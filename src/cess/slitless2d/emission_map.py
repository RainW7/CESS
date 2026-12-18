"""Shared, nonnegative line morphology for registered slitless views.

Disk-plane coordinates use gas Re. The reported velocity is evaluated at
twice the stellar Re. Each visit carries its own dispersion, PSF, position
angle, continuum amplitude and sky offset.
"""
from dataclasses import dataclass, replace
import math
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from .diagnostics import compute_soft_residual_z
from .kinematics import _initial_variance
from .recentering import (_View, _grid_diagnostics, _profile, _rotation_curve_eval,
                          _velocity_errors, shift_image_cubic)
from .source import Sampling, _adaptive_psf_samples


def _rings(n, radius, legacy=False):
    if legacy:
        layout = [(0.55, 5), (1.17, 8), (1.88, 12)]
    else:
        # Annular populations proportional to circumference. Round cumulative
        # counts to keep the requested total, including the central node.
        nr = max(1, round(math.sqrt((n-1)/math.pi+.25)-.5))
        r = np.arange(1, nr+1)
        counts = np.diff(np.rint(np.r_[0, np.cumsum(r)]*(n-1)/r.sum()).astype(int))
        layout = zip(radius*r/nr, counts)
    centers = [(0., 0.)]
    for i, (rad, count) in enumerate(layout):
        if count:
            angles = 2*math.pi*(np.arange(count)+(0 if legacy else .5*(i % 2)))/count
            centers.extend(zip(rad*np.cos(angles), rad*np.sin(angles)))
    return np.array(centers)


def _smooth(renderer):
    if renderer.base_morphology.n == 1.:
        return renderer.u, renderer.v, renderer.w, renderer.r, renderer.cp
    disk = replace(renderer.base_morphology, n=1., pa_deg=0.)
    dx, dy, w, r, cp, _ = _adaptive_psf_samples(disk, Sampling(), 1., renderer._is_non_gaussian)
    return dx/disk.re_pixel, dy/disk.re_pixel, w, r/disk.re_pixel, cp


@dataclass(frozen=True)
class EmissionMapBasis:
    """Localized packet arrays are (n_nodes, order²), excluding the smooth atom.

    Metadata and penalties follow matrix column order, smooth first if present.
    The radius of a circular Gaussian enclosing half its flux equals its HWHM.
    """
    mode: str
    include_smooth_atom: bool
    quadrature_order: int
    centers_re: np.ndarray
    atom_types: np.ndarray
    scales_re: np.ndarray
    regularization_weights: np.ndarray
    x_disk: np.ndarray
    y_disk: np.ndarray
    w: np.ndarray
    r_disk: np.ndarray
    cos_phi: np.ndarray

    @property
    def n_atoms(self):
        return len(self.atom_types)

    @property
    def n_nodes(self):
        return len(self.centers_re)

    def _packets(self, renderer, indices):
        return (self.x_disk[indices], self.y_disk[indices]*renderer.base_morphology.axis_ratio,
                self.w[indices], self.r_disk[indices], self.cos_phi[indices])

    def render_atom_matrix(self, renderer, *, vproj_km_s, rt_pixel, v_sys_km_s=0.,
                           sigma_v_km_s=30., dx_pix=0., dy_pix=0.):
        """Return (ny*nx, n_atoms) line templates in expected electrons."""
        params = dict(vproj_km_s=vproj_km_s, rt_pixel=rt_pixel, v_sys_km_s=v_sys_km_s,
                      sigma_v_km_s=sigma_v_km_s, dx_pix=dx_pix, dy_pix=dy_pix)
        columns = []
        if self.include_smooth_atom:
            columns.append(renderer.render_custom_packets(*_smooth(renderer), **params).ravel())
        for i in range(self.n_nodes):
            columns.append(renderer.render_custom_packets(*self._packets(renderer, i), **params).ravel())
        return np.column_stack(columns)

    def combine_packets(self, weights, base_renderer):
        """Normalize coefficients before combining. Retain the smooth cutoff losses."""
        c = np.asarray(weights, float)
        if (c.shape != (self.n_atoms,) or not np.isfinite(c).all() or (c < 0).any()
                or not 0 < c.sum() < np.inf):
            raise ValueError('Require one nonnegative coefficient per atom and positive finite sum')
        c = c/c.sum()
        local = c[int(self.include_smooth_atom):]
        use = local > 0
        x, y, w, r, cp = self._packets(base_renderer, use)
        packets = [a.ravel() for a in (x, y, w*local[use, None], r, cp)]
        if self.include_smooth_atom and c[0] > 0:
            x, y, w, r, cp = _smooth(base_renderer)
            return tuple(np.concatenate(pair) for pair in zip((x, y, w*c[0], r, cp), packets))
        return tuple(packets)


def build_emission_map_basis(*, mode='dense', n_target_nodes=177, radius_max_re=2.4,
                             atom_hwhm_re=.22, include_smooth_atom=True, quadrature_order=5,
                             coarse_hwhm_re=.45, n_coarse_nodes=26):
    """Construct concentric Gaussian dictionaries in the intrinsic disk plane."""
    if mode not in ('dense', 'hybrid_multiscale', 'coarse_26'):
        raise ValueError('Unknown basis mode')
    for n in (n_target_nodes, quadrature_order, n_coarse_nodes):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('Node counts and quadrature order must be positive integers')
    if not all(0 < x < math.inf for x in (radius_max_re, atom_hwhm_re, coarse_hwhm_re)):
        raise ValueError('Scales in Re must be finite and positive')
    layers = []
    if mode != 'dense':
        n = 26 if mode == 'coarse_26' else n_coarse_nodes
        layers.append(('coarse', coarse_hwhm_re, _rings(n, radius_max_re, legacy=n == 26)))
    if mode != 'coarse_26':
        layers.append(('fine', atom_hwhm_re, _rings(n_target_nodes, radius_max_re)))
    centers = np.vstack([c for _, _, c in layers])
    types = [name for name, _, c in layers for _ in c]
    scales = np.array([s for _, s, c in layers for _ in c])
    nodes, coeff = hermgauss(quadrature_order)
    offsets = np.array(np.meshgrid(nodes, nodes)).reshape(2, -1)/math.sqrt(math.log(2.))
    x, y = centers.T[:, :, None] + offsets[:, None, :]*scales[:, None]
    w = np.broadcast_to(np.outer(coeff, coeff).ravel()/math.pi, x.shape)
    radius = np.hypot(x, y)
    cp = np.divide(x, radius, out=np.zeros_like(x), where=radius > 0)
    penalty = (scales.min()/scales)**2
    if include_smooth_atom:
        types.insert(0, 'smooth')
        scales, penalty = np.r_[1., scales], np.r_[1.e-6, penalty]
    return EmissionMapBasis(mode, include_smooth_atom, quadrature_order, centers, np.array(types),
                            scales, penalty, x, y, w, radius, cp)


@dataclass
class _Visit:
    view: _View
    renderer: object
    params: dict
    variance: np.ndarray

    def projected(self, columns):
        """Whiten and remove the span of free sky and continuum for this visit."""
        root = np.sqrt(self.view.weight.ravel())
        cont = self.view.cont.ravel()
        mat = np.column_stack((columns, self.view.data.ravel()))*root[:, None]
        sky = root/np.linalg.norm(root)
        mat -= np.outer(sky, sky@mat)
        if np.ptp(cont[root > 0]) > 0:
            c = root*cont
            c -= sky*(sky@c)
            c /= np.linalg.norm(c)
            mat -= np.outer(c, c@mat)
        return mat[:, :-1], mat[:, -1]


def _visit(row, sigma):
    renderer = row['renderer']
    y = np.asarray(row['observed_minus_bkg'], float)
    c = np.asarray(row['continuum_template'], float)
    mask = row.get('pixel_mask')
    mask = np.ones_like(y, bool) if mask is None else np.asarray(mask, bool)
    if not renderer.shape_yx == y.shape == c.shape == mask.shape or not mask.any():
        raise ValueError('Require matching stamp and mask shapes with included pixels')
    dx, dy = row.get('xy_offset_pix', (0., 0.))
    params = dict(v_sys_km_s=row.get('v_sys_km_s', 0.), sigma_v_km_s=sigma, dx_pix=dx, dy_pix=dy)
    if not np.isfinite(list(params.values())).all():
        raise ValueError('Invalid registration or dispersion')
    noise = float(row['read_noise_e'])
    bg = np.broadcast_to(np.asarray(row['background_e'], float), y.shape)
    if noise < 0 or not np.isfinite(noise) or (bg[mask] < 0).any() or not np.isfinite(bg[mask]).all():
        raise ValueError('Require finite nonnegative background and read noise')
    var = _initial_variance(y, c, mask.ravel(), np.maximum(bg + noise**2, 1.e-12))
    c = np.where(mask, c, 0.)
    if dx or dy:
        c = shift_image_cubic(c, (dx, dy))
    view = _View(np.where(mask, y, 0.), c, np.where(mask, 1./var, 0.), None, None, None)
    return _Visit(view, renderer, params, var)


def _solve_map(visits, basis, v, rt, lam):
    blocks = [s.projected(basis.render_atom_matrix(s.renderer, vproj_km_s=v, rt_pixel=rt, **s.params))
              for s in visits]
    design = np.vstack([a for a, _ in blocks])
    data = np.concatenate([b for _, b in blocks])
    gram = design.T@design
    penalty = lam*np.median(gram.diagonal())*basis.regularization_weights
    system = gram + np.diag(penalty)
    try:
        lower = np.linalg.cholesky(system)
        rhs = solve_triangular(lower, design.T@data, lower=True)
        c = nnls(lower.T, rhs)[0]
    except (np.linalg.LinAlgError, RuntimeError):
        # Rank-deficient or unregularized dictionaries: avoid normal equations.
        aug = np.vstack((design, np.diag(np.sqrt(penalty))))
        q, r = np.linalg.qr(aug, mode='reduced')
        c = nnls(r, q[:data.size].T@data)[0]
    if not 0 < c.sum() < math.inf:
        raise FloatingPointError('No positive emission map')
    active = np.ix_(c > 0, c > 0)
    if np.any(penalty):
        edf = np.trace(np.linalg.solve(system[active], gram[active]))
    else:
        edf = np.linalg.matrix_rank(design[:, c > 0])
    return c/c.sum(), float(edf), penalty


def _bank(s, packets, vg, rg):
    # All turnover radii produce identical templates at zero velocity.
    images = []
    for v in vg:
        for j, rt in enumerate(rg):
            if v == 0 and j:
                images.append(images[-1])
            else:
                images.append(s.renderer.render_custom_packets(
                    *packets, vproj_km_s=v, rt_pixel=rt, **s.params))
    return np.stack(images, axis=-1), s.view.cont


def _map_errors(visits, basis, weights, penalty, amp, v, rt):
    """Local Schur errors including active map amplitudes and visit nuisances."""
    active = weights > 0
    h = np.diag(np.r_[0., 0., penalty[active]])
    for s in visits:
        packets = basis.combine_packets(weights, s.renderer)

        def render(speed, radius):
            return s.renderer.render_custom_packets(*packets, vproj_km_s=speed, rt_pixel=radius, **s.params)

        dv = (render(v+1., rt)-render(v-1., rt))/2.
        dr = (render(v, rt*math.exp(.001))-render(v, rt*math.exp(-.001)))/.002
        atoms = basis.render_atom_matrix(s.renderer, vproj_km_s=v, rt_pixel=rt, **s.params)
        jac, _ = s.projected(np.column_stack((amp*dv.ravel(), amp*dr.ravel(), atoms[:, active])))
        h += jac.T@jac
    r = visits[0].renderer
    return _velocity_errors(h, v, rt, np.array([2*r.stellar_re_pixel]), r.rotation_profile)


def _fit_grid(vproj_grid, rt_grid, re):
    vg = np.asarray(np.arange(-360., 361., 30.) if vproj_grid is None else vproj_grid, float)
    rg = np.asarray(re*np.array([.3, .6, 1., 1.6]) if rt_grid is None else rt_grid, float)
    if (any(a.ndim != 1 or not a.size or not np.isfinite(a).all() or (np.diff(a) <= 0).any()
            for a in (vg, rg)) or rg[0] <= 0):
        raise ValueError('Require increasing finite grids and positive turnover radii')
    return np.union1d(vg, [0.]), rg


def fit_shared_emission_map(visits, *, basis=None, mode='dense', n_target_nodes=177,
                            atom_hwhm_re=.22, lam=.01, vproj_grid=None, rt_grid=None,
                            multi_start_vproj=(-180., 0., 180.), max_alternating_iters=3,
                            dv_tol_km_s=2., sigma_v_km_s=30., soft_var_fraction=0.,
                            compute_schur_covariance=False) -> dict:
    """Alternate regularized map reconstruction and exact shared-flux profiling.

    Observations, sky background and read noise are in electrons. True masks
    include pixels. Registration is fixed. The discrete velocity profile, D and
    nested null condition on the final normalized map. Across starts the
    objective includes its ridge cost. Schur errors marginalize active atoms.
    """
    start = time.perf_counter()
    starts = np.asarray(multi_start_vproj, float)
    if (starts.ndim != 1 or not starts.size or not np.isfinite(starts).all()
            or not isinstance(max_alternating_iters, (int, np.integer)) or max_alternating_iters < 1
            or not all(0 <= a < np.inf for a in (lam, dv_tol_km_s, sigma_v_km_s, soft_var_fraction))):
        raise ValueError('Invalid starting velocities, iteration count, regularization, dispersion or tolerance')
    shots = [_visit(row, sigma_v_km_s) for row in visits]
    if not shots:
        raise ValueError('At least one view required')
    views = [s.view for s in shots]
    ref = shots[0].renderer
    re, profile = ref.stellar_re_pixel, ref.rotation_profile
    if any(s.renderer.rotation_profile != profile or s.renderer.stellar_re_pixel != re for s in shots):
        raise ValueError('Views must share a rotation profile and stellar Re in pixels')
    vg, rg = _fit_grid(vproj_grid, rt_grid, re)
    if basis is None:
        basis = build_emission_map_basis(mode=mode, n_target_nodes=n_target_nodes, atom_hwhm_re=atom_hwhm_re)
    dof = sum(np.count_nonzero(view.weight) for view in views)-3-2*len(views)
    # Several starts often reach the same (V, Rt). Cache compact grid scores,
    # retaining images only for the winning solution.
    cache = {}

    def step(v, rt):
        if (v, rt) not in cache:
            w, edf, penalty = _solve_map(shots, basis, v, rt, lam)
            banks = [_bank(s, basis.combine_packets(w, s.renderer), vg, rg) for s in shots]
            chi, amps = _profile(views, banks)
            idx = int(chi.argmin())
            if not np.isfinite(chi).all() or not 0 < amps[0, idx] < np.inf:
                raise FloatingPointError('Invalid profiled amplitudes or costs')
            separate = sum(_profile([view], [bank])[0].min() for view, bank in zip(views, banks))
            d = max(0., float(chi[idx]-separate))
            i, j = divmod(idx, len(rg))
            a = amps[:, idx]
            objective = float(chi[idx]+a[0]**2*(penalty@np.square(w)))
            cache[v, rt] = (objective, vg[i], rg[j], w, edf, penalty, chi, a, d)
        return cache[v, rt]

    best = None
    failures = []
    for v0 in starts:
        v, rt = float(v0), rg[np.argmin(abs(rg-.6*re))]
        try:
            for iteration in range(1, max_alternating_iters+1):
                solution = step(v, rt)
                dv = float(solution[1]-v)
                v, rt = solution[1:3]
                if abs(dv) <= dv_tol_km_s:
                    break
        except (np.linalg.LinAlgError, RuntimeError, FloatingPointError) as exc:
            failures.append(str(exc))
            continue
        if best is None or (solution[0], abs(dv)) < (best[0][0], abs(best[2])):
            best = solution, iteration, dv

    info = dict(n_basis_atoms=basis.n_atoms, dof=dof, soft_var_fraction=soft_var_fraction,
                failed_starts=tuple(failures), vproj_grid=vg, rt_grid=rg)
    if best is None:
        nan = math.nan
        return dict(**info, status='map_failed', ok=False, bad_fit=True, map_failed=True,
                    optimizer_success=False, early_stopped=False, line_amplitude=0.,
                    vproj_km_s=nan, rt_pixel=nan, rt_over_re=nan, v2re_km_s=nan,
                    v2re_interval_km_s=(nan, nan), interval_lo_km_s=nan, interval_hi_km_s=nan,
                    interval_width_km_s=nan, chi2=nan, dof_effective=nan, edf=nan, z_resid=nan,
                    z_soft=nan, delta_chi2_null=nan, null_chi2=nan, D=nan, discordance=nan,
                    multimodal=None, is_multimodal=False, weights=np.zeros(basis.n_atoms),
                    n_active_atoms=0, n_iters=0, dv_last_km_s=nan,
                    velocity_profile_chi2=np.full_like(vg, nan), model_images=[],
                    fit_seconds=time.perf_counter()-start)

    (objective, v, rt, weights, edf, penalty, chi, amps, d), iteration, dv = best
    early = abs(dv) > dv_tol_km_s
    models = []
    for k, s in enumerate(shots):
        image = s.renderer.render_custom_packets(*basis.combine_packets(weights, s.renderer),
                                                vproj_km_s=v, rt_pixel=rt, **s.params)
        models.append(amps[0]*image+amps[2*k+1]*s.view.cont+amps[2*k+2])
    soft = compute_soft_residual_z([view.data for view in views], models, [s.variance for s in shots],
                                   pixel_masks=[view.weight > 0 for view in views], dof=dof,
                                   edf=edf, soft_var_fraction=soft_var_fraction)
    nu = soft['dof_effective']
    chi2 = float(chi.min())
    ok = bool(not early and dof > 0)
    info.update(_grid_diagnostics(vg, rg, chi, re, profile))
    info.update(soft)
    if compute_schur_covariance:
        info.update(_map_errors(shots, basis, weights, penalty, amps[0], v, rt))
    return dict(**info, status='ok' if ok else ('early_stopped' if early else 'invalid_dof'),
                ok=ok, bad_fit=not ok, map_failed=False, optimizer_success=ok, early_stopped=early,
                vproj_km_s=float(v), rt_pixel=float(rt), rt_over_re=float(rt/re),
                v2re_km_s=float(_rotation_curve_eval(2*re, v, rt, profile)),
                objective=objective, chi2=chi2, edf=edf, chi2_grid=chi.reshape(vg.size, rg.size),
                z_resid=(chi2/nu-1)*math.sqrt(nu/2.), D=d, discordance=d,
                weights=weights, n_active_atoms=int(np.count_nonzero(weights)),
                line_amplitude=float(amps[0]), continuum_amplitudes=amps[1::2],
                background_offsets_e=amps[2::2], n_iters=iteration, dv_last_km_s=dv,
                model_images=models, fit_seconds=time.perf_counter()-start)
