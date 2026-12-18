"""Blind registration and template-bank fitting of independent slitless views.

Each view is a mapping with 2D data (observed_minus_bkg), continuum_template,
ivar, line_template at zero systemic velocity, and dispersion_vector in detector
pixels per km/s. The optional line_bank has shape (ny,nx,n_vproj*n_rt) in
C order (Rt fastest). A FastMultiLineRenderer can supply missing templates
and dispersion. The bank approximation translates each complex rigidly at
its reference wavelength. The continuous solver disperses every line separately.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .diagnostics import detect_multimodal_profile
from .models import LinearGeometry
from .source import C_KMS, ROTATION_PROFILES


def _rotation_curve_eval(radius, vproj, rt, profile='arctan'):
    x = radius / rt
    if profile == 'arctan':
        return (2.0 / np.pi) * vproj * np.arctan(x)
    if profile == 'tanh':
        return vproj * np.tanh(x)
    if profile == 'exponential':
        return vproj * (1.0 - np.exp(-x))
    return vproj * x / np.sqrt(1.0 + x * x)


def dispersion_velocity_vector_pix_per_kms(geometry, wavelength_A) -> np.ndarray:
    """Local signed (dx/dv, dy/dv) at observed wavelength in Angstrom."""
    w = float(wavelength_A)
    if not np.isfinite(w) or w <= 0:
        raise ValueError('wavelength_A must be positive and finite')
    if isinstance(geometry, LinearGeometry):
        dx = w / (C_KMS * geometry.dlambda_dp * math.hypot(1., geometry.slope))
        return np.array([dx, dx*geometry.slope])
    dv = 10.
    plus, minus = [np.asarray(geometry.offsets(w*(1.+v/C_KMS))[:2], float) for v in (dv, -dv)]
    return (plus-minus)/(2*dv)


def shift_image_cubic(image, shift_xy, *, mode='edge') -> np.ndarray:
    """Translate a stamp or stack (+x right, +y down) with Keys a=-1/2."""
    out = np.asarray(image, float)
    shift = np.asarray(shift_xy, float)
    if out.ndim not in (2, 3) or shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError('Require a 2D or 3D image and finite (dx,dy)')
    if mode not in ('edge', 'constant'):
        raise ValueError("mode must be 'edge' or 'constant'")
    for axis, delta in enumerate(shift[::-1]):
        if not delta:
            continue
        start = math.floor(-delta)
        t = -delta-start
        weights = (-.5*t*(1-t)**2, 1-2.5*t*t+1.5*t**3,
                   .5*t+2*t*t-1.5*t**3, -.5*t*t*(1-t))
        n = out.shape[axis]
        indices = np.arange(n) + start
        result = np.zeros_like(out)
        for j, weight in enumerate(weights, -1):
            if weight:
                sample = np.take(out, indices+j, axis=axis, mode='clip')
                if mode == 'constant':
                    np.moveaxis(sample, axis, 0)[(indices+j < 0) | (indices+j >= n)] = 0.
                result += weight*sample
        out = result
    return out


def _offset_sigmas(value, count):
    sigma = np.broadcast_to(np.asarray(np.inf if value is None else value, float), (count,)).copy()
    if not (sigma > 0).all():
        raise ValueError('Require positive offset prior sigma per visit')
    return sigma


def _velocity_search(cost, limit, coarse=100., fine=10.):
    if not np.isfinite([limit, coarse, fine]).all() or min(limit, coarse, fine) <= 0:
        raise ValueError('Velocity search limit and steps must be positive and finite')

    def grid(center, width, step):
        positive = np.arange(step, width, step)
        candidates = np.clip(center + np.r_[0., positive, -positive, -width, width], -limit, limit)
        return float(min(candidates, key=cost))

    coarse_v = grid(0., limit, coarse)
    return coarse_v, grid(coarse_v, min(limit, coarse), fine)


def _scaled_inverse(h):
    scale = np.sqrt(np.maximum(np.diag(h), 0.))
    scale[scale == 0] = 1.
    return np.linalg.pinv(h/scale[:, None]/scale, hermitian=True, rcond=1e-12)/scale[:, None]/scale


def _schur_covariance(h, count=2):
    """Marginalize the trailing nuisance block, independent of its column units."""
    cross = h[:count, count:]
    info = h[:count, :count] - cross @ _scaled_inverse(h[count:, count:]) @ cross.T
    info = .5*(info + info.T)
    if np.any(np.diag(info) <= 1.e-12*np.diag(h)[:count]):
        return np.full_like(info, np.nan)
    scale = np.sqrt(np.diag(info))
    corr = info/scale[:, None]/scale
    if np.linalg.eigvalsh(corr)[0] < 1e-12:
        return np.full_like(info, np.nan)
    return np.linalg.inv(corr)/scale[:, None]/scale


def _velocity_errors(h, vproj, rt, radii, profile):
    """Propagate the local Fisher matrix in (Vproj, ln Rt, nuisances)."""
    eps = 1.e-4
    jac = np.column_stack((
        _rotation_curve_eval(radii, 1., rt, profile),
        (_rotation_curve_eval(radii, vproj, rt*math.exp(eps), profile)
         - _rotation_curve_eval(radii, vproj, rt*math.exp(-eps), profile))/(2*eps)))
    result = {}
    for tag, matrix in [('conditional', h[:2, :2]), ('marginal', h)]:
        cov = _schur_covariance(matrix)
        errors = np.sqrt(np.maximum(0., np.einsum('ij,jk,ik->i', jac, cov, jac)))
        result[f'vproj_err_{tag}_km_s'] = float(np.sqrt(cov[0, 0]))
        result[f'v2re_err_{tag}_km_s'] = float(errors[-1])
    result['vproj_err_km_s'] = result['vproj_err_marginal_km_s']
    result['v2re_err_km_s'] = result['v2re_err_marginal_km_s']
    result['projected_curve_err_km_s'] = errors[:-1].tolist()
    return result


@dataclass(frozen=True)
class _View:
    data: np.ndarray
    cont: np.ndarray
    weight: np.ndarray
    line: np.ndarray
    disp: np.ndarray
    bank: np.ndarray | None


def _prepare(view, grid=None):
    data = np.asarray(view.get('observed_minus_bkg', view.get('data')), float)
    cont = view.get('continuum_template', view.get('continuum', view.get('cont')))
    cont = np.zeros_like(data) if cont is None else np.asarray(cont, float)
    if data.ndim != 2 or cont.shape != data.shape:
        raise ValueError('Require matching 2D data and continuum_template')
    ivar = view.get('ivar', view.get('inv_var', view.get('invvar')))
    if ivar is None:
        variance = view.get('variance', np.maximum(data, 0.) + view.get('background_e', 0.)
                            + view.get('read_noise_e', 0.)**2)
        variance = np.asarray(variance, float)
        if np.any((variance <= 0) & np.asarray(view.get('pixel_mask', True))):
            raise ValueError('Active pixels require positive variance or explicit ivar')
        ivar = np.divide(1., variance, where=variance > 0., out=np.zeros_like(variance))
    weight = np.where(view.get('pixel_mask', True), np.broadcast_to(ivar, data.shape), 0.)
    data = np.where(weight > 0, data, 0.)
    if not np.isfinite([data, cont, weight]).all() or (weight < 0).any() or not weight.any():
        raise ValueError('Require finite active data and continuum, nonnegative ivar and usable pixels')
    renderer = view.get('renderer')
    bank = view.get('line_bank', view.get('line_templates', view.get('templates', view.get('bank'))))
    line = view.get('line_template', view.get('line0', view.get('line')))
    disp = view.get('dispersion_vector', view.get('dispersion_pix_per_kms', view.get('disp')))
    if disp is None:
        disp = view.get('dispersion_vector_pix_per_kms', view.get('disp_vec'))
    if renderer is not None:
        if disp is None:
            wave = renderer.line_waves[renderer.line_rel_flux.argmax()]
            disp = dispersion_velocity_vector_pix_per_kms(renderer.order.geometry, wave)

        def render(v, rt):
            return renderer.render(vproj_km_s=v, rt_pixel=rt, sigma_v_km_s=view.get('sigma_v_km_s', 30.))

        if line is None:
            line = render(0., renderer.stellar_re_pixel)
        if grid is not None and bank is None:
            bank = np.stack([render(v, rt) for v in grid[0] for rt in grid[1]], axis=-1)
    if grid is not None:
        bank = np.asarray(bank, float)
        size = len(grid[0])*len(grid[1])
        if bank.shape == (len(grid[0]), len(grid[1]), *data.shape):
            bank = bank.reshape(size, *data.shape)
        if bank.shape == (size, *data.shape) and bank.shape != (*data.shape, size):
            bank = np.moveaxis(bank, 0, -1)
        if bank.shape == (*data.shape, len(grid[0]), len(grid[1])):
            bank = bank.reshape(*data.shape, size)
        if bank.shape != (*data.shape, size) or not np.isfinite(bank).all():
            raise ValueError('line_bank must be finite with shape (ny,nx,len(vproj_grid)*len(rt_grid))')
        if line is None:
            line = bank[..., np.argmin(abs(grid[0]))*len(grid[1])]
    line, disp = np.asarray(line, float), np.asarray(disp, float)
    if line.shape != data.shape or disp.shape != (2,) or not np.isfinite(line).all() or not np.isfinite(disp).all():
        raise ValueError('Require a matching line_template and finite dispersion_vector=(dx/dv,dy/dv)')
    return _View(data, cont, weight, line, disp, bank)


def _shifted(views, v, offsets, bank=False):
    return [(shift_image_cubic(view.bank if bank else view.line, xy+v*view.disp),
             shift_image_cubic(view.cont, xy)) for view, xy in zip(views, offsets)]


def _profile(views, shifted):
    """Exact shared nonnegative line, per-view nonnegative continuum and free sky.

    Eliminate sky by centering. At fixed line amplitude a the optimal continuum
    is max(0,(cy-a*cl)/cc). The remaining derivative is monotone piecewise
    linear. Solve for its root across all bank columns simultaneously.
    """
    terms = []
    for view, (line, cont) in zip(views, shifted):
        w, y, c = view.weight.ravel(), view.data.ravel(), cont.ravel()
        l = line.reshape(y.size, -1)
        norm = w.sum()
        ym, cm, lm = w@y/norm, w@c/norm, w@l/norm
        y, c, l = y-ym, c-cm, l-lm
        if np.ptp(c) == 0.:
            c = np.zeros_like(c)
        cc, cy, cl = (w*c)@c, (w*c)@y, (w*c)@l
        ll, ly = np.einsum('ij,i,ij->j', l, w, l), (w*y)@l
        terms.append((ll, ly, cl, cc, cy, ym, cm, lm, (w*y)@y))
    ll = np.sum([t[0] for t in terms], axis=0)
    ly = np.sum([t[1] for t in terms], axis=0)
    # The fully projected curvature is a lower bound on every segment.
    floor = ll - sum(t[2]**2/t[3] for t in terms if t[3] > 0)
    slope0 = -ly + sum(t[2]*max(0., t[4]/t[3]) for t in terms if t[3] > 0)
    lo = np.zeros_like(ll)
    hi = np.maximum(0., -slope0)/np.maximum(floor, np.maximum(ll*1e-14, 1.e-300))
    a = np.maximum(0., ly/np.maximum(ll, 1.e-300))
    for _ in range(60):
        slope, curvature = a*ll-ly, ll.copy()
        for _, _, cl, cc, cy, *_ in terms:
            if cc > 0:
                b = (cy-a*cl)/cc
                slope += cl*np.maximum(0., b)
                curvature -= np.where(b > 0., cl**2/cc, 0.)
        lo = np.where(slope < 0., a, lo)
        hi = np.where(slope >= 0., a, hi)
        candidate = a - slope/np.maximum(curvature, 1.e-300)
        new = np.where((candidate < lo) | (candidate > hi), (lo+hi)*.5, candidate)
        new = np.where(slope0 >= 0, 0., new)
        if np.all(abs(new-a) <= 1e-13*np.maximum(abs(new), 1e-30)):
            break
        a = new
    costs, amplitudes = [], []
    for ll, ly, cl, cc, cy, ym, cm, lm, yy in terms:
        b = np.maximum(0., (cy-a*cl)/cc) if cc > 0 else np.zeros_like(a)
        amplitudes.extend([b, ym-a*lm-b*cm])
        costs.append(np.maximum(0., yy+a*(a*ll-2*ly)+b*(b*cc+2*(a*cl-cy))))
    return np.sum(costs, axis=0), np.stack([a, *amplitudes])


def _registration_system(views, v, offsets, amplitudes, sigmas, v_sigma, fit_xy, derivatives=None):
    """Whitened Jacobian in [optional V,lnRt], A, v_sys, (c,b)_j, (x,y)_j."""
    n = len(views)
    shift_start = 2+2*n
    size = shift_start + (2*n if fit_xy else 0)
    blocks, residuals = [], []
    for j, (view, xy) in enumerate(zip(views, offsets)):
        shift = xy+v*view.disp
        line = shift_image_cubic(view.line, shift)
        cont = shift_image_cubic(view.cont, xy)
        a = amplitudes[0]
        b, sky = amplitudes[1+2*j:3+2*j]
        w = np.sqrt(view.weight.ravel())
        residuals.append((view.data-a*line-b*cont-sky).ravel()*w)
        block = np.zeros((w.size, size))
        block[:, 0] = line.ravel()
        block[:, 2+2*j] = cont.ravel()
        block[:, 3+2*j] = 1.
        for axis in (0, 1):
            step = .001*np.eye(2)[axis]
            dl = a*(shift_image_cubic(view.line, shift+step)-shift_image_cubic(view.line, shift-step))/.002
            block[:, 1] += view.disp[axis]*dl.ravel()
            if fit_xy:
                dc = b*(shift_image_cubic(view.cont, xy+step)-shift_image_cubic(view.cont, xy-step))/.002
                block[:, shift_start+2*j+axis] = (dl+dc).ravel()
        if derivatives is not None:
            d = shift_image_cubic(derivatives[j], shift).reshape(-1, 2)
            block = np.column_stack((a*d, block))
        blocks.append(block*w[:, None])
    prior = np.zeros(size)
    prior[1] = 1./v_sigma
    if fit_xy:
        prior[shift_start:] = 1./np.repeat(sigmas, 2)
    center = np.r_[amplitudes[0], v, amplitudes[1:], offsets.ravel() if fit_xy else []]
    prior_rows = np.diag(prior)
    if derivatives is not None:
        prior_rows = np.pad(prior_rows, ((0, 0), (2, 0)))
    return np.vstack([*blocks, prior_rows]), np.concatenate([*residuals, -center*prior])


def _register(views, limit, coarse, fine, v_prior, xy_prior, rounds, max_step, fit_xy, start=None):
    if not views or not isinstance(rounds, (int, np.integer)) or rounds < 0 or not 0 < max_step < np.inf:
        raise ValueError('Require views, nonnegative integer n_rounds and positive finite max_step_pix')
    sigmas = _offset_sigmas(xy_prior, len(views))
    v_sigma = np.inf if v_prior is None else float(v_prior)
    if not v_sigma > 0:
        raise ValueError('v_sys_prior_sigma_km_s must be positive')
    offsets = np.zeros((len(views), 2))

    def evaluate(v, xy):
        chi, amps = _profile(views, _shifted(views, v, xy))
        cost = chi[0] + (v/v_sigma)**2 + np.sum((xy/sigmas[:, None])**2)
        return cost, amps[:, 0]

    if start is None:
        coarse_v, v = _velocity_search(lambda v: evaluate(v, offsets)[0], limit, coarse, fine)
    else:
        coarse_v, v, offsets = start['coarse_v_sys_km_s'], start['v_sys_km_s'], start['offsets_xy_pix']
    cost, amps = evaluate(v, offsets)
    max_last = 0.
    accepted = True
    for _ in range(rounds):
        jac, residual = _registration_system(views, v, offsets, amps, sigmas, v_sigma, fit_xy)
        scale = np.linalg.norm(jac, axis=0)
        scale[scale == 0.] = 1.
        step = np.linalg.lstsq(jac/scale, residual, rcond=1.e-12)[0]/scale
        dv = step[1]
        dxy = step[-offsets.size:].reshape(offsets.shape) if fit_xy else np.zeros_like(offsets)
        largest = max(np.max(abs(dxy)), max(np.max(abs(dv*view.disp)) for view in views))
        damping = min(1., max_step/max(largest, 1.e-30))
        accepted = False
        # Re-profile the linear block exactly at each trial, including active bounds.
        for _ in range(10):
            trial_v = float(np.clip(v+damping*dv, -limit, limit))
            trial_xy = offsets+damping*dxy
            q, candidate = evaluate(trial_v, trial_xy)
            if q <= cost + 1.e-10*max(1., cost):
                accepted = True
                v, offsets, amps, cost = trial_v, trial_xy, candidate, q
                break
            damping *= .5
        max_last = float(largest*damping)
    jac, _ = _registration_system(views, v, offsets, amps, sigmas, v_sigma, fit_xy)
    h = jac.T@jac
    edge = bool(abs(v) >= limit-1.e-8)
    # A pure line without registration or redshift priors is degenerate:
    # a common velocity shift can be absorbed by independent visit offsets.
    indices = np.r_[1, 0, 2:h.shape[0]]
    identifiable = np.isfinite(_schur_covariance(h[np.ix_(indices, indices)], 1)[0, 0])
    return dict(v_sys_km_s=v, coarse_v_sys_km_s=coarse_v, offsets_xy_pix=offsets,
                prior_sigmas_xy_pix=sigmas, edge_hit=edge,
                converged=bool(identifiable and accepted and not edge and amps[0] > 0 and max_last < .1),
                n_rounds=rounds, max_last_step_pix=max_last,
                max_offset_pix=float(np.max(np.linalg.norm(offsets, axis=1))),
                gauss_newton_hessian=h, nuisance_covariance=_scaled_inverse(h),
                line_amplitude=float(amps[0]), continuum_amplitudes=amps[1::2],
                background_offsets_e=amps[2::2])


def solve_blind_recentering(views, *, v_sys_limit_km_s=1800., coarse_step_km_s=100.,
                            fine_step_km_s=10., v_sys_prior_sigma_km_s=None,
                            prior_sigma_xy_pix=None, n_rounds=2, max_step_pix=1.,
                            fit_xy_offsets=True) -> dict:
    """Fit a shared line amplitude and velocity, per-view continuum, sky and offsets.

    Matrix order is line amplitude, velocity, interleaved continuum/sky pairs,
    then interleaved dx/dy pairs. Priors act on absolute shifts around zero.
    """
    return _register([_prepare(view) for view in views], v_sys_limit_km_s, coarse_step_km_s,
                     fine_step_km_s, v_sys_prior_sigma_km_s, prior_sigma_xy_pix, n_rounds,
                     max_step_pix, fit_xy_offsets)


def _grid_diagnostics(vg, rg, chi, re_pixel, profile):
    """Profile Vproj and project the full accepted grid onto V(2 stellar Re)."""
    costs = chi.reshape(len(vg), len(rg))
    vp = costs.min(axis=1)
    order = np.argsort(vg)
    multi = detect_multimodal_profile(vg[order], vp[order])
    i, j = np.nonzero(costs <= vp.min()+3.841459)
    speeds = _rotation_curve_eval(2*re_pixel, vg[i], rg[j], profile)
    lo, hi = float(speeds.min()), float(speeds.max())
    null = float(vp[vg == 0][0]) if 0 in vg else None
    return dict(vproj_grid=vg.copy(), rt_grid=rg.copy(), velocity_profile_chi2=vp,
                null_chi2=null, delta_chi2_null=None if null is None else float(null-vp.min()),
                v2re_interval_km_s=(lo, hi), interval_lo_km_s=lo, interval_hi_km_s=hi,
                interval_width_km_s=hi-lo, multimodal=multi, is_multimodal=multi['is_multimodal'])


def fit_blind_recentered_profile(views, *, vproj_grid, rt_grid, re_pixel, rotation_profile='arctan',
                                 v_sys_limit_km_s=1800., v_sys_prior_sigma_km_s=None,
                                 prior_sigma_xy_pix=None, n_rounds=2, fit_xy_offsets=True,
                                 compute_schur_covariance=True) -> dict:
    """Profile signed speeds (km/s) and physical turnover radii (pixels).

    D is the excess chi-square relative to independent per-view grid minima
    at the same registration. Errors use local bank derivatives in V and ln Rt.
    """
    vg, rg = np.asarray(vproj_grid, float), np.asarray(rt_grid, float)
    if (any(g.ndim != 1 or not g.size or not np.isfinite(g).all()
            or np.unique(g).size != g.size for g in (vg, rg))
            or not (rg > 0).all() or not 0 < re_pixel < np.inf or rotation_profile not in ROTATION_PROFILES):
        raise ValueError('Require distinct finite grid values, positive radii and a valid rotation profile')
    prepared = [_prepare(view, (vg, rg)) for view in views]
    args = (v_sys_limit_km_s, 100., 10., v_sys_prior_sigma_km_s, prior_sigma_xy_pix,
            n_rounds, 1., fit_xy_offsets)
    result = _register(prepared, *args)
    previous = None
    for iteration in range(4):
        shifted = _shifted(prepared, result['v_sys_km_s'], result['offsets_xy_pix'], bank=True)
        chi, amps = _profile(prepared, shifted)
        best = int(chi.argmin())
        selected = [replace(view, line=view.bank[..., best]) for view in prepared]
        if best == previous or iteration == 3:
            break
        # Remove the bias of registration against a nonrotating template.
        result = _register(selected, *args, start=result)
        previous = best
    i, j = divmod(best, len(rg))
    v, rt = float(vg[i]), float(rg[j])
    separate = sum(_profile([view], [images])[0].min() for view, images in zip(prepared, shifted))
    dof = sum(np.count_nonzero(view.weight) for view in prepared) - 4 - len(prepared)*(2+2*fit_xy_offsets)
    result.update(vproj_km_s=v, rt_pixel=rt, rt_over_re=rt/re_pixel,
                  v2re_km_s=float(_rotation_curve_eval(2*re_pixel, v, rt, rotation_profile)),
                  chi2=float(chi[best]), dof=dof, D=max(0., float(chi[best]-separate)),
                  chi2_grid=chi.reshape(len(vg), len(rg)), line_amplitude=float(amps[0, best]),
                  continuum_amplitudes=amps[1::2, best], background_offsets_e=amps[2::2, best])
    bad = not result['converged'] or amps[0, best] <= 0 or dof <= 0
    result.update(_grid_diagnostics(vg, rg, chi, re_pixel, rotation_profile),
                  discordance=result['D'], bad_fit=bool(bad), status='fit_failed' if bad else 'ok',
                  z_resid=(result['chi2']/dof-1)*math.sqrt(dof/2) if dof > 0 else math.nan)
    if compute_schur_covariance:
        if min(len(vg), len(rg)) < 2:
            raise ValueError('Schur covariance requires at least two samples per grid axis')
        derivatives = []
        for view in prepared:
            bank = view.bank.reshape(*view.data.shape, len(vg), len(rg))
            dv = np.gradient(bank[..., j], vg, axis=-1)[..., i]
            dr = np.gradient(bank[..., i, :], np.log(rg), axis=-1)[..., j]
            derivatives.append(np.stack([dv, dr], axis=-1))
        jac, _ = _registration_system(
            selected, result['v_sys_km_s'], result['offsets_xy_pix'], amps[:, best],
            result['prior_sigmas_xy_pix'], np.inf if v_sys_prior_sigma_km_s is None else v_sys_prior_sigma_km_s,
            fit_xy_offsets, derivatives)
        result.update(_velocity_errors(jac.T@jac, v, rt, np.array([2*re_pixel]), rotation_profile))
    return result
