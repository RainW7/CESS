"""Lazy, continuous positive Gaussian mixtures for 1D Sérsic extraction."""
from functools import lru_cache
import hashlib
from io import BytesIO
import math

import numpy as np
from scipy.special import chndtr, erf, roots_legendre

from cess.morphology.aperture import _integer, _real
from cess.resources import resource_path

REE80_TO_SIGMA = 1 / math.sqrt(2 * math.log(5))
BASIS_PATH = resource_path('basic_file/sersic_mge_1d_v11.npz')


@lru_cache(maxsize=1)
def _basis():
    raw = BASIS_PATH.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        grid, sigma = data['n'], data['sigma_over_re']
        weights = data['weights'].astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    return grid, sigma, weights, hashlib.sha256(raw).hexdigest()


def basis_provenance():
    """Bind the loaded coefficients to the exact bytes used by this process."""
    return dict(schema='cess.profile_library_description', version=4,
                provenance_status='bundled_sersic_mge_1d_v11',
                resources=dict(source_basis=dict(path=str(BASIS_PATH), sha256=_basis()[3])))


def fast_mge_decomposition(n):
    """Convexly interpolate densities on shared widths, omitting zero weights."""
    n = _real(n, 'n')
    if not .5 <= n <= 8:
        raise ValueError('Sérsic n must be in [0.5, 8]')
    grid, sigma, fits, _ = _basis()
    i = grid.searchsorted(n)
    w = fits[i]
    if grid[i] != n:
        t = (n - grid[i - 1]) / (grid[i] - grid[i - 1])
        w = (1 - t) * fits[i - 1] + t * w
    active = w > 0
    weights = w[active]
    return sigma[active], weights / weights.sum()


def _components(n, re_pixel, axis_ratio, psf_sigma_pixel, re_kind):
    q = _real(axis_ratio, 'axis_ratio')
    re = _real(re_pixel, 're_pixel')
    psf = _real(psf_sigma_pixel, 'psf_sigma_pixel', positive=False)
    if q > 1 or re_kind not in ('major', 'circularized'):
        raise ValueError('Require q <= 1 and major or circularized Re')
    if re_kind == 'circularized':
        re /= math.sqrt(q)
    sigma, w = fast_mge_decomposition(n)
    return (sigma * re)**2, w, q, psf**2


@lru_cache(maxsize=16)
def _quadrature(order):
    x, w = roots_legendre(order)
    return (x + 1) / 2, w / 2


def _extent(sigma, weights, target, lower, upper, spatial):
    """Binary search monotone enclosed probability, saturating at the cap."""
    if not 0 < _real(target, 'target fraction') < 1:
        raise ValueError('Target fraction must be in (0, 1)')
    lo = _integer(lower, 'minimum', int(spatial))
    hi = _integer(upper, 'maximum', lo, 1001 if spatial else 1024)
    if spatial:
        lo, hi = lo // 2, (hi - 1) // 2
        if lo > hi:
            raise ValueError('Spatial range contains no odd width')
    factor = 1 / (math.sqrt(2) * sigma)
    while lo < hi:
        mid = (lo + hi) // 2
        if erf((mid + .5) * factor) @ weights >= target:
            hi = mid
        else:
            lo = mid + 1
    return 2 * lo + 1 if spatial else lo


def _rectangle(x, y, rho, w, n_quad):
    """Mixture P(|X|<x, |Y|<y) for standardized edges and component correlations.

    Integrate the bivariate normal CDF derivative from independence to rho.
    Substituting rho=sin(theta) cancels its singular Jacobian. Beyond 8 sigma
    a marginal tail contributes less than 1.3e-15 to any rectangle.
    """
    mass = erf(x / math.sqrt(2)) @ (w * erf(y / math.sqrt(2)))
    active = (y < 8) & (rho > 1.e-14)
    if active.any():
        nodes, weights = _quadrature(n_quad)
        angle = np.arcsin(rho[active])
        # Cluster the angular nodes at the correlated endpoint for very
        # thin, tilted disks. Include the Jacobian of t -> 1-(1-t)^2.
        if angle.max() > 1.4:
            weights = weights * (2 * (1 - nodes))
            nodes = nodes * (2 - nodes)
        theta = angle[:, None] * nodes
        r = np.sin(theta)
        scale = -.5 / np.cos(theta)**2
        edges = x[:, active]
        i, j = np.nonzero(edges < 8)
        u, v = edges[i, j, None], y[active][j, None]
        cross = 2 * u * v * r[j]
        base = u*u + v*v
        integral = (np.exp((base - cross) * scale[j]) -
                    np.exp((base + cross) * scale[j])) @ weights
        mass += np.bincount(i, integral * (angle * w[active] / math.pi)[j], minlength=len(x))
    return mass


def fast_mge_strip_kernel(n, re_pixel, pa_deg, axis_ratio, psf_sigma_pixel, *,
                          lsf_convention='point_source', re_kind='major', spatial_pixels=None,
                          target_strip_fraction=.95, min_spatial_pixels=5, max_spatial_pixels=81,
                          kernel_radius_pixels=None, target_kernel_fraction=.995,
                          min_kernel_radius=4, max_kernel_radius=64, apply_morphology=True, n_quad=24):
    """Absolute spatial probabilities and conditional, finite dispersion kernel.

    PA is measured from image x in degrees. All sizes are pixels. The point
    source LSF already includes the dispersion PSF. The finite x window retains
    its actual probability even when the requested containment exceeds the cap.
    """
    a2, w, q, p2 = _components(n, re_pixel, axis_ratio, psf_sigma_pixel, re_kind)
    if lsf_convention not in ('point_source', 'pre_psf'):
        raise ValueError('Unknown lsf_convention')
    if not isinstance(apply_morphology, (bool, np.bool_)):
        raise ValueError('apply_morphology must be boolean')
    if not math.isfinite(pa_deg):
        raise ValueError('Nonfinite PA')
    n_quad = _integer(n_quad, 'n_quad', 1, 512)
    angle = math.radians(pa_deg % 180)
    c, s = math.cos(angle), math.sin(angle)
    sx = np.sqrt(a2 * (c*c + (q*s)**2) + (p2 if lsf_convention == 'pre_psf' else 0))
    sy = np.sqrt(a2 * (s*s + (q*c)**2) + p2)
    rho = np.minimum(1., a2 * abs(c*s) * (1 - q*q) / (sx * sy))
    count = (_extent(sy, w, target_strip_fraction, min_spatial_pixels, max_spatial_pixels, True)
             if spatial_pixels is None else _integer(spatial_pixels, 'spatial_pixels', 1, 1001))
    radius = (_extent(sx, w, target_kernel_fraction, min_kernel_radius, max_kernel_radius, False)
              if kernel_radius_pixels is None else _integer(kernel_radius_pixels, 'kernel_radius_pixels', 0, 1024))
    y = count / (2 * sy)
    fraction = min(1., float(erf(y / math.sqrt(2)) @ w))
    edges = np.arange(count + 1) - count / 2
    height = .5 * (np.diff(erf(edges[:, None] / (math.sqrt(2)*sy)), axis=0) @ w)
    width = np.ones(1)
    if apply_morphology:
        x = (np.arange(radius + 1)[:, None] + .5) / sx
        enclosed = _rectangle(x, y, rho, w, n_quad) / fraction
        # Enforce monotonicity at machine precision in the Gaussian tails.
        enclosed = np.maximum.accumulate(np.minimum(enclosed, 1.))
        side = .5 * np.diff(enclosed)
        width = np.concatenate((side[::-1], enclosed[:1], side))
    return dict(width=width, height=height, source_fraction=fraction, spatial_pixels=count,
                kernel_radius_pixels=len(width)//2, profile_height_sum=float(height.sum()))


def mge_elliptical_aperture_fraction(n, re_pixel, axis_ratio, a_ap_pixel, b_ap_pixel,
                                     psf_sigma_pixel, *, re_kind='major'):
    """Centered, aligned ellipse mass via the Hoyt CDF of each Gaussian.

    After scaling to the unit circle the radial CDF is a difference of two
    first-order Marcum Q functions, evaluated as noncentral chi-square CDFs.
    """
    a2, w, q, p2 = _components(n, re_pixel, axis_ratio, psf_sigma_pixel, re_kind)
    x = _real(a_ap_pixel, 'a_ap_pixel') / np.sqrt(a2 + p2)
    y = _real(b_ap_pixel, 'b_ap_pixel') / np.sqrt(a2 * q*q + p2)
    active = np.minimum(x, y) < 9
    u, v = ((x[active] + y[active])/2)**2, ((x[active] - y[active])/2)**2
    mass = np.ones_like(w)
    mass[active] = chndtr(u, 2, v) - chndtr(v, 2, u)
    return min(1., float(mass @ w))
