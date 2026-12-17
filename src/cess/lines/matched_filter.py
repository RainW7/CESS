"""Pixel-integrated Gaussian emission templates on calibrated spectra.

Wavelengths in Angstrom, flux density and errors in uJy, adjacent covariance
in uJy squared. Masks are True on usable samples. Variances are conditional
on fixed centers and clipping decisions. No continuum division in detection.
"""
from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from scipy.sparse import csr_matrix

from cess.constants import C_AA_S as C_AA
from cess.contracts import FORCED_LINE_DTYPE
from cess.spectra.integration import bin_edges

FWHM = 2.3548200450309493
ATOMIC_LINES = {
    'Lyalpha': 1215.67, 'CIV': 1549.06, 'CIII]': 1908.73, 'MgII': 2798.75,
    '[OII]': 3727.42, 'Hbeta': 4861.35, '[OIII]4959': 4958.91,
    '[OIII]5007': 5006.84, 'Halpha+[NII]': 6562.82, '[SII]': 6723.60}


def _inputs(wave, flux, error, mask, covariance=None):
    w, f, e = (np.asarray(a, float) for a in (wave, flux, error))
    edges = bin_edges(w)
    if f.shape != w.shape or e.shape != w.shape or (mask is not None and np.shape(mask) != w.shape):
        raise ValueError('Expected aligned wavelength, flux, error and mask vectors')
    valid = np.isfinite(f) & np.isfinite(e) & (e > 0)
    if mask is not None:
        valid &= np.asarray(mask) == 1
    factor = 1.e-29*C_AA/w**2
    cov = np.zeros(w.size-1)
    if covariance is not None:
        if np.shape(covariance) != cov.shape:
            raise ValueError('covariance_lag1 must have length N-1')
        cov = np.where(valid[:-1] & valid[1:], covariance, 0.)*factor[:-1]*factor[1:]
    return (w, edges, np.where(valid, f*factor, 0.), np.where(valid, e*factor, 1.),
            valid, cov, factor)


def _projection(x, error, use, degree):
    """Return design and coefficient map B such that fitted flux = X B f."""
    design = np.polynomial.chebyshev.chebvander(x, min(degree, use.sum()-1))
    weights = use/error
    return design, np.linalg.pinv(weights[:, None]*design)*weights


def _fit(w, f, e, valid, degree, n_iter, upper, lower):
    x = 2*(w-w[0])/(w[-1]-w[0])-1
    keep = valid.copy()
    for iteration in range(n_iter+1):
        design, transform = _projection(x, e, keep, degree)
        continuum = design @ (transform @ f)
        if iteration == n_iter:
            break
        residual = (f-continuum)/e
        # Extreme peaks can displace the entire first fit. If a majority
        # would be discarded, initialize with a robust flux envelope,
        # then re-fit and allow rejected continuum pixels to re-enter.
        new = valid & (residual <= upper) & (residual >= -lower)
        if new.sum()*2 < valid.sum():
            distance = abs(f-np.median(f[valid]))
            new = valid & (distance <= 5*np.maximum(np.median(distance[valid]), e))
        if new.sum() <= degree or np.array_equal(new, keep):
            break
        keep = new
    return continuum, keep, design, transform


def fit_weighted_continuum(wave, flux_ujy, error_ujy, mask=None, *, degree=3, n_iter=4,
                           sigma_upper=2.5, sigma_lower=3.5):
    """Return clipped inverse-variance Chebyshev f_lambda and retained pixels."""
    w, _, f, e, valid, _, _ = _inputs(wave, flux_ujy, error_ujy, mask)
    if not valid.any():
        return np.full_like(w, np.nan), valid
    return _fit(w, f, e, valid, degree, n_iter, sigma_upper, sigma_lower)[:2]


def effective_line_fwhm_aa(target_fwhm_aa, width_kernel, dlambda_aa):
    """Combine a Gaussian target with the central moment of the actual strip."""
    if width_kernel is None:
        return float(target_fwhm_aa)
    kernel = np.asarray(width_kernel, float)
    if (kernel.ndim != 1 or not np.isfinite(kernel).all() or np.any(kernel < 0)
            or kernel.sum() <= 0):
        raise ValueError('Invalid morphology kernel')
    prob = kernel/kernel.sum()
    x = np.arange(kernel.size)
    return np.hypot(target_fwhm_aa, FWHM*dlambda_aa*np.sqrt(prob @ (x-prob@x)**2))


def _variance(a, e, cov):
    active = (a[:-1] != 0) & (a[1:] != 0)
    return np.sum((a*e)**2) + 2*np.sum((a[:-1]*a[1:])[active]*cov[active])


def measure_matched_filter_at(wave, flux_ujy, error_ujy, center_wave_aa, fwhm_eff_aa, *,
                              covariance_lag1=None, mask=None, model_ujy=None,
                              continuum_flam=None, local_sideband=True):
    """Estimate integrated flux (erg/s/cm²) and observed EW (Angstrom).

    Fit a weighted affine continuum on both flanks or a clipped band continuum
    at edges. Project the template through the same fit to remove wing leakage.
    A caller-supplied fallback continuum is treated as fixed.
    """
    w, edges, f, e, valid, cov, factor = _inputs(wave, flux_ujy, error_ujy, mask, covariance_lag1)
    c, sigma = center_wave_aa, fwhm_eff_aa/FWHM
    if not np.isfinite([c, sigma]).all() or sigma <= 0:
        raise ValueError('Require a finite center and positive Gaussian width')
    step = np.median(np.diff(w))
    radius = max(2.5*sigma, 2*step)
    inner, outer = max(4*sigma, radius+step), max(9*sigma, radius+6*step)
    l = np.searchsorted(w, c-radius)
    u = np.searchsorted(w, c+radius, side='right')
    ll, lu, rl, ru = np.searchsorted(w, [c-outer, c-inner, c+inner, c+outer])
    result = dict(line_start=l, line_stop=u, left_start=ll, left_stop=lu, right_start=rl,
                  right_stop=ru, nline=u-l, nside=lu-ll+ru-rl, valid=False, flag=2,
                  reason='insufficient_support', flux=np.nan, flux_error=np.nan, error=np.nan,
                  snr=np.nan, model_flux=np.nan, model_snr=np.nan, continuum_flam=np.nan,
                  ew_obs_aa=np.nan, model_ew_obs_aa=np.nan)
    core = valid & (abs(w-c) <= radius)
    if not core.any() or not edges[0] <= c <= edges[-1]:
        return result
    mass = np.diff(ndtr((edges-c)/sigma))
    g = mass/(mass.sum()*np.diff(edges))
    side = valid & (abs(w-c) >= inner) & (abs(w-c) < outer)
    x = (w-c)/outer
    affine = local_sideband and side[ll:lu].sum() >= 2 and side[rl:ru].sum() >= 2
    fixed = not affine and continuum_flam is not None
    if affine:
        design, transform = _projection(x, e, side, 1)
        at_center = transform[0]
    elif not fixed:
        support = valid & ~core
        if support.sum() < 2:
            return result
        _, _, design, transform = _fit(w, f, e, support, 3, 4, 2.5, 3.5)
        xc = 2*(c-w[0])/(w[-1]-w[0])-1
        at_center = np.polynomial.chebyshev.chebval(xc, transform)
    a = core*g/e**2
    if fixed:
        baseline = np.broadcast_to(continuum_flam, w.shape)
        f = np.where(valid, f-baseline, 0.)
    else:
        a -= (a @ design) @ transform
    norm = a @ g
    if norm <= 0:
        return result
    a /= norm
    variance = _variance(a, e, cov)
    if not np.isfinite(variance) or variance <= 0:
        return dict(result, flag=128, reason='invalid_variance')
    err = np.sqrt(variance)
    flux = a @ f
    cont = np.interp(c, w, baseline) if fixed else at_center @ (f-flux*g)
    if not np.isfinite(flux):
        return dict(result, flag=64, reason='invalid_continuum')
    result.update(valid=True, flag=0, reason='ok', flux=flux, error=err, flux_error=err,
                  snr=flux/err, continuum_flam=cont, ew_obs_aa=flux/cont if cont > 0 else np.nan)
    if model_ujy is not None:
        model = np.where(valid, np.asarray(model_ujy)*factor, 0.)
        if fixed:
            model_cont, _ = fit_weighted_continuum(w, model_ujy, error_ujy, valid & ~core)
            model = np.where(valid, model-model_cont, 0.)
            mc = np.interp(c, w, model_cont)
        mf = a @ model
        if not fixed:
            mc = at_center @ (model-mf*g)
        result.update(model_flux=mf, model_snr=mf/err, model_ew_obs_aa=mf/mc if mc > 0 else np.nan)
    return result


@lru_cache(maxsize=1)
def _template_geometry(wave_bytes, sigma):
    """Reuse only geometry between adjacent noisy and noiseless scans."""
    w = np.frombuffer(wave_bytes, dtype=float)
    edges = bin_edges(w)
    lo = np.searchsorted(edges, w-8*sigma).clip(1, w.size)-1
    hi = np.searchsorted(edges, w+8*sigma).clip(1, w.size)
    row = np.repeat(np.arange(w.size), hi-lo)
    col = np.arange(row.size) + np.repeat(lo-np.cumsum(hi-lo)+(hi-lo), hi-lo)
    mass = ndtr((edges[col+1]-w[row])/sigma)-ndtr((edges[col]-w[row])/sigma)
    g = mass / (np.bincount(row, mass)[row]*np.diff(edges)[col])
    indptr = np.r_[0, np.cumsum(hi-lo)]
    return row, col, csr_matrix((g, col, indptr), shape=(len(w), len(w)))


def _scan(w, edges, f, e, valid, cov, sigma, fit):
    """Banded template bank. Include low-rank continuum terms in A C A^T."""
    continuum, _, design, transform = fit
    row, col, templates = _template_geometry(w.tobytes(), sigma)
    g = templates.data
    weights = g*valid[col]/e[col]**2
    bank = csr_matrix((weights, templates.indices, templates.indptr), shape=templates.shape)
    moments = bank @ design
    # Diagonal of (bank - moments @ transform) C (bank - moments @ transform)^T.
    ct = e[:, None]**2 * transform.T
    ct[1:] += cov[:, None]*transform.T[:-1]
    ct[:-1] += cov[:, None]*transform.T[1:]
    var = np.bincount(row, (weights*e[col])**2)
    if cov.any():
        adjacent = row[1:] == row[:-1]
        var += 2*np.bincount(row[:-1][adjacent], (weights[:-1]*weights[1:])[adjacent]*
                             cov[col[:-1][adjacent]], minlength=w.size)
    var += np.sum(moments*(moments @ (transform @ ct)-2*(bank @ ct)), axis=1)
    norm = np.bincount(row, weights*g)
    # A clipped pixel does not enter the continuum estimate.
    response = templates @ transform.T
    norm -= np.sum(moments*response, axis=1)
    usable = valid & (var > 0) & (norm > 0)
    numerator = bank @ (f-continuum)
    snr = np.full_like(w, -np.inf)
    snr[usable] = numerator[usable]/np.sqrt(var[usable])
    return snr, numerator, norm, var


def detect_lines_matched_filter(wave, flux_ujy, error_ujy, *, fwhm_eff_aa, snr_threshold=5.,
                                covariance_lag1=None, mask=None, continuum_degree=3, n_iter=4,
                                sigma_upper=2.5, sigma_lower=3.5, min_separation_fwhm=1.2):
    """Return positive emission peaks. Pixel indices refer to the supplied window."""
    from astropy import units as u
    from astropy.table import QTable
    w, edges, f, e, valid, cov, _ = _inputs(wave, flux_ujy, error_ujy, mask, covariance_lag1)
    peaks = []
    if valid.sum() > continuum_degree+1:
        if not np.isfinite(fwhm_eff_aa) or fwhm_eff_aa <= 0 or not np.isfinite(cov).all():
            raise ValueError('Invalid effective line width or adjacent covariance')
        fit = _fit(w, f, e, valid, continuum_degree, n_iter, sigma_upper, sigma_lower)
        snr, num, norm, var = _scan(w, edges, f, e, valid, cov, fwhm_eff_aa/FWHM, fit)
        idx = np.flatnonzero((snr >= snr_threshold) & (snr > np.r_[-np.inf, snr[:-1]]) &
                             (snr >= np.r_[snr[1:], -np.inf]))
        for i in idx[np.argsort(-snr[idx])]:
            center = w[i]
            if 0 < i < len(w)-1 and np.isfinite(snr[i-1:i+2]).all():
                a, b, d = snr[i-1:i+2]
                delta = .5*(a-d)/(a-2*b+d)
                center = np.interp(i+delta, [i-1, i, i+1], w[i-1:i+2])
            if all(abs(center-p[0]) >= min_separation_fwhm*fwhm_eff_aa for p in peaks):
                peaks.append((center, i, snr[i], num[i]/norm[i], np.sqrt(var[i])/norm[i]))
    centers, idx, sn, flux, errors = np.asarray(sorted(peaks), float).reshape(-1, 5).T
    return QTable(dict(line_center=centers*u.AA, line_type=np.full(len(peaks), 'emission'),
                       line_center_index=idx.astype(int), line_snr=sn, line_flux=flux,
                       line_flux_error=errors, fwhm_eff_aa=np.full(len(peaks), fwhm_eff_aa)))


def measure_forced_atomic_lines(wave, flux_ujy, error_ujy, z, *, fwhm_eff_aa, source_row=0,
                                covariance_lag1=None, mask=None, model_ujy=None,
                                min_wl=None, max_wl=None):
    """Measure every in-band transition at a known z, retaining nondetections."""
    edges = bin_edges(wave)
    low = edges[0] if min_wl is None else min_wl
    high = edges[-1] if max_wl is None else max_wl
    rows = []
    for name, rest in ATOMIC_LINES.items():
        obs = rest*(1+z)
        if low <= obs <= high:
            m = measure_matched_filter_at(wave, flux_ujy, error_ujy, obs, fwhm_eff_aa,
                                          covariance_lag1=covariance_lag1, mask=mask,
                                          model_ujy=model_ujy)
            rows.append((source_row, name, rest, obs, fwhm_eff_aa, m['flux'], m['flux_error'],
                         m['snr'], m['model_flux'], m['model_snr'], m['continuum_flam'],
                         m['ew_obs_aa']/(1+z), m['model_ew_obs_aa']/(1+z), m['valid'], m['flag']))
    return np.asarray(rows, dtype=FORCED_LINE_DTYPE)
