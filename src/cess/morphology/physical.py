"""Continuous major-axis size model. All draws use the caller's random stream."""
from functools import lru_cache

import numpy as np
from scipy.special import expit, ndtr, ndtri


@lru_cache(maxsize=8)
def _cosmology(H0, Om0):
    from astropy.cosmology import FlatLambdaCDM
    return FlatLambdaCDM(H0=H0, Om0=Om0)


def _number(row, name):
    try:
        return float(row[name])
    except (KeyError, ValueError, TypeError, IndexError):
        return np.nan


LOG_SFR_NAMES = ('log_sfr', 'LOG_SFR', 'logSFR', 'log(SFR)[0,1]_{MAL}',
                 'log(SFR)_{MAL}', 'log(SFH(0)/[M_{sun}/yr])[0,1]_{MAL}')


def catalog_log_sfr(row):
    for key in LOG_SFR_NAMES:
        value = _number(row, key)
        if np.isfinite(value) or value == -np.inf:
            return value
    return np.nan


def _resolved(row, pixel_scale):
    try:
        kind = row['TYPE']
    except (KeyError, ValueError, TypeError, IndexError):
        return None, None
    if isinstance(kind, bytes):
        kind = kind.decode('ascii', errors='replace')
    kind = str(kind).strip().upper()
    radius = _number(row, 'SHAPE_R') / pixel_scale
    if not np.isfinite(radius) or radius <= 0:
        return None, None
    if kind in ('REX', 'PSF'):
        return None, np.clip(radius, .05, 500.)
    n = {'EXP': 1., 'DEV': 4., 'SER': _number(row, 'SERSIC')}.get(kind)
    e1, e2 = _number(row, 'SHAPE_E1'), _number(row, 'SHAPE_E2')
    e = np.hypot(e1, e2)
    if n is None or not np.isfinite(n) or n <= 0 or not e < 1:
        return None, None
    return (n, radius, .5*np.degrees(np.arctan2(e2, e1)), (1-e)/(1+e)), radius


def sample_physical_morphology(mstar, z, *, rng, sfr=None, log_sfr=None, color_gr=None, color_rz=None,
                               arcsecperpix=.074, H0=67.4, Om0=.315, catalog_row=None,
                               use_catalog_morphology=False):
    """Return (Sérsic n, major Re in pixels, PA degrees, b/a) for one source.

    mstar is log10(M/Msun) as in BayeSED, or a linear solar mass above 100.
    Supply either nonnegative linear sfr (Msun/yr) or log_sfr (dex). Without
    SFR, the color-modulated logistic prior is a population assumption.
    Tractor ellipticities are interpreted in the input coordinate frame.
    """
    if rng is None or not np.isfinite([mstar, z, arcsecperpix]).all() or z < 0 or arcsecperpix <= 0:
        raise ValueError('Require explicit rng, finite mass, nonnegative z and positive pixel scale')
    if sfr is not None and (log_sfr is not None or sfr < 0):
        raise ValueError('Supply either nonnegative sfr or log_sfr')
    radius = None
    if use_catalog_morphology:
        resolved, radius = _resolved(catalog_row, arcsecperpix)
        if resolved is not None:
            return resolved
    mass = np.log10(mstar) if mstar > 100 else mstar
    if sfr is not None:
        log_sfr = np.log10(sfr) if sfr > 0 else (-np.inf if sfr == 0 else np.nan)
    elif log_sfr is None:
        log_sfr = catalog_log_sfr(catalog_row)
    if np.isfinite(log_sfr) or log_sfr == -np.inf:
        late = log_sfr-mass > -11. + .5*np.log10(1+z)
    else:
        color = 0.
        if color_gr is not None and color_rz is not None and np.isfinite([color_gr, color_rz]).all():
            color = np.clip(color_gr + color_rz - 1.2, -2., 2.)
        late = rng.uniform() >= expit((mass-10.6-.2*z)/.45 + 1.4*color)
    if late:
        a, beta, alpha, scatter = 6.9, -.75, .22, .16
        median, spread, low, high = 1., .20, .5, 2.5
        q0 = np.clip(rng.normal(.20, .05), .10, .35)
        cos_i = rng.uniform()
        q = np.sqrt(cos_i**2 + q0**2*(1-cos_i**2))
    else:
        a, beta, alpha, scatter = 4.3, -1.48, .75, .12
        median, spread, low, high = 3.8, .18, 2., 7.5
        q = np.clip(rng.normal(.75, .15), .35, 1.)
    if radius is None:
        log_r = alpha*(mass-np.log10(5.e10)) + rng.normal(0, scatter)
        kpc = a*(1+z)**beta * 10**log_r
        scale = _cosmology(H0, Om0).kpc_proper_per_arcmin(max(z, 1.e-8)).value / 60
        radius = np.clip(kpc / (arcsecperpix*scale), .05, 500.)
    lo, hi = ndtr(np.log10(np.array([low, high])/median)/spread)
    n = median * 10**(spread*ndtri(rng.uniform(lo, hi)))
    return float(n), float(radius), rng.uniform(-90., 90.), float(q)
