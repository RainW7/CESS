"""Conditional CSST disk-kinematics forecasts from CESS catalogues and recovery trials."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from astropy import units as u
from scipy.stats import median_abs_deviation

from cess.io.parameters import read_parameter_table
from cess.lines.measurement import C_ANGSTROM_S
from cess.photometry.measurement import UJY_CGS
from cess.pipeline.results import DESI_PARAMETER_NAMES
from cess.spectra.integration import bin_edges

from .models import grid
from .recovery import wilson_interval


__all__ = [
    'LINE_BAND_SPECS', 'cosmo_distances_mpc', 'assign_tully_fisher_kinematics',
    'extract_cess_catalog_emission_population', 'fit_tully_fisher_relation',
    'compare_tully_fisher_bias', 'compute_survey_yield_forecast',
]

# Redshift selection limits by band and rest wavelengths in Å.
LINE_BAND_SPECS = {
    'Halpha': {'rest_wavelength_A': 6562.80, 'z_ranges': {'GI': (0.02, 0.48)}},
    'OIII': {'rest_wavelength_A': 5006.84, 'z_ranges': {'GI': (0.28, 0.95), 'GV': (0.02, 0.25)}},
    'OII': {'rest_wavelength_A': 3727.40, 'z_ranges': {
        'GV': (0.12, 0.68), 'GI': (0.70, 1.60), 'GU': (0.01, 0.09)}},
}
_LINE_HALF_WIDTH_A = 110.
_CONTINUUM_SIDEBAND_A = (150., 380.)
_COMPANIONS = {('GI', 'Halpha'): ('GV', 'OIII'), ('GV', 'OIII'): ('GI', 'Halpha')}


def _scalar(value, name):
    value = np.asarray(value)
    if value.ndim != 0 or value.dtype.kind not in 'iuf' or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real scalar')
    return float(value)


def _range(values, name):
    bounds = np.asarray(values, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError(f'{name} requires two finite increasing limits')
    return tuple(map(float, bounds))


def cosmo_distances_mpc(z: float | np.ndarray, *, H0: float = 70.0, Om: float = 0.3) -> tuple:
    """Return luminosity distance (Mpc) and transverse proper kpc/arcsec at z >= 0.

    H0 is in km/s/Mpc. The flat cosmology contains matter and a cosmological
    constant, with zero radiation density. Results follow the input shape.
    """
    z = np.asarray(z, dtype=float)
    H0, Om = _scalar(H0, 'H0'), _scalar(Om, 'Om')
    if not np.isfinite(z).all() or (z < 0).any() or H0 <= 0 or not 0 <= Om <= 1:
        raise ValueError('require finite z >= 0, H0 > 0 and 0 <= Om <= 1')
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=H0, Om0=Om, Tcmb0=0.)
    distance = cosmo.luminosity_distance(z).to_value(u.Mpc)
    scale = cosmo.kpc_proper_per_arcmin(z).to_value(u.kpc / u.arcsec)
    return distance, scale


def assign_tully_fisher_kinematics(
    log_mstar, axis_ratio, redshift, *, rng=None, alpha_tf: float = 2.18, beta_tf: float = 0.27,
    scatter_dex: float = 0.07, q0: float = 0.20, rt_over_re: float = 0.60,
    sigma_v_z0_km_s: float = 25.0, sigma_v_z_slope_km_s: float = 20.0,
    vmax_bounds_km_s: tuple[float, float] = (35.0, 400.0),
    tractor_type=None, decouple_round_types: bool = True,
) -> dict:
    """Assign an arctan rotation curve and gas dispersion to broadcastable disk arrays.

    Mass is log10(M*/Msun). The TF relation gives asymptotic circular speed at
    a mass pivot of 10. q0 is the intrinsic oblate thickness. The dispersion
    law uses redshift clipped to [0, 3]. Pass a NumPy Generator or seed for
    reproducible intrinsic scatter. All returned speeds are in km/s.
    With tractor_type, REX and PSF rows use independent isotropic inclinations
    by default. The reported kinematic axis ratio includes intrinsic thickness.
    """
    mass, q, z = np.broadcast_arrays(*[np.asarray(x, float) for x in (log_mstar, axis_ratio, redshift)])
    if tractor_type is not None:
        mass, q, z, types = np.broadcast_arrays(mass, q, z, np.asarray(tractor_type, str))
    if not all(np.isfinite(x).all() for x in (mass, q, z)) or ((q < 0) | (q > 1)).any():
        raise ValueError('disk inputs must be finite with 0 <= axis_ratio <= 1')
    alpha_tf, beta_tf = _scalar(alpha_tf, 'alpha_tf'), _scalar(beta_tf, 'beta_tf')
    scatter_dex, q0 = _scalar(scatter_dex, 'scatter_dex'), _scalar(q0, 'q0')
    rt_over_re = _scalar(rt_over_re, 'rt_over_re')
    sigma0 = _scalar(sigma_v_z0_km_s, 'sigma_v_z0_km_s')
    slope = _scalar(sigma_v_z_slope_km_s, 'sigma_v_z_slope_km_s')
    vmin, vmax = _range(vmax_bounds_km_s, 'vmax_bounds_km_s')
    if scatter_dex < 0 or not 0 <= q0 < 1 or rt_over_re <= 0 or vmin <= 0:
        raise ValueError('require scatter_dex >= 0, 0 <= q0 < 1, rt_over_re > 0 and positive speed bounds')
    if min(sigma0, sigma0 + 3.0 * slope) < 0:
        raise ValueError('gas dispersion must be nonnegative over 0 <= z <= 3')

    generator = np.random.default_rng(rng) if scatter_dex or tractor_type is not None else None
    logv = alpha_tf + beta_tf * (mass - 10.)
    if scatter_dex:
        logv = logv + generator.normal(0., scatter_dex, size=mass.shape)
    speed = np.clip(10. ** np.clip(logv, np.log10(vmin), np.log10(vmax)), vmin, vmax)
    cos2 = np.clip((q**2 - q0**2) / (1. - q0**2), 0., 1.)
    extra = {}
    if tractor_type is not None:
        mask = np.asarray(np.isin(np.char.upper(np.char.strip(types)), ['REX', 'PSF']) & decouple_round_types)
        cos2 = np.asarray(cos2)
        cos2[mask] = generator.uniform(size=int(mask.sum()))**2
        extra = dict(inclination_decoupled=mask,
                     kinematic_axis_ratio=np.asarray(np.sqrt(cos2 + q0**2*(1.-cos2))))
    sin_i = np.sqrt(1. - cos2)
    v2re = (2. / np.pi) * speed * np.arctan(2. / rt_over_re)
    return dict(vmax_km_s=speed, inclination_deg=np.degrees(np.arccos(np.sqrt(cos2))),
                sin_i=sin_i, vproj_km_s=speed * sin_i, v2re_true_km_s=v2re,
                v2re_proj_km_s=v2re * sin_i, sigma_v_km_s=sigma0 + slope * np.clip(z, 0., 3.),
                rt_over_re=np.full(mass.shape, rt_over_re), **extra)


@dataclass
class _BandSpectrum:
    wave: np.ndarray
    edges: np.ndarray
    flux: h5py.Dataset

    @classmethod
    def open(cls, group, flux_key):
        wave = grid(group['wave'], 'band wavelength [Angstrom]')
        edges = grid(group['wave_edges'], 'wave_edges') if 'wave_edges' in group else bin_edges(wave)
        if edges.size != wave.size + 1 or not ((edges[:-1] < wave) & (wave < edges[1:])).all():
            raise ValueError(f'{group.name}: wavelength centers must lie inside their bin edges')
        flux = group[flux_key]
        if flux.ndim != 2 or flux.shape[1] != wave.size:
            raise ValueError(f'{flux.name} must have shape (source, wavelength)')
        return cls(wave, edges, flux)

    def measure(self, row, center):
        """Return signed window flux and local median continuum f_lambda in cgs."""
        lo, hi = center - _LINE_HALF_WIDTH_A, center + _LINE_HALF_WIDTH_A
        if lo < self.edges[0] or hi > self.edges[-1]:
            return None
        f_lambda = self.flux[row] * (UJY_CGS * C_ANGSTROM_S / self.wave**2)
        delta = np.abs(self.wave - center)
        inner, outer = _CONTINUUM_SIDEBAND_A
        side = (inner <= delta) & (delta <= outer) & np.isfinite(f_lambda)
        width = np.minimum(self.edges[1:], hi) - np.maximum(self.edges[:-1], lo)
        line = width > 0
        if not side.any() or not np.isfinite(f_lambda[line]).all():
            return None
        continuum = float(np.median(f_lambda[side]))
        if continuum <= 0:
            return None
        return float((f_lambda[line] - continuum) @ width[line]), continuum


def extract_cess_catalog_emission_population(
    product_path, *, band='GI', line='Halpha', z_range=None, max_sersic_n=2.5,
    min_rest_ew_A=15.0, min_line_flux_erg_cm2_s=0.0, mag_z_max=21.0,
    pixel_scale_arcsec=0.074, use_incident_spectrum=True,
) -> dict:
    """Select emission disks from a CESS product, retaining original zero-based rows.

    n_total_valid counts unflagged sources within the z-band AB magnitude cut.
    n_disks_in_z additionally requires finite parameters, physical disk morphology,
    and the inclusive redshift and Sérsic cuts. Re retains the catalogue radius
    convention and is converted from pixels to arcseconds. G/R magnitudes retain
    the input catalogue values.

    Line flux (erg/cm²/s) sums signed f_lambda excess over the full observed
    ±110 Å aperture, including blended neighbors. Bin widths are intersected
    with the aperture. Available finite samples in the 150–380 Å sidebands
    define a constant median continuum; a positive continuum is required for EW.
    Missing line pixels invalidate a measurement. Companion flux uses the same
    estimator and is reported independently of the primary-line EW/flux cuts.
    """
    band = band.upper()
    if line not in LINE_BAND_SPECS or band not in LINE_BAND_SPECS[line]['z_ranges']:
        raise ValueError(f'unsupported line/band combination: {line!r}, {band!r}')
    spec = LINE_BAND_SPECS[line]
    limits = spec['z_ranges'][band] if z_range is None else _range(z_range, 'z_range')
    max_n = _scalar(max_sersic_n, 'max_sersic_n')
    min_ew = _scalar(min_rest_ew_A, 'min_rest_ew_A')
    min_flux = _scalar(min_line_flux_erg_cm2_s, 'min_line_flux_erg_cm2_s')
    mag_limit = _scalar(mag_z_max, 'mag_z_max')
    scale = _scalar(pixel_scale_arcsec, 'pixel_scale_arcsec')
    if min_ew < 0 or min_flux < 0 or limits[0] < 0 or scale <= 0 or max_n <= 0:
        raise ValueError('require nonnegative EW, flux and redshift limits and positive pixel scale and Sérsic limit')
    if not isinstance(use_incident_spectrum, (bool, np.bool_)):
        raise ValueError('use_incident_spectrum must be boolean')
    flux_key = 'flux_ujy' if use_incident_spectrum else 'flux_ujy_model'
    product_path = Path(product_path).expanduser().resolve(strict=True)
    rows = []
    with h5py.File(product_path, 'r') as product:
        cat = product.get('catalog', product)
        spectra = product.get('spectra', product)
        primary = _BandSpectrum.open(spectra[band], flux_key)
        n_sources = primary.flux.shape[0]
        ds = cat['parameters_desi']
        names = None
        if ('catalog' not in product and ds.dtype.names is None
                and 'name' not in ds.attrs and 'columns' not in ds.attrs):
            names = DESI_PARAMETER_NAMES
        table = read_parameter_table(ds, ids=cat.get('ID'), n_sources=n_sources, names=names,
                                     required=DESI_PARAMETER_NAMES[2:])
        valid = np.isfinite(table['MAG_Z']) & (table['MAG_Z'] <= mag_limit)
        if 'data_mask' in cat or 'catalog' in product:
            mask = np.asarray(cat['data_mask'])
            if mask.shape not in ((n_sources,), (n_sources, 1)):
                raise ValueError('data_mask must contain one flag per product row')
            valid &= mask.reshape(n_sources) != 2
        q, n, z = table['baratio'], table['n'], table['z_best']
        disks = (valid & np.isfinite(table.values).all(axis=1)
                 & (0 < q) & (q <= 1) & (table['Re'] > 0) & (0 < n) & (n <= max_n)
                 & (limits[0] <= z) & (z <= limits[1]))

        companion = None
        companion_z_max = np.inf
        if (band, line) in _COMPANIONS:
            other_band, other_line = _COMPANIONS[band, line]
            if other_band in spectra and flux_key in spectra[other_band]:
                companion = _BandSpectrum.open(spectra[other_band], flux_key)
                if companion.flux.shape[0] != n_sources:
                    raise ValueError('companion band must share the primary catalogue row axis')
                companion_spec = LINE_BAND_SPECS[other_line]
                if line == 'Halpha':
                    companion_z_max = companion_spec['z_ranges'][other_band][1]
        for i in np.flatnonzero(disks):
            redshift = float(z[i])
            center = spec['rest_wavelength_A'] * (1. + redshift)
            measured = primary.measure(i, center)
            if measured is None:
                continue
            flux, continuum = measured
            ew = flux / continuum / (1. + redshift)
            if flux < min_flux or ew < min_ew:
                continue
            companion_flux = None
            if companion is not None and redshift <= companion_z_max:
                other = companion.measure(i, companion_spec['rest_wavelength_A'] * (1. + redshift))
                if other is not None:
                    companion_flux = other[0]
            rows.append(dict(product_row=int(i), z=redshift, mag_g=float(table['MAG_G'][i]),
                             mag_r=float(table['MAG_R'][i]), mag_z=float(table['MAG_Z'][i]),
                             sersic_n=float(n[i]), re_arcsec=float(scale * table['Re'][i]),
                             pa_deg=float(table['PA'][i]), axis_ratio=float(q[i]),
                             log_mstar=float(table['str_mass'][i]), line_wavelength_obs_A=center,
                             line_flux_erg_cm2_s=flux, rest_ew_A=ew,
                             continuum_fnu_ujy=continuum * center**2 / (UJY_CGS * C_ANGSTROM_S),
                             companion_line_flux_erg_cm2_s=companion_flux))
    return dict(product_path=str(product_path), band=band, line=line, z_range=limits,
                spectrum_dataset=flux_key,
                n_total_valid=int(valid.sum()), n_disks_in_z=int(disks.sum()), n_selected=len(rows), rows=rows)


def fit_tully_fisher_relation(
    log_mstar, v_circ_km_s, *, pivot_log_mstar: float = 10.0, weights=None,
    min_velocity_km_s: float = 20.0,
) -> dict:
    """Fit log10(V/km s⁻¹) on log10(M*/Msun) relative to the stated pivot.

    Inputs are aligned 1-D vectors. Finite pairs with positive velocity at or
    above the inclusive floor and positive weight enter the regression.
    Weights are relative inverse variances in log velocity. Coefficient errors
    use the weighted residual variance with N-2 degrees of freedom (NaN at N=2).
    RMS uses the regression weights. MAD is the unweighted, Gaussian-scaled
    median absolute deviation of the residuals in dex.
    """
    mass, speed = np.asarray(log_mstar, float), np.asarray(v_circ_km_s, float)
    if mass.ndim != 1 or speed.shape != mass.shape:
        raise ValueError('mass and velocity must be aligned 1-D arrays')
    pivot = _scalar(pivot_log_mstar, 'pivot_log_mstar')
    floor = _scalar(min_velocity_km_s, 'min_velocity_km_s')
    if floor < 0:
        raise ValueError('min_velocity_km_s must be nonnegative')
    w = np.ones_like(mass) if weights is None else np.asarray(weights, float)
    if w.shape != mass.shape or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('weights must be aligned, finite, and nonnegative')
    keep = np.isfinite(mass) & np.isfinite(speed) & (speed > 0) & (speed >= floor) & (w > 0)
    x, y, w = mass[keep] - pivot, np.log10(speed[keep]), w[keep]
    if x.size < 2 or x.min() == x.max():
        raise ValueError('TF fit requires at least two distinct stellar masses with usable velocities')
    w = w / w.max()
    w /= w.sum()
    x_mean, y_mean = w @ x, w @ y
    dx = x - x_mean
    sxx = w @ dx**2
    beta = (w * dx) @ (y - y_mean) / sxx
    alpha = y_mean - beta * x_mean
    residual = y - (alpha + beta * x)
    residual_var = w @ residual**2
    variance_scale = residual_var / (x.size - 2) if x.size > 2 else np.nan
    return dict(alpha=float(alpha), beta=float(beta),
                alpha_err=float(np.sqrt(variance_scale * (1. + x_mean**2 / sxx))),
                beta_err=float(np.sqrt(variance_scale / sxx)), rms_scatter_dex=float(np.sqrt(residual_var)),
                mad_scatter_dex=float(median_abs_deviation(residual, scale='normal')),
                n_used=int(x.size), pivot_log_mstar=pivot)


def compare_tully_fisher_bias(
    truth_log_mstar, truth_v_circ, recovered_mask, recovered_v_circ, *, pivot_log_mstar=10.0,
) -> dict:
    """Decompose TF coefficient shifts at a common radius, typically 2 Re.

    Supply true circular speeds for the full parent population. Measured values
    are deprojected speeds (|V_fit|/sin i), in full catalogue order or compact
    recovered-row order. All three fits admit every positive speed so that the
    boolean recovery mask alone defines the selected sample. Selected rows must
    have a measurement. The median residual is paired galaxy by galaxy in dex.
    """
    mass = np.asarray(truth_log_mstar, float)
    truth = np.asarray(truth_v_circ, float)
    selected = np.asarray(recovered_mask)
    measured = np.asarray(recovered_v_circ, float)
    if (mass.ndim != 1 or truth.shape != mass.shape or selected.shape != mass.shape
            or selected.dtype != bool):
        raise ValueError('truth arrays and boolean recovered_mask must be aligned 1-D arrays')
    if not np.isfinite(mass).all() or not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError('parent population requires finite masses and positive finite circular speeds')
    if measured.shape == truth.shape:
        measured = measured[selected]
    elif measured.shape != (int(selected.sum()),):
        raise ValueError('measured speeds must align with the catalogue or its recovered subset')
    measured = np.abs(measured)
    if not np.isfinite(measured).all() or (measured <= 0).any():
        raise ValueError('each recovered galaxy requires a finite nonzero deprojected speed')
    options = dict(pivot_log_mstar=pivot_log_mstar, min_velocity_km_s=0.)
    parent = fit_tully_fisher_relation(mass, truth, **options)
    subset = fit_tully_fisher_relation(mass[selected], truth[selected], **options)
    observed = fit_tully_fisher_relation(mass[selected], measured, **options)
    result = dict(truth_all=parent, truth_selected=subset, recovered_selected=observed,
                  median_logv_residual_dex=float(np.median(np.log10(measured) - np.log10(truth[selected]))))
    for key in ('alpha', 'beta'):
        result['selection_delta_' + key] = subset[key] - parent[key]
        result['measurement_delta_' + key] = observed[key] - subset[key]
        result['total_delta_' + key] = observed[key] - parent[key]
    return result


def _count(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def compute_survey_yield_forecast(
    strata_summary, *, total_valid_catalog_size: int, reference_surface_density_per_deg2: float = 2600.0,
    wide_area_deg2: float = 17500.0, deep_area_deg2: float = 400.0, crowding_retention_factor: float = 1.0,
) -> dict:
    """Expand stratum recovery counts to a magnitude-limited parent catalogue.

    Each disjoint emission-disk stratum supplies (n_pop_in_stratum, n_tested,
    n_recovered), as a mapping with these fields or a triple in this order.
    Supply a sequence of strata or a mapping keyed by stratum label. Sampling
    within each populated stratum must have equal, positive inclusion probability.

    The estimated count is sum(N_h * r_h / n_h). Independent binomial recovery
    uncertainty is propagated by adding the weighted lower and upper Wilson
    deviations separately in quadrature (MOVER, Zou, Huang & Zhang 2009,
    Computational Statistics & Data Analysis 53, 1080–1085). These approximate
    95% limits condition on population sizes, surface density, areas and retention.
    Wide and deep use the supplied recovery probabilities and differ by area.
    Results are scalars with corresponding *_ci95 pairs. For an empty disk
    population the within-disk fraction and interval are undefined (None).
    """
    total = _count(total_valid_catalog_size, 'total_valid_catalog_size')
    density = _scalar(reference_surface_density_per_deg2, 'reference_surface_density_per_deg2')
    wide, deep = _scalar(wide_area_deg2, 'wide_area_deg2'), _scalar(deep_area_deg2, 'deep_area_deg2')
    retention = _scalar(crowding_retention_factor, 'crowding_retention_factor')
    if total == 0 or min(density, wide, deep) < 0 or not 0 <= retention <= 1:
        raise ValueError('require a positive parent count, nonnegative density/areas, and 0 <= retention <= 1')

    keys = ('n_pop_in_stratum', 'n_tested', 'n_recovered')
    if isinstance(strata_summary, Mapping):
        items = [(0, strata_summary)] if all(k in strata_summary for k in keys) else strata_summary.items()
    else:
        items = enumerate(strata_summary)
    breakdown = []
    population = 0
    estimate = lower_variance = upper_variance = 0.
    for label, row in items:
        if isinstance(row, Mapping):
            if any(k not in row for k in keys):
                raise ValueError(f'stratum {label!r} requires {keys}')
            entry = dict(row)
            counts = [row[k] for k in keys]
        else:
            counts = tuple(row)
            if len(counts) != len(keys):
                raise ValueError(f'stratum {label!r} requires three counts')
            entry = {}
        size, tested, recovered = (_count(v, k) for v, k in zip(counts, keys))
        if not recovered <= tested <= size or (size > 0 and tested == 0):
            raise ValueError(f'stratum {label!r} requires recovered <= tested <= population and positive sampling')
        interval = wilson_interval(recovered, tested)
        rate = recovered / tested if tested else None
        expected = size * rate if tested else 0.
        if tested:
            lower_variance += (size * (rate - interval[0])) ** 2
            upper_variance += (size * (interval[1] - rate)) ** 2
        estimate += expected
        population += size
        entry.setdefault('stratum', label)
        entry.update(n_pop_in_stratum=size, n_tested=tested, n_recovered=recovered,
                     inverse_inclusion_probability=size / tested if tested else None,
                     weight_of_valid_catalog=size / total, recovery_fraction=rate,
                     recovery_fraction_ci95=interval, estimated_recovered=expected)
        breakdown.append(entry)

    if population > total:
        raise ValueError('sum of disjoint stratum populations exceeds total_valid_catalog_size')
    for entry in breakdown:
        entry['weight_of_emission_disks'] = entry['n_pop_in_stratum'] / population if population else None
    count_ci = np.array([max(0., estimate - np.sqrt(lower_variance)),
                         min(float(population), estimate + np.sqrt(upper_variance))])
    scale = density * retention / total
    result = dict(total_valid_catalog_size=total, n_emission_disks=population, by_stratum=breakdown,
                  estimated_recovered=estimate, estimated_recovered_ci95=count_ci.tolist(),
                  reference_surface_density_per_deg2=density, crowding_retention_factor=retention,
                  wide_area_deg2=wide, deep_area_deg2=deep)
    factors = dict(recoverable_fraction_of_valid_catalog=1. / total,
                   recoverable_fraction_of_emission_disks=1. / population if population else None,
                   surface_density_per_deg2=scale, wide_total_yield=scale * wide, deep_total_yield=scale * deep)
    for name, factor in factors.items():
        result[name] = estimate * factor if factor is not None else None
        result[name + '_ci95'] = (count_ci * factor).tolist() if factor is not None else None
    return result
