"""Neighbor contamination in detector-coordinate slitless kinematics cutouts.

Images are expected electrons per detector pixel in [y, x] order. Coordinates
and grating splits use the undispersed detector (x, y) system of render_ccd_field.
"""
from __future__ import annotations

import math

import numpy as np

from .diagnostics import deterministic_rng
from .kinematics import fit_kinematics_2d, fit_multiroll_kinematics_2d
from .models import Spectrum
from .observation import Galaxy
from .orders import DualGratingInwardDispersion
from .presets import get_csst_preset
from .psf2d import BAND_PSF_REFERENCE
from .scene import _pair
from .source import (Component, Sampling, Sersic, component_bounds, make_line_complex_components,
                     render_component, render_component_subset,
                     render_static_separable_fft, spatial_samples)

__all__ = [
    'galaxy_surface_density_per_deg2', 'stellar_surface_density_per_deg2', 'generate_realistic_crowding_field',
    'build_contamination_mask', 'build_contaminant_slope_basis', 'extract_target_cutout_and_contaminants',
    'fit_crowded_kinematics_2d', 'fit_crowded_multiroll_kinematics_2d',
]


def _image(value, name, shape=None):
    a = np.asarray(value, float)
    if a.ndim != 2 or not a.size or (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite 2D image matching the stamp')
    return a


def build_contamination_mask(contaminant_image, *, background_e, read_noise_e, target_line_template=None,
                             sigma_threshold=3.0, relative_threshold=None, min_unmasked_fraction=0.35) -> np.ndarray:
    """Return True for good pixels using background noise and optional local line contrast."""
    image = _image(contaminant_image, 'contaminant_image')
    if (not np.isfinite([background_e, read_noise_e, sigma_threshold]).all()
            or min(background_e, read_noise_e, sigma_threshold) < 0):
        raise ValueError('background, read noise and sigma threshold must be finite and nonnegative')
    if not 0 <= min_unmasked_fraction <= 1:
        raise ValueError('min_unmasked_fraction must lie in [0, 1]')
    noise = math.sqrt(background_e + read_noise_e**2)
    good = image <= sigma_threshold * noise
    if relative_threshold is not None and target_line_template is not None:
        if not np.isfinite(relative_threshold) or relative_threshold < 0:
            raise ValueError('relative_threshold must be finite and nonnegative')
        line = _image(target_line_template, 'target_line_template', image.shape)
        good &= ~((image > relative_threshold * np.maximum(line, 1e-6)) & (image > 0.5 * noise))
    needed = math.ceil(min_unmasked_fraction * image.size) - int(good.sum())
    if needed > 0:
        rejected = np.flatnonzero(~good)
        order = np.argsort(image.ravel()[rejected], kind='stable')
        good.flat[rejected[order[:needed]]] = True
    return good


def build_contaminant_slope_basis(templates, *, x_axis=1) -> tuple[list[np.ndarray], list[tuple[float, float]],
                                                                   list[tuple[float, float] | None]]:
    """Pair each nonzero flux template with a signed linear dispersion-axis color term.

    Both coefficients are dimensionless. Each returned prior initially equals None.
    """
    if x_axis not in (0, 1):
        raise ValueError('x_axis must be 0 or 1')
    basis, bounds = [], []
    shape = None
    for template in templates:
        t = _image(template, 'contaminant template', shape)
        shape = t.shape
        if t.any():
            n = shape[x_axis]
            coord = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
            basis.extend((t, t * (coord if x_axis == 1 else coord[:, None])))
            bounds.extend(((0.0, np.inf), (-np.inf, np.inf)))
    return basis, bounds, [None] * len(basis)


def _static(component):
    return (isinstance(component.spectrum, Spectrum) and component.rotation is None
            and component.sigma_v_km_s == 0)


def _source_sides(galaxy, instrument, sampling, side):
    x, y = galaxy.source_xy
    extent = max(c.morphology.re_pixel for c in galaxy.components) * sampling.cutoff_re
    if instrument.field_distortion is not None:
        jac = instrument.field_distortion.jacobian_and_shear(x, y)['jacobian']
        extent *= np.linalg.norm(jac[0])
    if x - extent < instrument.split_x < x + extent:
        return ('left', 'right')
    return (side or ('left' if x < instrument.split_x else 'right'),)


def _render_order_cutout(galaxy, components, order, inst, sampling, origin, shape, seam_side):
    """Render intersecting components; partition the source before dispersing its light."""
    x0, y0 = origin
    ny, nx = shape
    image = np.zeros(shape)
    for comp in components:
        args = comp, order.response, order.optics, order.geometry
        optics = dict(field_distortion=inst.field_distortion, order_num=order.order)
        xa, ya, xb, yb = component_bounds(*args, galaxy.source_xy, sampling, **optics)
        xa, ya = max(xa, x0), max(ya, y0)
        xb, yb = min(xb, x0 + nx), min(yb, y0 + ny)
        if xa >= xb or ya >= yb:
            continue
        kwargs = dict(source_xy=galaxy.source_xy, origin_xy=(xa, ya), shape=(yb-ya, xb-xa),
                      area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s, sampling=sampling, **optics)
        if _static(comp):
            if seam_side is not None:
                kwargs.update(split_x=inst.split_x, split_side=seam_side)
            patch = render_static_separable_fft(*args, **kwargs)
        elif seam_side is None:
            patch, _ = render_component(*args, **kwargs)
        else:
            dx, dy = spatial_samples(comp.morphology, sampling)[:2]
            if inst.field_distortion is not None:
                dx, _ = inst.field_distortion.warp_local_offsets(dx, dy, anchor_xy_local=galaxy.source_xy)
            left = galaxy.source_xy[0] + dx < inst.split_x
            patch, _ = render_component_subset(*args, sample_mask=left if seam_side == 'left' else ~left, **kwargs)
        image[ya-y0:yb-y0, xa-x0:xb-x0] += patch
    return image


def extract_target_cutout_and_contaminants(
    target_galaxy, neighbor_galaxies, *, line_wavelength_A: float, band: str = 'GI', chip_id: int = 1,
    orders: tuple[int, ...] = (0, 1, 2, 3), side: str | None = None, split_x: float = 3685.0,
    inward_mode: str = 'paired', psf_mode: str = 'csst_optical_2d', apply_field_distortion: bool = True,
    field_aberration_strength: float = 1.0, zernike_delta_nm: tuple[float, ...] | None = None,
    calibration_source_xy: tuple[float, float] | None = None, n_exposures: int = 1,
    exposure_time_s: float = 600.0, window_half_yx: tuple[int, int] | None = None,
    origin_xy: tuple[int, int] | None = None, shape_yx: tuple[int, int] | None = None,
    sampling: Sampling = Sampling(radial_order=20, azimuthal_order=40, cutoff_re=6.0, max_wave_step_A=20.0),
    min_contam_electrons: float = 1.0, group_by_neighbor: bool = True,
) -> dict:
    """Extract the target first-order continuum and retained neighbor images in electrons.

    The default window centers on the observed line wavelength (Angstrom) and
    uses the largest target component Re. Neighbor thresholds apply after both
    grating sides are accumulated, per galaxy or per (galaxy, diffraction order).
    """
    if side not in (None, 'left', 'right'):
        raise ValueError('side must be left or right')
    if not np.isfinite(min_contam_electrons) or min_contam_electrons < 0:
        raise ValueError('min_contam_electrons must be finite and nonnegative')
    inst = get_csst_preset(band, chip_id=chip_id, split_x=split_x, psf_mode=psf_mode,
                           n_exposures=n_exposures, exposure_time_s=exposure_time_s,
                           apply_field_distortion=apply_field_distortion, field_aberration_strength=field_aberration_strength,
                           zernike_delta_nm=zernike_delta_nm, calibration_source_xy=calibration_source_xy)
    # The reflected rule needs a +1 orientation reference even if neighbors use only order zero.
    resources = tuple(dict.fromkeys((1, *orders)))
    inward = inst.make_dual_inward_dispersion(orders=resources, mode=inward_mode)
    base = inst.make_order_factory(orders=resources, side='right')

    def side_orders(xy, tag):
        xy = tuple(xy)
        if isinstance(inward, DualGratingInwardDispersion):
            return inward.orders_for_side(tag, xy)
        return inward.orient(base(xy), (split_x - 1 if tag == 'left' else split_x, xy[1]))

    xy = target_galaxy.source_xy
    active_side = side or ('left' if xy[0] < split_x else 'right')
    order1 = next(o for o in side_orders(xy, active_side) if o.order == 1)
    if shape_yx is None:
        if window_half_yx is None:
            re = max(c.morphology.re_pixel for c in target_galaxy.components)
            window_half_yx = (math.ceil(2.5 * re + 8),) * 2
        hy, hx = _pair(window_half_yx, 'window_half_yx')
        shape_yx = (2 * hy + 1, 2 * hx + 1)
    shape = _pair(shape_yx, 'shape_yx', positive=True)
    if origin_xy is None:
        dx, dy, valid = order1.geometry.offsets(line_wavelength_A)
        if not valid:
            raise ValueError('line_wavelength_A falls outside the first-order trace')
        origin_xy = (round(xy[0] + float(dx) - (shape[1] - 1) / 2),
                     round(xy[1] + float(dy) - (shape[0] - 1) / 2))
    origin = _pair(origin_xy, 'origin_xy')

    def render_orders(gal, components, numbers, preferred_side=None):
        sides = _source_sides(gal, inst, sampling, preferred_side)
        by_order = {}
        for tag in sides:
            for order in side_orders(gal.source_xy, tag):
                if order.order in numbers:
                    image = _render_order_cutout(gal, components, order, inst, sampling, origin, shape,
                                                 tag if len(sides) == 2 else None)
                    if image.any():
                        if order.order in by_order:
                            by_order[order.order] += image
                        else:
                            by_order[order.order] = image
        return by_order

    static = [c for c in target_galaxy.components if _static(c)]
    continuum = render_orders(target_galaxy, static, (1,), active_side).get(1, np.zeros(shape))
    templates, records = [], []
    total = np.zeros(shape)
    for neighbor in neighbor_galaxies:
        by_order = render_orders(neighbor, neighbor.components, orders)
        if not by_order:
            continue
        groups = [list(by_order)] if group_by_neighbor else [[n] for n in by_order]
        for hits in groups:
            image = by_order[hits[0]]
            for number in hits[1:]:
                image = image + by_order[number]
            flux = float(image.sum())
            if flux >= min_contam_electrons:
                templates.append(image)
                total += image
                records.append(dict(source_id=neighbor.source_id, orders_hit=hits,
                                    cutout_electrons=flux, peak_electrons=float(image.max())))
    return dict(instrument=inst, order1=order1, origin_xy=origin, shape_yx=shape,
                target_continuum_template=continuum, contaminant_templates=templates,
                contaminant_records=records, total_contaminant_image=total,
                background_e=inst.total_background_e, read_noise_e=inst.total_read_noise_e)


_STRATEGIES = ('unmitigated', 'contam_mask', 'fixed_subtract', 'joint_deblend', 'joint_deblend_plus_mask')


def _strategy_visit(visit, strategy, include_slope_basis, flux_prior_sigma, slope_prior_sigma,
                    sigma_threshold, relative_threshold, min_unmasked_fraction, core_mask_sigma_threshold):
    if strategy not in _STRATEGIES:
        raise ValueError(f'unknown strategy {strategy!r}; expected one of {_STRATEGIES}')
    visit = dict(visit)
    data = np.asarray(visit['observed_minus_bkg'], float)
    raw = visit.pop('contaminant_templates', None)
    templates = [_image(t, 'contaminant template', data.shape) for t in (() if raw is None else raw)]
    line = visit.pop('target_line_template', None)
    if strategy in ('unmitigated', 'fixed_subtract', 'contam_mask'):
        visit.pop('contaminant_priors', None)
        visit.pop('contaminant_bounds', None)
    if strategy == 'unmitigated':
        visit.pop('pixel_mask', None)
        return visit, len(templates)
    if strategy in ('contam_mask', 'fixed_subtract', 'joint_deblend_plus_mask'):
        total = sum(templates, np.zeros(data.shape))
        if strategy == 'fixed_subtract':
            visit['observed_minus_bkg'] = data - total
            variance = np.maximum(total, 0.0)
            if visit.get('contaminant_variance_e') is not None:
                existing = _image(visit['contaminant_variance_e'], 'contaminant_variance_e', data.shape)
                if np.any(existing < 0):
                    raise ValueError('contaminant_variance_e must be nonnegative')
                variance += existing
            visit['contaminant_variance_e'] = variance
            return visit, len(templates)
        cores = strategy == 'joint_deblend_plus_mask'
        mask = build_contamination_mask(total, background_e=visit['background_e'], read_noise_e=visit['read_noise_e'],
                                        target_line_template=line, min_unmasked_fraction=min_unmasked_fraction,
                                        sigma_threshold=core_mask_sigma_threshold if cores else sigma_threshold,
                                        relative_threshold=None if cores else relative_threshold)
        if visit.get('pixel_mask') is not None:
            mask = mask & visit['pixel_mask']
        visit['pixel_mask'] = mask
    if strategy in ('joint_deblend', 'joint_deblend_plus_mask'):
        for sigma in (flux_prior_sigma, slope_prior_sigma):
            if sigma is not None and not sigma > 0:
                raise ValueError('flux and slope prior sigmas must be positive')
        flux_prior = (1.0, flux_prior_sigma) if flux_prior_sigma is not None else None
        if include_slope_basis:
            basis, bounds, _ = build_contaminant_slope_basis(templates)
            slope_prior = (0.0, slope_prior_sigma) if slope_prior_sigma is not None else None
            visit.update(contaminant_templates=basis, contaminant_bounds=bounds,
                         contaminant_priors=[flux_prior, slope_prior] * (len(basis) // 2))
        else:
            visit['contaminant_templates'] = templates
            if flux_prior is not None:
                visit['contaminant_priors'] = [flux_prior] * len(templates)
    return visit, len(templates)


def fit_crowded_kinematics_2d(
    observed_minus_bkg, *, background_e, read_noise_e, renderer, continuum_template,
    contaminant_templates=(), strategy='joint_deblend', include_slope_basis=False,
    flux_prior_sigma=None, slope_prior_sigma=None, target_line_template=None,
    sigma_threshold=3.0, relative_threshold=None, min_unmasked_fraction=0.35,
    core_mask_sigma_threshold=15.0, robust_sigma_clip=None, **fit_kwargs,
) -> dict:
    """Fit one cutout using a contamination strategy and raw neighbor images in electrons.

    For joint fits the optional dimensionless flux and color priors are centered
    at one and zero. robust_sigma_clip clips the initial null residual in joint
    fits. Additional keywords go to fit_kinematics_2d. n_contaminants counts
    input neighbor templates before adding slope columns.
    """
    visit = dict(observed_minus_bkg=observed_minus_bkg, background_e=background_e, read_noise_e=read_noise_e,
                 renderer=renderer, continuum_template=continuum_template, contaminant_templates=contaminant_templates,
                 target_line_template=target_line_template, **fit_kwargs)
    prepared, count = _strategy_visit(visit, strategy, include_slope_basis, flux_prior_sigma, slope_prior_sigma,
                                      sigma_threshold, relative_threshold, min_unmasked_fraction, core_mask_sigma_threshold)
    clip = robust_sigma_clip if strategy in ('joint_deblend', 'joint_deblend_plus_mask') else None
    result = fit_kinematics_2d(**prepared, robust_sigma_clip=clip)
    result.update(strategy=strategy, n_contaminants=count)
    return result


def fit_crowded_multiroll_kinematics_2d(
    visits, *, strategy='joint_deblend', include_slope_basis=False, flux_prior_sigma=None, slope_prior_sigma=None,
    sigma_threshold=3.0, relative_threshold=None, min_unmasked_fraction=0.35, core_mask_sigma_threshold=15.0,
    robust_sigma_clip=None, **fit_kwargs,
) -> dict:
    """Apply one strategy across visits, preserving independent neighbor amplitudes.

    Each visit supplies the usual multiroll inputs and its own contaminant_templates
    and optional target_line_template. n_contaminants sums the input counts across visits.
    Pass independent_visit_amplitudes=True to fit distinct target fluxes in each band.
    """
    prepared, counts = [], []
    for visit in visits:
        v, n = _strategy_visit(visit, strategy, include_slope_basis, flux_prior_sigma, slope_prior_sigma,
                               sigma_threshold, relative_threshold, min_unmasked_fraction, core_mask_sigma_threshold)
        prepared.append(v)
        counts.append(n)
    clip = robust_sigma_clip if strategy in ('joint_deblend', 'joint_deblend_plus_mask') else None
    result = fit_multiroll_kinematics_2d(prepared, robust_sigma_clip=clip, **fit_kwargs)
    result.update(strategy=strategy, n_contaminants=sum(counts), n_contaminants_per_visit=counts)
    return result


def _count_magnitudes(mag_ab, band):
    m = np.asarray(mag_ab, float)
    if band not in BAND_PSF_REFERENCE or not np.isfinite(m).all():
        raise ValueError('Require finite AB magnitudes and a GU, GV or GI band')
    return m


def galaxy_surface_density_per_deg2(mag_ab, *, band='GI') -> np.ndarray:
    """Differential counts per AB mag per deg², intended for 14–26 AB.

    Quadratic approximation to COSMOS2020 i counts (Weaver et al. 2022,
    Table 2, Farmer, doi:10.3847/1538-4365/ac3078), extrapolated below
    19.25. Adopt 65% normalization for the requested optical field depth.
    Use the same broadband prior for all three dispersed windows.
    """
    x = _count_magnitudes(mag_ab, band)-21.
    return np.asarray(.65*10.**(3.750 + .395*x - .01846*x*x))


def stellar_surface_density_per_deg2(mag_ab, *, galactic_lat_deg=50., band='GI') -> np.ndarray:
    """Differential counts per AB mag per deg² for a smooth high-latitude sky.

    Approximate the TRILEGAL high-latitude regime (Dal Tio et al. 2022,
    Fig. 20, doi:10.3847/1538-4365/ac7be6) with a disk column scaling,
    normalized to ~2700 stars at 14–24 AB and |b|=50 deg.
    """
    m = _count_magnitudes(mag_ab, band)
    b = np.asarray(galactic_lat_deg, float)
    if not np.isfinite(b).all():
        raise ValueError('Require finite Galactic latitude')
    column = np.sin(np.deg2rad(50.))/np.sin(np.deg2rad(np.clip(abs(b), 10., 90.)))
    return np.asarray(800.*10.**(.12*(m-24.))*column)


def _count_cdf(lo, hi, density):
    m = np.linspace(lo, hi, 1025)
    counts = density(m)
    return m, np.r_[0., np.cumsum(.5*(counts[:-1]+counts[1:])*np.diff(m))]


def _catalog_pool(rows, band, lo, hi):
    columns = ('MAG_Z', 'MAG_R') if band == 'GI' else ('MAG_R', 'MAG_Z')
    pool = []
    depth = lo
    for row in rows:
        mag = next((float(row[k]) for k in ('mag_ab', *columns)
                    if row.get(k) is not None and np.isfinite(float(row[k]))), None)
        if mag is None or not 14 <= mag <= 26:
            continue
        if lo <= mag <= hi:
            pool.append((mag, row))
        depth = max(depth, min(mag, hi))
    return pool, depth if pool else lo


def _field_galaxy(mag, row, rng, scale, sf_fraction):
    from cess.morphology.physical import sample_physical_morphology

    if 'z' in row:
        z = float(row['z'])
        if not 0 < z < np.inf:
            raise ValueError('Catalog galaxies require positive finite z')
    else:
        # Smail p(z) ~ z² exp[-(z/z0)^1.5], truncated by rejection.
        z0 = .62*10.**(.12*(mag-24.))
        z = 0.
        while not .05 <= z <= 2.2:
            z = z0*rng.gamma(2.)**(2/3)
    flux = row.get('line_flux_erg_cm2_s')
    sf = rng.random() < sf_fraction if flux is None else float(flux) > 0
    # Broad apparent luminosity / mass proxy with larger passive M/L.
    log_mass = np.clip(10.1-.4*(mag-23.) + 2*math.log10(z/.7)
                       + (0. if sf else .4) + rng.normal(0., .3), 7., 11.7)
    n, re, pa, q = sample_physical_morphology(
        log_mass, z, rng=rng, log_sfr=log_mass-9.5 if sf else -np.inf, arcsecperpix=scale)
    morph = Sersic(float(row.get('re_arcsec', re*scale))/scale, float(row.get('sersic_n', n)),
                   float(row.get('axis_ratio', q)), float(row.get('pa_deg', pa)))
    slope = float(row['spectral_slope']) if 'spectral_slope' in row else rng.normal(-.35 if sf else 2., .4)
    return morph, z, sf, slope


def _field_lines(morph, z, row, band, fnu, slope, rng):
    lo, hi = BAND_PSF_REFERENCE[band][2]
    components, equivalent_widths = [], {}
    catalog_flux = row.get('line_flux_erg_cm2_s')
    if catalog_flux is not None and not 0 <= float(catalog_flux) < np.inf:
        raise ValueError('Catalog line flux must be finite and nonnegative')
    for name, rest in [('Halpha_NII_SII', 6562.8), ('OIII_Hbeta', 5006.84), ('OII', 3727.4)]:
        wave = rest*(1+z)
        # microJy -> erg cm^-2 s^-1 Angstrom^-1. EW_obs = (1+z) EW_rest.
        flam = fnu*(wave/7500.)**slope*1.e-29*2.99792458e18/wave**2
        ew = rng.lognormal(math.log(50.), .55) if catalog_flux is None else float(catalog_flux)/(flam*(1+z))
        group = make_line_complex_components(morph, redshift=z, primary_flux_erg_cm2_s=flam*ew*(1+z),
                                             complex_name=name)
        visible = [c for c in group if lo <= c.spectrum.wavelength_A <= hi]
        if visible:
            components.extend(visible)
            equivalent_widths[name] = ew
    return components, equivalent_widths


def generate_realistic_crowding_field(
    target_xy, *, band='GI', chip_id=1, field_radius_arcsec=60., mag_range_ab=(16., 24.),
    galactic_lat_deg=50., seed=None, rng=None, pixel_scale_arcsec=.074,
    include_emission_lines=True, include_stars=True, catalog_rows=None, sf_fraction=.70,
    max_sources=2500,
) -> tuple[list[Galaxy], dict]:
    """Poisson field in a circular aperture, with continuum AB defined at 7500 Å.

    Use the catalogue as an empirical distribution (resampling with replacement)
    to its depth, with independent Poisson counts for the fainter tail and stars.
    A supplied line flux sets the primary flux of each visible complex. Positions
    are detector pixels before dispersion. Source records follow the Galaxy list.
    """
    center = np.asarray(target_xy, float)
    lo, hi = map(float, mag_range_ab)
    if (center.shape != (2,) or not np.isfinite(center).all() or not 14 <= lo < hi <= 26
            or not 0 < field_radius_arcsec < np.inf or not 0 < pixel_scale_arcsec < np.inf
            or not np.isfinite(galactic_lat_deg) or not 0 <= sf_fraction <= 1
            or not isinstance(max_sources, (int, np.integer)) or max_sources < 0):
        raise ValueError('Invalid field geometry, magnitude limits, source cap or population fraction')
    if rng is not None and seed is not None:
        raise ValueError('Supply either rng or seed')
    if rng is None:
        rng = np.random.default_rng() if seed is None else deterministic_rng(seed, 'crowding', band, chip_id)
    area = math.pi*(field_radius_arcsec/3600.)**2
    pool, depth = _catalog_pool(() if catalog_rows is None else catalog_rows, band, lo, hi)
    m, cumulative = _count_cdf(lo, hi, lambda x: galaxy_surface_density_per_deg2(x, band=band))
    bright = np.interp(depth, m, cumulative)
    ms, stars = _count_cdf(lo, hi, lambda x: stellar_surface_density_per_deg2(
        x, band=band, galactic_lat_deg=galactic_lat_deg))
    means = area*np.array([bright, cumulative[-1]-bright, stars[-1] if include_stars else 0.])
    counts = rng.poisson(means)
    drawn = int(counts.sum())
    if drawn > max_sources:
        counts = rng.multivariate_hypergeometric(counts, max_sources)
    n_cat, n_tail, n_star = map(int, counts)
    samples = [(*pool[i], 'catalog') for i in rng.integers(len(pool), size=n_cat)] if n_cat else []
    tail = np.interp(rng.uniform(bright, cumulative[-1], n_tail), cumulative, m)
    samples.extend((float(mag), {}, 'analytic') for mag in tail)
    star_mags = np.interp(rng.uniform(0., stars[-1], n_star), stars, ms)
    samples.extend((float(mag), {}, 'stellar') for mag in star_mags)
    wave = np.arange(1500., 20001., 50.)
    galaxies, records = [], []
    for i, (mag, row, origin) in enumerate(samples):
        radius = field_radius_arcsec*math.sqrt(rng.random())/pixel_scale_arcsec
        angle = rng.uniform(0., 2*math.pi)
        xy = tuple(map(float, center + radius*np.array([math.cos(angle), math.sin(angle)])))
        kind = 'star' if origin == 'stellar' else 'galaxy'
        if kind == 'star':
            morph, z, sf = Sersic(.5, .5, 1.), 0., False
            # Local G/K/M dwarf continuum slopes near 7500 Angstrom.
            slope = rng.normal(rng.choice([.5, 1.4, 2.8], p=[.15, .30, .55]), .20)
        else:
            morph, z, sf, slope = _field_galaxy(mag, row, rng, pixel_scale_arcsec, sf_fraction)
        fnu = 10.**(.4*(23.9-mag))
        continuum = Spectrum(wave, fnu*(wave/7500.)**slope)
        lines, ews = [], {}
        if include_emission_lines and sf:
            lines, ews = _field_lines(morph, z, row, band, fnu, slope, rng)
        components = (Component(morph, continuum, name='continuum'), *lines)
        source_id = f'neighbor_{kind}_{i}'
        galaxies.append(Galaxy(source_id, xy, components))
        records.append(dict(source_id=source_id, source_xy=xy, kind=kind, origin=origin, mag_ab=mag,
                            z=z, star_forming=sf, spectral_slope=slope, re_arcsec=morph.re_pixel*pixel_scale_arcsec,
                            sersic_n=morph.n, axis_ratio=morph.axis_ratio, pa_deg=morph.pa_deg,
                            has_emission_lines=bool(lines), rest_ew_A=ews, line_names=[c.name for c in lines]))
    return galaxies, dict(n_galaxies=n_cat+n_tail, n_stars=n_star, n_total=len(galaxies),
                          n_emission_line_galaxies=sum(r['has_emission_lines'] for r in records),
                          field_area_deg2=area, mag_range_ab=(lo, hi), galactic_lat_deg=galactic_lat_deg,
                          band=band, chip_id=chip_id, source_records=records, n_catalog=n_cat,
                          n_analytic=n_tail, catalog_max_mag_ab=depth if pool else None,
                          n_before_cap=drawn, seed=seed, pixel_scale_arcsec=pixel_scale_arcsec)
