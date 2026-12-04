#!/usr/bin/env python3
"""Wave A3. Run from the CESS checkout with PYTHONPATH="$PWD/src".

A: PSF tolerance. B: controlled continuum ladder. C: line interloper.
D: stratified injections into a shared four-order CCD field.
E: isolated, opposite-dispersion loose-morphology-prior check at Re=0.60 arcsec.
"""
import os

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.fft import next_fast_len, rfft2
from scipy.ndimage import median_filter

from cess.slitless2d import (
    Component,
    EmissionLine,
    FastMultiLineRenderer,
    PointingSpec,
    Sersic,
    Spectrum,
    build_dense_pointing_catalog_from_cess,
    component_bounds,
    extract_target_cutout_and_contaminants,
    fit_crowded_kinematics_2d,
    fit_crowded_multiroll_kinematics_2d,
    load_cess_1d_source,
    psf_wavefront_mismatch_metrics,
    render_component,
    render_static_separable_fft,
    score_kinematics_fit,
)
from cess.slitless2d.observation import Galaxy
from cess.slitless2d.models import LinearGeometry
from cess.slitless2d.recovery import wilson_interval
from run_v3_psf_distortion_validation import (
    CONT_SAMPLING,
    CORNER,
    EW,
    FIT_SAMPLING,
    FNU,
    HA,
    INCL,
    LINE_FLUX,
    LOOSE_PRIORS,
    MAG,
    ORDERS,
    PRODUCT,
    ROOT,
    SCALE,
    TRUTH_SAMPLING,
    Z,
    continuum,
    disk,
    emission,
    instrument,
    write_json,
)

OUT = ROOT / 'results/v4_psf_tolerance_crowding'
SEED = 20261202
SHAPE = (1024, 9216)
Y0, SPLIT = 4104, 3685.0
BINS = ('clean', 'moderate', 'heavy')
SINGLE = ('right',)
DUAL = ('left', 'right')
LADDER = ('unmitigated', 'contam_mask', 'fixed_subtract', 'joint_deblend', 'joint_deblend_slope')
CCD_METHODS = (*LADDER[:3], LADDER[-1], 'dual_gi2_gi1_joint_deblend')
# Nine flux-stratified detector positions from the fixed-seed GI field pilot.
# Only input counts entered their selection. Other catalogs are re-stratified.
SMOKE_XY = (
    (4605.075, 4871.246),
    (5088.275, 4749.772),
    (2227.274, 4823.223),
    (5719.114, 4445.347),
    (4641.778, 4295.317),
    (8051.596, 4593.922),
    (6719.905, 4520.155),
    (2921.418, 4900.292),
    (1729.770, 4752.869),
)
FIT_KEYS = (
    'status',
    'delta_chi2_rot',
    'v2re_km_s',
    'rt_pixel',
    'vproj_km_s',
    'velocity_boundary',
    'rt_boundary',
    'curve_radii_pixel',
    'projected_curve_km_s',
    'sigma_v_km_s',
    'gas_re_ratio',
    'gas_pa_offset_deg',
)


@dataclass(frozen=True)
class Case:
    section: str
    sweep: str
    value: float = 0.0
    strategy: str = 'unmitigated'
    mode: str = 'free_kinematics'
    sides: tuple = SINGLE
    re: float = 0.35
    zmode: str = ''

    @property
    def group(self):
        return f'{self.mode}_{len(self.sides)}visit'


ZINDEX = {'Z8': 4, 'Z7': 3, 'Z4': 0, 'Z6': 2}


def cases_for(sections):
    cases = []
    if 'A' in sections:
        cases += [Case('A', 'aberration_scale_sweep', f) for f in (0.0, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)]
        for mode, nm in [
            ('Z8', (0, 5, 10, 15, 25, 40, 60)),
            ('Z7', (15, 35, 60)),
            ('Z4', (25, 50, 100)),
            ('Z6', (25, 50)),
        ]:
            cases += [Case('A', 'zernike_mode_budget', v, zmode=mode) for v in nm]
        cases += [Case('A', 'calibration_star_offset', d) for d in (0, 500, 1000, 2000, 3000, 4500, 6200)]
    if 'B' in sections:
        cases += [Case('B', 'ladder', f, method) for f in (0.0, 0.15, 0.35, 0.70, 1.50) for method in LADDER]
    if 'C' in sections:
        for name in (
            'single_unmitigated',
            'single_joint_deblend',
            'single_joint_deblend_robust',
            'dual_gi2_gi1_joint_robust',
        ):
            cases.append(Case('C', 'interloper', 0.35, name, sides=DUAL if name.startswith('dual') else SINGLE))
    if 'E' in sections:
        cases.append(Case('E', 'loose_prior_check', mode='realistic', re=0.60, sides=DUAL))
    return cases


def psf_parameters(c):
    if c.section != 'A' or c.value == 0:
        return 2.0, None, None
    if c.sweep == 'aberration_scale_sweep':
        return 2.0 * (1.0 - c.value), None, None
    if c.sweep == 'calibration_star_offset':
        return 2.0, None, tuple(p - c.value / math.sqrt(2) for p in CORNER)
    nm = [0.0] * 8
    nm[ZINDEX[c.zmode]] = c.value
    return 2.0, tuple(nm), None


MATCH = (2.0, None, None)


@lru_cache(maxsize=48)
def optics(params):
    base = instrument(True, 600.0).optics
    if params == MATCH:
        return base
    strength, nm, star = params
    return replace(base, field_aberration_strength=strength, zernike_delta_nm=nm, calibration_source_xy=star)


@lru_cache(maxsize=8)
def factory(side, orders):
    inst = instrument(True, 600.0)
    # The native response tables depend on the grating, not the anchor. Load
    # them once; continue to evaluate the official trace at each source.
    reference = inst.make_order_factory(side=side, orders=orders)(CORNER)
    cached = replace(inst, response_overrides={o.order: o.response for o in reference})
    return cached.make_order_factory(side=side, orders=orders)


def geometry(xy, side, re):
    order = factory(side, (1,))(xy)[0]
    dx, dy, ok = order.geometry.offsets(HA)
    if not ok:
        raise ValueError(f'Halpha outside {side} first order at {xy}')
    half = math.ceil(2 * re / SCALE + 7)
    origin = (round(xy[0] + float(dx)) - half, round(xy[1] + float(dy)) - half)
    return order, origin, (2 * half + 1,) * 2


def render(comp, xy, order, origin, shape, sampling, seconds, *, static=False):
    inst = instrument(True, 600.0)
    fn = render_static_separable_fft if static else render_component
    result = fn(
        comp,
        order.response,
        order.optics,
        order.geometry,
        source_xy=xy,
        origin_xy=origin,
        shape=shape,
        area_cm2=inst.area_cm2,
        total_time_s=seconds,
        sampling=sampling,
        field_distortion=inst.field_distortion,
        order_num=order.order,
    )
    return result if static else result[0]


def cache_line_fft(renderer):
    """Use the renderer's padded multi-line FFT for one line; check the valid convolution."""
    reference_params = dict(
        vproj_km_s=137.0, rt_pixel=0.8 * renderer.base_morphology.re_pixel, v_sys_km_s=-23.0, sigma_v_km_s=47.0
    )
    reference = renderer.render(**reference_params)
    (kernel,) = renderer._detector_kernels
    kh, kw = kernel.shape
    renderer._halo = (kh // 2 + 2, kw // 2 + 2)
    renderer._subshape = tuple(
        next_fast_len(2 * (n - 1) + k + 4, real=True) for n, k in zip(renderer.shape_yx, kernel.shape, strict=True)
    )
    padded = np.zeros(renderer._subshape)
    padded[:kh, :kw] = kernel
    renderer._transfers = [rfft2(np.roll(padded, (-(kh // 2), -(kw // 2)), axis=(0, 1)))]
    np.testing.assert_allclose(renderer.render(**reference_params), reference, rtol=1e-10, atol=1e-9)
    renderer.render = lru_cache(maxsize=64)(renderer.render)


@lru_cache(maxsize=10)
def model(xy, side, re, seconds, params=MATCH):
    inst = instrument(True, seconds)
    morph = disk(re)
    order, origin, shape = geometry(xy, side, re)
    order = replace(order, optics=optics(params))
    r = FastMultiLineRenderer(
        base_morphology=morph,
        line_wavelengths_A=(HA,),
        line_relative_fluxes=(1.0,),
        reference_flux_erg_cm2_s=LINE_FLUX,
        order=order,
        source_xy=xy,
        origin_xy=origin,
        shape_yx=shape,
        area_cm2=inst.area_cm2,
        total_time_s=seconds,
        radial_order=20,
        azimuthal_order=40,
        cutoff_re=6.0,
        line_gh_order=3,
        field_distortion=inst.field_distortion,
    )
    cache_line_fft(r)
    cont = render(continuum(morph), xy, order, origin, shape, CONT_SAMPLING, seconds, static=True)
    return dict(
        renderer=r,
        continuum_template=cont,
        background_e=inst.total_background_e,
        read_noise_e=inst.total_read_noise_e,
    )


@lru_cache(maxsize=64)
def line600(xy, side, re, speed):
    order, origin, shape = geometry(xy, side, re)
    return render(emission(disk(re), speed), xy, order, origin, shape, TRUTH_SAMPLING, 600.0)


@lru_cache(maxsize=2)
def neighbor_continuum(product):
    if product.is_file():
        src = load_cess_1d_source(product, 582, band='GI')
        sed = src['spectrum']
        # Resolve the broad continuum while suppressing narrow CESS line peaks.
        smooth = median_filter(sed.fnu_ujy, size=15, mode='nearest')
        return Component(src['morphology'], Spectrum(sed.wave_A, smooth))
    return Component(Sersic(4.0, 1.2, 0.65, 40.0), Spectrum([1500.0, 20000.0], [0.65 * FNU, 1.35 * FNU]))


@lru_cache(maxsize=4)
def continuum_trail(product, interloper, side='right'):
    order, origin, shape = geometry(CORNER, 'right', 0.35)
    xy = (CORNER[0], CORNER[1] + 2.0)
    if interloper:
        # Register the compact neighbor's 9400 Å line to the prescribed detector location.
        dx, dy, _ = order.geometry.offsets(HA)
        desired = np.asarray(CORNER) + (float(dx) + 2.5, float(dy) + 2.5)
        for _ in range(6):
            neighbor_order = factory('right', (1,))(xy)[0]
            sx, sy, valid = neighbor_order.geometry.offsets(9400.0)
            if not valid:
                raise ValueError('Interloper line outside its GI1 trace')
            xy = tuple(desired - (sx, sy))
    _, origin, shape = geometry(CORNER, side, 0.35)
    neighbor_order = factory(side, (1,))(xy)[0]
    comp = neighbor_continuum(product)
    if interloper:
        # A red continuum makes a geometrically clear GI2 visit possible even
        # though a broad blue continuum from this position would cross Halpha.
        sed = comp.spectrum
        wave = np.union1d(sed.wave_A, [8800.0, 9000.0])
        red = np.interp(wave, sed.wave_A, sed.fnu_ujy) * np.clip((wave - 8800.0) / 200.0, 0.0, 1.0)
        comp = replace(comp, spectrum=Spectrum(wave, red))
    template = render(comp, xy, neighbor_order, origin, shape, CONT_SAMPLING, 600.0, static=True)
    template = np.maximum(template, 0.0)
    compact = np.zeros(shape)
    if interloper:
        compact = render(
            Component(Sersic(0.65), EmissionLine(9400.0, 0.35 * LINE_FLUX)),
            xy,
            neighbor_order,
            origin,
            shape,
            TRUTH_SAMPLING,
            600.0,
        )
    if side == 'right' and (template.sum() <= 0 or (interloper and compact.sum() <= 0)):
        raise ValueError('Neighbor misses the GI1 cutout')
    return template, compact, xy


def options(method):
    joint = 'joint' in method
    name = 'joint_deblend' if joint else method.removeprefix('single_')
    return dict(
        strategy=name,
        include_slope_basis=joint and method != 'joint_deblend',
        flux_prior_sigma=0.5,
        slope_prior_sigma=0.5,
        sigma_threshold=3.0,
        robust_sigma_clip=3.5 if 'robust' in method else None,
    )


def fit_visits(visits, c):
    kw = dict(**options(c.strategy), nuisance_mode=c.mode, priors=LOOSE_PRIORS if c.mode == 'realistic' else None)
    if len(visits) == 1:
        return fit_crowded_kinematics_2d(**visits[0], **kw, compute_covariance=False)
    return fit_crowded_multiroll_kinematics_2d(visits, **kw, free_per_visit_vsys=True)


def observation(truth, fitmodel, line, contam, templates, stream, speed):
    # Independent Poisson components sum to the correct shot noise. Keep the
    # sky, target continuum and read realization paired even across truth speeds.
    common, neighbor, read = (np.random.default_rng([*stream, k]) for k in range(3))
    photons = np.random.default_rng([*stream, 3, speed])
    data = (
        common.poisson(truth['continuum_template'] + truth['background_e'])
        + photons.poisson(line)
        + neighbor.poisson(contam)
        + read.normal(0.0, truth['read_noise_e'], line.shape)
        - truth['background_e']
    )
    return dict(**fitmodel, observed_minus_bkg=data, contaminant_templates=templates)


@lru_cache(maxsize=64)
def mismatch(params):
    def kernel(p):
        return optics(p).kernel_2d(HA, source_xy=CORNER, order=1, oversamp=4)

    return psf_wavefront_mismatch_metrics(kernel(MATCH), kernel(params))


def mc_job(job):
    c, start, end, product = job
    params = psf_parameters(c)
    metrics = mismatch(params) if c.section == 'A' and start == 0 else None
    seconds = 600.0 / len(c.sides)
    rows, showcase = [], None
    calibration = c.section == 'cal'
    for speed in (0,) if calibration else (0, 200):
        inputs, fluxes = [], []
        for side in c.sides:
            truth = model(CORNER, side, c.re, seconds)
            line = line600(CORNER, side, c.re, speed) * (seconds / 600.0)
            templates, contam = [], np.zeros_like(line)
            interloper_e = 0.0
            if c.section in ('B', 'C') and c.value:
                interloper = c.section == 'C'
                primary, _, _ = continuum_trail(product, interloper)
                template, compact, _ = continuum_trail(product, interloper, side)
                relative = 1.25 * (1.0 + 0.25 * np.linspace(-1.0, 1.0, line.shape[1]))
                reference_line = line600(CORNER, 'right', c.re, speed)
                scale = c.value * reference_line.sum() / (primary * relative).sum() * (seconds / 600.0)
                public = template * scale
                interloper_e = float(compact.sum() * (seconds / 600.0))
                contam = public * relative + compact * (seconds / 600.0)
                if side == 'left' and contam.sum() > 1e-10 * line.sum():
                    raise RuntimeError('Opposite-dispersion neighbor still intersects the Halpha stamp')
                templates = [public] if public.sum() > 1e-10 else []
            inputs.append((truth, model(CORNER, side, c.re, seconds, params), line, contam, templates))
            fluxes.append(
                dict(
                    side=side,
                    exposure_s=seconds,
                    true_line_e=float(line.sum()),
                    true_continuum_contam_e=float(contam.sum() - interloper_e),
                    true_interloper_e=interloper_e,
                    public_neighbor_e=sum(float(t.sum()) for t in templates),
                )
            )
        for trial in range(start, end):
            visits = []
            for side, args in zip(c.sides, inputs, strict=True):
                stream = [
                    SEED,
                    int(calibration),
                    round(c.re * 100),
                    len(c.sides),
                    int(c.mode == 'realistic'),
                    trial,
                    int(side == 'right'),
                ]
                visits.append(observation(*args, stream, speed))
            fit = fit_visits(visits, c)
            rows.append(dict(trial=trial, vmax=speed, visit_fluxes=fluxes, **{k: fit[k] for k in FIT_KEYS}))
            if (c.section, c.value, c.strategy, speed, trial) == ('B', 0.70, 'joint_deblend_slope', 200, 0):
                visit = visits[0]
                data = visit['observed_minus_bkg']
                line = inputs[0][2]
                fitted_cont = fit['continuum_amplitude'] * visit['continuum_template'] + fit['background_offset_e']
                showcase = dict(
                    raw_crowded_e=data,
                    true_line_e=line,
                    public_neighbor_e=visit['contaminant_templates'][0],
                    deblended_line_e=data - fit['contaminant_model'] - fitted_cont,
                    fitted_line_e=fit['model_rot'] - fit['contaminant_model'] - fitted_cont,
                    full_model_e=fit['model_rot'],
                    variance_e2=fit['variance_used'],
                    normalized_residual=(data - fit['model_rot']) / np.sqrt(fit['variance_used']),
                    true_contaminant_e=inputs[0][3],
                    f_contam=c.value,
                    seed=SEED,
                    trial=trial,
                    product=str(product),
                )
    return c, rows, metrics, showcase


def rate(numerator, n):
    return dict(count=numerator, n=n, fraction=numerator / n if n else None, wilson95=wilson_interval(numerator, n))


def scored(raw, re, threshold):
    row = dict(raw)
    row.update(
        score_kinematics_fit(
            row,
            truth_vproj_km_s=row['vmax'] * math.sin(math.radians(INCL)),
            truth_rt_pixel=0.6 * re / SCALE,
            re_pixel=re / SCALE,
            detection_threshold=threshold,
        )
    )
    return row


def summary(rows):
    rot = [r for r in rows if r['vmax'] != 0]
    null = [r for r in rows if r['vmax'] == 0]
    errors = [r['v2re_error_km_s'] for r in rot if r['numerical_ok']]
    null_errors = [r['v2re_error_km_s'] for r in null if r['numerical_ok']]
    return dict(
        rates={
            k: rate(sum(r[k] for r in sample), len(sample))
            for k, sample in [
                ('detected_rotation', rot),
                ('v2re_success', rot),
                ('curve_rms_success', rot),
                ('false_positive', null),
            ]
        },
        n_valid_rotators=len(errors),
        n_valid_nulls=sum(r['numerical_ok'] for r in null),
        median_abs_v2re_error_km_s=float(np.median(np.abs(errors))) if errors else None,
        median_signed_v2re_bias_km_s=float(np.median(errors)) if errors else None,
        null_median_abs_v2re_error_km_s=float(np.median(np.abs(null_errors))) if null_errors else None,
        null_median_signed_v2re_bias_km_s=float(np.median(null_errors)) if null_errors else None,
    )


def crowd_bin(f):
    return 'clean' if f < 0.05 else 'moderate' if f < 0.35 else 'heavy'


def grating(x, swapped=False):
    return 'left' if (x < SPLIT) != swapped else 'right'


def field_catalog(product):
    rng = np.random.default_rng([SEED, 41])
    if product.is_file():
        galaxies, records, _ = build_dense_pointing_catalog_from_cess(
            product,
            pointing=PointingSpec(180.0, 35.0),
            n_sources=120,
            subarray_origin_xy=(0, Y0),
            subarray_shape_yx=SHAPE,
            inflow_margin_x=0.0,
            include_split_seam_sources=0,
            split_x=SPLIT,
            mag_range=(17.0, 22.0),
            seed=SEED,
        )
    else:
        galaxies, records = [], []
        for i in range(120):
            mag = rng.uniform(17.0, 22.0)
            morph = Sersic(
                rng.uniform(2.0, 8.0), rng.uniform(1.0, 3.0), rng.uniform(0.4, 1.0), rng.uniform(0.0, 180.0)
            )
            flux = 10 ** ((23.9 - mag) / 2.5)
            color = rng.uniform(-0.3, 0.3)
            comp = Component(morph, Spectrum([1500.0, 20000.0], flux * np.array([1 - color, 1 + color])))
            xy = (rng.uniform(1, 9214), rng.uniform(Y0 + 10, Y0 + 1014))
            galaxies.append(Galaxy(f'synthetic{i:03d}', xy, (comp,)))
            records.append(dict(source_id=galaxies[-1].source_id, product_row=None, mag_z=mag))
    field = instrument(True, 600.0).field_distortion
    public, truth, meta = [], [], []
    for gal, record in zip(galaxies, records, strict=True):
        xy = tuple(float(v) for v in field.local_to_distorted_local(*gal.source_xy))
        comp = gal.components[0]
        # Select single-grating background footprints so a swapped second visit is unambiguous.
        margin = 2 + comp.morphology.re_pixel * CONT_SAMPLING.cutoff_re * np.linalg.norm(
            field.jacobian_and_shear(*xy)['jacobian'], ord=2
        )
        if abs(xy[0] - SPLIT) <= margin:
            xy = (SPLIT + math.copysign(margin + 2, xy[0] - SPLIT), xy[1])
        amp, slope = rng.uniform(-0.20, 0.20), rng.uniform(-0.15, 0.15)
        spectrum = comp.spectrum
        u = np.clip((spectrum.wave_A - 8100.0) / 1900.0, -1.0, 1.0)
        sed = Spectrum(spectrum.wave_A, spectrum.fnu_ujy * (1.0 + amp) * (1.0 + slope * u))
        public.append(replace(gal, source_xy=xy))
        truth.append(replace(gal, source_xy=xy, components=(replace(comp, spectrum=sed),)))
        meta.append(
            dict(
                source_id=gal.source_id,
                product_row=record['product_row'],
                mag_z=record['mag_z'],
                input_xy=gal.source_xy,
                detector_xy=xy,
                flux_error=amp,
                slope_error=slope,
            )
        )
    return public, truth, meta


def luminous_interval(wave, values):
    positive = np.flatnonzero(values > 0)
    if not positive.size:
        return np.inf, -np.inf
    return wave[max(0, positive[0] - 1)], wave[min(len(wave) - 1, positive[-1] + 1)]


def field_bounds(comp, order, xy, field):
    """Enclose all nonzero photons of an affine trace before constructing optical kernels."""
    geom = order.geometry
    if not isinstance(geom, LinearGeometry):
        return component_bounds(
            comp,
            order.response,
            order.optics,
            geom,
            xy,
            CONT_SAMPLING,
            field_distortion=field,
            order_num=order.order,
        )
    sed, response = comp.spectrum, order.response
    ranges = (
        luminous_interval(sed.wave_A, sed.fnu_ujy),
        luminous_interval(response.wave_A, response.efficiency),
        sorted(geom.wavelength(np.asarray(geom.dx_range))),
    )
    wave = [max(r[0] for r in ranges), min(r[1] for r in ranges)]
    if wave[0] >= wave[1]:
        return 0, 0, 0, 0
    dx, dy, _ = geom.offsets(np.array(wave))
    jac = field.jacobian_and_shear(*xy)['jacobian']
    # Finite Sérsic footprint, optical kernel, pixel integration and bilinear placement.
    pad = (
        comp.morphology.re_pixel * CONT_SAMPLING.cutoff_re * np.linalg.norm(jac, ord=2)
        + order.optics.stamp_half_pix
        + 4
    )
    return (
        math.floor(xy[0] + dx.min() - pad),
        math.floor(xy[1] + dy.min() - pad),
        math.ceil(xy[0] + dx.max() + pad) + 1,
        math.ceil(xy[1] + dy.max() + pad) + 1,
    )


def field_patches(job):
    """Rasterize each true background spectrum into both visits; return only its on-strip support."""
    gal, directory, windows = job
    xy = gal.source_xy
    comp = gal.components[0]
    field = instrument(True, 600.0).field_distortion
    patches = []
    for swapped in (False, True):
        for order in factory(grating(xy[0], swapped), ORDERS)(xy):
            bounds = field_bounds(comp, order, xy, field)
            if windows:
                hits = [b for b in windows[int(swapped)] if intersects(bounds, b)]
                if not hits:
                    continue
                bounds = (
                    max(bounds[0], min(b[0] for b in hits)),
                    max(bounds[1], min(b[1] for b in hits)),
                    min(bounds[2], max(b[2] for b in hits)),
                    min(bounds[3], max(b[3] for b in hits)),
                )
            x0, y0, x1, y1 = bounds
            x0, x1 = max(0, x0), min(SHAPE[1], x1)
            y0, y1 = max(Y0, y0), min(Y0 + SHAPE[0], y1)
            if x1 <= x0 or y1 <= y0:
                continue
            patch = render(comp, xy, order, (x0, y0), (y1 - y0, x1 - x0), CONT_SAMPLING, 600.0, static=True)
            path = directory / f'{gal.source_id}_{int(swapped)}_{order.order}.npy'
            np.save(path, np.maximum(patch, 0.0).astype(np.float32))
            patches.append((swapped, order.order, (x0, y0, x1, y1), path))
    return gal.source_id, patches


def window(image, origin, shape):
    x, y = origin
    ny, nx = shape
    return image[y - Y0 : y - Y0 + ny, x : x + nx]


def intersects(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def target_catalog(primary, quick):
    """Stratify on true primary-visit counts before any noise or fit; verify exact bins."""
    rng = np.random.default_rng([SEED, 42])
    # Scout with the local trace and a reference flux; only exact registered stamps are accepted.
    wanted = (2, 2, 2) if quick else (22, 7, 7)
    null_wanted = (1, 1, 1) if quick else (10, 4, 4)
    targets = []
    for speed, quotas in [(200, wanted), (0, null_wanted)]:
        counts = Counter()
        for _ in range(20000):
            xy = (float(rng.uniform(1500, 8200)), float(rng.uniform(Y0 + 165, Y0 + SHAPE[0] - 165)))
            if abs(xy[0] - SPLIT) < 150:
                continue
            side = grating(xy[0])
            refxy = (round(xy[0] / 512) * 512.0, round(xy[1] / 256) * 256.0)
            order, _, shape = geometry(refxy, side, 0.35)
            dx, dy, _ = order.geometry.offsets(HA)
            half = shape[0] // 2
            approx = (round(xy[0] + float(dx)) - half, round(xy[1] + float(dy)) - half)
            ref_flux = line600(CORNER, side, 0.35, speed).sum()
            rough = crowd_bin(window(primary, approx, shape).sum() / ref_flux)
            if counts[rough] >= quotas[BINS.index(rough)]:
                continue
            _, origin, shape = geometry(xy, side, 0.35)
            _, other, _ = geometry(xy, grating(xy[0], True), 0.35)
            if any(
                x < 0 or y < Y0 or x + shape[1] > SHAPE[1] or y + shape[0] > Y0 + SHAPE[0]
                for x, y in (origin, other)
            ):
                continue
            line = line600(xy, side, 0.35, speed)
            f = float(window(primary, origin, shape).sum(dtype=float) / line.sum())
            b = crowd_bin(f)
            if counts[b] >= quotas[BINS.index(b)]:
                continue
            targets.append(dict(trial=len(targets), xy=xy, vmax=speed, crowding_bin=b, f_contam=f))
            counts[b] += 1
            if sum(counts.values()) == sum(quotas):
                break
        else:
            raise RuntimeError(f'Insufficient physical bins at Vmax={speed}: {counts}, requested {quotas}')
    return targets


def ccd_public(target, neighbors, side, swapped, origin, shape):
    # For a swapped visit evaluate each physical half with the other official
    # grating. Background footprints were placed clear of the seam.
    groups = [(SPLIT, neighbors)]
    if swapped:
        groups = [
            (barrier, [g for g in neighbors if grating(g.source_xy[0], True) == tag])
            for tag, barrier in [('left', 1e6), ('right', -1e6)]
        ]
    images = []
    for barrier, galaxies in groups:
        if not galaxies and swapped:
            continue
        cut = extract_target_cutout_and_contaminants(
            target,
            galaxies,
            line_wavelength_A=HA,
            band='GI',
            chip_id=1,
            orders=ORDERS,
            side=side,
            split_x=barrier,
            exposure_time_s=600.0,
            n_exposures=1,
            apply_field_distortion=True,
            field_aberration_strength=2.0,
            psf_mode='csst_optical_2d',
            origin_xy=origin,
            shape_yx=shape,
            sampling=CONT_SAMPLING,
            min_contam_electrons=1.0,
        )
        images.extend(cut['contaminant_templates'])
    return images


def ccd_job(job):
    target, fields = job
    xy, speed = target['xy'], target['vmax']
    galaxy = Galaxy('injection', xy, (continuum(disk(0.35)),))
    visits, ratios = {}, []
    for swapped, (true_contam, neighbors) in enumerate(fields):
        side = grating(xy[0], swapped)
        _, origin, shape = geometry(xy, side, 0.35)
        public = ccd_public(galaxy, neighbors, side, bool(swapped), origin, shape)
        line = line600(xy, side, 0.35, speed)
        ratios.append(
            dict(
                true_contaminant_e_600s=float(true_contam.sum(dtype=float)),
                target_line_e_600s=float(line.sum()),
                f_contam=float(true_contam.sum(dtype=float) / line.sum()),
                side=side,
                stamp_origin=origin,
                n_public_neighbors=len(public),
            )
        )
        for seconds in (300.0,) if swapped else (600.0, 300.0):
            m = model(xy, side, 0.35, seconds)
            scale = seconds / 600.0
            visits[swapped, seconds] = observation(
                m,
                m,
                line * scale,
                true_contam * scale,
                [a * scale for a in public],
                [SEED, 43, target['trial'], int(seconds), swapped],
                speed,
            )
    rows = []
    for method in CCD_METHODS:
        dual = method.startswith('dual')
        selected = [visits[0, 300.0], visits[1, 300.0]] if dual else [visits[0, 600.0]]
        c = Case('D', 'ccd', strategy=method, sides=DUAL if dual else SINGLE)
        fit = fit_visits(selected, c)
        rows.append(dict(strategy=method, group=c.group, **target, **{k: fit[k] for k in FIT_KEYS}))
    return dict(**target, visits=ratios), rows


def field_images(pool, true, windows=()):
    fields = np.zeros((2, *SHAPE), dtype=np.float64)
    boxes = [defaultdict(list), defaultdict(list)]
    by_order = [Counter(), Counter()]
    with TemporaryDirectory(prefix='cess-v4-field-') as temp:
        for gid, patches in pool.map(field_patches, [(g, Path(temp), windows) for g in true]):
            for swapped, order, bounds, path in patches:
                x0, y0, x1, y1 = bounds
                patch = np.load(path)
                fields[int(swapped), y0 - Y0 : y1 - Y0, x0:x1] += patch
                by_order[int(swapped)][order] += float(patch.sum(dtype=float))
                # True/public SED >= 0.80*0.85 at every wavelength. Outside
                # these boxes all four orders together contribute <1 public
                # electron per stamp. All true electrons remain in the scene.
                stamp_npix = (2 * math.ceil(2 * 0.35 / SCALE + 7) + 1) ** 2
                iy, ix = np.nonzero(patch >= 0.67 / (len(ORDERS) * stamp_npix))
                if ix.size:
                    boxes[int(swapped)][gid].append(
                        (x0 + ix.min(), y0 + iy.min(), x0 + ix.max() + 1, y0 + iy.max() + 1)
                    )
                path.unlink()
    return fields, boxes, by_order


def stamp_box(xy, swapped):
    _, (x, y), (h, w) = geometry(xy, grating(xy[0], swapped), 0.35)
    return x, y, x + w, y + h


def run_ccd(pool, product, quick, thresholds, out):
    started = perf_counter()
    public, true, catalog = field_catalog(product)
    lookup = {g.source_id: g for g in public}
    windows = [[stamp_box(xy, swapped) for xy in SMOKE_XY] for swapped in (False, True)] if quick else []
    fields, boxes, by_order = field_images(pool, true, windows)
    targets = []
    if quick:
        for i, xy in enumerate(SMOKE_XY):
            speed = 200 if i < 6 else 0
            _, origin, shape = geometry(xy, grating(xy[0]), 0.35)
            line = line600(xy, grating(xy[0]), 0.35, speed)
            f = float(window(fields[0], origin, shape).sum() / line.sum())
            targets.append(dict(trial=i, xy=xy, vmax=speed, crowding_bin=crowd_bin(f), f_contam=f))
        counts = Counter((t['vmax'], t['crowding_bin']) for t in targets)
        if any(counts[speed, b] != n for b in BINS for speed, n in [(200, 2), (0, 1)]):
            windows = []
            fields, boxes, by_order = field_images(pool, true)
            targets = []
    if not targets:
        targets = target_catalog(fields[0], quick)
    field_s = perf_counter() - started
    jobs = []
    for t in targets:
        inputs = []
        for swapped in (0, 1):
            side = grating(t['xy'][0], swapped)
            _, (x, y), (h, w) = geometry(t['xy'], side, 0.35)
            hits = [
                lookup[g]
                for g, bs in boxes[swapped].items()
                if any(intersects(b, (x, y, x + w, y + h)) for b in bs)
            ]
            inputs.append((window(fields[swapped], (x, y), (h, w)).copy(), hits))
        jobs.append((t, inputs))
    records, rows = [], []
    jobs.sort(key=lambda job: -sum(len(neighbors) for _, neighbors in job[1]))
    for t, result in pool.map(ccd_job, jobs):
        if not np.isclose(t['f_contam'], t['visits'][0]['f_contam'], rtol=1e-10):
            raise RuntimeError('Primary field and cutout flux disagree')
        records.append(t)
        rows += [scored(r, 0.35, thresholds[r['group']]['threshold']) for r in result]
    records.sort(key=lambda r: r['trial'])
    rows.sort(key=lambda r: (r['trial'], CCD_METHODS.index(r['strategy'])))
    methods = {}
    for k in CCD_METHODS:
        sample = [r for r in rows if r['strategy'] == k]
        methods[k] = dict(
            overall=summary(sample),
            by_bin={b: summary([r for r in sample if r['crowding_bin'] == b]) for b in BINS},
        )
    write_json(
        out / 'ccd_crowding_mc.json',
        dict(
            quick=quick,
            seed=SEED,
            product=str(product),
            catalog_type='real CESS' if product.is_file() else 'synthetic',
            n_bg=len(true),
            catalog=catalog,
            shape_yx=SHAPE,
            origin_xy=(0, Y0),
            split_x=SPLIT,
            orders=ORDERS,
            integration_domain='patches covering all target windows' if windows else 'full CCD strip',
            field_and_placement_s=field_s,
            cutouts_and_fits_s=perf_counter() - started - field_s,
            rendered_e_by_order_at_600s=by_order,
            targets=records,
            methods=methods,
            trials=rows,
            calibration=thresholds,
            crowding_edges=[0.05, 0.35],
            public_template_min_e_at_600s=1.0,
            design='One target injection at a time in the same 120-galaxy field. Primary true flux selects strata before noise. Overall rates describe the stratified injection sample.',
            neighbor_error='True SED = public SED * (1+flux_error) * (1+slope_error*u), u=clip((wavelength_A-8100)/1900,-1,1).',
        ),
    )
    return rows, methods


def tsv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf8') as handle:
        w = csv.DictWriter(handle, fieldnames=keys, delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def summary_row(stats, **condition):
    row = dict(
        **condition,
        median_abs_v2re_error_km_s=stats['median_abs_v2re_error_km_s'],
        median_signed_v2re_bias_km_s=stats['median_signed_v2re_bias_km_s'],
    )
    for key, value in stats['rates'].items():
        low, high = value['wilson95'] or (None, None)
        row.update(
            {
                key: value['fraction'],
                key + '_count': value['count'],
                key + '_n': value['n'],
                key + '_wilson95_low': low,
                key + '_wilson95_high': high,
            }
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', '--out', type=Path, default=OUT)
    parser.add_argument('--only', nargs='+', choices=list('ABCDE'), default=list('ABCDE'))
    parser.add_argument('--product', type=Path, default=PRODUCT)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ncal, ntrial = (4, 2) if args.quick else (100, 40)
    start = perf_counter()
    cases = cases_for(args.only)
    groups = {c.group: (c.mode, c.sides, c.re) for c in cases}
    if 'D' in args.only:
        for sides in (SINGLE, DUAL):
            groups[f'free_kinematics_{len(sides)}visit'] = ('free_kinematics', sides, 0.35)
    calibrators = [Case('cal', 'isolated', mode=m, sides=s, re=r) for m, s, r in groups.values()]
    thresholds, trial_table, summary_table = {}, [], []
    outputs = {
        'A': 'psf_tolerance_results',
        'B': 'crowding_ladder_results',
        'C': 'interloper_results',
        'E': 'realistic_dual_results',
    }
    # Reuse the identical model, seed stream and fit for repeated matched cases.
    def equivalent(c):
        return (
            psf_parameters(c),
            c.re,
            c.sides,
            c.mode,
            (c.section, c.value, c.strategy) if c.section in ('B', 'C') else ('isolated',),
        )

    representatives = {}
    for c in cases:
        representatives.setdefault(equivalent(c), c)
    # Keep one matched A row as representative so all three sweeps get PSF metrics.
    with ProcessPoolExecutor(max_workers=7) as pool:

        def jobs(conditions, n, chunk):
            ordered = sorted(conditions, key=lambda c: (len(c.sides), c.re), reverse=True)
            return [(c, i, min(i + chunk, n), args.product) for c in ordered for i in range(0, n, chunk)]

        raws = defaultdict(list)
        for c, rows, _, _ in pool.map(mc_job, jobs(calibrators, ncal, 1 if args.quick else 4)):
            raws[c].extend(rows)
        for c in calibrators:
            rows = raws.pop(c)
            statistics = [r['delta_chi2_rot'] if r['status'] == 'ok' else 0.0 for r in rows]
            if (
                len(statistics) != ncal
                or len({r['trial'] for r in rows}) != ncal
                or not np.isfinite(statistics).all()
            ):
                raise RuntimeError('Incomplete matched-isolated null calibration')
            thresholds[c.group] = dict(
                n=ncal,
                re_arcsec=c.re,
                nuisance_mode=c.mode,
                sides=c.sides,
                statistics=statistics,
                status_counts=dict(Counter(r['status'] for r in rows)),
                threshold=float(np.quantile(statistics, 0.98, method='inverted_cdf')),
            )
        cal_seconds = perf_counter() - start
        metrics = {}
        for c, rows, psf, stamps in pool.map(
            mc_job, jobs(representatives.values(), ntrial, 2 if args.quick else 10)
        ):
            raws[c].extend(rows)
            if psf is not None:
                metrics[c] = psf
            if stamps is not None:
                np.savez_compressed(out / 'crowding_showcase.npz', **stamps)
        for section, name in outputs.items():
            if section not in args.only:
                continue
            results = defaultdict(list)
            for c in cases:
                if c.section != section:
                    continue
                ref = representatives[equivalent(c)]
                threshold = thresholds[c.group]['threshold']
                rows = [scored(row, c.re, threshold) for row in raws[ref]]
                data = dict(
                    **asdict(c), calibration_group=c.group, threshold=threshold, **summary(rows), trials=rows
                )
                if section == 'A':
                    data['psf_wavefront_mismatch_metrics'] = metrics[ref]
                    data['model_psf_parameters'] = dict(
                        zip(
                            ('field_aberration_strength', 'zernike_delta_nm', 'calibration_source_xy'),
                            psf_parameters(c),
                        )
                    )
                results[c.sweep].append(data)
                condition = dict(
                    section=section,
                    sweep=c.sweep,
                    value=c.value,
                    zmode=c.zmode,
                    strategy=c.strategy,
                    calibration_group=c.group,
                    threshold=threshold,
                )
                summary_table.append(summary_row(data, **condition))
                trial_table += [dict(**condition, **r) for r in rows]
            write_json(
                out / (name + '.json'),
                dict(quick=args.quick, seed=SEED, product=str(args.product), calibration=thresholds, **results),
            )
        eval_seconds = perf_counter() - start - cal_seconds
        if 'D' in args.only:
            ccd_rows, methods = run_ccd(pool, args.product, args.quick, thresholds, out)
            trial_table += [dict(section='D', **r, threshold=thresholds[r['group']]['threshold']) for r in ccd_rows]
            for method, data in methods.items():
                group = 'free_kinematics_2visit' if method == CCD_METHODS[-1] else 'free_kinematics_1visit'
                for label, stats in {'overall': data['overall'], **data['by_bin']}.items():
                    summary_table.append(
                        summary_row(
                            stats,
                            section='D',
                            sweep='ccd',
                            crowding_bin=label,
                            strategy=method,
                            calibration_group=group,
                            threshold=thresholds[group]['threshold'],
                        )
                    )
    tag = ''.join(sorted(set(args.only)))
    # Keep the trial TSV rectangular and scalar; visit flux vectors and fitted
    # radial curves are preserved at native precision in the section JSON.
    tsv(
        out / f'trials_{tag}.tsv',
        [{k: v for k, v in row.items() if not isinstance(v, (list, tuple, dict))} for row in trial_table],
    )
    tsv(out / f'summary_{tag}.tsv', summary_table)
    write_json(
        out / f'run_{tag}.json',
        dict(
            quick=args.quick,
            sections=tag,
            seed=SEED,
            workers=7,
            elapsed_s=perf_counter() - start,
            calibration_s=cal_seconds,
            controlled_evaluation_s=eval_seconds,
            ccd_s=perf_counter() - start - cal_seconds - eval_seconds,
            n_null_cal=ncal,
            n_trials_per_truth=ntrial,
            calibration=thresholds,
            operating_rule='Strict exceedance of matched isolated Vmax=0 inverse empirical CDF at 0.98. Separate calibration and evaluation RNG streams. Unsuccessful fits count as nondetections.',
            score='Projected V(2Re): detection, correct sign and error <= max(35 km/s, 20%). Curve: detection and RMSE <= 40 km/s at [0.5,1,1.5,2] Re. Error medians use all numerically valid rotators.',
            noise='Poisson(line + target continuum + true neighbors + sky + dark) and Gaussian read noise, one read per visit. Same draw across strategies on each scene.',
            instrument=instrument(True, 600.0).provenance,
            reference_xy=CORNER,
            band='GI',
            chip_id=1,
            budget_s=600,
            pixel_scale_arcsec=SCALE,
            ab_mag=MAG,
            z=Z,
            wavelength_A=HA,
            rest_ew_A=EW,
            line_flux_erg_cm2_s=LINE_FLUX,
            sersic_n=1,
            inclination_deg=INCL,
            pa_deg=90,
            rt_over_re=0.6,
            sigma_v_km_s=35,
            truth_sampling=asdict(TRUTH_SAMPLING),
            fit_sampling=asdict(replace(FIT_SAMPLING, adaptive_spatial=True)),
            continuum_sampling=asdict(CONT_SAMPLING),
            realistic_priors=LOOSE_PRIORS,
            product=str(args.product),
            continuum_source='CESS model row 582, 15-knot running median'
            if args.product.is_file()
            else 'synthetic sloped continuum',
            ladder='True continuum = public template × 1.25 × (1+0.25*u_x), u_x spans [-1,1]. Flux ratio uses in-stamp target line.',
            interloper='Same compact 9400 Å line and red neighbor continuum projected through both gratings. GI1 incident line flux is 0.35 times Halpha, offset (+2.5,+2.5) pix. Continuum rises from zero at 8800 Å to the catalog continuum at 9000 Å. GI2 clearance is checked on rendered electrons. Joint models contain only continuum and slope.',
            grating_geometry='Same sky PA in the paired GI2/GI1 configurations. Corner cutouts are unvignetted as in v3. CCD target windows must lie within both strip footprints.',
        ),
    )
    print(f'{tag} completed in {perf_counter()-start:.1f} s: {out}')


if __name__ == '__main__':
    main()
