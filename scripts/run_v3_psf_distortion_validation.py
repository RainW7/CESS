#!/usr/bin/env python3
"""Wave 3B conditional GI slitless benchmarks. Run from the CESS worktree with PYTHONPATH=src."""
import os

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
from scipy.special import gammainc, gammaincinv, gammaln

from cess.slitless2d import (
    CSSTFieldDistortion, CSSTOpticalPSF, Component, EmissionLine, FITS2DPSFOptics,
    FastMultiLineRenderer, GaussianOptics, PointingSpec, Rotation, Sampling, Sersic,
    Spectrum, build_dense_pointing_catalog_from_cess, component_bounds, fit_kinematics_2d,
    fit_multiroll_kinematics_2d, get_csst_preset, load_cess_1d_source, measure_psf_metrics,
    render_ccd_field, render_component, render_static_separable_fft, score_kinematics_fit,
    spatial_samples,
)
from cess.slitless2d.psf2d import BAND_PSF_REFERENCE, CHIP_CONF_PAIR, _enclosed_flux
from cess.slitless2d.recovery import wilson_interval
from cess.slitless2d.static import rectangle_probability

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/v3_optics_distortion'
PRODUCT = Path('/Users/rain/emulator/CESS_output_all') / (
    'CSST_grism_seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_'
    'neb_300r_i0100_2dal8_10_23492.hdf5')
DEMO = Path('/Users/rain/emulator/sls_1d_spec-master/example/output/demo3_opticalpsf.fits')
CENTER, CORNER = (4608., 4616.), (9000., 9000.)
SCALE, Z, MAG, EW, INCL = .074, .20, 18., 100., 60.
HA = 6562.8 * (1 + Z)
FNU = 10**((23.9 - MAG) / 2.5)  # microJy
LINE_FLUX = FNU * 1e-29 * 2.99792458e18 / HA**2 * EW * (1 + Z)
ORDERS = (0, 1, 2, 3)
SEED = 20261201
RADII = (.20, .35, .60, .90, 1.20, 1.50, 2.00)
FIT_SAMPLING = Sampling(radial_order=20, azimuthal_order=40, cutoff_re=6., line_order=3)
TRUTH_SAMPLING = Sampling(radial_order=64, azimuthal_order=160, cutoff_re=6., line_order=7)
CONT_SAMPLING = Sampling(radial_order=20, azimuthal_order=40, cutoff_re=6., max_wave_step_A=20.)
LOOSE_PRIORS = dict(log_re_ratio_prior_sigma=.35, delta_pa_prior_sigma=20.)


def write_json(path, data):
    data['software'] = dict(python=platform.python_version(), numpy=np.__version__,
                            scipy=scipy.__version__, architecture=platform.machine())
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


@lru_cache(maxsize=None)
def instrument(optical, seconds):
    return get_csst_preset(band='GI', chip_id=1, n_exposures=1, exposure_time_s=seconds,
                           psf_mode='csst_optical_2d' if optical else 'cess_ree80',
                           apply_field_distortion=optical, field_aberration_strength=2.)


def disk(re_arcsec):
    return Sersic(re_arcsec / SCALE, n=1., axis_ratio=math.cos(math.radians(INCL)), pa_deg=90.)


def emission(morph, vmax):
    return Component(morph, EmissionLine(HA, LINE_FLUX),
                     Rotation(vmax, .6 * morph.re_pixel, INCL), sigma_v_km_s=35.)


def continuum(morph):
    return Component(morph, Spectrum([1500., 20000.], [FNU, FNU]))


def draw(comp, order, inst, origin, shape, sampling, *, fft=False):
    args = (comp, order.response, order.optics, order.geometry)
    kw = dict(source_xy=CORNER, origin_xy=origin, shape=shape, sampling=sampling,
              area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
              field_distortion=inst.field_distortion, order_num=order.order)
    if fft:
        return render_static_separable_fft(*args, **kw, oversamp=2)
    return render_component(*args, **kw)[0]


def line_window(order, half):
    dx, dy, valid = order.geometry.offsets(HA)
    if not valid:
        raise ValueError('Halpha is outside the selected first-order beam')
    origin = (round(CORNER[0] + float(dx)) - half, round(CORNER[1] + float(dy)) - half)
    return origin, (2 * half + 1,) * 2


def mass_closure():
    # Start with all requested linspace nodes, insert mandatory indices and prune
    # the most closely spaced removable nodes until exactly 25 remain.
    grid = list(np.linspace(.5, 8., 25))
    pinned = {.5, .54, .77, 1., 1.23, 2., 4.37, 6., 8.}
    grid = sorted(set(grid) | pinned)
    while len(grid) > 25:
        _, j = min((grid[i+1] - grid[i-1], i) for i in range(1, len(grid)-1)
                   if grid[i] not in pinned)
        grid.pop(j)
    x, w = np.polynomial.legendre.leggauss(20)
    rows = []
    for n in grid:
        tmax = gammaincinv(2*n, .5) * 6**(1/n)
        t = .5 * tmax * (x + 1.)
        legacy = np.sum(.5 * tmax * w * np.exp((2*n-1)*np.log(t) - t - gammaln(2*n)))
        target = gammainc(2*n, tmax)
        weights = spatial_samples(Sersic(1., n=n), FIT_SAMPLING)[2]
        rows.append(dict(n=float(n), enclosed=target, legendre_error=abs(legacy-target),
                         jacobi_error=abs(weights.sum()-target)))
    return rows


def antialias(re_arcsec):
    inst = instrument(False, 600.)
    order = inst.make_order_factory(orders=(1,))(CORNER)[0]
    morph = disk(re_arcsec)
    origin, shape = line_window(order, math.ceil(6*morph.re_pixel + 15))
    cont = draw(continuum(morph), order, inst, origin, shape, CONT_SAMPLING, fft=True)
    rules = dict(reference=replace(FIT_SAMPLING, radial_order=80, azimuthal_order=320),
                 uniform=FIT_SAMPLING, adaptive=replace(FIT_SAMPLING, adaptive_spatial=True))
    row = dict(re_arcsec=re_arcsec, shape_yx=shape)
    for name, rule in rules.items():
        rot, null = (draw(emission(morph, v), order, inst, origin, shape, rule) for v in (200., 0.))
        if name == 'reference':
            reference = rot
            variance = rot + cont + inst.total_background_e + inst.total_read_noise_e**2
        dchi = float(np.sum((rot-null)**2 / variance))
        if name == 'reference':
            dchi_reference = dchi
        row[name] = dict(l2=float(np.linalg.norm(rot-reference) / np.linalg.norm(reference)),
                         delta_chi2_rot=dchi, delta_chi2_ratio=dchi / dchi_reference)
    return row


def fft_benchmark(product):
    if product.is_file():
        src = load_cess_1d_source(product, 582, band='GI')
        comp = Component(src['morphology'], src['spectrum'])
    else:
        comp = Component(disk(.35), Spectrum(np.linspace(1500., 20000., 500), np.full(500, FNU),
                                             {'source': 'synthetic flat fnu, 500 knots'}))
    result = dict(spectrum=comp.spectrum.provenance, morphology=asdict(comp.morphology),
                  requested_product=str(product), band='GI', source_xy=CORNER, exposure_s=600.,
                  knots=len(comp.spectrum.wave_A), oversamp=2, sampling=asdict(CONT_SAMPLING),
                  timing='wall seconds, warm bounds/PSF and spatial quadrature caches, one render per method',
                  combined_l2='sqrt(sum over orders and pixels of squared residuals / sum of squared direct images)',
                  modes={})
    for name, optical in [('gaussian', False), ('optical_distortion', True)]:
        inst = instrument(optical, 600.)
        rows = []
        direct_norm2 = diff_norm2 = 0.
        spatial_samples(comp.morphology, CONT_SAMPLING)
        for order in inst.make_order_factory(orders=ORDERS)(CORNER):
            xa, ya, xb, yb = component_bounds(comp, order.response, order.optics, order.geometry,
                                              CORNER, CONT_SAMPLING, field_distortion=inst.field_distortion,
                                              order_num=order.order)
            args = (comp, order, inst, (xa, ya), (yb-ya, xb-xa), CONT_SAMPLING)
            t0 = perf_counter()
            direct = draw(*args)
            t1 = perf_counter()
            fast = draw(*args, fft=True)
            t2 = perf_counter()
            norm = float(np.vdot(direct, direct))
            if norm <= 0:
                raise ValueError(f'No direct flux for order {order.order}')
            diff = fast - direct
            err = float(np.vdot(diff, diff))
            direct_norm2 += norm
            diff_norm2 += err
            rows.append(dict(order=order.order, direct_s=t1-t0, fft_s=t2-t1, speedup=(t1-t0)/(t2-t1),
                             direct_e=direct.sum(), fft_e=fast.sum(), flux_ratio=fast.sum()/direct.sum(),
                             l2=math.sqrt(err/norm), shape_yx=direct.shape, origin_xy=(xa, ya)))
        td, tf = (sum(r[key] for r in rows) for key in ('direct_s', 'fft_s'))
        result['modes'][name] = dict(orders=rows, direct_s=td, fft_s=tf, speedup=td/tf,
                                    flux_ratio=sum(r['fft_e'] for r in rows)/sum(r['direct_e'] for r in rows),
                                    l2=math.sqrt(diff_norm2/direct_norm2))
    return result


def numerical(out, product, quick):
    radii = (.20, .60, 2.) if quick else RADII
    write_json(out/'numerical_benchmarks.json', dict(
        radial_order=20, cutoff_re=6., mass_closure=mass_closure(), anti_aliasing=[antialias(r) for r in radii],
        ideal_statistic='sum((line_rot-line_null)^2 / (reference_rot+continuum+sky+dark+read_noise^2)) at fixed parameters in electrons',
        reference_sampling=[80, 320], uniform_sampling=[20, 40], adaptive_base_sampling=[20, 40],
        line_sampling=asdict(FIT_SAMPLING), line_wavelength_A=HA, line_flux_erg_cm2_s=LINE_FLUX,
        disk=dict(n=1, inclination_deg=INCL, pa_deg=90, vmax_km_s=200, rt_over_re=.6, sigma_v_km_s=35),
        instrument=instrument(False, 600.).provenance, source_xy=CORNER, exposure_s=600,
        fft=fft_benchmark(product)))


def field_maps(out):
    coord = np.linspace(200., 9216.-200., 25)
    x, y = np.meshgrid(coord, coord)
    rows = []
    for chip_id in sorted(CHIP_CONF_PAIR):
        field = CSSTFieldDistortion(chip_id=chip_id)
        j = field.jacobian_and_shear(x, y, wave_index=1)
        dx, dy = j['shift_dx_pix'], j['shift_dy_pix']
        x4, y4 = field.local_to_distorted_local(x, y, wave_index=4)
        cx, cy = x4 - x - dx, y4 - y - dy
        shift, chrom = np.hypot(dx, dy), np.hypot(cx, cy)
        jc = field.jacobian_and_shear(*CENTER, wave_index=1)
        row = dict(chip_id=chip_id, chip=field.chip.chip_name, max_shear=j['shear_amp'].max(),
                   max_anisotropy_pct=100*(j['anisotropy'].max()-1))
        for key, val in [('center_shift', np.hypot(jc['shift_dx_pix'], jc['shift_dy_pix'])),
                         ('min_shift', shift.min()), ('max_shift', shift.max()), ('max_chromatic_shift', chrom.max())]:
            row[key+'_pix'] = val
            row[key+'_arcsec'] = val * field.chip.pix_scale_arcsec
        rows.append(row)
        if chip_id == 1:
            provenance = field.provenance()
            np.savez_compressed(out/'field_distortion_chip1_map.npz', X=x, Y=y, DX_shift=dx, DY_shift=dy,
                                DET_J=j['det_jacobian'], ANISO=j['anisotropy'], G1=j['g1'], G2=j['g2'],
                                SHEAR_AMP=j['shear_amp'], ROT_DEG=j['local_rotation_deg'],
                                DX_w4_minus_w1=cx, DY_w4_minus_w1=cy)
    extrema = {}
    for key in ('min_shift_pix', 'max_shift_pix', 'max_shear', 'max_anisotropy_pct', 'max_chromatic_shift_pix'):
        select = min if key.startswith('min_') else max
        record = select(rows, key=lambda r: r[key])
        extrema[key] = dict(value=record[key], chip_id=record['chip_id'], chip=record['chip'])
    write_json(out/'field_distortion_summary.json', dict(chips=rows, grid_extrema=extrema, model=provenance,
               grid_pix=coord.tolist(), center_xy=CENTER, pixel_scale_arcsec=SCALE, primary_plane='wave1',
               anisotropy='principal stretch ratio, reported as 100*(ratio-1) in percent', chromatic='wave4 minus wave1'))


@lru_cache(maxsize=None)
def visit_model(re_arcsec, seconds, side, optical):
    inst = instrument(optical, seconds)
    order = inst.make_order_factory(orders=(1,), side=side)(CORNER)[0]
    morph = disk(re_arcsec)
    origin, shape = line_window(order, math.ceil(2*morph.re_pixel + 7))
    cont = draw(continuum(morph), order, inst, origin, shape, CONT_SAMPLING, fft=True)
    renderer = FastMultiLineRenderer(
        base_morphology=morph, line_wavelengths_A=(HA,), line_relative_fluxes=(1.,),
        reference_flux_erg_cm2_s=LINE_FLUX, order=order, source_xy=CORNER, shape_yx=shape,
        origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=seconds,
        radial_order=FIT_SAMPLING.radial_order, azimuthal_order=FIT_SAMPLING.azimuthal_order,
        cutoff_re=FIT_SAMPLING.cutoff_re, line_gh_order=FIT_SAMPLING.line_order,
        field_distortion=inst.field_distortion)
    return dict(renderer=renderer, continuum_template=cont, background_e=inst.total_background_e,
                read_noise_e=inst.total_read_noise_e)


@lru_cache(maxsize=None)
def direct_line(re_arcsec, seconds, side, optical, vmax):
    model = visit_model(re_arcsec, seconds, side, optical)
    rend = model['renderer']
    return draw(emission(rend.base_morphology, vmax), rend.order, instrument(optical, seconds),
                rend.origin_xy, rend.shape_yx, TRUTH_SAMPLING)


def characterize(out, fits_path):
    radii = np.linspace(.01, .60, 60)
    summary = dict(oversamp=4, sample_arcsec=SCALE/4, r_arcsec=radii.tolist(), bands={},
                   fits_path=str(fits_path), fits_available=fits_path.is_file(),
                   profile='annular mean enclosed-flux density per arcsec^2 about each stamp centroid',
                   fits_interpretation='the same external stamp supplies an achromatic comparison at each band')
    if fits_path.resolve() == DEMO and fits_path.is_file():
        summary['fits_reference'] = dict(native_wavelength_A=8000., aperture_m=4.,
                                         source=str(fits_path.with_name('script3.log')))
    arrays = {}
    demo = FITS2DPSFOptics(fits_path, target_half_size_pix=44) if fits_path.is_file() else None
    for band, chip in [('GI', 1), ('GU', 3), ('GV', 5)]:
        wave = BAND_PSF_REFERENCE[band][0]
        sigma = .19 / (math.sqrt(2*math.log(5.)) * SCALE)
        gauss = GaussianOptics(sigma, sigma, lambda_ref_A=wave)
        centers = np.arange(-60, 61) / 4.
        sx, sy = gauss.sigma(wave)
        def cells(width):
            return rectangle_probability(centers-.125, centers+.125, 0., width)
        stamps = dict(gaussian=(np.outer(cells(sy), cells(sx)), gauss.provenance()))
        for label, xy, strength in [('center', CENTER, 1.), ('corner', CORNER, 2.)]:
            kernel = CSSTOpticalPSF(band=band, chip_id=chip, field_aberration_strength=strength
                                    ).kernel_2d(wave, source_xy=xy, oversamp=4)
            stamps[label] = (kernel.image, kernel.provenance)
        if demo is not None:
            kernel = demo.kernel_2d(wave, oversamp=4)
            stamps['fits'] = (kernel.image, kernel.provenance)
        models = {}
        for label, (stamp, info) in stamps.items():
            metrics = measure_psf_metrics(stamp, SCALE/4)
            cx, cy = metrics['centroid_xy_pix']
            ee = np.array([_enclosed_flux(stamp, cx, cy, r/(SCALE/4)) for r in radii]) / stamp.sum()
            profile = np.diff(np.r_[0., ee]) / (np.pi*np.diff(np.r_[0., radii**2]))
            models[label] = dict(metrics=metrics, ee=ee.tolist(), profile_arcsec_m2=profile.tolist(),
                                 provenance=info, stamp_key=f'{band}_{label}')
            arrays[f'{band}_{label}'] = stamp
        summary['bands'][band] = dict(wavelength_A=wave, chip_id=chip, models=models)
    # Registered first-order line-only residual, same physical flux and window for each instrument.
    optical, gaussian = (direct_line(.35, 600., 'right', opt, 200.) for opt in (True, False))
    rend = visit_model(.35, 600., 'right', True)['renderer']
    dx, dy, _ = rend.order.geometry.offsets(HA)
    summary['residual'] = dict(re_arcsec=.35, wavelength_A=HA, source_xy=CORNER, origin_xy=rend.origin_xy,
                               line_center_xy=(CORNER[0]+float(dx), CORNER[1]+float(dy)),
                               normalization_e=float(gaussian.max()), reference='peak of Gaussian line in electrons',
                               gaussian='GI cess_ree80 dispersive Gaussian', optical='corner 2x field terms and wave1 distortion')
    arrays.update(diff_2d_rot=optical-gaussian, optical_2d_rot=optical, gaussian_2d_rot=gaussian)
    np.savez_compressed(out/'psf2d_stamps.npz', **arrays)
    write_json(out/'psf2d_characterization.json', summary)


@dataclass(frozen=True)
class Case:
    id: str
    re_arcsec: float
    vmax: float
    optical_fit: bool
    mode: str = 'free_kinematics'
    sides: tuple = ('right',)

    def calibration_group(self, *, matched_reference=False):
        fit = 'optical' if self.optical_fit or matched_reference else 'gaussian'
        return f'{self.mode}_{len(self.sides)}visit_{fit}'


CASES = (
    Case('V01', .35, 200, False), Case('V02', .35, 200, True),
    Case('V03', .35, 0, False), Case('V04', .35, 0, True),
    Case('V05', .60, 200, False), Case('V06', .60, 200, True),
    Case('V07', .60, 0, False), Case('V08', .60, 0, True),
    Case('V09', .60, 200, True, 'realistic'),
    Case('V10', .60, 200, True, 'realistic', ('left', 'right')),
    Case('V11', .60, 0, True, 'realistic', ('left', 'right')),
)


def mc_chunk(job):
    case, calibration, start, stop, seed = job
    seconds = 600. / len(case.sides)
    speed = 0 if calibration else case.vmax
    draws = []
    for trial in range(start, stop):
        visits = []
        for k, side in enumerate(case.sides):
            truth = visit_model(case.re_arcsec, seconds, side, True)
            line = direct_line(case.re_arcsec, seconds, side, True, speed)
            mean = line + truth['continuum_template'] + truth['background_e']
            # Evaluation draws are paired across fits to the same physical scene.
            # Each calibration block has its own independent stream.
            stream = (seed, int(calibration), int(case.id[1:]) if calibration else 0,
                      round(case.re_arcsec*100), int(speed), len(case.sides), trial, k)
            rng = np.random.default_rng(np.random.SeedSequence(stream))
            data = (rng.poisson(mean) + rng.normal(0., truth['read_noise_e'], mean.shape)
                    - truth['background_e'])
            visits.append(dict(visit_model(case.re_arcsec, seconds, side, case.optical_fit),
                               observed_minus_bkg=data))
        opts = dict(nuisance_mode=case.mode, priors=LOOSE_PRIORS if case.mode == 'realistic' else None)
        if len(visits) == 1:
            fit = fit_kinematics_2d(**visits[0], **opts, compute_covariance=False)
        else:
            fit = fit_multiroll_kinematics_2d(visits, **opts, free_per_visit_vsys=True)
        keys = ('status', 'delta_chi2_rot', 'vproj_km_s', 'rt_pixel', 'v2re_km_s',
                'velocity_boundary', 'rt_boundary', 'curve_radii_pixel', 'projected_curve_km_s',
                'sigma_v_km_s', 'gas_re_ratio', 'gas_pa_offset_deg')
        draws.append(dict(trial=trial, **{key: fit[key] for key in keys}))
    return case.id, 'calibration' if calibration else 'evaluation', draws


def rate(count, n):
    return dict(count=count, n=n, fraction=count/n, wilson95=wilson_interval(count, n))


def monte_carlo(out, quick):
    n_null, n_target = (1, 1) if quick else (25, 40)
    # Give solo calibration groups (e.g. realistic 1-visit V09) 2*n_null draws so every pool has >= 50 nulls.
    group_counts = {}
    for c in CASES:
        group_counts[c.calibration_group()] = group_counts.get(c.calibration_group(), 0) + 1
    def _case_nulls(case):
        return n_null if quick or group_counts[case.calibration_group()] > 1 else 2 * n_null
    # Small chunks keep the expensive two-visit fits spread across seven CPUs.
    jobs = [(case, cal, i, min(i+4, count), SEED)
            for case in reversed(CASES) for cal, count in [(True, _case_nulls(case)), (False, n_target)]
            for i in range(0, count, 4)]
    trials = {c.id: dict(calibration=[], evaluation=[]) for c in CASES}
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=7) as pool:
        for case_id, role, draws in pool.map(mc_chunk, jobs):
            trials[case_id][role].extend(draws)

    groups = {}
    for c in CASES:
        groups.setdefault(c.calibration_group(), []).append(c.id)
    thresholds = {}
    for key, ids in groups.items():
        # A failed fit cannot trigger a detection. Keep its zero statistic in the calibration denominator.
        statistics = [r['delta_chi2_rot'] if r['status'] == 'ok' else 0.
                      for case_id in ids for r in trials[case_id]['calibration']]
        thresholds[key] = dict(case_ids=ids, n=len(statistics),
                               threshold=float(np.quantile(statistics, .98, method='inverted_cdf')))
    cases, tsv = {}, []
    for c in CASES:
        scores, matched_scores = [], []
        threshold = thresholds[c.calibration_group()]['threshold']
        matched_threshold = thresholds[c.calibration_group(matched_reference=True)]['threshold']
        re_pix = c.re_arcsec/SCALE
        for row in trials[c.id]['evaluation']:
            score = score_kinematics_fit(row, truth_vproj_km_s=c.vmax*math.sin(math.radians(INCL)),
                                         truth_rt_pixel=.6*re_pix, re_pixel=re_pix, detection_threshold=threshold)
            mscore = score_kinematics_fit(row, truth_vproj_km_s=c.vmax*math.sin(math.radians(INCL)),
                                          truth_rt_pixel=.6*re_pix, re_pixel=re_pix, detection_threshold=matched_threshold)
            row.update(score)
            scores.append(score)
            matched_scores.append(mscore)
        rates = {}
        rates_at_matched = {}
        for name in ('detected_rotation', 'v2re_success', 'curve_rms_success', 'false_positive'):
            rates[name] = rate(sum(s[name] for s in scores), n_target)
            rates_at_matched[name] = rate(sum(s[name] for s in matched_scores), n_target)
        # Also evaluate null controls at the same operating threshold. Calibrating
        # each model on its own distorted nulls absorbs its false-positive inflation.
        if c.vmax == 0:
            rates['false_positive_at_matched_threshold'] = rates_at_matched['false_positive']
        abs_errors = [abs(s['v2re_error_km_s']) for s in scores if s['numerical_ok']]
        median = float(np.median(abs_errors)) if abs_errors else None
        cases[c.id] = dict(**asdict(c), rates=rates, rates_at_matched_threshold=rates_at_matched,
                           n_ok=len(abs_errors),
                           median_abs_v2re_error_km_s=median, calibration_group=c.calibration_group(),
                           threshold=threshold, matched_reference_threshold=matched_threshold, **trials[c.id])
        tsv.append(dict(case=c.id, re_arcsec=c.re_arcsec, vmax_km_s=c.vmax, optical_fit=c.optical_fit,
                        mode=c.mode, visits=len(c.sides), threshold=threshold, n_target=n_target,
                        n_ok=len(abs_errors), median_abs_v2re_error_km_s=median,
                        matched_reference_threshold=matched_threshold,
                        **{k:v['fraction'] for k, v in rates.items() if k != 'false_positive_at_matched_threshold'},
                        v2re_success_at_matched_threshold=rates_at_matched['v2re_success']['fraction'],
                        curve_rms_success_at_matched_threshold=rates_at_matched['curve_rms_success']['fraction'],
                        false_positive_at_matched_threshold=(rates['false_positive_at_matched_threshold']['fraction']
                                                              if c.vmax == 0 else None)))
    write_json(out/'kinematics_v3_mc.json', dict(
        quick=quick, seed=SEED, n_null_per_case=n_null, n_target_per_case=n_target,
        workers=7, elapsed_s=perf_counter()-t0, cases=cases, pooled_null_calibration=thresholds,
        calibration='Strict exceedance of the inverse-CDF 98th percentile of independent optical-truth nulls, pooled by fitted optics, nuisance mode and visit count.',
        null_comparison='false_positive uses each fit calibration. false_positive_at_matched_threshold uses the optical-fit threshold for the same nuisance mode and visit count.',
        scoring='Rates include all evaluation trials. Velocity recovery requires detection, correct sign and projected V(2Re) error <= max(35 km/s, 20% of the truth). Curve recovery requires detection and RMSE <=40 km/s at 0.5, 1, 1.5 and 2 Re.',
        noise='Poisson(line+continuum+sky+dark) plus independent Gaussian read noise, one read per visit',
        exposure_budget_s=600, truth=dict(band='GI', chip=1, source_xy=CORNER, ab_mag=MAG, z=Z,
                 inclination_deg=INCL, pa_deg=90., rt_over_re=.6, sigma_v_km_s=35., v_sys_km_s=0.,
                 rest_ew_A=EW, line_flux_erg_cm2_s=LINE_FLUX, pixel_scale_arcsec=SCALE,
                 field_aberration_strength=2., sampling=asdict(TRUTH_SAMPLING), model=instrument(True,600.).provenance),
        fit=dict(sampling=asdict(replace(FIT_SAMPLING, adaptive_spatial=True)), realistic_priors=LOOSE_PRIORS,
                 continuum='2x separable FFT flat fnu continuum, fitted with the corresponding instrument',
                 registered_cutouts='shared direct-image anchor with source offsets warped by the local distortion Jacobian',
                 opposite='Unvignetted GI2 and GI1 cutouts evaluated at the same prescribed corner. Detector PA stays at 90 deg. The grating signs implement relative angles of 90 and 270 deg.',
                 sky_dark_e_per_pixel_600s=instrument(True,600.).total_background_e,
                 read_noise_e_per_visit=instrument(True,600.).total_read_noise_e)))
    with (out/'kinematics_v3_summary.tsv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tsv[0].keys(), delimiter='\t')
        writer.writeheader()
        writer.writerows(tsv)


def ccd_strip(out, product, quick):
    if not product.is_file():
        write_json(out/'ccd_v3_comparison.json', dict(status='missing_real_catalog', product=str(product)))
        return
    shape, origin = (1024, 9216), (0, 4104)
    n = 2 if quick else 50
    galaxies, catalog, wcs = build_dense_pointing_catalog_from_cess(
        product, pointing=PointingSpec(180., 35.), n_sources=n, band='GI',
        subarray_origin_xy=origin, subarray_shape_yx=shape, inflow_margin_x=0.,
        include_split_seam_sources=min(2, n), mag_range=(17., 22.), split_x=3685., seed=SEED)
    field = CSSTFieldDistortion(chip_id=1)
    xy = np.array([g.source_xy for g in galaxies])
    warped = np.column_stack(field.local_to_distorted_local(*xy.T))
    shifted = [replace(g, source_xy=tuple(p)) for g, p in zip(galaxies, warped, strict=True)]
    shifts = np.linalg.norm(warped-xy, axis=1)
    metrics = {}
    for name, sources, optical in [('baseline', galaxies, False), ('v3', shifted, True)]:
        result = render_ccd_field(
            sources, band='GI', chip_id=1, orders=ORDERS, ccd_shape_yx=shape, origin_xy=origin,
            split_x=3685., psf_mode='csst_optical_2d' if optical else 'cess_ree80',
            apply_field_distortion=optical, n_exposures=1, exposure_time_s=600., seed=SEED,
            save_order_images=False, track_contamination=True, sampling=CONT_SAMPLING,
            wcs=wcs, meta_rows=catalog)
        s = result['summary']
        counts = [r['order1_contam_fraction'] for r in result['sources'] if r['order1_contam_fraction'] is not None]
        metrics[name] = {k: s[k] for k in ('render_seconds', 'total_source_electrons', 'fraction_pixels_overlapping',
                                            'fraction_order1_sources_contam_gt_10pct', 'n_rendered_sources',
                                            'n_split_seam_sources', 'instrument_provenance')}
        metrics[name].update(mean_astrometric_shift_pix=float(shifts.mean()) if optical else 0.,
                             mean_astrometric_shift_arcsec=float(shifts.mean()*SCALE) if optical else 0.,
                             n_order1_sources=len(counts), n_order1_contam_gt_10pct=sum(x>.1 for x in counts))
        del result
    write_json(out/'ccd_v3_comparison.json', dict(
        status='complete', product=str(product.resolve()), n=n, seed=SEED, shape_yx=shape, origin_xy=origin,
        orders=ORDERS, split_x=3685., exposure_s=600, metrics=metrics, sampling=asdict(CONT_SAMPLING),
        overlap='fraction of all strip pixels with >=2 contributions of >=1 electron',
        placement='Same CESS rows and sky positions projected to baseline TAN pixels and v3 wave1 distorted chip coordinates.',
        catalog=[dict(source_id=g.source_id, product_row=r['product_row'], input_xy=g.source_xy,
                      distorted_xy=p.tolist(), shift_pix=float(s))
                 for g, r, p, s in zip(galaxies, catalog, warped, shifts, strict=True)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', choices=list('ABCDE'), default=list('ABCDE'),
                        help='run selected benchmarks (default A B C D E)')
    parser.add_argument('--out', type=Path, help='output directory (quick runs have a separate default)')
    parser.add_argument('--product', type=Path, default=PRODUCT, help='CESS GI HDF5 for continuum and CCD benchmarks')
    parser.add_argument('--fits-psf', type=Path, default=DEMO, help='optional archived optical PSF stamp')
    parser.add_argument('--quick', action='store_true', help='three radii, one trial per role per case, two CCD sources')
    args = parser.parse_args()
    out = args.out or (OUTPUT.with_name(OUTPUT.name+'_quick') if args.quick else OUTPUT)
    out.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(args.only):
        t = perf_counter()
        if name == 'A':
            numerical(out, args.product, args.quick)
        elif name == 'B':
            field_maps(out)
        elif name == 'C':
            characterize(out, args.fits_psf)
        elif name == 'D':
            monte_carlo(out, args.quick)
        else:
            ccd_strip(out, args.product, args.quick)
        print(f'{name} {perf_counter()-t:.1f} s', flush=True)
    print(out)
    if 'E' in args.only and not args.product.is_file():
        parser.exit(1, f'Benchmark E requires a real CESS GI catalog at --product (requested {args.product}).\n')


if __name__ == '__main__':
    main()
