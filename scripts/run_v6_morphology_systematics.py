#!/usr/bin/env python3
"""Wave C3. Conditional isolated GI emission-line morphology benchmarks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from time import monotonic

for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import scipy
from cess.slitless2d import (
    FastMultiLineRenderer,
    Rotation,
    Sersic,
    fit_kinematics_2d,
    fit_multiroll_kinematics_2d,
)
from cess.slitless2d.kinematics import _rotation_curve_eval, score_kinematics_fit
from cess.slitless2d.morphology import (
    BulgeDiskSpec,
    ClumpyDiskSpec,
    RadialNIIGradientSpec,
    build_bulge_disk_fit_templates,
    effective_radial_nii_metrics,
    effective_single_sersic,
    generate_random_clumps,
    render_bulge_disk_continuum,
    render_clumpy_emission_line,
    render_radial_nii_halpha,
)
from cess.slitless2d.recovery import wilson_interval
from run_v5_survey_forecast import (
    Disk,
    SCALE,
    XY,
    geometry_model,
    lines,
    order_for,
    preset,
    rng_for,
    spectrum,
    visit_instrument,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v6_morphology_systematics'
FILES = {'1': 'clumpy_disks', '2': 'bulge_disk_balmer', '3': 'nii_and_gradients'}
RE = 0.50 / SCALE
RT = 0.60 * RE
RADII = RE * np.array([0.5, 1.0, 1.5, 2.0])
SPEC = spectrum('GI', 'Halpha', 0.20)
SEED = 20261202
DEEP = ('deep_single_gi1', 'deep_dual_gi2_gi1', 'deep_dual_gi2_gi1_clip', 'deep_ortho_90_0')
WIDE = ('wide_single_gi1', 'wide_dual_gi2_gi1')
PA45 = ('deep_single_pa45', 'deep_dual_gi2_gi1_pa45', 'deep_ortho_45_135')
BULGE = ('naive_single_sersic', 'single_cont_free_gas_re', 'bulge_disk_decomposed')
NII = ('gi1_fixed_nii', 'gi1_free_nii', 'gi2_gi1_fixed_nii', 'gi2_gi1_free_nii')


@dataclass(frozen=True)
class Cell:
    section: str
    strategy: str
    vmax: int = 0
    pa: int = 90
    fraction: float = 0.0
    turbulence: float = 0.0
    bt: float = 0.0
    ew: float = 80.0
    absorption: float = 0.0
    ratio: float = 0.35
    gradient: float = 0.0

    @property
    def settings(self):
        name = self.strategy
        if 'ortho' in name:
            views = [('right', self.pa), ('right', 0 if self.pa == 90 else 135)]
        elif 'dual' in name or name.startswith('gi2_gi1') or name in BULGE:
            views = [('left', self.pa), ('right', self.pa)]
        else:
            views = [('right', self.pa)]
        reads = (4 if name.startswith('wide') else 16) // len(views)
        return dict(
            views=views,
            reads=reads,
            fit_nii_ratio='free_nii' in name,
            extra_bulge_template=name == BULGE[2],
            robust_sigma_clip=3.5 if name.endswith('_clip') else None,
            nuisance_mode='realistic' if name == BULGE[1] else 'free_kinematics',
            rt_prior=False,
        )

    @property
    def control(self):
        # Match emission EW and fitted effective profile in addition to strategy.
        # A decomposed fit always gets a bulge template, even on a pure disk.
        return Cell(
            'control',
            self.strategy,
            pa=self.pa,
            ew=self.ew,
            bt=self.bt if self.strategy in BULGE[:2] else 0.0,
        )

    @property
    def pool(self):
        c = self.control
        return f'{c.strategy}__pa{c.pa}__ew{c.ew:g}__bt{c.bt:g}'


def cells():
    def both(section, strategies, **kw):
        return [Cell(section, s, vmax=v, **kw) for s in strategies for v in (0, 200)]

    design = []
    for f in (0.0, 0.1, 0.2, 0.3, 0.4):
        design += both('1A', DEEP + WIDE, fraction=f)
    design += both('1B-i', DEEP, fraction=0.25)
    design += both('1B-ii', PA45, pa=45, fraction=0.25)
    for dv in (0.0, 30.0, 60.0):
        design += both('1B-iii', DEEP[:2], fraction=0.25, turbulence=dv)
    for bt in (0.0, 0.15, 0.30, 0.45, 0.60):
        design += both('2A', BULGE, bt=bt)
    for ew in (25.0, 45.0, 80.0):
        for a in (0.0, 2.0, 4.0, 6.0):
            for v in (200,) if a == 2.0 else (0, 200):
                design.append(Cell('2B', BULGE[2], v, bt=0.30, ew=ew, absorption=a))
    for ratio in (0.05, 0.15, 0.35, 0.60, 0.90):
        design += both('3A', NII, ratio=ratio)
    for g in (-0.50, -0.35, -0.20, -0.10, 0.0, 0.15):
        design += both('3B', (NII[0], *NII[2:]), gradient=g)
        design += both('3B', (NII[0] + '_pa45', NII[3] + '_pa45'), pa=45, gradient=g)
    return design


def bulge_spec(c, pa):
    return BulgeDiskSpec(
        Sersic(RE, 1.0, 0.5, pa),
        Sersic(0.25 * RE, 4.0, 0.8, 90.0),
        bulge_to_total=c.bt,
        total_fnu_uJy=SPEC.fnu,
        disk_spectral_slope=-0.3,
        bulge_spectral_slope=1.0,
        pivot_wave_A=6562.8 * 1.2,
        disk_rotation=Rotation(c.vmax, RT, 60.0),
        disk_balmer_abs_ew_rest_A=c.absorption,
        bulge_balmer_abs_ew_rest_A=c.absorption,
    )


def clumps_for(c, trial):
    key = asdict(c)
    del key['strategy']
    return generate_random_clumps(
        rng_for(SEED, key, trial, 'clumps'),
        n_clumps=2 if c.section == '1B-i' else 3,
        total_clump_fraction=c.fraction,
        r_range_re=(0.30, 1.60),
        quadrant_mode='diagonal_shear' if c.section == '1B-i' else 'exponential_disk',
        re_over_disk_re=0.15,
        delta_v_sigma_km_s=c.turbulence,
    )


@lru_cache(maxsize=16)
def stamp(side, pa):
    fit, _, _ = geometry_model(Disk(pa=pa), 'GI', 'Halpha', side)
    return dict(
        order=fit.order,
        source_xy=XY,
        origin_xy=fit.origin_xy,
        shape_yx=fit.shape_yx,
        area_cm2=fit.area_cm2,
        total_time_s=150.0,
        field_distortion=preset('GI').field_distortion,
    )


@lru_cache(maxsize=24)
def continuum_models(bt, pa, side):
    spec = bulge_spec(Cell('2A', BULGE[0], bt=bt), pa)
    return build_bulge_disk_fit_templates(spec, **stamp(side, pa))


@lru_cache(maxsize=24)
def continuum_truth(bt, absorption, vmax, pa, side):
    spec = bulge_spec(Cell('2B', BULGE[2], vmax=vmax, bt=bt, absorption=absorption), pa)
    return render_bulge_disk_continuum(spec, redshift=0.2, include_effective_single=False, **stamp(side, pa))[
        'total_continuum_e'
    ]


@lru_cache(maxsize=24)
def fit_renderer(morph, pa, side, reads, ew):
    waves, ratios, _ = lines('Halpha', 0.2)
    kw = dict(stamp(side, pa), total_time_s=150.0 * reads)
    renderer = FastMultiLineRenderer(
        base_morphology=morph,
        line_wavelengths_A=waves,
        line_relative_fluxes=ratios,
        reference_flux_erg_cm2_s=SPEC.flux * ew / 80.0,
        radial_order=16,
        azimuthal_order=32,
        line_gh_order=3,
        cutoff_re=6.0,
        **kw,
    )
    # Finite differences in the other visit's wavelength zero point reuse this image exactly.
    model = copy(renderer)
    model.render = lru_cache(maxsize=24)(renderer.render)
    return model


@lru_cache(maxsize=32)
def smooth_line(morph, side, pa, vmax, ew, ratio, gradient):
    return render_radial_nii_halpha(
        morph,
        RadialNIIGradientSpec(ratio, gradient),
        redshift=0.2,
        rotation=Rotation(vmax, RT, 60.0),
        sigma_v_km_s=35.0,
        ha_flux_erg_cm2_s=SPEC.flux * ew / 80.0,
        **stamp(side, pa),
    )


def observation(c, side, pa, reads, trial, clumps):
    morph = Sersic(RE, 1.0, 0.5, pa)
    fit_morph = morph
    _, _, flat = geometry_model(Disk(pa=pa), 'GI', 'Halpha', side)
    continuum = template = SPEC.fnu * flat
    extra = {}
    if c.strategy in BULGE:
        model = continuum_models(c.bt, pa, side)
        if c.strategy == BULGE[2]:
            template = model['disk_template_e']
            extra = dict(
                contaminant_templates=[reads * model['bulge_template_e']], contaminant_bounds=[(0.0, np.inf)]
            )
        else:
            fit_morph = effective_single_sersic(bulge_spec(c, pa))
            template = model['effective_single_template_e']
        if c.section == 'control':
            morph = fit_morph
            continuum = SPEC.fnu * template
        else:
            continuum = continuum_truth(c.bt, c.absorption, c.vmax, pa, side)
    if clumps:
        line = render_clumpy_emission_line(
            ClumpyDiskSpec(morph, clumps, Rotation(c.vmax, RT, 60.0)),
            redshift=0.2,
            primary_flux_erg_cm2_s=SPEC.flux,
            radial_order=40,
            azimuthal_order=80,
            **stamp(side, pa),
        )
    else:
        line = smooth_line(morph, side, pa, c.vmax, c.ew, c.ratio, c.gradient)
    inst = visit_instrument('GI', side, reads)
    bg = inst.total_background_e
    mean = continuum + line + bg / reads
    key = asdict(c)
    if c.section != 'control':
        del key['strategy']
    # Common constituent 150-s frames pair nested depths and common grating/PA views.
    # Each physical read remains independent within every observing strategy.
    data = np.zeros_like(mean)
    for read in range(reads):
        rng = rng_for(SEED, key, trial, 'detector', side, pa, read)
        data += rng.poisson(mean) + rng.normal(0.0, inst.total_read_noise_e / math.sqrt(reads), mean.shape)
    return dict(
        observed_minus_bkg=data - bg,
        background_e=bg,
        read_noise_e=inst.total_read_noise_e,
        renderer=fit_renderer(fit_morph, pa, side, reads, c.ew),
        continuum_template=reads * template,
        **extra,
    )


def fit_trials(c, start, stop):
    cfg = c.settings
    opts = {k: cfg[k] for k in ('rt_prior', 'fit_nii_ratio', 'nuisance_mode', 'robust_sigma_clip')}
    if c.strategy == BULGE[1]:
        opts['priors'] = dict(
            log_re_ratio_bounds=(math.log(0.45), math.log(2.5)), log_re_ratio_prior_sigma=0.45
        )
    out = []
    for trial in range(start, stop):
        clumps = clumps_for(c, trial) if c.fraction else ()
        visits = [observation(c, side, pa, cfg['reads'], trial, clumps) for side, pa in cfg['views']]
        if len(visits) == 1:
            fit = fit_kinematics_2d(**visits[0], compute_covariance=False, **opts)
        else:
            fit = fit_multiroll_kinematics_2d(visits, **opts)
        row = {
            k: fit[k]
            for k in (
                'status',
                'vproj_km_s',
                'rt_pixel',
                'delta_chi2_rot',
                'velocity_boundary',
                'rt_boundary',
                'sigma_v_km_s',
                'nii_scale',
                'line_amplitude',
                'gas_re_ratio',
                'gas_pa_offset_deg',
            )
        }
        curve = _rotation_curve_eval(RADII, fit['vproj_km_s'], fit['rt_pixel'], 'arctan')
        shape = ClumpyDiskSpec(Sersic(RE, 1.0, 0.5, c.pa), clumps)
        row.update(
            trial=trial,
            curve_radii_pixel=RADII.tolist(),
            projected_curve_km_s=curve.tolist(),
            v2re_km_s=curve[-1],
            rt_over_rt_true=fit['rt_pixel'] / RT,
            delta_sigma_v_km_s=fit['sigma_v_km_s'] - 35.0,
            nii_to_ha_fit=0.35 * fit['nii_scale'],
            v_sys_km_s=float(np.mean(fit['v_sys_list_km_s'])) if len(visits) > 1 else fit['v_sys_km_s'],
            quadrupole_xy_over_re2=shape.morphology_asymmetry_metrics()['quadrupole_xy_over_re2'],
        )
        out.append(row)
    return out


def write_csv(path, rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()}
            )


def describe(values):
    if not values:
        return dict(median=None, q25=None, q75=None)
    a, b, c = np.percentile(values, [25, 50, 75])
    return dict(median=b, q25=a, q75=c)


def summarize(c, records, threshold):
    for row in records:
        row.update(
            score_kinematics_fit(
                row,
                truth_vproj_km_s=c.vmax * math.sin(math.radians(60)),
                truth_rt_pixel=RT,
                re_pixel=RE,
                detection_threshold=threshold,
                v2re_abs_tol_km_s=35.0,
                v2re_rel_tol=0.20,
                curve_rms_tol_km_s=40.0,
            )
        )
        row['abs_v2re_km_s'] = abs(row['v2re_km_s'])
    ok = [r for r in records if r['numerical_ok']]
    rates = {}
    for metric in ('detected_rotation', 'fpr', 'v2re_success', 'curve_rms_success'):
        valid = records if metric != 'fpr' or c.vmax == 0 else []
        if metric in ('v2re_success', 'curve_rms_success') and c.vmax == 0:
            valid = []
        n = len(valid)
        k = sum(r['false_positive' if metric == 'fpr' else metric] for r in valid)
        rates[metric] = dict(k=k, n=n, fraction=k / n if n else None, wilson95=wilson_interval(k, n))
    measures = {
        key: describe([r[key] for r in ok])
        for key in (
            'v2re_error_km_s',
            'abs_v2re_km_s',
            'curve_rms_km_s',
            'rt_over_rt_true',
            'delta_sigma_v_km_s',
            'line_amplitude',
            'v_sys_km_s',
            'nii_to_ha_fit',
        )
    }
    return dict(
        **asdict(c),
        pool=c.pool,
        threshold=threshold,
        n=len(records),
        n_ok=len(ok),
        rates=rates,
        measures=measures,
        mean_abs_quadrupole=float(np.mean([abs(r['quadrupole_xy_over_re2']) for r in records])),
    )


def metadata(quick, nnull, nreal):
    return dict(
        schema='cess.v6.morphology.1',
        quick=quick,
        seed=SEED,
        n_null=nnull,
        n_real=nreal,
        preset='csst_msc_v3',
        band='GI',
        chip_id=1,
        xy=XY,
        psf_mode='csst_optical_2d',
        apply_field_distortion=True,
        field_aberration_strength=1.0,
        exposure_time_s=150.0,
        sky_rate_e_s_pix={s: visit_instrument('GI', s, 1).sky_rate_e_s_pix for s in ('left', 'right')},
        z=0.2,
        AB=19.0,
        continuum_fnu_uJy=SPEC.fnu,
        flux_Ha_EW80_erg_cm2_s=SPEC.flux,
        disk=asdict(Disk()),
        rt_true_pixel=RT,
        evaluation_radii_pix=RADII.tolist(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        threshold_method='95th percentile (inverted_cdf), strict exceedance; failed controls count as non-detections',
        pairing='Identical intrinsic clumps and common detector reads across strategies within each science cell.',
        control='Isolated smooth disk, flat continuum, no absorption or gradient, total [N II]/Ha=0.35; match fitted profile, EW, visits and nuisance model.',
        intervals='Wilson 95%, conditional on the estimated threshold. Continuous summaries use all numerically OK fits.',
        clumps=dict(r_range_re=[0.30, 1.60], re_over_disk_re=0.15, n_default=3, n_diagonal=2),
        bulge=dict(
            n=4.0,
            re_over_disk=0.25,
            q=0.8,
            pa=90.0,
            slopes_disk_bulge=[-0.3, 1.0],
            absorption_sigma_km_s=[100.0, 180.0],
        ),
        gradient_ratio_bounds=[0.02, 2.50],
    )


def export(exp, design, results, out, meta):
    raw, summaries, controls, control_rows = [], [], {}, []
    for c in design:
        if c.pool not in controls:
            records = results[c.control]
            threshold = float(
                np.quantile(
                    [r['delta_chi2_rot'] if r['status'] == 'ok' else 0.0 for r in records],
                    0.95,
                    method='inverted_cdf',
                )
            )
            controls[c.pool] = dict(
                cell=asdict(c.control), settings=c.settings, threshold=threshold, records=records
            )
            control_rows.extend(dict(pool=c.pool, threshold=threshold, **r) for r in records)
        threshold = controls[c.pool]['threshold']
        rows = [dict(r) for r in results[c]]
        stats = summarize(c, rows, threshold)
        if exp == '2':
            eff = effective_single_sersic(bulge_spec(c, c.pa))
            stats.update(re_eff_over_re_disk=eff.re_pixel / RE, n_eff=eff.n)
        if exp == '3':
            stats.update(
                effective_radial_nii_metrics(
                    RadialNIIGradientSpec(c.ratio, c.gradient), Sersic(RE, 1.0, 0.5, c.pa)
                )
            )
        summaries.append(stats)
        raw.extend(dict(**asdict(c), pool=c.pool, threshold=threshold, **r) for r in rows)
    name = FILES[exp]
    data = dict(metadata=meta, calibrations=controls, cells=summaries, trials=raw)
    (out / f'{name}.json').write_text(json.dumps(data, allow_nan=False, separators=(',', ':')))
    flat = []
    for s in summaries:
        row = {k: v for k, v in s.items() if k not in ('rates', 'measures')}
        for group in ('rates', 'measures'):
            for metric, vals in s[group].items():
                row.update({f'{metric}_{k}': v for k, v in vals.items()})
        flat.append(row)
    write_csv(out / f'{name}_cells.csv', flat)
    write_csv(out / f'{name}_trials.csv', raw)
    write_csv(out / f'{name}_calibration.csv', control_rows)

    # A compact selection for the terminal. All estimates and intervals are in the tables.
    headline = []
    for row in summaries:
        baseline = row['section'] == '1A' and row['fraction'] == 0.30 and row['strategy'] in DEEP[:2]
        bulge = row['section'] == '2A' and row['bt'] == 0.60 and row['vmax'] == 200
        balmer = (
            row['section'] == '2B'
            and row['ew'] == 25.0
            and row['absorption'] in (0.0, 6.0)
            and row['vmax'] == 200
        )
        metallicity = row['section'] == '3A' and row['ratio'] == 0.90 and row['vmax'] == 200
        if baseline or bulge or balmer or metallicity:
            metric = 'curve_rms_success' if row['vmax'] else 'fpr'
            headline.append(
                dict(
                    section=row['section'],
                    strategy=row['strategy'],
                    vmax=row['vmax'],
                    metric=metric,
                    k=row['rates'][metric]['k'],
                    n=row['n'],
                    median_dv=row['measures']['v2re_error_km_s']['median'],
                    median_line_fraction=row['measures']['line_amplitude']['median'],
                    absorption=row['absorption'],
                    median_nii_to_ha=row['measures']['nii_to_ha_fit']['median'],
                )
            )
    print(json.dumps({name: headline}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--exp', choices=('all', *FILES), default='all')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    out = args.output_dir or (OUT / 'quick' if args.quick else OUT)
    out.mkdir(parents=True, exist_ok=True)
    nnull, nreal = (2, 1) if args.quick else (100, 30)
    meta = metadata(args.quick, nnull, nreal)
    design = [c for c in cells() if args.exp == 'all' or c.section.startswith(args.exp)]
    controls = list(dict.fromkeys(c.control for c in design))
    all_cells = controls + design
    print(f'{len(design)} cells × {nreal}, {len(controls)} pools × {nnull}; {out}', flush=True)
    # Checkpoint completed batches. Content fingerprint separates changed simulation code.
    digest = hashlib.blake2b(digest_size=12)
    for p in sorted(
        [
            Path(__file__),
            *ROOT.glob('scripts/run_v[345]*.py'),
            ROOT / 'scripts/run_kinematics_potential_sweep.py',
            *ROOT.glob('src/cess/slitless2d/*.py'),
        ]
    ):
        digest.update(p.read_bytes())
    digest.update(json.dumps(meta, sort_keys=True).encode())
    directory = out / '.batches' / digest.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    results = {c: [] for c in all_cells}
    jobs = {}
    timer = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for c in all_cells:
            n = nnull if c.section == 'control' else nreal
            cell_id = hashlib.blake2b(json.dumps(asdict(c)).encode(), digest_size=12).hexdigest()
            for start in range(0, n, 5):
                path = directory / f'{cell_id}_{start}.json'
                stop = min(start + 5, n)
                if path.exists():
                    batch = json.loads(path.read_text())
                    if [r['trial'] for r in batch] != list(range(start, stop)):
                        raise ValueError(f'Incomplete checkpoint {path}')
                    results[c].extend(batch)
                else:
                    jobs[executor.submit(fit_trials, c, start, stop)] = (c, path)
        for i, future in enumerate(as_completed(jobs), 1):
            c, path = jobs[future]
            batch = future.result()
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(batch, allow_nan=False))
            tmp.replace(path)
            results[c].extend(batch)
            if i % 25 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} batches, {monotonic()-timer:.0f} s', flush=True)
    for c, rows in results.items():
        rows.sort(key=lambda r: r['trial'])
        assert [r['trial'] for r in rows] == list(range(nnull if c.section == 'control' else nreal))
    for exp in FILES:
        subset = [c for c in design if c.section.startswith(exp)]
        if subset:
            export(exp, subset, results, out, meta)


if __name__ == '__main__':
    main()
