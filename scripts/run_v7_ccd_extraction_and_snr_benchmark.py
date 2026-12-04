#!/usr/bin/env python3
"""Wave D3 benchmarks. Run from the repository with its src directory on PYTHONPATH."""
from __future__ import annotations

import os

for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import h5py
import numpy as np

from cess.slitless2d import (
    CSSTDetectorEffects,
    CSST_SPECTROSCOPIC_CHIPS,
    DQ_BAD_COLUMN,
    DQ_BAD_PIXEL,
    DQ_COSMIC_RAY,
    DQ_SATURATED,
    FocalPlanePointingSpec,
    PointingSpec,
    build_dense_pointing_catalog_from_cess,
    compare_2d_extraction_to_cess1d,
    component_bounds,
    extract_1d_spectrum,
    load_chip_geometry,
    measure_0th_order_snr,
    render_ccd_field,
    simulate_12chip_pointing,
)
from cess.slitless2d.ccd_field import _render_sources, _render_context
from cess.slitless2d.extraction import _as_json
from cess.slitless2d.presets import load_cess_1d_source
from cess.photometry.measurement import _integrals, _abmag, UJY_CGS
from gravity.slitless2d_bayesed_batch import calibrated_patch, SAMPLING

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v7_ccd_extraction_snr'
CAT = Path(
    '/Users/rain/emulator/CESS_output_all/CSST_grism_seedcat2_0420_1058_MzLS_'
    '0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10_23492.hdf5'
)
BANDS = ('GU', 'GV', 'GI')
PRESETS = (('cess_v09', 'cess_ree80', False), ('csst_msc_v3', 'csst_optical_2d', True))
BINS = (17.0, 18.5, 19.5, 20.3, 21.0)
SEED = 20261202
OPTICS = dict(
    preset='csst_msc_v3',
    psf_mode='csst_optical_2d',
    apply_field_distortion=True,
    orders=(0, 1, 2, 3),
    n_exposures=4,
)
STRATEGIES = ('raw_boxcar', 'dq_boxcar', 'decontam_boxcar', 'decontam_horne_optimal')
TIERS = ('clean', 'moderate', 'heavy')
UPGRADE = (
    'snr1_optimal_expected_mean',
    'snr1_boxcar_expected_mean',
    'snr0_kron_expected',
    'snr0_optimal_expected',
)


def save_json(path, data):
    path.write_text(json.dumps(_as_json(data), indent=2, allow_nan=False) + '\n')


def save_csv(path, rows):
    rows = _as_json(rows)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )


def stats(values):
    a = np.asarray(list(values), float)
    a = a[np.isfinite(a)]
    q = np.percentile(a, (25, 50, 75)) if a.size else [None] * 3
    return dict(n=len(a), q25=q[0], median=q[1], q75=q[2])


def dense(args, n, shape, seam, seed):
    origin = (0, (9232 - shape[0]) // 2)
    galaxies, meta, wcs = build_dense_pointing_catalog_from_cess(
        args.catalog,
        pointing=PointingSpec(150.0, 2.0),
        n_sources=n,
        subarray_origin_xy=origin,
        subarray_shape_yx=shape,
        band='GI',
        mag_range=(17.0, 21.0),
        inflow_margin_x=1300.0,
        include_split_seam_sources=seam,
        seed=seed,
    )
    return (
        galaxies,
        dict(
            meta_rows=meta,
            wcs=wcs,
            origin_xy=origin,
            ccd_shape_yx=shape,
            band='GI',
            chip_id=1,
            seed=seed,
            dtype=np.float32,
            **OPTICS,
        ),
    )


def template_stamps(scene, gal, orders):
    s = scene['summary']
    _, stamps = next(
        _render_sources(
            [gal],
            _render_context(scene['preset'], orders, 'paired'),
            orders_tuple=orders,
            shape=s['shape_yx'],
            origin_xy=s['origin_xy'],
            sampling=SAMPLING,
            handle_split_seam=True,
            track_contamination=False,
            overlap_threshold_e=1.0,
            dtype=np.float32,
        )
    )
    return stamps


def previews(scene, galaxy, path):
    s = scene['summary']
    ny, nx = s['shape_yx']
    ox, oy = s['origin_xy']
    x = round(s['split_x']) - ox - 600
    y = int(np.clip(round(galaxy.source_xy[1]) - oy - 256, 0, ny - 512))
    crop = np.s_[y : y + 512, x : x + 1200]

    def bin8(a):
        return a.reshape(ny // 8, 8, nx // 8, 8).mean(axis=(1, 3), dtype=np.float32)

    # Subtracting the constant background commutes with block averaging.
    sci = scene['sci']
    bkg = np.float32(s['background_e_per_pixel'])
    # Profiles locate all split-source orders, including light outside the 1200-pixel crop.
    profiles = np.zeros((4, nx), np.float64)
    for order, (xa, _, xb, _, stamp) in template_stamps(scene, galaxy, OPTICS['orders']).items():
        profiles[order, xa:xb] = stamp.sum(axis=0, dtype=float)
    np.savez_compressed(
        path,
        full_binned_sci=bin8(sci) - bkg,
        full_binned_source=bin8(scene['source']),
        seam_zoom_sci=sci[crop] - bkg,
        seam_zoom_dq=scene['dq'][crop],
        seam_zoom_origin_xy=[ox + x, oy + y],
        seam_order_profiles_e=profiles,
    )


def experiment_one(args):
    strip = (256 if args.quick else 2048, 9216)
    galaxies, options = dense(args, 12 if args.quick else 120, strip, 4, SEED)
    scaling = []
    for workers in (1, 2) if args.quick else (1, 2, 4, 8):
        res = render_ccd_field(galaxies, **options, n_workers=workers)
        if workers == 1:
            reference = res['source']
        diff = max(
            np.max(np.abs(res['source'][i : i + 128] - reference[i : i + 128])) for i in range(0, strip[0], 128)
        )
        seconds = res['summary']['render_seconds']
        speed = (scaling[0]['render_seconds'] if scaling else seconds) / seconds
        scaling.append(
            dict(
                n_workers=workers,
                render_seconds=seconds,
                speedup=speed,
                parallel_efficiency=speed / workers,
                max_abs_diff_vs_serial=diff,
            )
        )
        del res
        print(f'Scaling {workers} workers {seconds:.2f} s', flush=True)
    del reference
    shape = (768 if args.quick else 9232, 9216)
    galaxies, options = dense(args, 20 if args.quick else 300, shape, 6, SEED + 1)
    res = render_ccd_field(galaxies, **options, n_workers=args.workers, detector_effects=CSSTDetectorEffects())
    summary = res['summary']
    sources = res['sources']
    keys = ('contam_from_order0_e', 'contam_from_other_order1_e', 'contam_from_higher_orders_e')
    totals = {k: sum(r.get(k, 0.0) for r in sources) for k in keys}
    shares = {k: v / sum(totals.values()) if sum(totals.values()) else None for k, v in totals.items()}
    seam = max((i for i in range(6)), key=lambda i: sources[i]['captured_by_order']['1'])
    previews(res, galaxies[seam], args.out / 'full_ccd_previews.npz')
    print(f"Full scene {summary['render_seconds']:.2f} s", flush=True)
    del res
    chips = []
    pointing = FocalPlanePointingSpec(150.0, 2.0, 0.0)
    for chip in CSST_SPECTROSCOPIC_CHIPS:
        fp = simulate_12chip_pointing(
            args.catalog,
            pointing=pointing,
            chip_ids=[chip],
            subarray_shape_yx=(256, 1024) if args.quick else (1024, 2048),
            subarray_origin_xy=(3100, 4100),
            dense_fallback_n_sources=4 if args.quick else 36,
            write_fits=False,
            seed=SEED,
            n_workers=1 if args.quick else min(4, args.workers),
            **OPTICS,
        )
        result = fp['chips'][chip]
        geom = load_chip_geometry(chip)
        chips.append(
            dict(
                **result['summary'],
                x_cen_mm=geom.x_cen_mm,
                y_cen_mm=geom.y_cen_mm,
                width_mm=geom.npix_x * geom.pix_size_mm,
                height_mm=geom.npix_y * geom.pix_size_mm,
                rotate_angle_deg=geom.rotate_angle_deg,
                sky_rate_e_s_pix=result['preset'].sky_rate_e_s_pix,
            )
        )
        del fp, result
    data = dict(
        scaling=scaling,
        scaling_shape_yx=strip,
        scaling_sources=12 if args.quick else 120,
        scaling_seed=SEED,
        forced_seam_sources={'scaling': 4, 'full': 6},
        full_mag_z_limits=[17.0, 21.0],
        inflow_margin_x=1300.0,
        sampling=asdict(SAMPLING),
        focal_subarray_origin_xy=[3100, 4100],
        dense_fallback_n_sources=4 if args.quick else 36,
        contamination_share_definition='summed electrons over individual +1 target footprints (own >= 1 e/pixel); overlapping footprints may count the same detector pixel twice',
        full_ccd=summary,
        full_sources=sources,
        contamination_e=totals,
        contamination_shares=shares,
        seam_source=sources[seam]['source_id'],
        pointing=asdict(pointing),
        chips=chips,
    )
    save_json(args.out / 'full_ccd_and_12chip.json', data)
    for name, rows in [('parallel_scaling', scaling), ('full_ccd_sources', sources), ('focal_plane', chips)]:
        save_csv(args.out / (name + '.csv'), rows)
    return dict(
        shape_yx=shape,
        seconds=summary['render_seconds'],
        rendered=summary['n_rendered_sources'],
        inflow=summary['n_off_detector_inflow'],
        seam=summary['n_split_seam_sources'],
        scaling=scaling,
        chips=len(chips),
        contamination_shares=shares,
        order_electrons=summary['order_electrons'],
        dq_pixel_counts={k: v for k, v in summary['detector_effects'].items() if k.startswith('n_')},
    )


def select_rows(args):
    with h5py.File(args.catalog) as h:
        cat = h['catalog']
        params = cat['parameters_desi']
        col = dict(zip(params.attrs['columns'], params[:].T))
        q = col['baratio']
        re = col['Re'] / np.sqrt(np.where(q > 0, q, np.nan))
        valid = (
            (cat['data_mask'][:] != 2)
            & (q >= 0.25)
            & (q <= 1.0)
            & (col['n'] >= 0.5)
            & (col['n'] <= 5.5)
            & (re >= 1.5)
            & (re <= 25.0)
            & (col['Re'] >= 1.5)
        )
        for key in ('MAG_G', 'MAG_R', 'MAG_Z', 'PA', 'z_best'):
            valid &= np.isfinite(col[key])
        for band in BANDS:
            zero = h['zero_order/' + band]
            valid &= zero['valid'][:].astype(bool) & (zero['expected_snr'][:] > 0)
        rng = np.random.default_rng(SEED)
        selected = []
        for i, (lo, hi) in enumerate(zip(BINS, BINS[1:])):
            mag = col['MAG_Z']
            pool = np.flatnonzero(valid & (mag >= lo) & ((mag <= hi) if i == 3 else (mag < hi)))
            count = 0
            for r in rng.permutation(pool):
                for band in BANDS:
                    spec = h['spectra/' + band]
                    mask = spec['spec_mask'][r].astype(bool)
                    if (
                        not mask.any()
                        or not all(
                            np.isfinite(spec[k][r][mask]).all()
                            for k in ('flux_ujy', 'flux_ujy_model', 'snr', 'ferr')
                        )
                        or not ((spec['ferr'][r][mask] > 0).all() and (spec['flux_ujy'][r][mask] > 0).any())
                    ):
                        break
                else:
                    selected.append(
                        dict(
                            row=int(r),
                            mag_g=col['MAG_G'][r],
                            mag_r=col['MAG_R'][r],
                            mag_z=mag[r],
                            mag_bin=i,
                            re_catalog_pix=col['Re'][r],
                            re_pix=re[r],
                            re_arcsec=0.074 * re[r],
                            sersic_n=col['n'][r],
                            axis_ratio=q[r],
                            pa_deg=col['PA'][r],
                            redshift=col['z_best'][r],
                        )
                    )
                    count += 1
                if count == (1 if args.quick else 12):
                    break
            else:
                raise ValueError(f'Insufficient valid rows in MAG_Z bin {i}')
    return selected


def compare(task):
    path, row, band, (preset, psf, distort), showcase = task
    seed = SEED + 3 * row['row'] + BANDS.index(band)
    res = compare_2d_extraction_to_cess1d(
        path,
        row['row'],
        band=band,
        preset=preset,
        psf_mode=psf,
        apply_field_distortion=distort,
        return_arrays=showcase,
        seed=seed,
    )
    if not res['n_common_bins']:
        raise ValueError(f'Empty wavelength intersection for {task}')
    record = {k: v for k, v in res.items() if isinstance(v, (int, float, str)) or v is None}
    record.update(
        row,
        mag_band=row[dict(GU='mag_g', GV='mag_r', GI='mag_z')[band]],
        spatial_pixels_cess1d=res['reference_extraction']['spatial_pixels'],
        n_pixels_zero_cess1d=res['reference_zero_order']['n_pixels'],
        n_pixels_kron=res['zero_order']['kron_aperture']['n_pixels'],
        n_pixels_optimal=res['zero_order']['optimal']['n_pixels'],
    )
    arrays = None
    if showcase:
        ref = res['reference_spectrum']
        box, opt = (res['spectra'][k] for k in ('boxcar', 'optimal'))
        native = np.asarray(ref['flux_ujy_model'], float) / np.asarray(ref['ferr'], float)
        arrays = dict(
            wave_A=ref['wave'],
            ref_fnu_ujy=ref['flux_ujy'],
            box_fnu_ujy=box['fnu_ujy'],
            opt_fnu_ujy=opt['fnu_ujy'],
            box_expected_snr=box['expected_snr'],
            opt_expected_snr=opt['expected_snr'],
            ref_unresampled_snr=native * np.sqrt(record['wce_variance_factor']),
            common_mask=res['common_mask'],
        )
    return record, arrays


def experiment_two(args):
    rows = select_rows(args)
    showcase = max((r for r in rows if r['mag_bin'] == 0), key=lambda r: r['re_pix'])['row']
    tasks = [
        (args.catalog, r, b, p, b == 'GI' and r['row'] == showcase)
        for r in rows
        for b in BANDS
        for p in PRESETS
    ]
    results, spectra = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record, arrays in pool.map(compare, tasks):
            results.append(record)
            if arrays:
                spectra[record['preset']] = arrays
    summary, upgrade = [], []
    for band in BANDS:
        paired = {}
        for preset, _, _ in PRESETS:
            group = [r for r in results if r['band'] == band and r['preset'] == preset]
            paired[preset] = {r['row']: r for r in group}
            for k in group[0]:
                if k.startswith(('snr', 'order0_', 'order1_')):
                    summary.append(dict(band=band, preset=preset, metric=k, **stats(r[k] for r in group)))
        for k in UPGRADE:
            ratios = [r[k] / paired['cess_v09'][i][k] for i, r in paired['csst_msc_v3'].items()]
            upgrade.append(dict(band=band, metric=k, **stats(ratios)))
    save_json(
        args.out / 'snr_2d_vs_cess1d.json',
        dict(
            mag_z_edges=BINS,
            rows=results,
            showcase_row=showcase,
            showcase=spectra,
            summary=summary,
            upgrade=upgrade,
        ),
    )
    for name, data in [('snr_measurements', results), ('snr_summary', summary), ('upgrade_ratios', upgrade)]:
        save_csv(args.out / (name + '.csv'), data)
    headline = {}
    for band in BANDS:
        headline[band] = {
            r['metric']: r['median']
            for r in summary
            if r['band'] == band
            and (
                (
                    r['preset'] == 'cess_v09'
                    and r['metric']
                    in ('snr1_boxcar_over_cess1d_unresampled', 'snr1_optimal_over_cess1d_unresampled')
                )
                or (
                    r['preset'] == 'csst_msc_v3'
                    and r['metric']
                    in (
                        'snr0_kron_over_cess1d',
                        'snr0_optimal_over_cess1d',
                        'order0_total_counts_closure_ratio',
                    )
                )
            )
        }
    return dict(
        galaxies=len(rows),
        comparisons=len(results),
        showcase_row=showcase,
        band_medians=headline,
        upgrade=upgrade,
    )


def tier(fraction):
    if fraction < 0.05:
        return 'clean'
    return 'moderate' if fraction <= 0.30 else 'heavy'


def eligible(scene, galaxy, rec):
    if (
        not rec['in_ccd_center']
        or rec['crosses_split_seam']
        or not 18 <= rec['mag_z'] <= 20.5
        or rec.get('order1_contam_fraction') is None
    ):
        return False
    inst = scene['preset']
    x, y = scene['summary']['origin_xy']
    ny, nx = scene['sci'].shape
    for order in inst.make_order_factory(orders=(0, 1), side=rec['side'])(galaxy.source_xy):
        a, b, c, d = component_bounds(
            galaxy.components[0],
            order.response,
            order.optics,
            order.geometry,
            galaxy.source_xy,
            SAMPLING,
            field_distortion=inst.field_distortion,
            order_num=order.order,
        )
        if a < x or b < y or c > x + nx or d > y + ny:
            return False
    return True


def crowded_target(scene, galaxy, rec):
    inst = scene['preset']
    offset = scene['summary']['origin_xy']
    spec = galaxy.components[0].spectrum
    orders = inst.make_order_factory(orders=(0, 1), side=rec['side'])(galaxy.source_xy)
    stamps = template_stamps(scene, galaxy, (0, 1))
    base = dict(
        source_id=rec['source_id'],
        row=rec['product_row'],
        mag_z=rec['mag_z'],
        re_pix=rec['re_pix'],
        contam_fraction=rec['order1_contam_fraction'],
        tier=tier(rec['order1_contam_fraction']),
    )
    measurements, photometry = [], []
    spectra = dict(**base, spectra={})
    for order in orders:
        xa, ya, xb, yb, own = stamps[order.order]
        view = np.s_[ya:yb, xa:xb]
        origin = (offset[0] + xa, offset[1] + ya)
        data, var = calibrated_patch(scene, view, origin)
        flags = scene['dq'][view]
        contam = scene['source'][view] - own
        common = dict(
            source_xy=galaxy.source_xy,
            origin_xy=origin,
            area_cm2=inst.area_cm2,
            total_time_s=inst.total_exposure_s,
            source_2d=own,
        )
        if order.order == 0:
            response = order.response
            wave = np.union1d(
                response.wave_A,
                spec.wave_A[(spec.wave_A > response.wave_A[0]) & (spec.wave_A < response.wave_A[-1])],
            )
            norm, signal = _integrals(
                wave,
                np.interp(wave, spec.wave_A, spec.fnu_ujy),
                np.interp(wave, response.wave_A, response.efficiency),
            )
            true_mag = _abmag(signal / norm * UJY_CGS)
            for strategy in ('raw_kron', 'dq_decontam_kron', 'dq_decontam_optimal'):
                masked = strategy != 'raw_kron'
                phot = measure_0th_order_snr(
                    data,
                    var,
                    order0=order,
                    **common,
                    aperture_radius_pix=2.5 * rec['re_pix'],
                    elliptical_params=(1.0, 0.0),
                    method='optimal' if strategy.endswith('optimal') else 'aperture',
                    contamination_2d=contam if masked else None,
                    dq_mask=flags == 0 if masked else None,
                )
                photometry.append(
                    dict(
                        **base,
                        strategy=strategy,
                        true_mag_0th=true_mag,
                        observed_mag_0th=phot['observed_mag'],
                        mag0_abs_err=abs(true_mag - phot['observed_mag']),
                        snr=phot['snr'],
                        n_pixels=phot['n_pixels'],
                    )
                )
            continue
        half = max(4.0, 2.5 * rec['re_pix'])
        for strategy in STRATEGIES:
            ext = extract_1d_spectrum(
                data,
                var,
                order=order,
                half_width_pix=half,
                **common,
                method='optimal' if strategy.endswith('optimal') else 'boxcar',
                spatial_profile_2d=own,
                dq_mask=flags == 0 if strategy != 'raw_boxcar' else None,
                contamination_2d=contam if strategy.startswith('decontam') else None,
            )
            wave = ext['wave_A']
            truth = np.interp(wave, spec.wave_A, spec.fnu_ujy)
            inband = (truth > 0) & (ext['throughput'] >= 0.1 * max(order.response.efficiency))
            use = inband & ext['valid_mask'] & np.isfinite(ext['fnu_ujy'])
            if not use.any():
                raise ValueError(f"No usable bins for {rec['source_id']}")
            ribbon = np.abs(np.arange(own.shape[0])[:, None] - ext['y_trace']) <= half
            ribbon_flags = np.bitwise_or.reduce(np.where(ribbon, flags[:, ext['ix']], 0), axis=0)
            artifact = (ribbon_flags & (DQ_BAD_COLUMN | DQ_BAD_PIXEL | DQ_COSMIC_RAY | DQ_SATURATED)) != 0
            err = ext['fnu_ujy'][use] - truth[use]
            rel = err / truth[use]
            measurements.append(
                dict(
                    **base,
                    strategy=strategy,
                    n_inband=int(inband.sum()),
                    n_valid=int(use.sum()),
                    half_width_pix=half,
                    n_dq_flagged_cols=int((inband & artifact).sum()),
                    median_rel_flux_bias=np.median(rel),
                    median_abs_rel_flux_err=np.median(abs(rel)),
                    rmse_rel_flux_err=np.sqrt(np.mean(rel ** 2)),
                    max_rel_spike=max(abs(rel)),
                    mean_snr=ext['snr'][use].mean(),
                    effective_snr=np.median(truth[use]) / np.sqrt(np.mean(err ** 2)),
                )
            )
            spectra.update(
                wave_A=wave,
                true_fnu_ujy=truth,
                inband=inband,
                ribbon_dq_bits=ribbon_flags,
                dq_flagged_cols=artifact,
                detector_x=ext['ix'] + origin[0],
            )
            spectra['spectra'][strategy] = dict(
                fnu_ujy=ext['fnu_ujy'], valid_mask=use, dq_flagged_cols=artifact
            )
    return measurements, photometry, spectra


def experiment_three(args):
    shape = (768 if args.quick else 2048, 9216)
    galaxies, options = dense(args, 80 if args.quick else 200, shape, 4, SEED + 2)
    # Inject the stored incident spectrum for direct comparison to known input f_nu.
    for i, (gal, meta) in enumerate(zip(galaxies, options['meta_rows'])):
        src = load_cess_1d_source(args.catalog, meta['product_row'], band='GI', use_model_flux=False)
        galaxies[i] = replace(gal, components=(replace(gal.components[0], spectrum=src['spectrum']),))
    effects = CSSTDetectorEffects(cr_rate_per_pix_per_exp=1e-3, cr_coadd_rejection_eff=0.75, n_bad_columns=4)
    scene = render_ccd_field(galaxies, **options, n_workers=args.workers, detector_effects=effects)
    groups = {k: [] for k in TIERS}
    for gal, rec in zip(galaxies, scene['sources'], strict=True):
        if eligible(scene, gal, rec):
            groups[tier(rec['order1_contam_fraction'])].append((gal, rec))
    # Round-robin by tier, retaining catalogue order within each tier.
    targets = [
        (group[i]) for i in range(max(map(len, groups.values()))) for group in groups.values() if i < len(group)
    ][: 12 if args.quick else 45]
    rows, zero, showcase = [], [], None
    best = -np.inf
    for gal, rec in targets:
        first, phot, spec = crowded_target(scene, gal, rec)
        rows.extend(first)
        zero.extend(phot)
        hit = spec['inband'] & ((spec['ribbon_dq_bits'] & (DQ_COSMIC_RAY | DQ_BAD_COLUMN)) != 0)
        if hit.any() and spec['contam_fraction'] >= 0.05:
            raw = spec['spectra']['raw_boxcar']['fnu_ujy'][hit]
            truth = spec['true_fnu_ujy'][hit]
            score = np.nanmax(abs(raw / truth - 1))
            if score > best:
                best, showcase = score, spec
    if showcase is None:
        raise RuntimeError('No target has both >=5% contamination and an in-band CR or bad column')
    summary = []
    for data, metrics in [
        (
            rows,
            (
                'median_rel_flux_bias',
                'median_abs_rel_flux_err',
                'rmse_rel_flux_err',
                'max_rel_spike',
                'effective_snr',
                'mean_snr',
                'n_dq_flagged_cols',
            ),
        ),
        (zero, ('mag0_abs_err', 'snr')),
    ]:
        for cat in TIERS:
            for method in dict.fromkeys(r['strategy'] for r in data):
                group = [r for r in data if r['strategy'] == method and r['tier'] == cat]
                for key in metrics:
                    summary.append(dict(tier=cat, strategy=method, metric=key, **stats(r[key] for r in group)))
    save_json(
        args.out / 'crowded_and_dq_extraction.json',
        dict(
            scene=scene['summary'],
            eligible={k: len(v) for k, v in groups.items()},
            spectra=rows,
            photometry=zero,
            summary=summary,
            showcase=showcase,
            truth_dataset='spectra/GI/flux_ujy',
            throughput_cut=0.1,
            zero_aperture='2.5 x semimajor Re',
            contamination_model='exact noiseless total_source - own order; neighbor Poisson variance retained',
            showcase_selection='largest absolute raw relative error in an in-band CR/bad column, contamination >= 5%',
        ),
    )
    for name, data in [('crowded_spectra', rows), ('crowded_photometry', zero), ('crowded_summary', summary)]:
        save_csv(args.out / (name + '.csv'), data)
    return dict(
        targets=len(targets),
        tiers={k: sum(r['tier'] == k for r in rows if r['strategy'] == STRATEGIES[0]) for k in TIERS},
        showcase=showcase['source_id'],
        raw_flagged_spike=best,
        median_abs_rel_flux_err={
            m: stats(r['median_abs_rel_flux_err'] for r in rows if r['strategy'] == m)['median']
            for m in STRATEGIES
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CAT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    args.out = args.out or (OUT / 'quick' if args.quick else OUT)
    args.catalog = args.catalog.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    report = dict(
        quick=args.quick,
        workers=args.workers,
        seed=SEED,
        catalog=str(args.catalog),
        python=sys.executable,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        invocation=sys.argv,
        sampling=asdict(SAMPLING),
        pixel_scale_arcsec=0.074,
        radius_definition='catalog Re circularized; re_pix and re_arcsec are model semimajor-axis radii',
        mag_band_definition='DESI MAG_G/R/Z proxies for GU/GV/GI',
        full_and_pointing_sed='standalone noiseless CESS flux_ujy_model, zero-padded beyond band',
        parity_sed='incident flux_ujy, common configured support, reference diagonal WCE variance removed',
        crowded_sed='incident flux_ujy, zero-padded beyond band',
    )
    for key, run in [('full_ccd', experiment_one), ('snr', experiment_two), ('crowded', experiment_three)]:
        t = perf_counter()
        report[key] = run(args)
        report[key]['wall_seconds'] = perf_counter() - t
        print(f"{key} complete in {report[key]['wall_seconds']:.2f} s", flush=True)
    report['wall_seconds'] = perf_counter() - start
    save_json(args.out / 'benchmark_summary.json', report)
    print(json.dumps(_as_json(report), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
