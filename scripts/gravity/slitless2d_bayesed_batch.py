#!/usr/bin/env python3
"""Render original BayeSED catalogues one file at a time on a Gravity node."""
from __future__ import annotations

import os
for _variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                  'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
import csv
from dataclasses import asdict
import fcntl
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import tempfile

import h5py
import numpy as np

from cess.io.parameters import read_parameter_table
from cess.slitless2d import (
    CSSTDetectorEffects, CSSTFieldDistortion, CSST_SPECTROSCOPIC_CHIPS, Component, FocalPlanePointingSpec,
    Sampling, Sersic, Spectrum, compare_2d_extraction_to_cess1d, component_bounds,
    extract_1d_spectrum, get_csst_preset, load_chip_geometry, measure_0th_order_snr,
    project_sky_to_12chips, render_ccd_field, write_ccd_field_fits,
)
from cess.slitless2d.bayesed import InvalidSourceRow, load_bayesed_source
from cess.slitless2d.catalog_link import link_product
from cess.slitless2d.ccd_field import _ideal_pixel_positions
from cess.slitless2d.crowding import _render_order_cutout, _source_sides
from cess.slitless2d.extraction import _as_json
from cess.slitless2d.observation import Galaxy, make_tan_wcs
from cess.slitless2d.presets import DEFAULT_CHIP_BY_BAND, _simulation_window
from cess.slitless2d.psf2d import CHIP_CONF_PAIR

DEFAULT_GRAVITY_BAYESED_DIR = "/home/cossim/CSSTMOCK/slitless/wenrun/CSST_mock_spec_phot_sedlib"
SAMPLING = Sampling(radial_order=32, azimuthal_order=64, cutoff_re=6., max_wave_step_A=25.)
STAMP_XY = (6450., 4616.)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bayesed-input', type=Path, default=Path(DEFAULT_GRAVITY_BAYESED_DIR))
    p.add_argument('--cess-product', type=Path)
    p.add_argument('--compare-cess1d', action='store_true', help='Run the paired stamp parity comparison')
    p.add_argument('--sed-dataset')
    p.add_argument('--mode', choices=('stamps', 'pointing'), default='stamps')
    p.add_argument('--bands', nargs='+', default=['GI'])
    p.add_argument('--orders', nargs='+', default=['0,1,2,3'])
    p.add_argument('--chips', nargs='+', help='Physical chip IDs, comma- or space-separated')
    p.add_argument('--all-12-chips', action='store_true')
    p.add_argument('--subarray', type=int, nargs=2, metavar=('NY', 'NX'),
                   help='Centered detector window, in pixels')
    p.add_argument('--pointing', type=float, nargs=2, metavar=('RA_DEG', 'DEC_DEG'),
                   help='Optical axis. Default centers the first source on the first selected CCD.')
    p.add_argument('--roll-deg', type=float, default=0.)
    p.add_argument('--dense-n-sources', type=int, help='Use synthetic positions if fewer than N sky sources lie in a chip window')
    p.add_argument('--row-start', type=int, default=0)
    p.add_argument('--row-stop', type=int, help='Exclusive original row index')
    p.add_argument('--max-sources', type=int, help='Limit selected original rows per file')
    p.add_argument('--default-re-pix', type=float, default=3., help='Circularized half-light radius')
    p.add_argument('--default-n', type=float, default=1.)
    p.add_argument('--default-pa', type=float, default=0.)
    p.add_argument('--default-q', type=float, default=.7)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--save-fits', action='store_true')
    p.add_argument('--seed', type=int, default=20261202)
    p.add_argument('--workers', type=int, default=4, help='CCD rendering processes per pointing')
    p.add_argument('--n-exposures', type=int, default=4)
    p.add_argument('--exposure-time-s', type=float, default=150.)
    p.add_argument('--preset', choices=('cess_v09', 'csst_msc_v3', 'sls_legacy'), default='csst_msc_v3')
    p.add_argument('--psf-mode', default='csst_optical_2d',
                   choices=('csst_optical_2d', 'csst_spec_optical_2d', 'cess_ree80', 'csst_spec_ree80', 'v1_compat'))
    p.add_argument('--no-distortion', action='store_true')
    p.add_argument('--detector-effects', action='store_true')
    a = p.parse_args()
    def items(values, convert):
        return [convert(v) for s in values for v in re.split(r'[\s,]+', s.strip()) if v]
    try:
        a.bands, a.orders = items(a.bands, str.upper), items(a.orders, int)
        if a.all_12_chips and a.chips:
            p.error('choose --chips or --all-12-chips')
        a.chips = (list(CSST_SPECTROSCOPIC_CHIPS) if a.all_12_chips else
                   items(a.chips, int) if a.chips else [DEFAULT_CHIP_BY_BAND[b] for b in a.bands])
        for values, allowed in ((a.bands, DEFAULT_CHIP_BY_BAND), (a.chips, CHIP_CONF_PAIR), (a.orders, (0,1,2,3))):
            if len(set(values)) != len(values) or not set(values) <= set(allowed):
                p.error(f'invalid or duplicate selection: {values}')
        Sersic(a.default_re_pix, a.default_n, a.default_q, a.default_pa)
    except (KeyError, ValueError) as exc:
        p.error(str(exc))
    if a.output_dir is None and not a.dry_run:
        p.error('--output-dir is required')
    if a.row_start < 0 or (a.row_stop is not None and a.row_stop <= a.row_start):
        p.error('invalid row interval')
    if any(x is not None and x <= 0 for x in (a.workers, a.n_exposures, a.max_sources, a.dense_n_sources)):
        p.error('counts must be positive')
    if not np.isfinite(a.exposure_time_s) or a.exposure_time_s <= 0:
        p.error('exposure duration must be positive and finite')
    if a.subarray and any(x < 1 or x > full for x, full in zip(a.subarray, (9232, 9216))):
        p.error('subarray must fit the physical chip')
    if a.pointing and (not np.isfinite(a.pointing).all() or
                       not 0 <= a.pointing[0] < 360 or not -90 < a.pointing[1] < 90):
        p.error('--pointing requires ICRS RA in [0,360) and Dec in (-90,90)')
    if not np.isfinite(a.roll_deg):
        p.error('--roll-deg must be finite')
    if a.detector_effects and a.mode != 'pointing':
        p.error('--detector-effects requires pointing mode')
    if a.compare_cess1d and (not a.cess_product or a.mode != 'stamps'):
        p.error('--compare-cess1d requires --mode stamps and --cess-product')
    return a


def seed_for(seed, *identity):
    payload = json.dumps([seed, *identity], ensure_ascii=True).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), 'little')


@lru_cache(maxsize=4)
def inputs(path):
    path = path.expanduser().resolve(strict=True)
    files = sorted(p for p in (path.iterdir() if path.is_dir() else [path])
                   if p.is_file() and p.suffix.lower() in ('.h5', '.hdf5'))
    if not files:
        raise ValueError(f'no HDF5 inputs at {path}')
    return files


def pair_for(raw, product):
    if product is None:
        return None
    if product.is_file():
        return product.resolve()
    candidates = [p for p in inputs(product) if p.stem == raw.stem or
                  p.stem.startswith('CSST_grism_' + raw.stem)]
    if len(candidates) != 1:
        raise ValueError(f'{raw.name}: expected one matching CESS product, found {candidates}')
    return candidates[0]


def instrument_options(a):
    return dict(preset=a.preset, psf_mode=a.psf_mode, apply_field_distortion=not a.no_distortion,
                n_exposures=a.n_exposures, exposure_time_s=a.exposure_time_s)


def signature(path):
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def rows_for(n, a):
    stop = min(n, a.row_stop if a.row_stop is not None else n)
    if a.max_sources:
        stop = min(stop, a.row_start + a.max_sources)
    return range(a.row_start, stop)


def metadata(raw, product, a):
    """Only catalogue columns are materialized. Raw spectra stay on disk until selected."""
    with h5py.File(raw, 'r') as h:
        n = len(h['ID'])
        # The raw adapter checks that parameters is explicitly source by field.
        wanted = {'ra', 'dec', 'n', 're', 'pa', 'baratio'}
        names = [v.decode('utf-8') if isinstance(v, (bytes, np.bytes_)) else str(v)
                 for v in h['parameters_name'][:]]
        columns = {name.lower(): h['parameters'][:, j] for j, name in enumerate(names)
                   if name.lower() in wanted}
        cat = h.get('catalog', h)
        if 'parameters_desi' in cat:
            table = read_parameter_table(cat['parameters_desi'], n_sources=n)
            columns.update({k.lower(): table[k] for k in table.names})
        for key in ('n', 'Re', 'PA', 'baratio', 'RA', 'Dec'):
            if key in cat:
                if cat[key].shape != (n,):
                    raise ValueError(f'{key} must be aligned with ID')
                columns[key.lower()] = cat[key][:]
    rows = rows_for(n, a)
    pair_rows, skipped = {}, []
    link = None
    if product is not None:
        link = link_product(raw, product)
        pair_rows = {int(r): i for i, r in enumerate(link.source_rows)}
        with h5py.File(product, 'r') as h:
            cat = h.get('catalog', h)
            pairs = read_parameter_table(cat['parameters_desi'], ids=cat['ID'],
                                         required=('n', 'Re', 'PA', 'baratio'))
    result = []
    for r in rows:
        i = pair_rows.get(r)
        if product and (i is None or link.data_mask[i] == 2):
            skipped.append(dict(row=r, reason='absent from paired product' if i is None else 'product data_mask=2'))
            continue
        def value(key, default):
            if product is not None:
                if key in pairs:
                    return float(pairs[key][i])
            col = columns.get(key.lower())
            return float(col[r]) if col is not None else default

        q = value('baratio', a.default_q)
        radius = value('Re', a.default_re_pix)
        try:
            if not 0 < q <= 1:
                raise ValueError('baratio must be in (0, 1]')
            morph = Sersic(radius / np.sqrt(q), value('n', a.default_n), q, value('PA', a.default_pa))
        except ValueError as exc:
            skipped.append(dict(row=r, reason=f'invalid morphology: {exc}'))
            continue
        defaults = [key for key in ('Re', 'n', 'PA', 'baratio')
                    if product is None and key.lower() not in columns]
        result.append(dict(row=r, product_row=i, ra_deg=value('RA', np.nan), dec_deg=value('Dec', np.nan),
                           re_pix=morph.re_pixel, sersic_n=morph.n, axis_ratio=q, pa_deg=morph.pa_deg,
                           morphology_source='cess_product' if product else 'bayesed',
                           morphology_default_fields=','.join(defaults)))
    return result, skipped, link


def galaxy(raw, record, xy, a, coverage):
    src = load_bayesed_source(raw, source_row=record['row'], sed_dataset=a.sed_dataset,
                              required_observed_range_aa=coverage)
    m = Sersic(record['re_pix'], record['sersic_n'], record['axis_ratio'], record['pa_deg'])
    spectrum = Spectrum(src.wavelength_observed_aa, src.fnu_ujy, src.provenance)
    # Row prefix retains duplicate IDs. Hex retains arbitrary byte IDs in FITS ASCII.
    ident = src.source_id.hex() if isinstance(src.source_id, bytes) else str(src.source_id)
    gid = f"row{record['row']}_{ident}"
    meta = dict(record, source_id=gid, redshift=src.redshift, raw_id=src.provenance['source_id'],
                sed_dataset=src.provenance['arrays']['fnu']['dataset_path'],
                selected_content_sha256=src.provenance['selected_content_sha256'])
    return Galaxy(gid, tuple(map(float, xy)), (Component(m, spectrum),)), meta


def write_json(path, obj):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(_as_json(obj), f, allow_nan=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


SNR_FIELDS = ('row', 'product_row', 'source_id', 'band', 'chip', 'side', 'seed', 're_pix',
              'sersic_n', 'axis_ratio', 'pa_deg', 'sed_dataset', 'selected_content_sha256',
              'snr0_aperture', 'snr0_optimal', 'snr1_boxcar', 'snr1_optimal')


def write_csv(path, records):
    keys = list(dict.fromkeys([*SNR_FIELDS, *(k for r in records for k in r if k != 'comparison')]))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(_as_json(records))


def calibrated_patch(scene, view, xy):
    """Return bias/background-subtracted electrons and their variance in a local window."""
    inst = scene['preset']
    data = scene['sci'][view].astype(float)
    var = scene['variance'][view].astype(float)
    detector = scene['summary'].get('detector_effects')
    if detector:
        ay, ax = np.shape(detector['channel_gain'])
        ny, nx = inst.ccd_shape_yx
        ix = np.minimum((xy[0]+np.arange(data.shape[1])) // (nx//ax), ax-1)
        iy = np.minimum((xy[1]+np.arange(data.shape[0])) // (ny//ay), ay-1)
        index = (iy[:, None], ix)
        gain = np.asarray(detector['channel_gain'])[index]
        data = (data - np.asarray(detector['channel_bias_e'])[index]) / gain
        var /= gain**2
    return data - inst.total_background_e, var


def extract(scene, gal, meta, a, *, isolated=False):
    """Use per-source order templates on the actual scene, retaining neighbor shot noise."""
    inst = scene['preset']
    x0, y0 = scene['summary']['origin_xy']
    ny, nx = scene['sci'].shape
    sides = _source_sides(gal, inst, SAMPLING, None)
    radius = max(3.5, 2.5*meta['re_pix'])
    for side in sides:
        row = dict(meta, band=inst.band, chip=inst.chip_id, side=side, seed=scene['summary']['seed'])
        row['raw_id'] = json.dumps(meta['raw_id'], ensure_ascii=True, sort_keys=True)
        for order in inst.make_order_factory(orders=tuple(n for n in a.orders if n in (0,1)),
                                              side=side)(gal.source_xy):
            comp = gal.components[0]
            xa, ya, xb, yb = component_bounds(comp, order.response, order.optics, order.geometry,
                                               gal.source_xy, SAMPLING, field_distortion=inst.field_distortion,
                                               order_num=order.order)
            xa, ya, xb, yb = max(x0,xa), max(y0,ya), min(x0+nx,xb), min(y0+ny,yb)
            row[f'order{order.order}_on_detector'] = False
            if xa >= xb or ya >= yb:
                continue
            view = np.s_[ya-y0:yb-y0, xa-x0:xb-x0]
            xy = (xa, ya)
            own = (scene['order_images'][order.order][view] if isolated and len(sides) == 1 else
                   _render_order_cutout(gal, gal.components, order, inst, SAMPLING, xy,
                                        (yb-ya, xb-xa), side if len(sides) == 2 else None))
            if not own.any():
                continue
            row[f'order{order.order}_on_detector'] = True
            data, var = calibrated_patch(scene, view, xy)
            common = dict(origin_xy=xy, source_xy=gal.source_xy, area_cm2=inst.area_cm2,
                          total_time_s=inst.total_exposure_s, source_2d=own,
                          contamination_2d=scene['source'][view]-own,
                          dq_mask=None if scene['dq'] is None else scene['dq'][view])
            if order.order == 1:
                for method in ('boxcar', 'optimal'):
                    res = extract_1d_spectrum(data, var, order=order, method=method, half_width_pix=radius,
                                              spatial_profile_2d=own, **common)
                    row['snr1_'+method] = res['mean_snr']
                    row['snr1_'+method+'_expected'] = res['mean_expected_snr']
                    row['n_bins_'+method] = int(res['valid_mask'].sum())
            else:
                for method in ('aperture', 'optimal'):
                    res = measure_0th_order_snr(data, var, order0=order, method=method,
                                                aperture_radius_pix=radius, elliptical_params=(1.,0.), **common)
                    row['snr0_'+method] = res['snr']
                    row['snr0_'+method+'_expected'] = res['expected_snr']
        yield row


def render(raw, a, inst, galaxies, meta, shape, origin, seed, wcs=None):
    result = render_ccd_field(galaxies, meta_rows=meta, band=inst.band, chip_id=inst.chip_id,
                              orders=a.orders, ccd_shape_yx=shape, origin_xy=origin, seed=seed,
                              sampling=SAMPLING, wcs=wcs, n_workers=a.workers,
                              detector_effects=CSSTDetectorEffects() if a.detector_effects else None,
                              **instrument_options(a))
    result['summary'].update(raw_input=signature(raw), sources=_as_json(meta),
                             sampling=asdict(SAMPLING), n_exposures=a.n_exposures,
                             exposure_time_s=a.exposure_time_s)
    return result


def coverage(orders):
    return min(o.response.wave_A[0] for o in orders), max(o.response.wave_A[-1] for o in orders)


def stamps(raw, product, records, skipped, directory, a, link):
    measurements = []
    for band in a.bands:
        inst = get_csst_preset(band, **instrument_options(a))
        orders = inst.make_order_factory(orders=tuple(a.orders), side='right')(STAMP_XY)
        for record in records:
            try:
                gal, meta = galaxy(raw, record, STAMP_XY, a, coverage(orders))
            except InvalidSourceRow as exc:
                skipped.append(dict(row=record['row'], band=band, reason=str(exc)))
                continue
            seed = seed_for(a.seed, raw.name, record['row'], band, 'stamp')
            origin, shape = _simulation_window(gal.components, orders, STAMP_XY, SAMPLING, inst.field_distortion, (2,2))
            result = render(raw, a, inst, [gal], [meta], shape, origin, seed)
            rows = list(extract(result, gal, meta, a, isolated=True))
            if a.compare_cess1d:
                rows[0]['comparison'] = compare_2d_extraction_to_cess1d(
                    product, record['product_row'], band=band, input_path=raw, sed_dataset=a.sed_dataset,
                    source_xy=STAMP_XY, seed=seed, linked_rows=link, **instrument_options(a))
            measurements.extend(rows)
            if a.save_fits:
                write_ccd_field_fits(directory / f"row{record['row']}_{band}.fits", result)
            del result
    write_csv(directory / 'snr.csv', measurements)
    write_json(directory / 'snr.json', dict(raw_input=str(raw), measurements=measurements, skipped=skipped))


def optical_axis(records, a):
    if a.pointing:
        return FocalPlanePointingSpec(*a.pointing, a.roll_deg)
    # Invert the TAN position of this CCD center by updating the optical axis.
    if not records:
        raise ValueError('empty catalogue selection requires an explicit --pointing')
    center = next((r for r in records if np.isfinite(r['ra_deg']) and 0 <= r['ra_deg'] <= 360
                   and -90 < r['dec_deg'] < 90), None)
    if center is None:
        raise ValueError('supply --pointing when there is no usable sky center')
    ra, dec = center['ra_deg'] % 360, center['dec_deg']
    geom = load_chip_geometry(a.chips[0])
    cx, cy = geom.npix_x/2, geom.npix_y/2
    if not a.no_distortion:
        cx, cy = _ideal_pixel_positions(CSSTFieldDistortion(geom.chip_id), cx, cy)
    fp_center = geom.local_to_fp(cx, cy)
    axis = FocalPlanePointingSpec(ra, dec, a.roll_deg)
    for _ in range(12):
        wcs = make_tan_wcs(**asdict(axis), reference_pixel_xy=(0,0))
        x, y = wcs.pixel_to_world_values(*fp_center)
        dra, ddec = (ra-x+180) % 360-180, dec-y
        if max(abs(dra), abs(ddec)) < 1e-10:
            return axis
        axis = FocalPlanePointingSpec((axis.ra_deg+dra) % 360, axis.dec_deg+ddec, a.roll_deg)
    raise ValueError('could not center the CCD; supply the optical axis with --pointing')


def pointing(raw, records, skipped, directory, a):
    axis = optical_axis(records, a)
    projections = project_sky_to_12chips([r['ra_deg'] for r in records], [r['dec_deg'] for r in records],
                                         pointing=axis, chip_ids=a.chips, apply_field_distortion=not a.no_distortion)
    summaries = []
    for chip, proj in projections.items():
        inst = get_csst_preset(proj['band'], chip_id=chip, **instrument_options(a))
        ny, nx = a.subarray or inst.ccd_shape_yx
        y0, x0 = (np.asarray(inst.ccd_shape_yx) - (ny,nx)) // 2
        origin = (int(x0), int(y0))
        seed = seed_for(a.seed, raw.name, chip, 'noise')
        in_window = ((x0-.5 <= proj['x_pix']) & (proj['x_pix'] < x0+nx-.5) &
                     (y0-.5 <= proj['y_pix']) & (proj['y_pix'] < y0+ny-.5))
        n_in_window = int(in_window.sum())
        dense = a.dense_n_sources is not None and n_in_window < a.dense_n_sources
        if dense:
            placed = []
            for i, rec in enumerate(records[:a.dense_n_sources]):
                rng = np.random.default_rng(seed_for(a.seed, raw.name, chip, rec['row'], 'placement'))
                placed.append((i, *(rng.uniform((x0,y0), (x0+nx,y0+ny)))))
        else:
            placed = zip(proj['indices'], proj['x_pix'], proj['y_pix'])
        # Both grating halves use their own response tables.
        support = coverage([order for side in ('left', 'right')
                            for order in inst.make_order_factory(orders=tuple(a.orders), side=side)(STAMP_XY)])
        galaxies, meta = [], []
        for i, x, y in placed:
            try:
                gal, item = galaxy(raw, records[i], (x,y), a, support)
            except InvalidSourceRow as exc:
                skipped.append(dict(row=records[i]['row'], chip=chip, reason=str(exc)))
                continue
            galaxies.append(gal)
            meta.append(item)
        result = render(raw, a, inst, galaxies, meta, (ny,nx), origin, seed, wcs=proj['wcs'])
        result['summary'].update(pointing=asdict(axis), placement='synthetic' if dense else 'sky',
                                 catalog_radec='original input sky positions')
        if result['dq'] is None:
            result['dq'] = np.zeros((ny,nx), np.uint16)
        stem = f'chip{chip:02}_{inst.band}'
        write_ccd_field_fits(directory / (stem+'.fits'), result)
        rows = [row for g, m in zip(galaxies,meta) for row in extract(result, g, m, a)]
        write_csv(directory / (stem+'_snr.csv'), rows)
        summaries.append(dict(chip=chip, band=inst.band, seed=seed, fits=stem+'.fits', csv=stem+'_snr.csv',
                              dense_fallback=dense, n_projected_in_window=n_in_window,
                              n_input=len(galaxies), n_rendered=result['summary']['n_rendered_sources']))
        del result
    write_json(directory/'pointing_manifest.json', dict(pointing=asdict(axis), chips=summaries, skipped=skipped))


def plan(a):
    jobs = []
    for raw in inputs(a.bayesed_input):
        product = pair_for(raw, a.cess_product)
        if product is not None:
            with h5py.File(product, 'r') as paired:
                catalog = paired.get('catalog', paired)
                if 'parameters_desi' not in catalog or 'ID' not in catalog:
                    raise ValueError(f'{product} lacks CESS catalogue IDs or morphology')
        with h5py.File(raw, 'r') as h:
            rows = rows_for(len(h['ID']), a)
            if 'best_fit' not in h or not isinstance(h['best_fit'], h5py.Group):
                raise ValueError(f'{raw} lacks original BayeSED best_fit group')
            candidates = sorted(name for name in h['best_fit'] if name.startswith('spec_'))
        dataset_path = None
        for probe_row in rows:
            try:
                first = load_bayesed_source(raw, source_row=probe_row, sed_dataset=a.sed_dataset)
                dataset_path = first.provenance['arrays']['fnu']['dataset_path']
                break
            except InvalidSourceRow:
                continue
        if dataset_path is None:
            if a.sed_dataset is not None:
                dataset_path = '/' + str(a.sed_dataset).strip('/')
            elif len(candidates) == 1:
                dataset_path = '/best_fit/' + candidates[0]
            else:
                raise ValueError(f'{raw}: explicit --sed-dataset required; candidates={candidates!r}')
        jobs.append(dict(raw=signature(raw), product=signature(product) if product else None,
                         row_start=rows.start, row_stop=rows.stop, n_selected=len(rows),
                         dataset=dataset_path))
    config = {k: v for k,v in vars(a).items() if k not in (
        'bayesed_input', 'cess_product', 'dry_run', 'resume', 'overwrite', 'manifest', 'output_dir')}
    config['output_dir'] = str(a.output_dir.resolve()) if a.output_dir else None
    return dict(schema=1, config=config, files=jobs)


def estimates(run, a):
    n = sum(j['n_selected'] for j in run['files'])
    if a.mode == 'pointing':
        pixels = int(np.prod(a.subarray or (9232,9216)))
        scenes = len(run['files'])*len(a.chips)
        # Float32 source, science, variance, expectation and order planes plus overlap/DQ.
        plane_bytes = pixels*(4*(4+len(a.orders))+4)
    else:
        scenes = n*len(a.bands)
        pixels = 128*4096  # nominal compact continuum stamp
        plane_bytes = pixels*(4*(4+len(a.orders))+4)
    return dict(scenes=scenes, approximate_plane_mib=round(plane_bytes/2**20, 2),
                approximate_seconds=round(scenes*pixels/8e6 + n*len(a.orders)*
                                          (len(a.bands) if a.mode == 'stamps' else len(a.chips))*.4, 2),
                basis='Planning heuristic: 8 Mpixel/s detector I/O and 0.4 s/order/source. '
                      'Stamp estimate assumes 128x4096 pixels. Plane memory excludes workers and FFT scratch.')


def execute(a, run, manifest):
    if manifest.exists() and a.resume:
        state = json.loads(manifest.read_text())
        if state['plan'] != run:
            raise ValueError('resume plan differs from the manifest')
    else:
        if manifest.exists() and not a.overwrite:
            raise FileExistsError(manifest)
        state = dict(plan=run, files={})
    for job in run['files']:
        raw = Path(job['raw']['path'])
        product = Path(job['product']['path']) if job['product'] else None
        directory = a.output_dir / (raw.name+'.'+a.mode)
        prior = state['files'].get(str(raw), {})
        if a.resume and prior.get('status') == 'complete':
            if all((directory/name).is_file() and (directory/name).stat().st_size == size
                   for name, size in prior['products'].items()):
                print(json.dumps(dict(skipped_completed=str(raw))), flush=True)
                continue
        if directory.exists() and not (a.overwrite or (a.resume and prior)):
            raise FileExistsError(directory)
        directory.mkdir(exist_ok=True)
        state['files'][str(raw)] = dict(status='running')
        write_json(manifest, state)
        with tempfile.TemporaryDirectory(dir=directory) as stage:
            stage = Path(stage)
            records, skipped, link = metadata(raw, product, a)
            if a.mode == 'stamps':
                stamps(raw, product, records, skipped, stage, a, link)
            else:
                pointing(raw, records, skipped, stage, a)
            if signature(raw) != job['raw'] or (product and signature(product) != job['product']):
                raise ValueError('input changed during batch run')
            products = {}
            for f in sorted(stage.iterdir()):
                products[f.name] = f.stat().st_size
                f.replace(directory/f.name)
        state['files'][str(raw)] = dict(status='complete', directory=str(directory), products=products)
        write_json(manifest, state)
        print(json.dumps(dict(completed=str(raw), products=len(products))), flush=True)


def main():
    a = parse_args()
    run = plan(a)
    print(json.dumps(dict(plan=run, estimate=estimates(run, a))), flush=True)
    if a.dry_run:
        return
    a.output_dir = a.output_dir.resolve()
    manifest = (a.manifest or a.output_dir/'manifest.json').resolve()
    if manifest.suffix.lower() != '.json' or any(
            manifest.is_relative_to(a.output_dir/(Path(j['raw']['path']).name+'.'+a.mode)) for j in run['files']):
        raise ValueError('use a separate JSON file for the batch manifest')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with (a.output_dir/'.batch.lock').open('a') as lock, Path(str(manifest)+'.lock').open('a') as manifest_lock:
        for f in (lock, manifest_lock):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(a, run, manifest)


if __name__ == '__main__':
    main()
