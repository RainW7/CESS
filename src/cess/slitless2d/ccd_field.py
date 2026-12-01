"""Single-CCD pointing-driven 2D CSST slitless image generator.

Implements official ``csst-sims/csst_msc_sim`` ``release_v3.0`` dual-grating
inward dispersion on a CSST spectroscopic CCD (default 9216 x 9232 pixels,
pixel scale 0.074"/pix, grating split at ``split_x = 3685``, configurable e.g.
to 4608 for symmetric 50% split):
  - Left grating  (x < split_x):  e.g. CSST_GI2.conf, +1 order disperses -> +x.
  - Right grating (x >= split_x): e.g. CSST_GI1.conf, +1 order disperses -> -x.
  - Extended sources straddling ``split_x`` physically split their source-plane
    samples across the left and right gratings!
  - Sources whose centers fall outside the CCD edge but whose finite spectral
    traces disperse into the CCD (off-detector inflow) are automatically included.

Supports:
  - Multi-order rendering: 0, +1, +2, +3 (and optional -1, -2).
  - Memory-safe float32 full-CCD accumulation (~325 MB per full 9232x9216 image)
    as well as fast cropped subarray rendering.
  - Pixel-level multi-source spectral overlap / contamination tracking
    (``N_OVERLAP`` map and per-source 1st-order contamination fractions).
  - Direct ingestion of CESS 1D HDF5 products (standalone or paired with raw
    BayeSED inputs), plus a realistic density-matched pointing catalog builder.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .distortion import CSSTFieldDistortion
from .models import Spectrum
from .observation import Galaxy, _json_safe, make_tan_wcs
from .orders import DualGratingInwardDispersion
from .presets import DEFAULT_CHIP_BY_BAND, get_csst_preset, load_cess_1d_source
from .source import (
    Component,
    render_static_separable_fft,
    Sampling,
    component_bounds,
    render_component,
    render_component_subset,
    spatial_samples,
)


@dataclass(frozen=True)
class PointingSpec:
    """Sky pointing specification for a single CSST spectroscopic CCD."""
    ra_deg: float
    dec_deg: float
    roll_deg: float = 0.0
    reference_pixel_xy: tuple[float, float] | None = None
    pixel_scale_arcsec: float = 0.074


def build_sky_catalog_from_cess(
    product_path,
    *,
    pointing: PointingSpec,
    band='GI',
    ccd_shape_yx=(9232, 9216),
    input_path=None,
    sed_dataset=None,
    re_definition='circularized',
    margin_pix=2600.0,
    max_sources=2000,
    mag_limit=None,
    rows=None,
    apply_field_distortion=False,
    chip_id=None,
):
    """Select and project real sky-coordinate sources from a CESS 1D HDF5 catalog.

    Preserves row-level selection provenance and retains off-detector sources
    within ``margin_pix`` so spectra dispersing onto the CCD are captured.
    """
    import h5py

    ny, nx = int(ccd_shape_yx[0]), int(ccd_shape_yx[1])
    ref_xy = pointing.reference_pixel_xy or (nx / 2.0, ny / 2.0)
    wcs = make_tan_wcs(
        ra_deg=pointing.ra_deg,
        dec_deg=pointing.dec_deg,
        pixel_scale_arcsec=pointing.pixel_scale_arcsec,
        reference_pixel_xy=ref_xy,
        roll_deg=pointing.roll_deg,
    )
    product = Path(product_path).expanduser().resolve(strict=True)
    with h5py.File(product, 'r') as h:
        cat = h['catalog'] if 'catalog' in h else h
        ds = cat['parameters_desi']
        raw_cols = ds.attrs.get('columns', ds.attrs.get('name', []))
        cols = [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in raw_cols]
        if not cols:
            cols = ['RA', 'Dec', 'z_best', 'MAG_G', 'MAG_R', 'MAG_Z', 'n', 'Re', 'PA', 'baratio', 'str_mass']
        data_mask = cat['data_mask'][:] if 'data_mask' in cat else np.ones(len(ds), dtype=int)
        row_indices = np.arange(len(ds)) if rows is None else np.asarray(rows, dtype=int)
        params = ds[:]

    ra_i = cols.index('RA')
    dec_i = cols.index('Dec')
    mag_col = {'GU': 'MAG_G', 'GV': 'MAG_R', 'GI': 'MAG_Z'}.get(band.upper(), 'MAG_Z')
    mag_i = cols.index(mag_col) if mag_col in cols else None

    ra = params[row_indices, ra_i]
    dec = params[row_indices, dec_i]
    valid = (data_mask[row_indices] != 2) & np.isfinite(ra) & np.isfinite(dec)
    if mag_limit is not None and mag_i is not None:
        mags = params[row_indices, mag_i]
        valid &= np.isfinite(mags) & (mags <= float(mag_limit))

    # Fast angular prefilter before TAN WCS projection (radius = CCD diagonal + margin)
    max_ang_deg = (math.hypot(nx / 2.0, ny / 2.0) + float(margin_pix) + 200.0) * pointing.pixel_scale_arcsec / 3600.0
    cosd = math.cos(math.radians(pointing.dec_deg))
    dra = ((ra - pointing.ra_deg + 180.0) % 360.0) - 180.0
    near = valid & (np.abs(dec - pointing.dec_deg) <= max_ang_deg) & (np.abs(dra) * max(cosd, 0.05) <= max_ang_deg)
    cand_rows = row_indices[near]

    galaxies = []
    meta_rows = []
    if apply_field_distortion:
        chip = DEFAULT_CHIP_BY_BAND[band.upper()] if chip_id is None else chip_id
        distortion = CSSTFieldDistortion(chip_id=chip)
        xy = distortion.distort_sky_to_local(ra[near], dec[near], wcs=wcs)
    else:
        xy = wcs.world_to_pixel_values(ra[near], dec[near])
    for r, x, y in zip(cand_rows, *xy):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if not (-margin_pix <= x < nx + margin_pix and -margin_pix <= y < ny + margin_pix):
            continue
        if len(galaxies) >= max_sources:
            raise ValueError(f'Selected sources exceed max_sources={max_sources}')
        src = load_cess_1d_source(
            product, int(r), band=band, input_path=input_path,
            sed_dataset=sed_dataset, re_definition=re_definition,
        )
        comp = Component(src['morphology'], src['spectrum'], None, 0.0, name='cess_1d_sed')
        gid = f'row{int(r)}_{src["source_id"]}'
        galaxies.append(Galaxy(gid, (float(x), float(y)), (comp,)))
        meta_rows.append({
            'source_id': gid,
            'product_row': int(r),
            'ra_deg': src['ra_deg'],
            'dec_deg': src['dec_deg'],
            'x_pix': float(x),
            'y_pix': float(y),
            'redshift': src['redshift'],
            'mag_z': src['mag_z'],
            're_pix': src['morphology'].re_pixel,
            'sersic_n': src['morphology'].n,
            'axis_ratio': src['morphology'].axis_ratio,
            'pa_deg': src['morphology'].pa_deg,
        })
    return galaxies, meta_rows, wcs


def build_dense_pointing_catalog_from_cess(
    product_path,
    *,
    pointing: PointingSpec,
    n_sources: int = 120,
    band='GI',
    ccd_shape_yx=(9232, 9216),
    subarray_origin_xy=(0, 0),
    subarray_shape_yx=None,
    inflow_margin_x=1300.0,
    mag_range=(17.0, 22.0),
    seed=20261127,
    input_path=None,
    re_definition='circularized',
    include_split_seam_sources=4,
    split_x=3685.0,
):
    """Build a realistic-density pointing catalog by placing real CESS 1D galaxies onto a CCD.

    Useful when a local CESS HDF5 shard spans the whole sky sparsely (e.g.
    ~4.5 sources/deg^2), enabling controlled full-CCD multi-source crowding,
    order-overlap, and split-seam validation with authentic CESS spectra and
    morphologies.
    """
    import h5py

    ny_ccd, nx_ccd = int(ccd_shape_yx[0]), int(ccd_shape_yx[1])
    ox, oy = int(subarray_origin_xy[0]), int(subarray_origin_xy[1])
    ny, nx = (ny_ccd, nx_ccd) if subarray_shape_yx is None else (int(subarray_shape_yx[0]), int(subarray_shape_yx[1]))
    ref_xy = pointing.reference_pixel_xy or (nx_ccd / 2.0, ny_ccd / 2.0)
    wcs = make_tan_wcs(
        ra_deg=pointing.ra_deg,
        dec_deg=pointing.dec_deg,
        pixel_scale_arcsec=pointing.pixel_scale_arcsec,
        reference_pixel_xy=ref_xy,
        roll_deg=pointing.roll_deg,
    )
    product = Path(product_path).expanduser().resolve(strict=True)
    with h5py.File(product, 'r') as h:
        cat = h['catalog'] if 'catalog' in h else h
        ds = cat['parameters_desi']
        raw_cols = ds.attrs.get('columns', ds.attrs.get('name', []))
        cols = [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in raw_cols]
        if not cols:
            cols = ['RA', 'Dec', 'z_best', 'MAG_G', 'MAG_R', 'MAG_Z', 'n', 'Re', 'PA', 'baratio', 'str_mass']
        data_mask = cat['data_mask'][:] if 'data_mask' in cat else np.ones(len(ds), dtype=int)
        params = ds[:]

    mag_col = {'GU': 'MAG_G', 'GV': 'MAG_R', 'GI': 'MAG_Z'}.get(band.upper(), 'MAG_Z')
    mag_i = cols.index(mag_col)
    re_i = cols.index('Re')
    n_i = cols.index('n')
    q_i = cols.index('baratio')
    valid = (
        (data_mask != 2)
        & np.isfinite(params[:, mag_i])
        & (params[:, mag_i] >= mag_range[0])
        & (params[:, mag_i] <= mag_range[1])
        & np.isfinite(params[:, re_i]) & (params[:, re_i] > 0.5) & (params[:, re_i] < 40.0)
        & np.isfinite(params[:, n_i]) & (params[:, n_i] >= 0.5) & (params[:, n_i] <= 6.0)
        & np.isfinite(params[:, q_i]) & (params[:, q_i] >= 0.15) & (params[:, q_i] <= 1.0)
    )
    pool = np.flatnonzero(valid)
    if len(pool) == 0:
        raise ValueError('No valid CESS rows match the requested magnitude/morphology range')

    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool, size=int(n_sources), replace=(len(pool) < n_sources))

    galaxies = []
    meta_rows = []
    for i, r in enumerate(chosen):
        src = load_cess_1d_source(product, int(r), band=band, input_path=input_path, re_definition=re_definition)
        if i < include_split_seam_sources and ox < split_x < ox + nx:
            # Place a few extended galaxies directly straddling the grating split seam!
            x = float(split_x + rng.uniform(-1.5, 1.5))
            y = float(oy + (i + 1) * ny / (include_split_seam_sources + 1))
        else:
            x = float(rng.uniform(ox - inflow_margin_x, ox + nx + inflow_margin_x))
            y = float(rng.uniform(oy + 10.0, oy + ny - 10.0))
        ra_s, dec_s = wcs.pixel_to_world_values(x, y)
        comp = Component(src['morphology'], src['spectrum'], None, 0.0, name='cess_1d_sed')
        gid = f'src{i:04d}_r{int(r)}'
        galaxies.append(Galaxy(gid, (x, y), (comp,)))
        meta_rows.append({
            'source_id': gid,
            'product_row': int(r),
            'ra_deg': float(ra_s),
            'dec_deg': float(dec_s),
            'x_pix': x,
            'y_pix': y,
            'redshift': src['redshift'],
            'mag_z': src['mag_z'],
            're_pix': src['morphology'].re_pixel,
            'sersic_n': src['morphology'].n,
            'axis_ratio': src['morphology'].axis_ratio,
            'pa_deg': src['morphology'].pa_deg,
        })
    return galaxies, meta_rows, wcs


def _render_static_separable_fft(comp, *args, **kwargs):
    """Compatibility wrapper preserving the original comp keyword."""
    return render_static_separable_fft(comp, *args, **kwargs)


def render_ccd_field(
    galaxies,
    *,
    band='GI',
    preset='csst_msc_v3',
    orders=(0, 1, 2, 3),
    ccd_shape_yx=None,
    origin_xy=(0, 0),
    split_x=None,
    inward_mode='paired',
    handle_split_seam=True,
    n_exposures=4,
    exposure_time_s=150.0,
    psf_mode='cess_ree80',
    chip_id: int | None = None,
    psf_fits_path=None,
    psf_pca_dir=None,
    apply_field_distortion: bool = False,
    field_aberration_strength: float = 1.0,
    seed=20261127,
    sampling=Sampling(radial_order=32, azimuthal_order=64, cutoff_re=6.0, max_wave_step_A=25.0),
    save_order_images=True,
    track_contamination=True,
    overlap_threshold_e=1.0,
    dtype=np.float32,
    apply_saturation=False,
    wcs=None,
    meta_rows=None,
):
    """Render a multi-source, multi-order CSST CCD scene with dual-grating inward dispersion.

    Parameters
    ----------
    galaxies : sequence of Galaxy
        Sources positioned in global CCD pixel coordinates (x, y).
    orders : tuple of int
        Spectral orders to render (default ``(0, 1, 2, 3)``; also supports -1, -2).
    ccd_shape_yx : (ny, nx) or None
        Defaults to the full CSST CCD shape ``(9232, 9216)`` from ``csst_msc_sim v3.0``.
    origin_xy : (x0, y0)
        Global CCD pixel coordinate of array index [0, 0].
    split_x : float or None
        X-coordinate of the dual-grating divider (default ``3685`` from
        ``csst_msc_sim v3.0``; set ``4608`` for symmetric 50% split).
    inward_mode : {'paired', 'reflected'}
        ``paired`` uses official paired left/right CSST grating configs (e.g.
        ``CSST_GI2.conf`` for x < split_x dispersing +x, ``CSST_GI1.conf`` for
        x >= split_x dispersing -x). ``reflected`` reflects a single conf.
    handle_split_seam : bool
        When True, extended sources whose finite footprint straddles ``split_x``
        split their source-plane quadrature points between left and right gratings.
    dtype : numpy floating dtype
        ``np.float32`` (default) keeps a full 9232x9216 image at ~325 MiB.
    """
    t0 = time.perf_counter()
    inst = get_csst_preset(
        band=band, preset=preset, n_exposures=n_exposures,
        exposure_time_s=exposure_time_s, split_x=split_x, psf_mode=psf_mode,
        chip_id=chip_id, psf_fits_path=psf_fits_path, psf_pca_dir=psf_pca_dir,
        apply_field_distortion=apply_field_distortion, field_aberration_strength=field_aberration_strength,
    )
    shape = inst.ccd_shape_yx if ccd_shape_yx is None else (int(ccd_shape_yx[0]), int(ccd_shape_yx[1]))
    ny, nx = shape
    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    sx_split = float(inst.split_x)
    orders_tuple = tuple(int(o) for o in orders)

    inward = inst.make_dual_inward_dispersion(orders=orders_tuple, split_x=sx_split, mode=inward_mode)
    base_factory = inst.make_order_factory(orders=orders_tuple, side='right')

    total_source = np.zeros(shape, dtype=dtype)
    order_images = {o: np.zeros(shape, dtype=dtype) for o in orders_tuple} if save_order_images else {}
    n_overlap = np.zeros(shape, dtype=np.uint16) if track_contamination else None

    # Store compact per-source order+1 stamps (only bounding boxes) for exact contamination metrics
    order1_boxes = {} if track_contamination else None
    meta_by_id = {m['source_id']: m for m in (meta_rows or [])}
    source_records = []

    for gal in galaxies:
        gx, gy = gal.source_xy
        max_extent = max(c.morphology.re_pixel * sampling.cutoff_re for c in gal.components)
        if inst.field_distortion is not None:
            jac = inst.field_distortion.jacobian_and_shear(gx, gy)['jacobian']
            max_extent *= np.linalg.norm(jac[0])
        crosses_seam = bool(handle_split_seam and (gx - max_extent < sx_split < gx + max_extent))

        if crosses_seam:
            side_label = 'split_seam'
            if isinstance(inward, DualGratingInwardDispersion):
                left_ords = inward.orders_for_side('left', (gx, gy))
                right_ords = inward.orders_for_side('right', (gx, gy))
            else:
                left_ords = inward.orient(base_factory((gx, gy)), (sx_split - 1.0, gy))
                right_ords = inward.orient(base_factory((gx, gy)), (sx_split + 1.0, gy))
            side_order_pairs = [('left', left_ords), ('right', right_ords)]
        else:
            side_label = 'left' if gx < sx_split else 'right'
            if isinstance(inward, DualGratingInwardDispersion):
                ords = inward.orders_for_side(side_label, (gx, gy))
            else:
                ords = inward.orient(base_factory((gx, gy)), (gx, gy))
            side_order_pairs = [(side_label, ords)]

        rec = {
            'source_id': gal.source_id,
            'source_xy': [float(gx), float(gy)],
            'side': side_label,
            'crosses_split_seam': crosses_seam,
            'in_ccd_center': bool(x0 <= gx < x0 + nx and y0 <= gy < y0 + ny),
            'captured_by_order': {str(o): 0.0 for o in orders_tuple},
        }
        if gal.source_id in meta_by_id:
            rec.update({k: meta_by_id[gal.source_id][k] for k in ('product_row', 'ra_deg', 'dec_deg', 'redshift', 'mag_z', 're_pix', 'sersic_n', 'axis_ratio', 'pa_deg') if k in meta_by_id[gal.source_id]})

        src_order1_accum = None
        src_order1_box = None

        for side_tag, order_list in side_order_pairs:
            for order in order_list:
                ord_sum = 0.0
                for comp in gal.components:
                    optical_args = dict(field_distortion=inst.field_distortion, order_num=order.order)
                    xa, ya, xb, yb = component_bounds(comp, order.response, order.optics, order.geometry,
                                                      gal.source_xy, sampling, **optical_args)
                    xa, ya, xb, yb = max(xa, x0), max(ya, y0), min(xb, x0 + nx), min(yb, y0 + ny)
                    if xa >= xb or ya >= yb:
                        continue
                    args = (comp, order.response, order.optics, order.geometry)
                    kwargs = dict(source_xy=gal.source_xy, shape=(yb-ya, xb-xa), origin_xy=(xa, ya),
                                  area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
                                  sampling=sampling, **optical_args)
                    if (comp.rotation is None and comp.sigma_v_km_s == 0
                            and isinstance(comp.spectrum, Spectrum)):
                        if crosses_seam:
                            kwargs.update(split_x=sx_split, split_side=side_tag)
                        img = render_static_separable_fft(*args, **kwargs)
                    elif crosses_seam:
                        dx, dy = spatial_samples(comp.morphology, sampling)[:2]
                        if inst.field_distortion is not None:
                            dx, _ = inst.field_distortion.warp_local_offsets(dx, dy, anchor_xy_local=gal.source_xy)
                        left = gx + dx < sx_split
                        mask = left if side_tag == 'left' else ~left
                        img, _ = render_component_subset(*args, sample_mask=mask, **kwargs)
                    else:
                        img, _ = render_component(*args, **kwargs)
                    cap = float(img.sum())
                    if cap <= 0.0:
                        continue
                    ord_sum += cap
                    view = np.s_[ya - y0:yb - y0, xa - x0:xb - x0]
                    img_cast = img.astype(dtype, copy=False)
                    total_source[view] += img_cast
                    if save_order_images:
                        order_images[order.order][view] += img_cast
                    if track_contamination:
                        n_overlap[view] += (img >= overlap_threshold_e).astype(np.uint16)
                        if order.order == 1:
                            if src_order1_box is None:
                                src_order1_box = (xa - x0, ya - y0, xb - x0, yb - y0)
                                src_order1_accum = img_cast.copy()
                            else:
                                # Expand box for split-seam or multi-component sources
                                bx0, by0, bx1, by1 = src_order1_box
                                nx0, ny0, nx1, ny1 = min(bx0, xa - x0), min(by0, ya - y0), max(bx1, xb - x0), max(by1, yb - y0)
                                merged = np.zeros((ny1 - ny0, nx1 - nx0), dtype=dtype)
                                merged[by0 - ny0:by1 - ny0, bx0 - nx0:bx1 - nx0] += src_order1_accum
                                merged[(ya - y0) - ny0:(yb - y0) - ny0, (xa - x0) - nx0:(xb - x0) - nx0] += img_cast
                                src_order1_box = (nx0, ny0, nx1, ny1)
                                src_order1_accum = merged
                rec['captured_by_order'][str(order.order)] += ord_sum

        rec['total_captured_e'] = float(sum(rec['captured_by_order'].values()))
        rec['off_detector_inflow'] = bool((not rec['in_ccd_center']) and rec['total_captured_e'] > 0.0)
        if track_contamination and src_order1_box is not None:
            order1_boxes[gal.source_id] = (src_order1_box, src_order1_accum)
        source_records.append(rec)

    # Compute exact per-source 1st-order contamination fractions from total_source & order_images
    if track_contamination:
        for rec in source_records:
            gid = rec['source_id']
            if gid not in order1_boxes:
                rec['order1_contam_fraction'] = None
                rec['order1_pixel_overlap_fraction'] = None
                continue
            (bx0, by0, bx1, by1), own_img = order1_boxes[gid]
            mask_sig = own_img >= overlap_threshold_e
            if not np.any(mask_sig):
                rec['order1_contam_fraction'] = 0.0
                rec['order1_pixel_overlap_fraction'] = 0.0
                continue
            tot_patch = total_source[by0:by1, bx0:bx1]
            other_flux = np.maximum(tot_patch[mask_sig] - own_img[mask_sig], 0.0)
            own_flux = float(np.sum(own_img[mask_sig]))
            rec['order1_contam_fraction'] = float(np.sum(other_flux) / max(own_flux + float(np.sum(other_flux)), 1e-12))
            ov_patch = n_overlap[by0:by1, bx0:bx1]
            rec['order1_pixel_overlap_fraction'] = float(np.mean(ov_patch[mask_sig] >= 2))
            if save_order_images:
                # Breakdown of contamination by source order (0th vs +1st neighbors vs higher orders)
                if 0 in order_images:
                    o0 = float(np.sum(order_images[0][by0:by1, bx0:bx1][mask_sig]))
                    rec['contam_from_order0_e'] = o0
                o1_other = float(np.sum(np.maximum(order_images[1][by0:by1, bx0:bx1][mask_sig] - own_img[mask_sig], 0.0))) if 1 in order_images else 0.0
                rec['contam_from_other_order1_e'] = o1_other
                higher_e = sum(
                    float(np.sum(order_images[m][by0:by1, bx0:bx1][mask_sig]))
                    for m in orders_tuple if m not in (0, 1) and m in order_images
                )
                rec['contam_from_higher_orders_e'] = higher_e

    # Single unified detector noise realization (Poisson(source + sky + dark) + Gaussian read noise)
    bkg_e = float(inst.total_background_e)
    rn_e = float(inst.total_read_noise_e)
    rng = np.random.default_rng(seed)
    expected = total_source + dtype(bkg_e)
    variance = expected + dtype(rn_e * rn_e)
    # Chunk Poisson/Normal draws by rows to keep peak memory small on 9232x9216 CCDs
    sci = np.empty(shape, dtype=dtype)
    row_chunk = 512
    for r0 in range(0, ny, row_chunk):
        r1 = min(ny, r0 + row_chunk)
        exp_c = np.maximum(expected[r0:r1], 0.0)
        obs_c = rng.poisson(exp_c).astype(np.float64)
        if rn_e > 0:
            obs_c += rng.normal(0.0, rn_e, size=exp_c.shape)
        if apply_saturation:
            obs_c = np.minimum(obs_c, inst.full_well_e * inst.n_exposures)
        sci[r0:r1] = obs_c.astype(dtype)

    elapsed = time.perf_counter() - t0
    n_rendered = sum(1 for r in source_records if r['total_captured_e'] > 0)
    n_inflow = sum(1 for r in source_records if r['off_detector_inflow'])
    n_seam = sum(1 for r in source_records if r['crosses_split_seam'] and r['total_captured_e'] > 0)
    contam_vals = [r['order1_contam_fraction'] for r in source_records if r.get('order1_contam_fraction') is not None]
    summary = {
        'band': inst.band,
        'preset': inst.name,
        'shape_yx': list(shape),
        'origin_xy': [x0, y0],
        'split_x': sx_split,
        'inward_mode': inward_mode,
        'orders': list(orders_tuple),
        'n_input_sources': len(galaxies),
        'n_rendered_sources': n_rendered,
        'n_off_detector_inflow': n_inflow,
        'n_split_seam_sources': n_seam,
        'background_e_per_pixel': bkg_e,
        'read_noise_e': rn_e,
        'total_source_electrons': float(np.sum(total_source, dtype=np.float64)),
        'order_electrons': {str(o): float(np.sum(img, dtype=np.float64)) for o, img in order_images.items()},
        'fraction_pixels_with_signal': float(np.mean(total_source >= overlap_threshold_e)),
        'fraction_pixels_overlapping': float(np.mean(n_overlap >= 2)) if n_overlap is not None else None,
        'max_pixel_overlap_count': int(n_overlap.max()) if n_overlap is not None else None,
        'median_order1_contam_fraction': float(np.median(contam_vals)) if contam_vals else None,
        'fraction_order1_sources_contam_gt_10pct': float(np.mean(np.asarray(contam_vals) > 0.10)) if contam_vals else None,
        'render_seconds': elapsed,
        'seed': int(seed),
        'instrument_provenance': inst.provenance,
    }
    return {
        'sci': sci,
        'source': total_source,
        'variance': variance,
        'order_images': order_images,
        'n_overlap': n_overlap,
        'sources': source_records,
        'summary': summary,
        'wcs': wcs,
        'preset': inst,
    }


def write_ccd_field_fits(path, result, *, overwrite=False):
    """Write a complete multi-extension CSST CCD slitless simulation FITS product."""
    from astropy.io import fits
    from astropy.table import Table

    out_path = Path(path).expanduser().resolve()
    if out_path.exists() and not overwrite:
        raise FileExistsError(f'Refusing to overwrite existing FITS file: {out_path}')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = result['summary']
    inst = result['preset']
    wcs = result['wcs']
    x0, y0 = summary['origin_xy']

    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = ('CSST-SLS', 'CSST Slitless Spectrograph')
    primary.header['FILTER'] = (inst.band, 'Grism band')
    primary.header['CHIPID'] = (inst.chip_id, 'Official CSST chip ID')
    primary.header['PRESET'] = (inst.name, 'Instrument parameter preset')
    primary.header['EXPTIME'] = (inst.total_exposure_s, 'Total exposure time [s]')
    primary.header['NEXP'] = (inst.n_exposures, 'Number of coadded exposures')
    primary.header['RDNOISE'] = (inst.total_read_noise_e, 'Effective read noise [e-]')
    primary.header['SKYBKG'] = (inst.total_background_e, 'Sky + dark background [e-/pix]')
    primary.header['SPLITX'] = (summary['split_x'], 'Dual-grating inward split x [pix]')
    primary.header['INWARD'] = (summary['inward_mode'], 'Inward dispersion mode')
    primary.header['NSOURCE'] = (summary['n_rendered_sources'], 'Number of rendered sources')
    hdus = [primary]

    def _hdr(unit):
        hdr = fits.Header() if wcs is None else wcs.to_header()
        if wcs is not None:
            hdr['CRPIX1'] -= x0
            hdr['CRPIX2'] -= y0
        hdr['BUNIT'] = unit
        hdr['X0'], hdr['Y0'] = x0, y0
        return hdr

    hdus.append(fits.ImageHDU(result['sci'], header=_hdr('electron'), name='SCI'))
    hdus.append(fits.ImageHDU(result['source'], header=_hdr('electron'), name='SOURCE'))
    hdus.append(fits.ImageHDU(result['variance'], header=_hdr('electron2'), name='VARIANCE'))
    if result['n_overlap'] is not None:
        hdus.append(fits.ImageHDU(result['n_overlap'], header=_hdr('count'), name='N_OVERLAP'))
    for ord_num, img in result['order_images'].items():
        hdus.append(fits.ImageHDU(img, header=_hdr('electron'), name=f'ORDER_{ord_num:+d}'))

    if result['sources']:
        rows_flat = []
        for r in result['sources']:
            row_d = {
                'SOURCE_ID': str(r['source_id']),
                'X_PIX': float(r['source_xy'][0]),
                'Y_PIX': float(r['source_xy'][1]),
                'SIDE': str(r['side']),
                'SEAM': bool(r['crosses_split_seam']),
                'INFLOW': bool(r['off_detector_inflow']),
                'TOT_E': float(r['total_captured_e']),
                'ORD0_E': float(r['captured_by_order'].get('0', 0.0)),
                'ORD1_E': float(r['captured_by_order'].get('1', 0.0)),
                'ORD2_E': float(r['captured_by_order'].get('2', 0.0)),
                'ORD3_E': float(r['captured_by_order'].get('3', 0.0)),
                'CONTAM1': float(r['order1_contam_fraction']) if r.get('order1_contam_fraction') is not None else np.nan,
            }
            if 'ra_deg' in r:
                row_d['RA_DEG'] = float(r['ra_deg'])
                row_d['DEC_DEG'] = float(r['dec_deg'])
            if 'redshift' in r:
                row_d['Z'] = float(r['redshift'])
            if 'mag_z' in r:
                row_d['MAG_Z'] = float(r['mag_z'])
            rows_flat.append(row_d)
        hdus.append(fits.table_to_hdu(Table(rows_flat)))
        hdus[-1].name = 'CATALOG'

    encoded = json.dumps(_json_safe(summary), sort_keys=True, allow_nan=False).encode('utf-8')
    hdus.append(fits.ImageHDU(np.frombuffer(encoded, dtype=np.uint8), name='PROVENANCE'))
    fits.HDUList(hdus).writeto(out_path, overwrite=overwrite, checksum=True)
    return out_path
