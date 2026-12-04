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

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
import json
import math
from pathlib import Path
import time

import numpy as np

from cess.cli.parallel import worker_thread_environment

from .distortion import CSSTFieldDistortion, load_chip_geometry
from .psf2d import CHIP_CONF_PAIR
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


DQ_OK = 0
DQ_SATURATED = 1 << 0
DQ_COSMIC_RAY = 1 << 1
DQ_BAD_PIXEL = 1 << 2
DQ_BAD_COLUMN = 1 << 3
DQ_SPLIT_SEAM = 1 << 4


def _integer_at_least(value, name, lower):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < lower):
        raise ValueError(f'{name} must be an integer >= {lower}')
    return int(value)


@dataclass(frozen=True)
class CSSTDetectorEffects:
    """Parameters of a conditional coadded CCD realization, in electrons."""
    enable_16ch_readout: bool = True
    n_amp_y: int = 2
    n_amp_x: int = 8
    bias_residual_sigma_e: float = 1.5
    gain_scatter_frac: float = 0.005
    read_noise_scatter_frac: float = 0.05
    enable_saturation: bool = True
    bloom_bleed: bool = False
    enable_cosmic_rays: bool = True
    cr_rate_per_pix_per_exp: float = 2.5e-4
    cr_coadd_rejection_eff: float = 0.90
    enable_bad_pixels: bool = True
    bad_pixel_fraction: float = 1.0e-4
    n_bad_columns: int = 2
    flag_split_seam_width_pix: int = 2

    def __post_init__(self):
        for name in ('enable_16ch_readout', 'enable_saturation', 'bloom_bleed',
                     'enable_cosmic_rays', 'enable_bad_pixels'):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f'{name} must be Boolean')
        for name in ('n_amp_y', 'n_amp_x', 'n_bad_columns', 'flag_split_seam_width_pix'):
            _integer_at_least(getattr(self, name), name, int(name.startswith('n_amp')))
        for name in ('bias_residual_sigma_e', 'gain_scatter_frac', 'read_noise_scatter_frac',
                     'cr_rate_per_pix_per_exp', 'cr_coadd_rejection_eff', 'bad_pixel_fraction'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and non-negative')
        if self.cr_coadd_rejection_eff > 1 or self.bad_pixel_fraction > 1:
            raise ValueError('rejection efficiency and bad pixel fraction must be <= 1')


def _bleed_column(sci, dq, y, x, excess, limit, lo, hi):
    """Distribute charge to the nearest available wells in this amplifier."""
    for distance in range(1, max(y-lo, hi-1-y) + 1):
        rows = [r for r in (y-distance, y+distance) if lo <= r < hi and sci[r, x] < limit]
        # Fill the smaller available well first, then give its surplus to the other.
        rows.sort(key=lambda r: limit - float(sci[r, x]))
        for i, r in enumerate(rows):
            charge = min(excess / (len(rows)-i), limit - float(sci[r, x]))
            sci[r, x] += charge
            dq[r, x] |= DQ_SATURATED
            excess -= charge
        if excess <= 0:
            break
    return excess


def apply_csst_detector_effects(expected_e, *, inst, origin_xy=(0, 0), split_x=None,
                                effects=CSSTDetectorEffects(), seed=20261202, dtype=np.float32):
    """Draw a coadd from expected source + sky + dark electrons, in 512-row strips.

    VAR is the conditional Poisson + read variance before clipping and track injection.
    DQ identifies nonlinear or defective pixels for rejection. Defect counts and CR
    rates refer to the simulated window. Amplifier boundaries use full-chip coordinates.
    """
    expected = np.asarray(expected_e)
    if expected.ndim != 2 or min(expected.shape) < 1 or np.dtype(dtype).kind != 'f':
        raise ValueError('require a nonempty 2D expectation and floating output dtype')
    ny, nx = expected.shape
    x0, y0 = (_integer_at_least(value, 'origin_xy', 0) for value in origin_xy)
    ch, cw = inst.ccd_shape_yx
    h, w = ch // effects.n_amp_y, cw // effects.n_amp_x
    if not h or not w or min(x0, y0) < 0 or x0+nx > cw or y0+ny > ch:
        raise ValueError('window and amplifier layout must fit the physical CCD')
    rng = np.random.default_rng(seed)
    layout = (effects.n_amp_y, effects.n_amp_x)
    gain, bias, rn_scale = np.ones(layout), np.zeros(layout), np.ones(layout)
    if effects.enable_16ch_readout:
        gain = np.clip(rng.normal(1, effects.gain_scatter_frac, layout), .8, 1.2)
        bias = rng.normal(0, effects.bias_residual_sigma_e, layout)
        rn_scale = np.clip(rng.normal(1, effects.read_noise_scatter_frac, layout), .5, 2.)
    ax = np.minimum((x0 + np.arange(nx)) // w, layout[1]-1)
    ay = np.minimum((y0 + np.arange(ny)) // h, layout[0]-1)
    sci = np.empty(expected.shape, dtype=dtype)
    variance = np.empty_like(sci)
    dq = np.zeros(expected.shape, np.uint16)
    bad_cols = (rng.choice(nx, min(nx, effects.n_bad_columns), replace=False)
                if effects.enable_bad_pixels else np.empty(0, dtype=int))
    dq[:, bad_cols] |= DQ_BAD_COLUMN
    for start in range(0, ny, 512):
        sl = slice(start, start+512)
        mu = expected[sl].astype(float, copy=True)
        if not np.isfinite(mu).all() or np.any(mu < 0):
            raise ValueError('expected electrons must be finite and non-negative')
        if effects.enable_bad_pixels and effects.bad_pixel_fraction:
            bad = rng.random(mu.shape) < effects.bad_pixel_fraction
            dq[sl][bad] |= DQ_BAD_PIXEL
            hot = bad.nonzero()
            new_counts = np.where(rng.random(len(hot[0])) < .5, 0,
                                  mu[hot] + rng.uniform(50, 500, len(hot[0])))
            mu[hot] = new_counts
        mu[:, bad_cols] = 0
        amps = (ay[sl, None], ax)
        g = gain[amps]
        rn = rn_scale[amps] * inst.total_read_noise_e
        sci[sl] = (rng.poisson(mu) + rng.normal(0, rn)) * g + bias[amps]
        variance[sl] = (mu + rn**2) * g**2
    if effects.enable_cosmic_rays:
        effective_exps = (1 if inst.n_exposures == 1 else
                          inst.n_exposures * (1-effects.cr_coadd_rejection_eff))
        hits = rng.poisson(effects.cr_rate_per_pix_per_exp * ny * nx * effective_exps)
        # Integer eight-connected tracks, with a single energy budget per incident ray.
        for length, direction in zip(rng.integers(1, 6, hits), rng.integers(0, 8, hits)):
            angle = direction * np.pi / 4
            step = np.arange(length)
            y = rng.integers(ny) + round(np.sin(angle)) * step
            x = rng.integers(nx) + round(np.cos(angle)) * step
            inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
            pixels = (y[inside], x[inside])
            sci[pixels] += np.clip(rng.lognormal(np.log(3000), .85), 300, 60000) / length
            dq[pixels] |= DQ_COSMIC_RAY
    lost = 0.
    if effects.enable_saturation:
        limit = inst.full_well_e * inst.n_exposures
        for start in range(0, ny, 512):
            strip = sci[start:start+512]
            sat = strip >= limit
            dq[start:start+512][sat] |= DQ_SATURATED
            if effects.bloom_bleed:
                for r, x in zip(*np.nonzero(strip > limit)):
                    y = start + r
                    excess = float(sci[y, x]) - limit
                    sci[y, x] = limit
                    lo = max(0, ay[y]*h-y0)
                    hi = ny if ay[y] == layout[0]-1 else min(ny, (ay[y]+1)*h-y0)
                    lost += _bleed_column(sci, dq, y, x, excess, limit, lo, hi)
            else:
                np.minimum(strip, limit, out=strip)
    if split_x is not None and effects.flag_split_seam_width_pix:
        dq[:, np.abs(x0 + np.arange(nx) - split_x) <= effects.flag_split_seam_width_pix] |= DQ_SPLIT_SEAM
    summary = dict(parameters=asdict(effects), channel_gain=gain.tolist(),
                   channel_bias_e=bias.tolist(), channel_read_noise_scale=rn_scale.tolist(),
                   unplaced_bleed_e=lost)
    for name, bit in [('saturated', DQ_SATURATED), ('cr', DQ_COSMIC_RAY),
                      ('bad', DQ_BAD_PIXEL), ('bad_column', DQ_BAD_COLUMN), ('seam', DQ_SPLIT_SEAM)]:
        summary[f'n_{name}_pixels'] = sum(int(np.count_nonzero(dq[r:r+512] & bit))
                                          for r in range(0, ny, 512))
    return dict(sci=sci, variance=variance, dq=dq, detector_summary=summary)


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
        data_mask = cat['data_mask'][:].reshape(-1) if 'data_mask' in cat else np.ones(len(ds), dtype=int)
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
        gal, meta = _catalog_galaxy(product, r, x, y, band, input_path, sed_dataset, re_definition)
        galaxies.append(gal)
        meta_rows.append(meta)
    return galaxies, meta_rows, wcs


def _catalog_galaxy(product, r, x, y, band, input_path, sed_dataset, re_definition='circularized'):
    src = load_cess_1d_source(
        product, int(r), band=band, input_path=input_path,
        sed_dataset=sed_dataset, re_definition=re_definition,
    )
    comp = Component(src['morphology'], src['spectrum'], None, 0.0, name='cess_1d_sed')
    gid = f'row{int(r)}_{src["source_id"]}'
    galaxy = Galaxy(gid, (float(x), float(y)), (comp,))
    meta = {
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
    }
    return galaxy, meta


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
    sed_dataset=None,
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
        data_mask = cat['data_mask'][:].reshape(-1) if 'data_mask' in cat else np.ones(len(ds), dtype=int)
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
        src = load_cess_1d_source(product, int(r), band=band, input_path=input_path, sed_dataset=sed_dataset, re_definition=re_definition)
        if i < include_split_seam_sources and ox < split_x < ox + nx:
            # Place a few extended galaxies directly straddling the grating split seam!
            x = float(split_x + rng.uniform(-1.5, 1.5))
            y = float(oy + (i + 1) * ny / (include_split_seam_sources + 1))
        else:
            x = float(rng.uniform(ox - inflow_margin_x, ox + nx + inflow_margin_x))
            y = float(rng.uniform(oy + min(10., ny/2), oy + ny - min(10., ny/2)))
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


class _OrderStamps(dict):
    """Compact per-order images and the contributions in legacy addition order."""

    def __init__(self):
        super().__init__()
        self.contributions = []

    def add(self, number, box, pixels, overlap):
        self.contributions.append((number, box, pixels, overlap))
        if number not in self:
            self[number] = (*box, pixels)
            return
        x, y, r, t, old = self[number]
        xa, ya, xb, yb = box
        left, bottom, right, top = min(x, xa), min(y, ya), max(r, xb), max(t, yb)
        merged = np.zeros((top-bottom, right-left), dtype=pixels.dtype)
        merged[y-bottom:t-bottom, x-left:r-left] = old
        merged[ya-bottom:yb-bottom, xa-left:xb-left] += pixels
        self[number] = (left, bottom, right, top, merged)


def _render_context(inst, orders, inward_mode):
    return (inst, inst.make_dual_inward_dispersion(orders=orders, split_x=inst.split_x, mode=inward_mode),
            inst.make_order_factory(orders=orders, side='right'))


def _render_sources(galaxies, context, *, orders_tuple, shape, origin_xy, sampling,
                    handle_split_seam, track_contamination, overlap_threshold_e, dtype):
    inst, inward, base_factory = context
    sx_split = inst.split_x
    ny, nx = shape
    x0, y0 = origin_xy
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
        stamps = _OrderStamps()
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

                    box = (xa-x0, ya-y0, xb-x0, yb-y0)
                    pixels = img.astype(dtype, copy=False)
                    overlap = img >= overlap_threshold_e if track_contamination else None
                    stamps.add(order.order, box, pixels, overlap)
                rec['captured_by_order'][str(order.order)] += ord_sum
        rec['total_captured_e'] = float(sum(rec['captured_by_order'].values()))
        rec['off_detector_inflow'] = bool(not rec['in_ccd_center'] and rec['total_captured_e'] > 0)
        yield rec, stamps


def _init_render_worker(preset_kwargs, orders, inward_mode, options):
    global _worker_context, _worker_options
    _worker_context = _render_context(get_csst_preset(**preset_kwargs), orders, inward_mode)
    _worker_options = options


def _render_source_batch_worker(task):
    return list(_render_sources(task, _worker_context, **_worker_options))


def _parallel_stamps(galaxies, workers, batch_size, initargs):
    # Bound completed but unconsumed results when the first source is expensive.
    batches = iter(galaxies[i:i+batch_size] for i in range(0, len(galaxies), batch_size))
    with (worker_thread_environment(1),
          ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                              initializer=_init_render_worker, initargs=initargs) as pool):
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_render_source_batch_worker, batch))
            if len(pending) == workers:
                yield from pending.popleft().result()
        for future in pending:
            yield from future.result()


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
    n_workers: int = 1,
    batch_size: int | None = None,
    detector_effects: CSSTDetectorEffects | None = None,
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
    n_workers, batch_size : int
        Processes and sources per dispatched batch (default one source). Workers
        render clipped stamps. Only the parent allocates detector-sized images.
    detector_effects : CSSTDetectorEffects or None
        Select a coadded amplifier/defect/noise model and return a uint16 DQ image.
        With None, use the original noise draw and apply_saturation setting.
    dtype : numpy floating dtype
        ``np.float32`` (default) keeps a full 9232x9216 image at ~325 MiB.
    """
    t0 = time.perf_counter()
    _integer_at_least(n_workers, "n_workers", 1)
    if batch_size is not None:
        _integer_at_least(batch_size, "batch_size", 1)
    preset_kwargs = dict(
        band=band, preset=preset, n_exposures=n_exposures,
        exposure_time_s=exposure_time_s, split_x=split_x, psf_mode=psf_mode,
        chip_id=chip_id, psf_fits_path=psf_fits_path, psf_pca_dir=psf_pca_dir,
        apply_field_distortion=apply_field_distortion, field_aberration_strength=field_aberration_strength,
    )
    inst = get_csst_preset(**preset_kwargs)
    shape = inst.ccd_shape_yx if ccd_shape_yx is None else (int(ccd_shape_yx[0]), int(ccd_shape_yx[1]))
    ny, nx = shape
    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    sx_split = float(inst.split_x)
    orders_tuple = tuple(int(o) for o in orders)

    total_source = np.zeros(shape, dtype=dtype)
    order_images = {o: np.zeros(shape, dtype=dtype) for o in orders_tuple} if save_order_images else {}
    n_overlap = np.zeros(shape, dtype=np.uint16) if track_contamination else None

    # Store compact per-source order+1 stamps (only bounding boxes) for exact contamination metrics
    order1_boxes = {} if track_contamination else None
    meta_by_id = {m['source_id']: m for m in (meta_rows or [])}
    source_records = []

    options = dict(orders_tuple=orders_tuple, shape=shape, origin_xy=(x0, y0), sampling=sampling,
                   handle_split_seam=handle_split_seam, track_contamination=track_contamination,
                   overlap_threshold_e=overlap_threshold_e, dtype=dtype)
    if n_workers == 1 or len(galaxies) <= 1:
        rendered = _render_sources(galaxies, _render_context(inst, orders_tuple, inward_mode), **options)
    else:
        rendered = _parallel_stamps(galaxies, min(n_workers, len(galaxies)), batch_size or 1,
                                    (preset_kwargs, orders_tuple, inward_mode, options))
    for rec, stamps in rendered:
        # Replay individual additions to retain legacy float rounding and overlap counts
        # even when the same source has multiple components or crosses the grating seam.
        for number, (xa, ya, xb, yb), pixels, overlap in stamps.contributions:
            view = np.s_[ya:yb, xa:xb]
            total_source[view] += pixels
            if save_order_images:
                order_images[number][view] += pixels
            if track_contamination:
                n_overlap[view] += overlap
        if track_contamination and 1 in stamps:
            *box, pixels = stamps[1]
            order1_boxes[rec['source_id']] = (box, pixels)
        meta = meta_by_id.get(rec['source_id'], {})
        for key in ('product_row', 'ra_deg', 'dec_deg', 'redshift', 'mag_z', 're_pix',
                    'sersic_n', 'axis_ratio', 'pa_deg'):
            if key in meta:
                rec[key] = meta[key]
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

    del order1_boxes
    # Single unified detector noise realization (Poisson(source + sky + dark) + Gaussian read noise)
    bkg_e = float(inst.total_background_e)
    rn_e = float(inst.total_read_noise_e)
    expected = total_source + dtype(bkg_e)
    detector = None
    if detector_effects is not None:
        detector = apply_csst_detector_effects(expected, inst=inst, origin_xy=(x0, y0),
                                               split_x=sx_split, effects=detector_effects,
                                               seed=seed, dtype=dtype)
        sci, variance = detector['sci'], detector['variance']
    else:
        rng = np.random.default_rng(seed)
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

    del expected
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
    if detector is not None:
        summary['detector_effects'] = detector['detector_summary']
    return {
        'dq': detector['dq'] if detector is not None else None,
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
    if result.get('dq') is not None:
        hdus.append(fits.ImageHDU(result['dq'], header=_hdr('bitmask'), name='DQ'))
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
    else:
        hdus.append(fits.BinTableHDU.from_columns([
            fits.Column(name='SOURCE_ID', format='1A'), fits.Column(name='X_PIX', format='D'),
            fits.Column(name='Y_PIX', format='D')], nrows=0, name='CATALOG'))

    encoded = json.dumps(_json_safe(summary), sort_keys=True, allow_nan=False).encode('utf-8')
    hdus.append(fits.ImageHDU(np.frombuffer(encoded, dtype=np.uint8), name='PROVENANCE'))
    fits.HDUList(hdus).writeto(out_path, overwrite=overwrite, checksum=True)
    return out_path


CSST_SPECTROSCOPIC_CHIPS = tuple(sorted(CHIP_CONF_PAIR))


@dataclass(frozen=True)
class FocalPlanePointingSpec:
    """Sky position of the optical axis and position angle of focal-plane +y."""
    ra_deg: float
    dec_deg: float
    roll_deg: float = 0.0
    pixel_scale_arcsec: float = 0.074


def _selected_chips(chip_ids):
    ids = CSST_SPECTROSCOPIC_CHIPS if chip_ids is None else tuple(chip_ids)
    if len(set(ids)) != len(ids) or any(chip not in CHIP_CONF_PAIR for chip in ids):
        raise ValueError('chip_ids must contain distinct spectroscopic chips')
    return ids


def _ideal_pixel_positions(distortion, x, y):
    """Invert the near-identity forward map, including its tangent extension at chip rims."""
    u, v = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    for _ in range(20):
        measured_x, measured_y = distortion.local_to_distorted_local(u, v)
        du, dv = x - measured_x, y - measured_y
        u += du
        v += dv
        if np.all(np.maximum(np.abs(du), np.abs(dv)) < 1e-8):
            return u, v
    raise ValueError('could not invert the chip footprint distortion')


def project_sky_to_12chips(ra_deg, dec_deg, *, pointing: FocalPlanePointingSpec,
                           chip_ids=None, margin_pix=1500.0, apply_field_distortion=True):
    """Project a catalogue into detector pixels. Indices address the original sky rows.

    Returned WCS objects describe the ideal TAN. Corners give sky coordinates
    of the physical detector boundary (half a pixel outside the outer centers).
    """
    ra, dec = np.broadcast_arrays(np.atleast_1d(ra_deg), np.atleast_1d(dec_deg))
    if ra.ndim != 1 or not np.isfinite(margin_pix) or margin_pix < 0:
        raise ValueError('require a one-dimensional catalogue and finite non-negative margin')
    fp_wcs = make_tan_wcs(reference_pixel_xy=(0, 0), **asdict(pointing))
    fx, fy = fp_wcs.world_to_pixel_values(ra, dec)
    indices = np.flatnonzero(np.isfinite(fx) & np.isfinite(fy))
    chips = {}
    for chip in _selected_chips(chip_ids):
        geom = load_chip_geometry(chip)
        nx, ny = geom.npix_x, geom.npix_y
        wcs = fp_wcs.deepcopy()
        wcs.wcs.crpix -= [geom.x_start_fp_pix, geom.y_start_fp_pix]
        cx = np.array([0, nx, nx, 0]) - .5
        cy = np.array([0, 0, ny, ny]) - .5
        if apply_field_distortion:
            distortion = CSSTFieldDistortion(chip)
            x, y = distortion.distort_sky_to_local(ra[indices], dec[indices], wcs=wcs)
            cx, cy = _ideal_pixel_positions(distortion, cx, cy)
        else:
            x, y = geom.fp_to_local(fx[indices], fy[indices])
        # Local pixel centers run from zero to N-1; the silicon ends half a pixel farther.
        use = ((-.5-margin_pix <= x) & (x < nx-.5+margin_pix) &
               (-.5-margin_pix <= y) & (y < ny-.5+margin_pix))
        x, y = x[use], y[use]
        chips[chip] = dict(chip_id=chip, chip_name=geom.chip_name, band=CHIP_CONF_PAIR[chip][0],
                           geometry=geom, wcs=wcs, indices=indices[use], x_pix=x, y_pix=y,
                           corners_radec=np.column_stack(wcs.pixel_to_world_values(cx, cy)),
                           in_chip_mask=(x >= -.5) & (x < nx-.5) & (y >= -.5) & (y < ny-.5))
    return chips


def simulate_12chip_pointing(product_path, *, pointing: FocalPlanePointingSpec,
                             chip_ids=None, bands=None, preset='csst_msc_v3',
                             orders=(0, 1, 2, 3), subarray_shape_yx=None,
                             subarray_origin_xy=(0, 0), n_exposures=4, exposure_time_s=150.0,
                             psf_mode='csst_optical_2d', apply_field_distortion=True,
                             detector_effects=None, n_workers=1, max_sources_per_chip=2000,
                             mag_limit=None, input_path=None, sed_dataset=None, output_dir=None,
                             write_fits=False, overwrite=False, seed=20261202,
                             dense_fallback_n_sources=None):
    """Render one chip at a time. Full-frame and FITS runs return chip summaries;
    in-memory subarray runs return image products. Dense fallback replaces a
    catalogue below the specified count with a seeded synthetic placement.
    """
    import h5py

    ids = _selected_chips(chip_ids)
    if bands is not None:
        wanted = {b.upper() for b in ([bands] if isinstance(bands, str) else bands)}
        if not wanted <= {'GU', 'GV', 'GI'}:
            raise ValueError('bands must be GU, GV or GI')
        ids = [i for i in ids if CHIP_CONF_PAIR[i][0] in wanted]
    if not ids:
        raise ValueError('no chips selected')
    _integer_at_least(max_sources_per_chip, 'max_sources_per_chip', 0)
    if dense_fallback_n_sources is not None:
        _integer_at_least(dense_fallback_n_sources, 'dense_fallback_n_sources', 0)
        if dense_fallback_n_sources > max_sources_per_chip:
            raise ValueError('dense_fallback_n_sources exceeds max_sources_per_chip')
    directory = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    if write_fits and directory is None:
        raise ValueError('write_fits requires output_dir')
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / 'pointing_manifest.json'
        if manifest.exists() and not overwrite:
            raise FileExistsError(manifest)
    product = Path(product_path).expanduser().resolve(strict=True)
    with h5py.File(product, 'r') as h:
        cat = h.get('catalog', h)
        ds = cat['parameters_desi']
        names = ds.attrs.get('columns', ds.attrs.get('name', ['RA','Dec','z_best','MAG_G','MAG_R','MAG_Z']))
        cols = [v.decode() if isinstance(v, bytes) else str(v) for v in names]
        ra, dec = ds[:, cols.index('RA')], ds[:, cols.index('Dec')]
        valid = cat['data_mask'][:].reshape(-1) != 2 if 'data_mask' in cat else np.ones(len(ds), bool)
        mags = {}
        if mag_limit is not None:
            for band in {CHIP_CONF_PAIR[i][0] for i in ids}:
                mags[band] = ds[:, cols.index({'GU':'MAG_G','GV':'MAG_R','GI':'MAG_Z'}[band])]
    projections = project_sky_to_12chips(ra, dec, pointing=pointing, chip_ids=ids,
                                         apply_field_distortion=apply_field_distortion)
    chips, summaries = {}, {}
    for chip, proj in projections.items():
        band, geom, wcs = proj['band'], proj['geometry'], proj['wcs']
        rows = proj['indices']
        keep = valid[rows]
        if mag_limit is not None:
            keep &= mags[band][rows] <= mag_limit
        rows = rows[keep]
        if len(rows) > max_sources_per_chip:
            raise ValueError(f'chip {chip} exceeds max_sources_per_chip={max_sources_per_chip}')
        use_dense = dense_fallback_n_sources is not None and len(rows) < dense_fallback_n_sources
        placement_seed, noise_seed = map(int, np.random.SeedSequence([seed, chip]).generate_state(2))
        if use_dense:
            local = PointingSpec(**asdict(pointing), reference_pixel_xy=tuple(wcs.wcs.crpix-1))
            mag_hi = min(22., float(mag_limit)) if mag_limit is not None else 22.
            mag_lo = min(17., mag_hi - 2.0)
            galaxies, metadata, _ = build_dense_pointing_catalog_from_cess(
                product, pointing=local, n_sources=dense_fallback_n_sources, seed=placement_seed,
                band=band, ccd_shape_yx=(geom.npix_y, geom.npix_x), sed_dataset=sed_dataset,
                subarray_origin_xy=subarray_origin_xy, subarray_shape_yx=subarray_shape_yx,
                input_path=input_path, mag_range=(mag_lo, mag_hi))
            if apply_field_distortion:
                distortion = CSSTFieldDistortion(chip)
                for galaxy, meta in zip(galaxies, metadata):
                    ideal = _ideal_pixel_positions(distortion, *galaxy.source_xy)
                    meta['ra_deg'], meta['dec_deg'] = map(float, wcs.pixel_to_world_values(*ideal))
        else:
            galaxies, metadata = [], []
            for r, x, y in zip(rows, proj['x_pix'][keep], proj['y_pix'][keep]):
                gal, meta = _catalog_galaxy(product, r, x, y, band, input_path, sed_dataset)
                galaxies.append(gal)
                metadata.append(meta)
        result = render_ccd_field(galaxies, band=band, preset=preset, orders=orders, chip_id=chip,
                                  ccd_shape_yx=subarray_shape_yx, origin_xy=subarray_origin_xy,
                                  n_exposures=n_exposures, exposure_time_s=exposure_time_s,
                                  psf_mode=psf_mode, apply_field_distortion=apply_field_distortion,
                                  detector_effects=detector_effects, n_workers=n_workers, seed=noise_seed,
                                  wcs=wcs, meta_rows=metadata)
        summary = result['summary']
        summary.update(chip_id=chip, chip_name=geom.chip_name, corners_radec=proj['corners_radec'].tolist(),
                       n_projected_sources=len(rows), dense_fallback=use_dense, placement_seed=placement_seed)
        if write_fits:
            path = directory / f'csst_{geom.chip_name}_{band}.fits'
            write_ccd_field_fits(path, result, overwrite=overwrite)
            summary['fits_path'] = str(path)
        summaries[chip] = summary
        chips[chip] = result if subarray_shape_yx is not None and not write_fits else summary
        del result
    summary = dict(n_chips=len(chips), seed=int(seed), product_path=str(product),
                   input_path=str(input_path) if input_path is not None else None,
                   sed_dataset=sed_dataset, mag_limit=mag_limit, max_sources_per_chip=max_sources_per_chip,
                   dense_fallback_n_sources=dense_fallback_n_sources, apply_field_distortion=apply_field_distortion,
                   n_rendered_sources=sum(v['n_rendered_sources'] for v in summaries.values()))
    info = dict(pointing=asdict(pointing), chips=chips, summary=summary)
    if directory is not None:
        with manifest.open('w' if overwrite else 'x') as output:
            json.dump(_json_safe(dict(info, chips=summaries)), output, indent=2, allow_nan=False)
    return info
