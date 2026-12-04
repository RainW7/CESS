"""Pointing-based multi-order, multi-source observations with one noise draw."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

from .scene import compose_scene, Stamp, _pair
from .source import Component, Sampling, component_bounds, render_component


@dataclass(frozen=True)
class Galaxy:
    source_id: str
    source_xy: tuple[float, float]
    components: tuple[Component, ...]

    def __post_init__(self):
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError('source_id must be nonempty text')
        if np.shape(self.source_xy) != (2,) or not np.isfinite(self.source_xy).all():
            raise ValueError('source_xy must be a finite pair')
        if not self.components or any(not isinstance(c, Component) for c in self.components):
            raise ValueError('Galaxy requires at least one Component')


def make_tan_wcs(*, ra_deg, dec_deg, pixel_scale_arcsec, reference_pixel_xy, roll_deg=0.):
    """Explicit ideal TAN projection, no focal-plane distortion/calibration.

    Zero-based pixel centres; at roll=0, +x is west and +y is north. roll is
    the position angle of detector +y east of north. RA is ICRS degrees.
    """
    from astropy.wcs import WCS
    vals = [ra_deg, dec_deg, pixel_scale_arcsec, *reference_pixel_xy, roll_deg]
    if (len(reference_pixel_xy) != 2 or not np.isfinite(vals).all() or
            not 0 <= ra_deg < 360 or not -90 < dec_deg < 90 or pixel_scale_arcsec <= 0):
        raise ValueError('Invalid explicit TAN pointing')
    angle, scale = np.deg2rad(roll_deg), pixel_scale_arcsec/3600
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.cunit = ['deg', 'deg']
    wcs.wcs.radesys = 'ICRS'
    wcs.wcs.crval = [ra_deg, dec_deg]
    wcs.wcs.crpix = np.asarray(reference_pixel_xy)+1
    wcs.wcs.cd = scale*np.array([[-np.cos(angle), np.sin(angle)],
                                  [np.sin(angle), np.cos(angle)]])
    return wcs


def render_observation(galaxies, order_factory, *, shape_yx, origin_xy=(0, 0),
                       area_cm2, total_time_s, background_electrons,
                       read_noise_electrons, seed, sampling=Sampling(),
                       inward=None, max_memory_mb=2048, save_order_images=True, field_distortion=None):
    """Render finite stamps, add all expectations, then draw detector noise once.

    ``order_factory(source_xy)`` returns explicit per-source spectral orders,
    allowing field-dependent legacy coefficients. Off-detector source centres
    are retained when any finite order footprint reaches the detector.
    ``records`` preserves every supplied source and skipped order, with reasons.
    No claim of catalogue completeness or actual CSST CCD geometry is made.
    """
    shape, origin = _pair(shape_yx, 'shape_yx', positive=True), _pair(origin_xy, 'origin_xy')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Nonnegative integer seed required')
    if not np.isfinite(max_memory_mb) or max_memory_mb <= 0:
        raise ValueError('max_memory_mb must be positive')
    galaxies = list(galaxies)
    if len({g.source_id for g in galaxies}) != len(galaxies):
        raise ValueError('Duplicate source IDs in observation')
    sample_orders = list(order_factory(galaxies[0].source_xy if galaxies else (0., 0.)))
    numbers = [o.order for o in sample_orders]
    if not numbers or len(set(numbers)) != len(numbers):
        raise ValueError('Need nonempty unique spectral orders')
    pixels = int(shape[0])*int(shape[1])
    # Conservative live-array estimate; packet work buffers are bounded separately.
    estimate = pixels*8*(10+(len(numbers) if save_order_images else 0))/2**20+128
    if estimate > max_memory_mb:
        raise ValueError(f'Estimated image memory {estimate:.0f} MiB exceeds explicit cap {max_memory_mb} MiB')
    total = np.zeros(shape, float)
    order_images = {order: np.zeros(shape, float) for order in numbers} if save_order_images else {}
    records = []
    x0,y0 = origin
    for galaxy in galaxies:
        orders = list(order_factory(galaxy.source_xy))
        if [o.order for o in orders] != numbers:
            raise ValueError('Order factory must preserve order identifiers and sequence')
        if inward is not None:
            orders = inward.orient(orders, galaxy.source_xy)
        record = {'source_id': galaxy.source_id, 'source_xy': list(galaxy.source_xy), 'orders': []}
        for order in orders:
            budgets = []
            for component in galaxy.components:
                xa,ya,xb,yb = component_bounds(component, order.response, order.optics,
                    order.geometry, galaxy.source_xy, sampling, field_distortion=field_distortion, order_num=order.order)
                xa,ya,xb,yb = max(xa,x0),max(ya,y0),min(xb,x0+shape[1]),min(yb,y0+shape[0])
                if xa >= xb or ya >= yb:
                    budgets.append({'component': component.name, 'status': 'outside finite footprint',
                                    'captured_e': 0., 'infinite_tail_not_rendered': True})
                    continue
                image,budget = render_component(component, order.response, order.optics, order.geometry,
                    source_xy=galaxy.source_xy, shape=(yb-ya,xb-xa), origin_xy=(xa,ya),
                    area_cm2=area_cm2, total_time_s=total_time_s, sampling=sampling,
                    field_distortion=field_distortion, order_num=order.order)
                view = np.s_[ya-y0:yb-y0,xa-x0:xb-x0]
                total[view] += image
                if save_order_images:
                    order_images[order.order][view] += image
                budgets.append(budget)
            record['orders'].append({'order': order.order, 'label': order.label, 'components': budgets})
        records.append(record)
    rng = np.random.default_rng(seed)
    scene = compose_scene([Stamp(total, origin)], shape, origin_xy=origin,
        background_electrons=background_electrons, read_noise_electrons=read_noise_electrons, rng=rng)
    return scene, order_images, {'sources': records, 'seed': int(seed),
        'rng': 'numpy.random.default_rng/PCG64', 'numpy_version': np.__version__,
        'area_cm2': float(area_cm2), 'exposure_seconds': float(total_time_s),
        'memory_estimate_mib': estimate, 'orders': numbers,
        'inward_dispersion': None if inward is None else {'split_x': inward.split_x, 'provenance': inward.provenance},
        'noise_model': 'sum all source/order expectations, Poisson(source+sky+dark), one Gaussian read draw',
        'scope': 'conditional finite-footprint model; no completeness or calibrated-CSST assertion'}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        if np.isnan(value):
            raise ValueError('NaN in provenance')
        return '+inf' if value > 0 else '-inf'
    return value


def write_observation(path, scene, order_images, provenance, *, wcs=None):
    """Exclusive multi-order FITS output; no overwrite of earlier science files.

    SCI contains background; SOURCE and ORDER images are noise-free electrons.
    EXPECTED and VARIANCE are simulation expectations, NOT inference inputs.
    WCS maps undispersed sky positions; dispersed pixel wavelength additionally
    requires source/order trace, explicitly stored in provenance.
    """
    from astropy.io import fits
    primary = fits.PrimaryHDU()
    primary.header['MODEL'] = 'CESS2D-conditional'
    primary.header['EXPTIME'] = float(provenance['exposure_seconds'])
    hdus = [primary]
    fields = [('SCI', scene.observed_electrons, 'electron'),
              ('SOURCE', scene.source_electrons, 'electron'),
              ('EXPECTED', scene.expected_electrons, 'electron'),
              ('BACKGROUND', scene.background_electrons, 'electron'),
              ('VARIANCE', scene.variance_electrons2, 'electron2')]
    fields += [(f'ORDER_{order:+d}', a, 'electron') for order,a in order_images.items()]
    for name, array, unit in fields:
        header = fits.Header() if wcs is None else wcs.to_header()
        if wcs is not None:
            header['CRPIX1'] -= scene.origin_xy[0]
            header['CRPIX2'] -= scene.origin_xy[1]
        header['BUNIT'] = unit
        header['X0'],header['Y0'] = scene.origin_xy
        header['WCSROLE'] = 'undispersed reference positions'
        hdus.append(fits.ImageHDU(array, header=header, name=name))
    encoded = json.dumps(_json_safe(provenance), sort_keys=True, allow_nan=False).encode('utf-8')
    hdus.append(fits.ImageHDU(np.frombuffer(encoded, dtype=np.uint8), name='PROVENANCE'))
    descriptor = os.open(Path(path), os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o666)
    with os.fdopen(descriptor, 'wb') as stream:
        fits.HDUList(hdus).writeto(stream, checksum=True)
