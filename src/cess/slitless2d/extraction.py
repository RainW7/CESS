"""Trace extraction and integrated photometry in detector electrons.

Arrays use [y, x]. A Boolean dq_mask selects usable pixels (True = good);
an integer DQ image selects pixels with no flags. Variances are in electron².
"""
from __future__ import annotations

import json
import math

import h5py
import numpy as np

from cess.photometry.measurement import MAG_DERIVATIVE, PLANCK_ERG_S, UJY_CGS, _abmag, _integrals
from .presets import get_csst_preset, load_cess_1d_source
from .source import Component, Sampling, component_bounds, render_static_separable_fft


def _inputs(image, variance, source, template, contamination, extra_variance, dq, area, time, width):
    if not np.all(np.isfinite([area, time, width])) or min(area, time, width) <= 0:
        raise ValueError('area, exposure time and aperture width must be finite and positive')
    data = np.asarray(image, float)
    if data.ndim != 2 or min(data.shape) == 0:
        raise ValueError('expected a nonempty 2D science image')
    for arr in (variance, source, template, contamination, extra_variance, dq):
        if arr is not None and np.shape(arr) != data.shape:
            raise ValueError('all image planes must match the science image shape')
    var = np.asarray(variance, float)
    if var.shape != data.shape:
        raise ValueError('variance must match the science image shape')
    if contamination is not None:
        data = data - contamination
    if extra_variance is not None:
        var = var + extra_variance
    good = np.isfinite(data) & np.isfinite(var) & (var > 0)
    if dq is not None:
        flags = np.asarray(dq)
        if flags.dtype.kind not in 'biu':
            raise ValueError('dq_mask must be a Boolean good mask or an integer DQ plane')
        good &= flags if flags.dtype.kind == 'b' else flags == 0
    source = None if source is None else np.asarray(source, float)
    if template is not None:
        template = np.asarray(template, float)
        if not np.isfinite(template).all():
            raise ValueError('spatial template must be finite')
        template = np.maximum(template, 0.)
    return data, var, good, source, template


def _estimate(data, var, source, profile, optimal):
    """Apply the same linear estimator to data and the noiseless expectation."""
    if not len(data):
        return np.nan, np.nan, np.nan, 0.
    if optimal:
        weight = profile / var
        denom = np.dot(profile, weight)
        if denom <= 0:
            return np.nan, np.nan, np.nan, 0.
        weight /= denom
        expected = np.dot(weight, source) if source is not None else np.nan
        return np.dot(weight, data), 1/denom, expected, profile.sum()**2 / np.dot(profile, profile)
    expected = source.sum() if source is not None else np.nan
    return data.sum(), var.sum(), expected, float(data.size)


def _trace_columns(order, shape, source_xy, origin_xy):
    ny, nx = shape
    geometry, response = order.geometry, order.response
    dx = np.arange(nx) + (origin_xy[0] - source_xy[0])
    lo, hi = geometry.dx_range
    ix = np.flatnonzero((lo <= dx) & (dx <= hi))
    wave = geometry.wavelength(dx[ix])
    supported = (response.wave_A[0] <= wave) & (wave <= response.wave_A[-1]) & np.isfinite(wave)
    ix, wave = ix[supported], wave[supported]
    _, ty, valid = geometry.offsets(wave)
    trace = ty + (source_xy[1] - origin_xy[1])
    keep = valid & (trace >= 0) & (trace <= ny-1)
    ix, wave, trace = ix[keep], wave[keep], trace[keep]
    # The inverse of a curved x projection is restricted to its unique branch.
    # Keep edge counts even when a half-pixel endpoint has no calibrated wavelength.
    full_bin = np.ones(ix.size, dtype=bool)
    if getattr(geometry, '_trace_matrix', None) is not None and len(geometry._projected_x) > 2:
        full_bin = (dx[ix]-.5 >= lo) & (dx[ix]+.5 <= hi)
    centers = dx[ix[full_bin]]
    width = np.full(ix.size, np.nan)
    width[full_bin] = np.abs(geometry.wavelength(centers+.5) - geometry.wavelength(centers-.5))
    sort = np.argsort(wave)
    return ix[sort], wave[sort], trace[sort], width[sort]


def _resample(native, target):
    target = np.asarray(target, float)
    if (target.ndim != 1 or len(target) < 2 or not np.all(np.isfinite(target)) or
            np.any(target <= 0) or np.any(np.diff(target) <= 0)):
        raise ValueError('target_wave_A must have at least two positive increasing centers')
    wave = native['wave_A']

    def interp(key):
        if not wave.size:
            return np.full(target.shape, np.nan)
        return np.interp(target, wave, native[key], left=np.nan, right=np.nan)

    scale = np.gradient(target) / interp('dlambda_A')
    root = np.sqrt(scale)
    out = dict(wave_A=target, flux_e_per_target_bin=interp('flux_e')*scale,
               expected_flux_e_per_target_bin=interp('expected_flux_e')*scale,
               fnu_ujy=interp('fnu_ujy'), fnu_err_ujy=interp('fnu_err_ujy')/root,
               expected_fnu_ujy=interp('expected_fnu_ujy'), snr=interp('snr')*root,
               expected_snr=interp('expected_snr')*root)
    valid = interp('valid_mask') == 1
    # Do not interpolate across a trace that exits and re-enters the cutout.
    for i in np.flatnonzero(np.abs(np.diff(native['ix'])) > 1):
        valid &= ~((wave[i] < target) & (target < wave[i+1]))
    for key, arr in out.items():
        if key != 'wave_A':
            arr[~valid] = np.nan
    out['valid_mask'] = valid
    return out


def extract_1d_spectrum(sci_minus_bkg, variance, *, order, source_xy, origin_xy=(0, 0),
                        area_cm2, total_time_s, method='optimal', half_width_pix=6.0,
                        spatial_profile_2d=None, source_2d=None, contamination_2d=None,
                        contamination_variance_2d=None, dq_mask=None, min_throughput=1e-4,
                        min_profile_coverage=0.25, target_wave_A=None):
    """Extract a spectrum sorted by increasing wavelength (Å).

    Boxcar fluxes are aperture electrons. Optimal weights use a profile normalized
    over the entire cutout column, recovering total column electrons. Resampling
    uses local linear interpolation and independent-bin noise-width scaling.
    """
    if method not in ('boxcar', 'optimal'):
        raise ValueError('method must be boxcar or optimal')
    if not 0 <= min_profile_coverage <= 1 or not np.isfinite(min_throughput) or min_throughput < 0:
        raise ValueError('invalid profile coverage or throughput threshold')
    data, var, good, source, template = _inputs(
        sci_minus_bkg, variance, source_2d, spatial_profile_2d, contamination_2d,
        contamination_variance_2d, dq_mask, area_cm2, total_time_s, half_width_pix)
    ix, wave, trace, width = _trace_columns(order, data.shape, source_xy, origin_xy)
    throughput = np.interp(wave, order.response.wave_A, order.response.efficiency)
    flux, var_e, expected, n_pix, fraction = np.full((5, len(ix)), np.nan)
    rows = np.arange(data.shape[0])
    optimal = method == 'optimal'
    for j, x in enumerate(ix):
        if template is None:
            optics = order.optics
            if hasattr(optics, 'kernel_2d'):
                kernel = optics.kernel_2d(wave[j], source_xy=source_xy, order=order.order)
                sigma = kernel.effective_sigma_pix()[1]
            elif hasattr(optics, 'sigma'):
                sigma = optics.sigma(wave[j])[1]
            else:
                sigma = max(1.2, half_width_pix / 2.5)
            p = np.exp(-.5*((rows-trace[j])/sigma)**2)
        else:
            p = template[:, x]
        if p.sum() > 0:
            p = p / p.sum()
        aperture = np.abs(rows-trace[j]) <= half_width_pix
        if not np.any(aperture):
            aperture[int(np.rint(trace[j]))] = True
        m = aperture & good[:, x]
        profile = p[m]
        fraction[j] = profile.sum()
        if optimal and fraction[j] < min_profile_coverage:
            n_pix[j] = 0.
            continue
        model = source[m, x] if source is not None else None
        flux[j], var_e[j], expected[j], n_pix[j] = _estimate(
            data[m, x], var[m, x], model, profile, optimal)
    err = np.sqrt(var_e)
    calibrated = (throughput >= min_throughput) & (throughput > 0) & (width > 0)
    conv = np.divide(PLANCK_ERG_S*wave, area_cm2*total_time_s*width*throughput*UJY_CGS,
                     where=calibrated, out=np.full_like(wave, np.nan))
    valid = calibrated & np.isfinite(err) & (err > 0)
    out = dict(method=method, order=int(order.order), wave_A=wave, ix=ix, y_trace=trace,
               dlambda_A=width, throughput=throughput, aperture_fraction_col=fraction,
               n_pix_col=n_pix, flux_e=flux, var_e=var_e, flux_err_e=err,
               expected_flux_e=expected, snr=flux/err, expected_snr=expected/err,
               fnu_ujy=flux*conv, fnu_err_ujy=err*conv, expected_fnu_ujy=expected*conv,
               valid_mask=valid)
    for key in ('snr', 'expected_snr'):
        values = out[key][valid & np.isfinite(out[key])]
        out['mean_'+key] = float(values.mean()) if values.size else np.nan
        out['median_'+key] = float(np.median(values)) if values.size else np.nan
    if target_wave_A is not None:
        out['resampled'] = _resample(out, target_wave_A)
    return out


def _zero_geometry(order, source_xy, origin_xy):
    wave, throughput = order.response.wave_A, order.response.efficiency
    if not np.any(throughput > 0):
        raise ValueError('zero-order response must have positive throughput')
    mid = np.average(wave, weights=throughput)
    tx, ty, _ = order.geometry.offsets(mid)
    dx, _, _ = order.geometry.offsets(wave[throughput > 0])
    return (float(source_xy[0]+tx-origin_xy[0]), float(source_xy[1]+ty-origin_xy[1]),
            float(np.ptp(dx)), float(np.max(np.abs(dx-tx))))


def measure_0th_order_snr(sci_minus_bkg, variance, *, order0, source_xy, origin_xy=(0, 0),
                          area_cm2, total_time_s, method='aperture', aperture_radius_pix=5.0,
                          elliptical_params=None, template_2d=None, source_2d=None,
                          contamination_2d=None, contamination_variance_2d=None, dq_mask=None,
                          return_trace=False):
    """Measure integrated zero-order flux, optionally returning column photometry.

    The default circle covers the supplied radius and the dispersed response
    centers. For an explicit ellipse the radius is the semimajor axis, with
    (minor/major, PA counterclockwise from detector +x). Template normalization
    refers to the supplied cutout. The image includes the full photometric aperture
    in a matched-area comparison.
    """
    if method not in ('aperture', 'optimal'):
        raise ValueError('method must be aperture or optimal')
    optimal = method == 'optimal'
    template = source_2d if template_2d is None else template_2d
    if optimal and template is None:
        raise ValueError('optimal photometry requires template_2d or source_2d')
    data, var, good, source, template = _inputs(
        sci_minus_bkg, variance, source_2d, template, contamination_2d,
        contamination_variance_2d, dq_mask, area_cm2, total_time_s, aperture_radius_pix)
    xc, yc, span, extent = _zero_geometry(order0, source_xy, origin_xy)
    y, x = np.ogrid[:data.shape[0], :data.shape[1]]
    if elliptical_params is None:
        m = (x-xc)**2 + (y-yc)**2 <= max(aperture_radius_pix, extent)**2
    else:
        q, pa = elliptical_params
        if not 0 < q <= 1 or not np.isfinite(pa):
            raise ValueError('require finite PA and 0 < axis ratio <= 1')
        c, s = np.cos(np.deg2rad(pa)), np.sin(np.deg2rad(pa))
        u, v = (x-xc)*c + (y-yc)*s, -(x-xc)*s + (y-yc)*c
        m = u**2 + (v/q)**2 <= aperture_radius_pix**2
    m &= good
    p = None
    fraction = 1.
    if template is not None:
        norm = template.sum()
        p = template/norm if norm > 0 else np.zeros_like(template)
        fraction = float(p[m].sum())
    counts, var_e, expected, n_pix = _estimate(data[m], var[m], source[m] if source is not None else None,
                                               p[m] if p is not None else None, optimal)
    err = np.sqrt(var_e)
    eff, _ = _integrals(order0.response.wave_A, None, order0.response.efficiency)
    conv = area_cm2 * total_time_s * (1 if optimal else fraction) * eff * UJY_CGS / PLANCK_ERG_S
    fnu = counts / conv if conv > 0 else np.nan
    snr = counts / err
    out = dict(method=method, order=0, centroid_xy=(xc, yc), dx_span_pix=span,
               observed_counts_e=counts, expected_counts_e=expected, variance_e2=var_e,
               n_pixels=n_pix, aperture_fraction=fraction, snr=snr, expected_snr=expected/err,
               observed_flux_ujy=fnu, flux_err_ujy=err / conv if conv > 0 else np.nan,
               observed_mag=_abmag(fnu*UJY_CGS), mag_err=MAG_DERIVATIVE/snr if snr > 0 else np.nan)
    if return_trace:
        ix = np.flatnonzero(m.any(axis=0))
        values = np.full((len(ix), 4), np.nan)
        for j, col in enumerate(ix):
            keep = m[:, col]
            profile = p[keep, col] if optimal else None
            if optimal and p[:, col].sum() > 0:
                profile = profile / p[:, col].sum()
            model = source[keep, col] if source is not None else None
            values[j] = _estimate(data[keep, col], var[keep, col], model, profile, optimal)
        obs, v, exp, pixels = values.T
        out['trace'] = dict(ix=ix, observed_counts_e=obs, variance_e2=v, expected_counts_e=exp,
                            n_pixels=pixels, snr=obs/np.sqrt(v), expected_snr=exp/np.sqrt(v))
    return out


def _reference_row(h, row, band):
    spec = h[f'spectra/{band}']
    first = {key: spec[key][row] for key in ('flux_elec', 'snr', 'flux_ujy', 'spec_mask',
                                               'snr_mask', 'sky_rate_e_s_pixel', 'flux_ujy_model', 'ferr') if key in spec}
    first['wave'] = spec['wave'][:]
    first['flux_ujy_definition'] = str(spec['flux_ujy'].attrs.get('definition', ''))
    cat = h.get('catalog', h)
    extraction = cat.get('spectral_extraction', {})
    from cess.io.products import extraction_index
    index = extraction_index(extraction, row, band) if extraction else row
    aperture = {k: float(extraction[k][index]) for k in ('spatial_pixels', 'source_fraction')
                if k in extraction}
    grism = cat.get('parameters_grism', h.get('parameters_grism'))
    keys = (band.lower() + '_snr_mean', band.lower() + '_wave_off')
    if isinstance(grism, h5py.Dataset):
        columns = [v.decode() if isinstance(v, bytes) else str(v)
                   for v in grism.attrs.get('columns', grism.attrs.get('name', []))]
        for key in keys:
            if key in columns:
                aperture[key] = float(grism[row, columns.index(key)])
    elif grism is not None:
        aperture.update({key: float(grism[key][row]) for key in keys if key in grism})
    zero = h.get(f'zero_order/{band}', {})
    phot = {key: float(zero[key][row]) for key in
            ('source_counts_e', 'expected_snr', 'snr', 'n_pixels', 'aperture_fraction', 'model_mag',
             'sky_counts_e', 'variance_e2', 'total_exposure_s', 'read_variance_e2') if key in zero}
    config = json.loads(h['provenance'].attrs.get('config_json', '{}')) if 'provenance' in h else {}
    return first, aperture, phot, config


def _comparison_stamp(comp, order, inst, xy, time, reads, sky, rng, aperture_radius=None):
    optical = dict(field_distortion=inst.field_distortion, order_num=order.order)
    sampling = Sampling()
    args = (comp, order.response, order.optics, order.geometry)
    xa, ya, xb, yb = component_bounds(*args, xy, sampling, **optical)
    if aperture_radius is not None:
        xc, yc, _, span_radius = _zero_geometry(order, xy, (0, 0))
        r = max(aperture_radius, span_radius)
        xa, ya = min(xa, math.floor(xc-r)), min(ya, math.floor(yc-r))
        xb, yb = max(xb, math.ceil(xc+r)+1), max(yb, math.ceil(yc+r)+1)
    image = render_static_separable_fft(*args, source_xy=xy, origin_xy=(xa, ya), shape=(yb-ya, xb-xa),
                                        area_cm2=inst.area_cm2, total_time_s=time, sampling=sampling,
                                        **optical)
    background = (sky + inst.dark_current_e_s_pix)*time
    mean = image + background
    rn = inst.read_noise_per_exp_e * np.sqrt(reads)
    data = rng.poisson(mean) - background + rng.normal(0, rn, image.shape)
    kwargs = dict(source_xy=xy, origin_xy=(xa, ya), area_cm2=inst.area_cm2,
                  total_time_s=time, source_2d=image)
    return data, mean + rn**2, kwargs


def _as_json(value):
    if isinstance(value, dict):
        return {k: _as_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _as_json(value.tolist())
    if isinstance(value, np.generic):
        return _as_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _ratio(a, b):
    return float(a/b) if np.isfinite(b) and b != 0 else np.nan


def compare_2d_extraction_to_cess1d(product_path, row, *, band='GI', preset='cess_v09',
                                    psf_mode='cess_ree80', apply_field_distortion=False,
                                    chip_id=None, side='right', source_xy=(6000.0, 4616.0),
                                    n_exposures=4, exposure_time_s=150.0, seed=20261202,
                                    input_path=None, re_definition='circularized', return_arrays=False,
                                    custom_aperture_radius_pix: float | None = None, sed_dataset=None,
                                    linked_rows=None):
    """Compare one row on the common supported CESS wavelength grid.

    First-order ratios use observed S/N on identical bins, without an S/N cut.
    Expected ratios also report the reference with the diagonal WCE variance
    reduction removed. The Kron-like circular aperture defaults to 2.5 Re.
    Flux closure compares integrated noiseless optimal f_nu to stored incident
    f_nu over those bins. Zero-order closure compares expected aperture counts.
    Its exposure and aperture follow the stored photometry when available.
    The cess_v09 comparison uses the row's stored sky rates for each order.
    """
    band = band.upper()
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    with h5py.File(product_path, 'r') as h:
        cat = h.get('catalog', h)
        if row < 0 or row >= len(cat['parameters_desi']):
            raise ValueError('row outside the CESS catalogue')
        if 'data_mask' in cat and cat['data_mask'][row] == 2:
            raise ValueError(f'CESS row {row} is marked invalid')
        ref, aperture, phot, config = _reference_row(h, row, band)
    # Structured products distinguish incident f_nu from a flux already
    # redistributed by morphology and scaled by the 1D extraction aperture.
    use_model = 'incident' not in ref['flux_ujy_definition'].lower()
    src = load_cess_1d_source(product_path, row, band=band, input_path=input_path,
                              re_definition=re_definition, use_model_flux=use_model, sed_dataset=sed_dataset,
                              linked_rows=linked_rows)
    inst = get_csst_preset(band=band, preset=preset, n_exposures=n_exposures,
                           exposure_time_s=exposure_time_s, chip_id=chip_id,
                           psf_mode=psf_mode, apply_field_distortion=apply_field_distortion)
    comp = Component(src['morphology'], src['spectrum'])
    orders = {o.order: o for o in inst.make_order_factory(orders=(0, 1), side=side)(source_xy)}
    first, zero = orders[1], orders[0]
    wave = ref['wave']
    half = aperture.get('spatial_pixels', np.nan)/2
    if not np.isfinite(half) or half <= 0:
        half = max(3.5, 2.5*comp.morphology.re_pixel)
    sky1 = sky0 = inst.sky_rate_e_s_pix
    if preset == 'cess_v09' and np.isfinite(ref.get('sky_rate_e_s_pixel', np.nan)):
        sky1 = float(ref['sky_rate_e_s_pixel'])
    rng = np.random.default_rng(seed)
    data, var, kwargs = _comparison_stamp(comp, first, inst, source_xy, inst.total_exposure_s,
                                           inst.n_exposures, sky1, rng)
    spectra = {m: extract_1d_spectrum(data, var, order=first, half_width_pix=half, method=m,
                                      spatial_profile_2d=kwargs['source_2d'], target_wave_A=wave,
                                      **kwargs)['resampled'] for m in ('boxcar', 'optimal')}
    box, opt = spectra['boxcar'], spectra['optimal']
    throughput = np.interp(wave, first.response.wave_A, first.response.efficiency, left=0, right=0)
    common = (np.asarray(ref['spec_mask'], bool) & (throughput >= .01*max(first.response.efficiency))
              & np.isfinite(ref['snr']) & box['valid_mask'] & opt['valid_mask'])
    def mean(values):
        return np.mean(values[common]) if common.any() else np.nan
    s_box, s_opt, s_ref = map(mean, (box['snr'], opt['snr'], ref['snr']))
    wave_off = aperture.get(band.lower() + '_wave_off', 0.)
    frac = wave_off - math.floor(wave_off)
    factor = (1. - frac)**2 + frac**2
    expected_ref = ref['snr']
    if 'flux_ujy_model' in ref and 'ferr' in ref:
        err = ref['ferr']
        expected_ref = np.divide(ref['flux_ujy_model'], err, out=np.full(err.shape, np.nan),
                                 where=np.isfinite(err) & (err > 0))
    b_exp, o_exp, ref_exp = map(mean, (box['expected_snr'], opt['expected_snr'], expected_ref))
    native_exp = mean(expected_ref * math.sqrt(factor))
    flux_use = common & np.isfinite(ref['flux_ujy'])
    widths = np.gradient(wave)[flux_use]
    flux_ratio = _ratio(np.dot(opt['expected_fnu_ujy'][flux_use], widths),
                        np.dot(ref['flux_ujy'][flux_use], widths))

    npix = phot.get('n_pixels', np.nan)
    radius = math.sqrt(npix/np.pi) if np.isfinite(npix) and npix > 0 else max(3.5, 2*comp.morphology.re_pixel)
    kron = max(3.5, 2.5*comp.morphology.re_pixel) if custom_aperture_radius_pix is None else float(custom_aperture_radius_pix)
    if not math.isfinite(kron) or kron <= 0:
        raise ValueError('custom_aperture_radius_pix must be positive and finite')
    time0 = phot.get('total_exposure_s', np.nan)
    stored_reads = config.get('zero_order_exposures', {})
    stored_reads = stored_reads.get(band) if isinstance(stored_reads, dict) else stored_reads
    if not np.isfinite(time0) or time0 <= 0:
        time0 = (inst.total_exposure_s if stored_reads is None
                 else stored_reads * float(config.get('expt', exposure_time_s)))
    reads0 = stored_reads if stored_reads is not None else max(1, round(time0/exposure_time_s))
    if preset == 'cess_v09' and npix > 0 and np.isfinite(phot.get('sky_counts_e', np.nan)):
        sky0 = phot['sky_counts_e'] / (npix*time0)
    data, var, kwargs = _comparison_stamp(comp, zero, inst, source_xy, time0, reads0,
                                           sky0, rng, aperture_radius=max(radius, kron))
    measures = {m: measure_0th_order_snr(data, var, order0=zero, method=m, aperture_radius_pix=radius,
                                          **kwargs) for m in ('aperture', 'optimal')}
    # An explicit circle keeps the aperture at exactly kron even for a long zero-order trace.
    measures['kron_aperture'] = measure_0th_order_snr(
        data, var, order0=zero, aperture_radius_pix=kron, elliptical_params=(1., 0.), **kwargs)
    k = measures['kron_aperture']['expected_snr']
    a, o = measures['aperture']['expected_snr'], measures['optimal']['expected_snr']
    zref = phot.get('expected_snr', np.nan)
    summary = dict(product_path=str(product_path), row=int(row), source_id=src['source_id'],
                   band=band, preset=preset, psf_mode=psf_mode, apply_field_distortion=apply_field_distortion,
                   chip_id=inst.chip_id, side=side, source_xy=source_xy, seed=seed,
                   re_definition=re_definition, sed_provenance=src['spectrum'].provenance,
                   exposure_s_order1=inst.total_exposure_s, exposure_s_order0=time0,
                   n_exposures_order1=inst.n_exposures, n_exposures_order0=reads0,
                   reference_expnum=config.get('expnum'), reference_expt=config.get('expt'),
                   sky_rate_order1_e_s_pixel=sky1, sky_rate_order0_e_s_pixel=sky0,
                   half_width_pix=half, aperture_radius_pix=radius, reference_extraction=aperture,
                   reference_zero_order=phot, zero_order=measures,
                   n_common_bins=int(common.sum()), n_reference_bins=len(wave),
                   wave_off_pix=wave_off, wce_variance_factor=factor,
                   snr1_boxcar_expected_mean=b_exp, snr1_optimal_expected_mean=o_exp,
                   snr1_cess1d_expected_mean=ref_exp, snr1_cess1d_unresampled_expected_mean=native_exp,
                   snr1_boxcar_over_cess1d_unresampled=_ratio(b_exp, native_exp),
                   snr1_optimal_over_cess1d_unresampled=_ratio(o_exp, native_exp),
                   snr1_optimal_over_boxcar_expected=_ratio(o_exp, b_exp),
                   kron_aperture_radius_pix=kron, snr0_kron_expected=k,
                   snr0_kron_over_cess1d=_ratio(k, zref), snr0_optimal_over_kron=_ratio(o, k),
                   snr1_boxcar_mean=s_box, snr1_optimal_mean=s_opt, snr1_cess1d_mean=s_ref,
                   snr1_boxcar_over_cess1d=_ratio(s_box, s_ref), snr1_optimal_over_cess1d=_ratio(s_opt, s_ref),
                   snr1_optimal_over_boxcar=_ratio(s_opt, s_box),
                   snr0_aperture_expected=a, snr0_optimal_expected=o, snr0_cess1d_expected=zref,
                   snr0_aperture_over_cess1d=_ratio(a, zref), snr0_optimal_over_cess1d=_ratio(o, zref),
                   snr0_optimal_over_aperture=_ratio(o, a), order1_flux_closure_ratio=flux_ratio,
                   order0_counts_closure_ratio=_ratio(measures['aperture']['expected_counts_e'],
                                                      phot.get('source_counts_e', np.nan)))
    if 'flux_elec' in ref:
        use = common & np.isfinite(ref['flux_elec'])
        summary['order1_boxcar_counts_closure_ratio'] = _ratio(
            box['expected_flux_e_per_target_bin'][use].sum(), ref['flux_elec'][use].sum())
    summary['order0_total_counts_closure_ratio'] = _ratio(
        measures['optimal']['expected_counts_e'] * phot.get('aperture_fraction', np.nan),
        phot.get('source_counts_e', np.nan))
    if return_arrays:
        summary.update(spectra=spectra, reference_spectrum=ref, common_mask=common)
    return _as_json(summary)
