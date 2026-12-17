"""Shared preparation and writers for standard and paired simulations.

Tuple unpacking and source-loop decisions stay in each runner.
Operations are supplied by that runner at task time so its public bindings and
the existing monkeypatch hooks retain their meaning. No resources load here at
import time and no random stream or configuration state is kept in this module.
"""
import numpy as np
from scipy.interpolate import interp1d

from cess.config import ADAPTIVE_MODES
from cess.instrument.spectral import output_pixel_count
from cess.pipeline.support import load_sky_table


BANDS = ('GU', 'GV', 'GI')
PHOTOMETRIC_BANDS = ('nuv', 'u', 'g', 'r', 'i', 'z', 'y')


def validate_output_layout(layout):
    """Reject an unsupported storage layout before any scientific calculation."""
    if layout not in ('legacy', 'structured'):
        raise ValueError('output_layout must be legacy or structured')
    return layout


def finalize_product(handle, layout):
    """Finalize a newly written product inside its atomic publication scope.

    The structured layout moves HDF5 objects, retaining values, dtypes and
    dataset attributes without recalculation or a second spectral data copy.
    """
    validate_output_layout(layout)
    if layout == 'structured':
        from cess.io.products import structure_product
        structure_product(handle)


def prepare_resources(settings, legacy_axes, photometry, include_zero, operations):
    """Load existing cached resources and the explicitly selected profile model."""
    operations['configure_morphology'](settings)
    context = None
    widthlib = heightlib = None
    axes = legacy_axes
    noise_options = {}
    mode = settings['spectral_extraction']['mode']
    if mode in ADAPTIVE_MODES:
        from cess.morphology.fast_mge import basis_provenance
        provenance = basis_provenance()
        noise_options = dict(normalize_morphology_kernel=False,
                             extraction_weighting='optimal' if mode == 'mge_optimal' else 'boxcar',
                             aperture_correct=mode == 'mge_adaptive_boxcar')
    elif mode == 'mge_strip':
        from cess.morphology.runtime import load_mge_source_library
        context = load_mge_source_library(settings)
        provenance = context['provenance']
        noise_options = {'normalize_morphology_kernel': False}
    else:
        widthlib, heightlib, axes, provenance = operations['load_profile_libraries'](settings, legacy_axes)
    cached = operations['cached_table']
    for key in ('min_calibration_throughput', 'sky_estimation_n_pixels'):
        if key in settings:
            noise_options[key] = settings[key]
    bkg = load_sky_table(settings['bkg_spec_path'], table_reader=cached,
                         constants_standard=settings.get('constants_standard', 'legacy'))
    options = {'clip_negative': True} if settings.get('response_clip_negative') else {}
    sky_orders = {band: [operations['throughput_arrays'](cached(path), **options)
                         for path in settings.get(band.lower() + '_sky_order_paths', [])]
                  for band in BANDS}
    first = {band: cached(settings[band.lower() + 'tp_path']) for band in BANDS}
    zero = {band: cached(settings[band.lower() + 'tp0_path']) for band in BANDS} if include_zero else {}
    curves = {band: {'first': operations['throughput_arrays'](first[band], **options)} for band in BANDS}
    zero_proxy = include_zero and settings.get('simulate_zero_order_1d_spectra', True)
    if zero_proxy:
        for band in BANDS:
            curves[band]['zero_legacy'] = operations['throughput_arrays'](zero[band], **options)
    interpolators = {band: {key: operations['throughput_interpolator'](table, **options)
        for key, table in [('first', first[band])] +
            ([('zero_legacy', zero[band])] if zero_proxy else [])} for band in BANDS}
    photometric = {band: cached(settings[band + 'tp_path']) for band in PHOTOMETRIC_BANDS} if photometry else {}
    return dict(mge_context=context, widthlib=widthlib, heightlib=heightlib,
                axes=axes, profile_provenance=provenance,
                morphology_noise_options=noise_options, bkg=bkg,
                background_interpolator=interp1d(bkg['wavelength'], bkg['fnu']),
                response_curves=curves, sky_orders=sky_orders, interpolators=interpolators,
                zero_tables=zero, photometric_tables=photometric)


def prepare_input(engine, selected, settings, resources, operations):
    """Prepare the selected source interval without changing the forward model."""
    from cess.io.catalog_adapter import catalog_adapter
    from cess.io.input_quality import input_quality_flags, redshift_mismatch_mask
    spectra = catalog_adapter(selected.handle, settings).read(selected.selection, settings)
    parameters, flux, redshift = spectra.parameters, spectra.flux, spectra.redshift
    optional_mag_z = (parameters.meta.get('missing_mag_z', False)
                      and settings.get('morphology_sampling_model') == 'vdw14_physical')
    quality = input_quality_flags(parameters, flux, redshift, optional_mag_z=optional_mag_z)
    if spectra.invalid_lines:
        quality[list(spectra.invalid_lines)] |= np.uint32(64)
    rejected = quality != 0
    if rejected.any():
        # Only a private in-memory copy is masked. The HDF5 input and cached
        # source arrays retain their original values and row ordering.
        flux = flux.copy()
        flux[rejected] = np.nan
    bands = {}
    masks = []
    design = settings['spectral_extraction']
    padding = (design.get('max_kernel_radius', design.get('kernel_radius_pixels', 64))
               if settings.get('morphology_edge_padding') else 0)
    if settings.get('morphology_edge_padding') and settings.get('wce_model', {}).get('mode') == 'wavelength_shift':
        padding += max(4, int(np.ceil(5 * settings['wce_model']['zero_point_sigma_pix'])) + 2)
    buffer_options = {'pad_pixels': padding} if padding else {}
    if spectra.lines:
        # Analytic lines have intrinsic velocity dispersion but no upstream
        # instrumental LSF. Apply the full instrument LSF to that component.
        from copy import copy
        line_engine = copy(engine)
        line_engine.config = dict(engine.config, template_lsf={'mode': 'delta'})
    for band in BANDS:
        options = dict(grism=band, fwhm=settings[band.lower() + '_ree80'],
                       responses=resources['response_curves'][band], **buffer_options)
        wave, incident, valid, invalid, folded = engine.kernels_convolve(
            spectra.wave, flux, redshift, **options)
        for i, (grid, line) in spectra.lines.items():
            if not valid[i]:
                continue
            _, extra, covered, _, weighted = line_engine.kernels_convolve(
                grid, line[None, :], redshift[i:i+1], **options)
            if not covered[0]:
                valid[i], invalid[i] = False, True
                continue
            incident[i] += extra[0]
            for key in folded:
                folded[key][i] += weighted[key][0]
        pad = (len(wave) - output_pixel_count(settings, band)) // 2 if padding else 0
        science = slice(pad, len(wave) - pad)
        padded_rates = {key: engine.response_electron_rate(wave, value * 1.e-29)
                        for key, value in folded.items()} if pad else {}
        bands[band] = dict(wave=wave[science], incident=incident[:, science],
                           folded={key: value[:, science] for key, value in folded.items()},
                           padded_rates=padded_rates, pad=pad)
        masks.append((valid, invalid))
    per_band = settings.get('band_mask_policy') == 'per_band'
    if per_band:
        valid = np.logical_or.reduce([v for v, _ in masks])
    else:
        valid, invalid = operations['combine_band_masks'](masks, len(selected['ID']))
    quality[(quality == 0) & ~valid] |= np.uint32(256)
    valid &= quality == 0
    invalid = ~valid
    for band, (covered, _) in zip(BANDS, masks):
        data = bands[band]
        data['valid'] = valid & covered if per_band else valid
        for spectrum in (data['incident'], *data['folded'].values()):
            spectrum[~data['valid']] = np.nan
        if settings.get('line_detection_model') == 'matched_filter_snr':
            data['line_fwhm_aa'] = np.full(len(valid), np.nan)
    bkg = resources['bkg']
    reference = {band: {key: engine.native_sky_rate(
        0., 0., bkg['wavelength'], bkg['fnu'], native_wave, response,
        apply_position_scale=False)
        for key, (native_wave, response) in resources['response_curves'][band].items()}
        for band in BANDS}
    for band, orders in resources['sky_orders'].items():
        if orders:
            reference[band]['first'] = sum(engine.native_sky_rate(
                0., 0., bkg['wavelength'], bkg['fnu'], wave, response, apply_position_scale=False)
                for wave, response in orders)
    sky_rates = {band: {key: np.full(len(selected['ID']), np.nan)
                       for key in resources['response_curves'][band]} for band in BANDS}
    for band in BANDS:
        data = bands[band]
        data['response'] = {key: function(data['wave'])
                            for key, function in resources['interpolators'][band].items()}
        data['background_fnu'] = resources['background_interpolator'](data['wave'])
        if data['pad']:
            pad = data['pad']
            for rate in data['padded_rates'].values():
                rate[~data['valid']] = np.nan
            data['source_rates'] = {k: v[:, pad:-pad] for k, v in data['padded_rates'].items()}
        else:
            data['source_rates'] = {key: engine.response_electron_rate(data['wave'], value * 1.e-29)
                                    for key, value in data['folded'].items()}
        data['fnu'] = data['incident'] * 1.e-29
    return dict(spec_name=spectra.spec_name, spectra=spectra, paired=not resources['zero_tables'],
                redshift_mismatch_mask=redshift_mismatch_mask(parameters, redshift),
                redshift=redshift, bands=bands, mask=valid, mask_nan=invalid,
                sky_reference=reference, sky_rates=sky_rates, parameters=parameters,
                input_quality_flags=quality, optional_mag_z=optional_mag_z)


def prepare_source_profile(engine, morphology, settings, resources, prepared,
                           index, row_rng, apply_morphology, operations):
    """Use the original draw and lookup order; return original sampled values."""
    row = prepared['parameters'][index]
    ra, dec = row['RA'], row['DEC']
    scale = 1.
    if settings['background_mode'] != 'fixed_template':
        scale = 10. ** (0.4 * (settings['background_v_mag'] - engine.match_bkg_mag(ra, dec)))
    for band, curves in prepared['sky_reference'].items():
        if settings.get('band_mask_policy') == 'per_band' and not prepared['bands'][band]['valid'][index]:
            continue
        for key, reference in curves.items():
            prepared['sky_rates'][band][key][index] = reference * scale
    args = (row['MAG_Z'], 14, 21, .5, 5, row['log(M*)[0,1]_{MAL}'], row['z_{MAL}'])
    rng = row_rng('morphology')
    if settings.get('morphology_sampling_model') == 'vdw14_physical':
        n, re, pa, ar = morphology.get_2d_param(
            *args, rng if rng is not None else np.random.default_rng(), row)
    else:
        with operations['legacy_rng'](rng):
            n, re, pa, ar = morphology.get_2d_param(*args)
    diagnostics = None
    design = settings.get('spectral_extraction', {})
    if design.get('mode') in ADAPTIVE_MODES:
        from cess.morphology.fast_mge import fast_mge_strip_kernel, REE80_TO_SIGMA
        options = {k: v for k, v in design.items() if k != 'mode'}
        profiles, kernels = {}, {}
        for band in BANDS:
            psf = settings[band.lower() + '_ree80'] * REE80_TO_SIGMA / settings['arcsecperpix']
            if psf not in profiles:
                profiles[psf] = fast_mge_strip_kernel(np.clip(n, .5, 8.), re, pa, ar, psf,
                                                     apply_morphology=apply_morphology, **options)
            kernels[band] = profiles[psf]
        width = {b: k['width'] for b, k in kernels.items()}
        height = {b: k['height'] for b, k in kernels.items()}
        extraction = {b: {key: k[key] for key in ('source_fraction', 'spatial_pixels', 'profile_height_sum')}
                      for b, k in kernels.items()}
    elif resources['mge_context'] is not None:
        from cess.morphology.runtime import select_mge_extraction
        selected = select_mge_extraction(resources['mge_context'], n, re, pa, ar,
                                         settings, apply_morphology=apply_morphology)
        width, height = selected['width'], selected['height']
        extraction = {name: selected[name] for name in
                      ('source_fraction', 'spatial_pixels', 'profile_height_sum')}
        diagnostics = selected['diagnostics']
    else:
        axes = [resources['axes'][name] for name in ('n', 're_pixel', 'pa_deg', 'axis_ratio')]
        width = morphology.match_input_paramters(resources['widthlib'], n, re, pa, ar, *axes)
        height = morphology.match_input_paramters(resources['heightlib'], n, re, pa, ar, *axes)
        extraction = operations['resolve_spectral_extraction'](settings, height)
    if settings.get('line_detection_model') == 'matched_filter_snr':
        from cess.instrument.spectral import target_fwhm
        from cess.lines.matched_filter import effective_line_fwhm_aa
        for band, data in prepared['bands'].items():
            kernel = width[band] if isinstance(width, dict) else width
            if data['valid'][index]:
                data['line_fwhm_aa'][index] = effective_line_fwhm_aa(
                    target_fwhm(settings, band), kernel if apply_morphology else None,
                    np.median(np.diff(data['wave'])))
    return n, re, pa, ar, width, height, extraction, diagnostics


def simulate_column_noise(method, band, key, index, ra, dec, prepared, options,
                          noise_options, height, width, extraction, rng):
    """Select the band-specific aperture, noise terms and full buffered rates."""
    data = prepared['bands'][band]
    if 'valid' in data and not data['valid'][index]:
        n = len(data['wave'])
        empty, mask, cov = np.full(n, np.nan), np.zeros(n, bool), np.full(n-1, np.nan)
        if prepared['paired']:
            return (empty,)*7 + (np.nan, empty, empty, np.nan, np.nan, mask, mask, cov, cov)
        return empty, empty, empty, np.nan, empty, np.nan, np.nan, mask, mask, cov
    if band in extraction:
        height, width, extraction = height[band], width[band], extraction[band]
    if data['pad']:
        noise_options = dict(noise_options, pad_pixels=data['pad'],
                             padded_source_rate_e_s_cm2=data['padded_rates'][key][index])
    return method(ra, dec, data['wave'], data['fnu'][index], data['wave'], data['background_fnu'],
                  data['response'][key], height, width, band, options['apply_morphology_effect'],
                  options['apply_wavelength_calibration_error'], rng=rng,
                  source_rate_e_s_cm2=data['source_rates'][key][index],
                  sky_rate_e_s_pixel=prepared['sky_rates'][band][key][index], return_covariance=True,
                  source_fraction=extraction['source_fraction'], extraction_n_pixels=extraction['spatial_pixels'],
                  **noise_options)


def measure_source_bands(engine, ra, dec, wave, flux, tables, bkg, settings,
                         exposures, re, row_rng, component_prefix, operations, *,
                         n=None, axis_ratio=None, sky_rates=None, index=None):
    """Measure in the caller's declared order, including unseeded RNG behavior."""
    results = {}
    for band, table in tables.items():
        kwargs = {}
        if (band in BANDS and settings.get('band_mask_policy') == 'per_band'
                and not np.isfinite(sky_rates[band]['first'][index])):
            from cess.io.science_writer import empty_photometry_result
            results[band] = empty_photometry_result('incomplete_source_coverage', 1)
            continue
        if settings.get('photometry_aperture_model') == 'kron_elliptical':
            kwargs.update(band=band, n=n, axis_ratio=axis_ratio)
        if band in BANDS and settings.get('zero_order_sky_mode') == 'full_detector':
            kwargs['sky_rate_e_s_pixel'] = sky_rates[band]['first'][index]
        results[band] = operations['measure_runner_band'](
            engine, ra, dec, wave, flux, table, bkg, settings, exposures[band], re,
            rng=row_rng(component_prefix + band), **kwargs)
    return results


def photometry_columns(results, bands):
    """Legacy parameter order: all model mags, all errors, all expected S/N."""
    return tuple(results[band][field] for field in
                 ('model_mag', 'model_mag_error', 'expected_snr') for band in bands)


def write_legacy_el_products(bands, operations):
    """Write existing ragged compatibility tables and details without reinterpretation."""
    # Preserve original order: all intrinsic tables, then all matched tables,
    # then diagnostics. `bands` contains (group, intrinsic, matched, S/N, details).
    for prefix, table_index, count_column in (('intri', 1, 'intri_el_number'),
                                               ('detect', 2, 'detect_el_number')):
        for item in bands:
            group, table = item[0], item[table_index]
            group.create_dataset(prefix + '_el_id', data=table['id'])
            for name, dtype in (('wave', np.dtype('float64')), ('idx', np.dtype('int64'))):
                import h5py
                data = group.create_dataset(prefix + '_el_' + name, (len(table),),
                                             dtype=h5py.vlen_dtype(dtype))
                operations['write_vlen_rows'](data, table[name])
                if name == 'wave':
                    data.attrs['unit'] = 'Angstrom'
            if prefix == 'detect':
                data = group.create_dataset('detect_el_snr', (len(table),),
                                             dtype=h5py.vlen_dtype(np.dtype('float64')))
                operations['write_vlen_rows'](data, item[3])
                data.attrs['unit'] = '1'
                data.attrs['definition'] = 'local mean per-pixel S/N around matched candidate; not integrated line S/N'
            group.create_dataset(prefix + '_el_elnumber', data=table[count_column])
    for group, _, _, _, details in bands:
        operations['write_el_details'](group, details)


def write_common_products(handle, groups, selected, settings, resources, prepared,
                          extraction_rows, mge_rows, covariance_rows, paired, operations):
    """Write geometry and forward products before any integrated line measurement."""
    handle.create_dataset('input_row_indices', data=selected.source_rows)
    mismatches = np.count_nonzero(prepared.get('redshift_mismatch_mask', False))
    if mismatches:
        handle.attrs['redshift_mismatch_count'] = mismatches
    if 'input_quality_flags' in prepared:
        from cess.io.input_quality import write_input_quality
        write_input_quality(handle, prepared['input_quality_flags'],
                            per_band=settings.get('band_mask_policy') == 'per_band',
                            optional_mag_z=prepared.get('optional_mag_z', False))
    if settings.get('line_detection_model') == 'matched_filter_snr':
        handle.create_dataset('spectral_redshift', data=prepared['redshift'])
    operations['write_spectral_extraction'](handle, extraction_rows, settings,
                                            resources['profile_provenance'])
    if resources['mge_context'] is not None:
        operations['write_mge_morphology'](handle, mge_rows, settings)
    for band in BANDS:
        group, data = groups[band], prepared['bands'][band]
        if settings.get('band_mask_policy') == 'per_band':
            group.create_dataset('band_valid_mask', data=data['valid']).attrs['axis_order'] = 'source'
        if 'line_fwhm_aa' in data:
            group.create_dataset('line_fwhm_aa', data=data['line_fwhm_aa']).attrs['unit'] = 'Angstrom'
        variants = [('first', '')]
        if not paired and settings.get('simulate_zero_order_1d_spectra', True):
            variants.append(('zero_legacy', '_0th'))
        for key, suffix in variants:
            wave, response = resources['response_curves'][band][key]
            center_response = np.interp(group['wave'][:], wave, response)
            operations['write_response_products'](group, data['folded'][key],
                data['source_rates'][key], center_response, prepared['sky_reference'][band][key],
                prepared['sky_rates'][band][key], settings, suffix=suffix, paired=paired)
    for band in BANDS:
        for suffix, rows in covariance_rows[band].items():
            values = np.asarray(rows, dtype=float).reshape((len(selected['ID']),
                                                           len(prepared['bands'][band]['wave']) - 1))
            dataset = operations['write_spectral_covariance'](groups[band], values, suffix=suffix)
            if settings.get('wce_model', {}).get('mode') == 'wavelength_shift':
                from cess.contracts import NATIVE_COVARIANCE_MODEL
                dataset.attrs.update(covariance_model=NATIVE_COVARIANCE_MODEL,
                                     longer_lags='zero for independent native pixel noise',
                                     cross_variant_covariance='independent draws when WCE enabled, identical when disabled')


def write_base_spectra(handle, waves, incident, padded, *, paired, zero_proxy=True):
    """Write existing base/partner spectra in field-band-variant order.

    Inputs are already converted/padded arrays. Standard partner keys use gu0
    and output _0th; paired partner keys/output use _wce. Intrinsic partner flux
    exists only for paired products, whereas partner masks exist only for
    standard products. No arrays, units, dtypes or attributes are changed here.
    """
    groups = {band: handle.create_group(band) for band in BANDS}
    for band in BANDS:
        groups[band].create_dataset('wave', data=waves[band])
    fields = (('flux_elec', 'elec_per_column'), ('flux_ujy', None),
              ('flux_ujy_with_noise', 'ujy_with_noise'), ('ferr', 'ferr'),
              ('snr', 'snr'), ('spec_mask', 'spec_mask'), ('snr_mask', 'snr_mask'))
    for dataset_name, field in fields:
        for band in BANDS:
            group, prefix = groups[band], band.lower()
            data = incident[band] if field is None else padded['padded_' + prefix + '_' + field]
            group.create_dataset(dataset_name, data=data)
            if field is None:
                if paired:
                    group.create_dataset('flux_ujy_wce', data=padded['padded_' + prefix + '_ujy_wce'])
            elif (paired and not field.endswith('_mask')) or (not paired and zero_proxy):
                suffix = '_wce' if paired else '_0th'
                key = prefix + '_' + field + '_wce' if paired else prefix + '0_' + field
                group.create_dataset(dataset_name + suffix, data=padded['padded_' + key])
    return groups
