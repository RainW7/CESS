"""Orchestration helpers for simulation runners.

I/O implementations live under cess.io. Profile loading stays here so existing
cached_pickle monkeypatches are resolved at call time. Resource cache identity
is shared with cess.io.cache; importing performs no resource/configuration I/O.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import os
import sys
import tempfile
import json
import pickle
import traceback
import h5py
import numpy as np
from scipy.interpolate import interp1d

from cess.contracts import (SCHEMA_VERSION, REPAIR_REVISION, COVARIANCE_MODEL,
    MGE_MORPHOLOGY_FIELDS, MGE_MORPHOLOGY_ATTRIBUTES, LINE_MEASUREMENT_DTYPE,
    OPTION_DEFAULTS)
from cess.io.cache import _RESOURCE_CACHE, _resource_key, cached_table, cached_pickle
from cess.io.selection import _SelectedDataset, SourceSelection, simulation_filename
from cess.io.atomic import output_destination, atomic_hdf5
from cess.io.science_writer import (write_spectral_extraction, write_mge_morphology,
    write_response_products, _PHOTOMETRY_NUMERIC, empty_photometry_result,
    write_photometry_results, pad_spectral_rows, write_vlen_rows, write_el_details,
    write_spectral_covariance, write_line_measurements, _spectral_provenance,
    _record_spectral_geometry, record_runner_provenance)


_MORPHOLOGY_CONFIGURATION = None

def normalise_options(options=None, defaults=None):
    """Accept the canonical switch names and the legacy CLI aliases."""
    result = dict(OPTION_DEFAULTS if defaults is None else defaults)
    aliases = {'morph': 'apply_morphology_effect',
               'wave_cal': 'apply_wavelength_calibration_error',
               'photo': 'apply_photometric', 'el_detect': 'apply_el_detect'}
    for name, value in ({} if options is None else dict(options)).items():
        name = aliases.get(name, name)
        if name not in OPTION_DEFAULTS:
            raise ValueError('Unknown runner option: {}'.format(name))
        if isinstance(value, str):
            if value.lower() not in ('true', 'yes', '1', 'false', 'no', '0'):
                raise ValueError('Invalid boolean option: {}'.format(value))
            value = value.lower() in ('true', 'yes', '1')
        result[name] = bool(value)
    return result

def profile_library_provenance(parameters, axes, widthlib=None, heightlib=None):
    """Describe loaded profile resources without inventing generation metadata.

    Runtime lookup axes are assumptions of this reader, separate from the
    unknown historical PSF, pixel scale and normalization. Cache identity and
    unchanged size/mtime checks tie the caller's loaded arrays to the resources
    being hashed; final publication checks those hashes again.
    """
    from cess.morphology.libraries import describe_profile_libraries
    keys = tuple(_resource_key('pickle', parameters[name])
                 for name in ('widthlib_pkl', 'heightlib_pkl'))
    current_width = cached_pickle(parameters['widthlib_pkl'])
    current_height = cached_pickle(parameters['heightlib_pkl'])
    if ((widthlib is not None and widthlib is not current_width) or
            (heightlib is not None and heightlib is not current_height)):
        raise ValueError('Profile resources changed after the runner loaded its arrays')
    signature = json.dumps({name: np.asarray(value).tolist() for name, value in axes.items()}, sort_keys=True)
    key = ('profile_provenance', keys, signature, parameters['arcsecperpix'],
           parameters.get('morphology_psf_fwhm'))
    if key not in _RESOURCE_CACHE:
        description = describe_profile_libraries(current_width, current_height, parameters, axes)
        after = tuple(_resource_key('pickle', parameters[name])
                      for name in ('widthlib_pkl', 'heightlib_pkl'))
        if after != keys:
            raise ValueError('Profile resources changed while their provenance was being recorded')
        _RESOURCE_CACHE[key] = description
    return deepcopy(_RESOURCE_CACHE[key])

def load_profile_libraries(parameters, legacy_axes):
    """Return two cached trusted libraries, their actual lookup axes and provenance.

    Omitted manifest preserves the existing legacy path. Explicit C7 bundles
    are rehashed before each cache use; their cached arrays originate from the
    same verified bytes passed to pickle.loads, never the legacy pickle cache.
    """
    if 'profile_library_manifest_path' not in parameters:
        width = cached_pickle(parameters['widthlib_pkl'])
        height = cached_pickle(parameters['heightlib_pkl'])
        description = profile_library_provenance(parameters, legacy_axes,
                                                 widthlib=width, heightlib=height)
        return width, height, legacy_axes, description
    from cess.morphology.libraries import verified_bundle_identity, load_verified_profile_bundle
    verified = verified_bundle_identity(parameters)
    key = ('verified_profile_bundle', str(Path(parameters['profile_library_manifest_path']).resolve()),
           verified['manifest_sha256'],
           tuple(verified['resources'][role]['sha256'] for role in ('width', 'height')),
           parameters['arcsecperpix'], parameters.get('morphology_psf_fwhm'))
    if key not in _RESOURCE_CACHE:
        _RESOURCE_CACHE[key] = load_verified_profile_bundle(parameters, verification=verified)
    width, height, axes, description = _RESOURCE_CACHE[key]
    return width, height, {name: values.copy() for name, values in axes.items()}, deepcopy(description)

def resolve_spectral_extraction(parameters, height):
    """Return explicit source/area assumptions; height sum is diagnostic only."""
    profile = np.asarray(height, dtype=float)
    if (profile.ndim != 1 or profile.size == 0 or np.any(~np.isfinite(profile)) or
            np.any(profile < 0) or not np.isfinite(profile.sum()) or profile.sum() <= 0):
        raise ValueError('Extraction height must be a nonempty finite nonnegative profile with positive sum')
    design = parameters['spectral_extraction']
    if design['mode'] == 'legacy_full':
        fraction, pixels = 1., int(profile.size)
    elif design['mode'] == 'explicit':
        fraction, pixels = design['source_fraction'], design['spatial_pixels']
    else:
        raise ValueError('Unknown spectral extraction mode')
    return dict(source_fraction=float(fraction), spatial_pixels=int(pixels),
                profile_height_sum=float(profile.sum()))

def configure_morphology(parameters):
    """Reuse lazy GEMS state between tasks with the same worker configuration."""
    import cess.morphology.empirical as morphology
    global _MORPHOLOGY_CONFIGURATION
    signature = json.dumps(parameters, sort_keys=True)
    if signature != _MORPHOLOGY_CONFIGURATION:
        morphology.configure(parameters)
        _MORPHOLOGY_CONFIGURATION = signature


def load_sky_table(path, *, table_reader=cached_table, constants_standard='legacy'):
    """Load native FITS fnu or Hubble photons/s/m²/Å/arcsec² into cgs fnu."""
    if Path(path).suffix.lower() not in ('.dat', '.txt', '.ascii'):
        return table_reader(path)
    from astropy.table import Table
    from cess.constants import planck
    h = planck(constants_standard)
    key = _resource_key('sky_ascii_' + constants_standard, path)
    if key not in _RESOURCE_CACHE:
        wave, photons = np.loadtxt(path, unpack=True)
        _RESOURCE_CACHE[key] = Table(dict(wavelength=wave, fnu=photons * 1.e-4 * h * wave))
    return _RESOURCE_CACHE[key]


def throughput_arrays(table, clip_negative=False):
    """Return native Angstrom/fractional-response arrays for either FITS schema.

    A missing FITS unit retains the established Angstrom input contract. Values
    outside the native wavelength coverage are never invented by this helper.
    """
    names = {name.lower(): name for name in table.colnames}
    wave_name = names.get('wavelength')
    value_name = names.get('efficiency', names.get('sensitivity'))
    if wave_name is None or value_name is None:
        raise ValueError('Throughput requires wavelength and efficiency/sensitivity columns')
    wave = np.asarray(table[wave_name], dtype=float)
    response = np.asarray(table[value_name], dtype=float)
    if clip_negative:
        response = np.where((response < 0) & (response > -1.e-3), 0., response)
    if (wave.ndim != 1 or response.shape != wave.shape or wave.size < 2 or
            not np.all(np.isfinite(wave)) or not np.all(np.isfinite(response)) or
            np.any(wave <= 0) or not np.all(np.diff(wave) > 0) or
            np.any(response < 0) or np.any(response > 1)):
        raise ValueError('Throughput columns must be finite, aligned, positive/increasing '
                         'in wavelength, and have fractional response between 0 and 1')
    return wave, response

def throughput_interpolator(table, clip_negative=False):
    """Interpolate a validated native throughput without out-of-range padding."""
    wave, response = throughput_arrays(table, clip_negative)
    return interp1d(wave, response)

def measure_runner_band(emulator, ra, dec, wave, flux, response_table,
                        background_table, parameters, n_exposures, re, rng=None, *,
                        band=None, n=None, axis_ratio=None, sky_rate_e_s_pixel=None):
    """Measure a full response support using one consistent aperture/noise model."""
    from cess.photometry.measurement import measure_photometry
    response_wave, response = throughput_arrays(response_table, parameters.get('response_clip_negative', False))
    positive = np.flatnonzero(response > 0)
    if positive.size == 0:
        raise ValueError('Photometric response has no positive support')
    lower = max(0, int(positive[0]) - 1)
    upper = min(len(response) - 1, int(positive[-1]) + 1)
    response_wave = response_wave[lower:upper + 1]
    response = response[lower:upper + 1]
    sky_rate = sky_rate_e_s_pixel
    if sky_rate is None:
        bkg_wave = np.asarray(background_table['wavelength'], dtype=float)
        if response_wave[0] < bkg_wave[0] or response_wave[-1] > bkg_wave[-1]:
            return empty_photometry_result('incomplete_background_coverage', 64)
        sky_rate = emulator.native_sky_rate(ra, dec, bkg_wave, background_table['fnu'],
                                            response_wave, response)
    if parameters.get('photometry_aperture_model') == 'kron_elliptical':
        from cess.morphology.fast_mge import REE80_TO_SIGMA, mge_elliptical_aperture_fraction
        sigma = parameters['photometry_psf_ree80_arcsec'][band] * REE80_TO_SIGMA / parameters['arcsecperpix']
        major = re / np.sqrt(axis_ratio) if parameters['spectral_extraction'].get('re_kind') == 'circularized' else re
        size = parameters.get('photometry_kron_factor', 2.5) * major
        blur = parameters.get('photometry_psf_factor', 2.5) * sigma
        a, b = np.hypot(size, blur), np.hypot(size * axis_ratio, blur)
        pixels = np.pi * a * b
        fraction = mge_elliptical_aperture_fraction(np.clip(n, .5, 8.), major, axis_ratio, a, b, sigma)
    else:
        fraction = parameters.get('photometry_aperture_fraction', .8)
        pixels = np.pi * (parameters.get('photometry_aperture_radius_re', 15.) * re) ** 2
    return measure_photometry(
        wave, flux, response_wave, response,
        area_cm2=np.pi * parameters['radi'] ** 2,
        exposure_s=parameters['expt'], n_exposures=n_exposures,
        aperture_fraction=fraction, n_pixels=pixels,
        sky_rate_e_s_pixel=sky_rate, dark_current_e_s_pixel=parameters['dc_value'],
        read_noise_e_pixel=parameters.get('read_noise', 5.), rng=rng,
        systematic_mag=parameters.get('photometry_systematic_mag', .02),
        detection_snr=parameters.get('photometry_detection_snr', 5.))

def combine_band_masks(band_masks, n_sources):
    """Require validity in every band; all other rows receive invalid status."""
    valid = np.ones(n_sources, dtype=bool)
    for good, bad in band_masks:
        good = np.asarray(good, dtype=bool)
        bad = np.asarray(bad, dtype=bool)
        if good.shape != (n_sources,) or bad.shape != (n_sources,):
            raise ValueError('Each band mask must have one entry per input ID')
        valid &= good & ~bad
    return valid, ~valid




def write_matched_catalogs(handle, source, engine, settings, operations, *, postprocess=False):
    """Use the same calibrated model, errors, masks and kernel width for all runners."""
    from cess.contracts import FORCED_LINE_DTYPE, NATIVE_COVARIANCE_MODEL
    from cess.instrument.spectral import window_indices
    from cess.lines.matched_filter import detect_lines_matched_filter, measure_forced_atomic_lines
    from cess.pipeline.common import write_legacy_el_products
    from cess.pipeline.results import emission_flags

    design = settings['line_detection']
    z = source['spectral_redshift'][:]
    flags = {}
    for band in settings['line_bands']:
        parent = source[band]
        group = handle.require_group(band)
        wave = parent['wave'][:]
        start, end = window_indices(settings, band, wave)
        widths = parent['line_fwhm_aa'][:]
        active = np.isfinite(widths)
        if 'band_valid_mask' in parent:
            active &= parent['band_valid_mask'][:]
        variants = ('', '_wce') if 'ferr_wce' in parent else ('',)
        for suffix in variants:
            error = parent['ferr'+suffix][:]
            data = parent['flux_ujy_with_noise'+suffix][:]
            model = parent['flux_ujy_model'+suffix][:]
            masks = parent['spec_mask'][:] & parent['calibration_support_mask'+suffix][:]
            covariance = parent['covariance_lag1'+suffix]
            if covariance.attrs.get('covariance_model') not in (COVARIANCE_MODEL, NATIVE_COVARIANCE_MODEL):
                raise ValueError('Missing certified covariance for matched-filter detection')
            cov = covariance[:]
            noisy, intrinsic, forced = [], [], []
            for i, redshift in enumerate(z):
                options = dict(fwhm_eff_aa=widths[i], mask=masks[i, start:end],
                               covariance_lag1=cov[i, start:end-1],
                               continuum_degree=design['continuum_degree'], n_iter=design['clip_iterations'],
                               sigma_upper=design['clip_sigma_upper'], sigma_lower=design['clip_sigma_lower'],
                               min_separation_fwhm=design['min_separation_fwhm'])
                for flux, threshold, target in ((data, 'noisy_snr_threshold', noisy),
                                                (model, 'intrinsic_snr_threshold', intrinsic)):
                    target.append(detect_lines_matched_filter(
                        wave[start:end], flux[i, start:end], error[i, start:end],
                        snr_threshold=design[threshold], **options))
                if design['forced_catalog'] and active[i]:
                    forced.append(measure_forced_atomic_lines(
                        wave, data[i], error[i], redshift, source_row=i, model_ujy=model[i],
                        fwhm_eff_aa=widths[i], mask=masks[i], covariance_lag1=cov[i],
                        min_wl=settings[band.lower()+'_min_wl'], max_wl=settings[band.lower()+'_max_wl']))
            tolerance = np.where(active, widths*design['match_tolerance_fwhm'], 0.)
            truth, detected, details = engine.el_success(noisy, intrinsic, tolerance, return_details=True)
            if suffix:
                write_el_details(group, details, suffix=suffix)
            else:
                flags[band] = emission_flags(len(z), truth['id'], detected['id'])
                snr = [np.asarray(row['line_snr']) for row in noisy]
                matched = [[] for _ in z]
                for pair in details['pairs']:
                    i = pair['id']
                    matched[i].append(snr[i][pair['noisy_peak_id']])
                values = [np.asarray(matched[i]) for i in detected['id']]
                write_legacy_el_products([(group, truth, detected, values, details)], operations)
                group['detect_el_snr'].attrs['definition'] = 'matched-filter SNR at detected pixel'
                if postprocess:
                    for name in list(group):
                        if name.startswith(('intri_el_', 'detect_el_')):
                            handle.move(band+'/'+name, band.lower()+'_'+name)
            write_line_measurements(group, engine, noisy, intrinsic, settings,
                                    source_group=parent, suffix=suffix)
            if design['forced_catalog']:
                rows = np.concatenate(forced) if forced else np.empty(0, dtype=FORCED_LINE_DTYPE)
                dataset = group.create_dataset('forced_lines'+suffix, data=rows)
                dataset.attrs.update(flux_unit='erg/s/cm^2', wavelength_unit='Angstrom',
                                     continuum_unit='erg/s/cm^2/Angstrom', axis_order='line',
                                     source_row_definition='local index into root ID',
                                     flag_meanings='2 insufficient_support, 128 invalid_variance')
    return flags
