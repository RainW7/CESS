"""Wave B2 regressions for band-dependent fluxes and conditional survey yields."""
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy import units as u
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from cess.slitless2d import (
    CSSTFieldDistortion, CSSTOpticalPSF, Component, FastMultiLineRenderer,
    Sampling, Sersic, Spectrum, assign_tully_fisher_kinematics,
    compare_tully_fisher_bias, compute_survey_yield_forecast, cosmo_distances_mpc,
    extract_cess_catalog_emission_population, fit_crowded_multiroll_kinematics_2d,
    fit_kinematics_2d, fit_multiroll_kinematics_2d, fit_tully_fisher_relation,
    get_csst_preset, render_static_separable_fft,
)


RE_ARCSEC = 0.35
RT_OVER_RE = 0.6
VPROJ = 200.0 * np.sin(np.deg2rad(60.0))
V2RE = VPROJ * (2 / np.pi) * np.arctan(2 / RT_OVER_RE)
LINE_AMPS = (0.45, 1.80)
CONT_AMPS = (0.70, 1.50)
LOCAL_PRODUCT = Path('/Users/rain/emulator/CESS_output_all') / (
    'CSST_grism_seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_'
    'neb_300r_i0100_2dal8_10_23492.hdf5')


@pytest.fixture(scope='module')
def band_stamps():
    """Nominal line and continuum templates of one z=0.15 disk on opposite grating halves."""
    bands = [
        ('GV', 5, 'left', (2800., 4616.), [4861.33, 4958.91, 5006.84], [0.5, 1/3, 1.]),
        ('GI', 1, 'right', (6500., 4616.), [6548.05, 6562.80, 6583.45], [0.1, 1., 0.3]),
    ]
    stamps = []
    for band, chip, side, xy, rest_wave, ratios in bands:
        inst = get_csst_preset(band, chip_id=chip, psf_mode='csst_optical_2d',
                               apply_field_distortion=True, n_exposures=1, exposure_time_s=600.)
        order, = inst.make_order_factory(orders=(1,), side=side)(xy)
        assert isinstance(order.optics, CSSTOpticalPSF)
        assert isinstance(inst.field_distortion, CSSTFieldDistortion)
        wave = 1.15 * np.array(rest_wave)
        dx, dy, valid = order.geometry.offsets(wave)
        assert np.all(valid) and np.all(np.interp(wave, order.response.wave_A,
                                                  order.response.efficiency) > 0)
        # Keep both ends of each complex and a margin for the projected disk.
        shape = (27, int(np.ceil(np.ptp(dx))) + 25)
        origin = (round(xy[0] + dx.min()) - 12, round(xy[1] + dy.mean()) - shape[0] // 2)
        morph = Sersic(RE_ARCSEC / inst.pixel_scale_arcsec, 1., 0.5, 90.)
        exposure = dict(source_xy=xy, origin_xy=origin, area_cm2=inst.area_cm2,
                        total_time_s=inst.total_exposure_s, field_distortion=inst.field_distortion)
        renderer = FastMultiLineRenderer(
            base_morphology=morph, line_wavelengths_A=tuple(wave), line_relative_fluxes=ratios,
            reference_flux_erg_cm2_s=6e-14, order=order, shape_yx=shape,
            radial_order=10, azimuthal_order=20, cutoff_re=3.5, line_gh_order=3, **exposure)
        line = renderer.render(vproj_km_s=VPROJ, rt_pixel=RT_OVER_RE * morph.re_pixel)
        continuum = render_static_separable_fft(
            Component(morph, Spectrum(order.response.wave_A[[0, -1]], [20., 20.])),
            order.response, order.optics, order.geometry, shape=shape,
            sampling=Sampling(cutoff_re=3.5, max_wave_step_A=16.), **exposure)
        visit = dict(renderer=renderer, continuum_template=continuum,
                     background_e=inst.total_background_e, read_noise_e=inst.total_read_noise_e)
        stamps.append((visit, line))
    return stamps


def make_visits(stamps, line_amps=LINE_AMPS, continuum_amps=CONT_AMPS):
    return [
        dict(visit, observed_minus_bkg=a * line + b * visit['continuum_template'])
        for (visit, line), a, b in zip(stamps, line_amps, continuum_amps, strict=True)
    ]


def assert_nested(fit):
    assert fit['status'] == 'ok'
    assert fit['objective_rot'] <= fit['objective_null'] + 1e-9
    assert fit['delta_chi2_rot'] >= 0
    assert fit['delta_chi2_rot'] == pytest.approx(
        fit['objective_null'] - fit['objective_rot'], abs=1e-9)


def assert_band_recovery(fit, rtol):
    assert_nested(fit)
    assert fit['independent_visit_amplitudes'] is True
    assert fit['v2re_km_s'] == pytest.approx(V2RE, abs=5.)
    assert_allclose(fit['line_amplitudes_per_visit'], LINE_AMPS, rtol=rtol)
    assert_allclose(fit['continuum_amplitudes_per_visit'], CONT_AMPS, rtol=rtol)


def test_noiseless_mismatched_band_amplitudes(band_stamps):
    visits = make_visits(band_stamps)
    independent = fit_multiroll_kinematics_2d(
        visits, nuisance_mode='oracle_fixed', independent_visit_amplitudes=True)
    shared = fit_multiroll_kinematics_2d(
        visits, nuisance_mode='oracle_fixed', independent_visit_amplitudes=False)
    assert_band_recovery(independent, rtol=0.02)
    assert shared['chi2_rot'] > independent['chi2_rot']


def test_nonrotating_disk_is_nested_with_separate_band_fluxes(band_stamps):
    static_stamps = []
    for visit, _ in band_stamps:
        renderer = visit['renderer']
        line = renderer.render(vproj_km_s=0., rt_pixel=RT_OVER_RE * renderer.base_morphology.re_pixel)
        static_stamps.append((visit, line))
    fit = fit_multiroll_kinematics_2d(
        make_visits(static_stamps), independent_visit_amplitudes=True, nuisance_mode='oracle_fixed',
        rt_prior=True, priors={'log_rt_over_re_prior_center': np.log(1.2)})
    assert_nested(fit)
    assert_allclose([fit['objective_null'], fit['objective_rot'], fit['delta_chi2_rot']],
                    0., rtol=0, atol=1e-8)


def test_noisy_joint_rotation_gain_on_identical_gi_pixels(band_stamps):
    visits = make_visits(band_stamps)
    # Independent band realizations. The GI-only fit receives the very same array.
    for visit, seed in zip(visits, (501, 502), strict=True):
        rng = np.random.default_rng(seed)
        sky = visit['background_e']
        counts = rng.poisson(visit['observed_minus_bkg'] + sky)
        visit['observed_minus_bkg'] = counts - sky + rng.normal(0, visit['read_noise_e'], counts.shape)
    gi = fit_kinematics_2d(**visits[1], nuisance_mode='oracle_fixed', compute_covariance=False)
    joint = fit_multiroll_kinematics_2d(
        visits, nuisance_mode='oracle_fixed', independent_visit_amplitudes=True)
    assert_nested(gi)
    assert_nested(joint)
    assert joint['delta_chi2_rot'] > gi['delta_chi2_rot'] > 0


def test_crowded_gi_slope_and_clean_gv(band_stamps):
    visits = make_visits(band_stamps)
    gi = visits[1]
    # A neighbor with the same dispersed continuum profile, displaced by four rows.
    neighbor = np.zeros_like(gi['continuum_template'])
    neighbor[4:] = gi['continuum_template'][:-4]
    x = np.linspace(-1., 1., neighbor.shape[1])
    gi['observed_minus_bkg'] += 1.3 * neighbor * (1 + 0.25 * x)
    gi['contaminant_templates'] = [neighbor]
    joint = fit_crowded_multiroll_kinematics_2d(
        visits, strategy='joint_deblend', include_slope_basis=True, robust_sigma_clip=4.0,
        nuisance_mode='oracle_fixed', independent_visit_amplitudes=True)
    assert_band_recovery(joint, rtol=1e-5)
    assert joint['n_contaminants_per_visit'] == [0, 1]
    # Even noiseless, some bright GI rotation residuals exceed 4 sigma
    # relative to the initial zero-rotation model used for clipping.
    gv_masked, gi_masked = joint['masked_fraction_per_visit']
    assert gv_masked == 0 and 0 < gi_masked < 1
    gv_coeff, gi_coeff = joint['contaminant_amplitudes_per_visit']
    assert gv_coeff == []
    assert_allclose(gi_coeff, [1.3, 1.3 * 0.25], rtol=1e-5)


@pytest.mark.parametrize('options', [{}, {'independent_visit_amplitudes': False}],
                         ids=['default', 'explicit-shared'])
def test_shared_amplitudes_on_matched_rolls(band_stamps, options):
    visits = make_visits(band_stamps, (1.2, 1.2), (0.8, 0.8))
    fit = fit_multiroll_kinematics_2d(visits, nuisance_mode='oracle_fixed', **options)
    assert_nested(fit)
    assert fit['independent_visit_amplitudes'] is False
    assert fit['v2re_km_s'] == pytest.approx(V2RE, abs=5.)
    for key, amplitude in [('line', 1.2), ('continuum', 0.8)]:
        assert fit[f'{key}_amplitude'] == pytest.approx(amplitude, rel=1e-3)
        assert fit[f'{key}_amplitudes_per_visit'] == [fit[f'{key}_amplitude']] * 2


def test_flat_lcdm_distances_and_proper_scale():
    z = np.array([0.1, 0.5, 1.0])
    # Flat matter + Lambda Friedmann integral with c in km/s and H0 in km/s/Mpc.
    dc = (299792.458 / 70.) * np.array([
        quad(lambda x: 1 / np.sqrt(0.3 * (1 + x)**3 + 0.7), 0., zi)[0] for zi in z])
    dl_ref = dc * (1 + z)
    scale_ref = dc / (1 + z) * 1000 * np.deg2rad(1 / 3600)
    dl, scale = cosmo_distances_mpc(z)
    assert dl.shape == scale.shape == z.shape
    assert_allclose(dl, dl_ref, rtol=0.005)
    assert_allclose(scale, scale_ref, rtol=0.005)
    for zi, di, si in zip(z, dl_ref, scale_ref, strict=True):
        dl, scale = cosmo_distances_mpc(float(zi))
        assert np.ndim(dl) == np.ndim(scale) == 0
        assert_allclose([dl, scale], [di, si], rtol=0.005)
    assert cosmo_distances_mpc(0.) == (0., 0.)
    for invalid in (-0.1, [0.1, -0.1]):
        with pytest.raises(ValueError, match='z'):
            cosmo_distances_mpc(invalid)


def test_oblate_inclinations_and_scatter_free_tully_fisher():
    q0 = 0.2
    q = np.array([1., 0.6, q0, 0.1])
    mass = np.array([9., 9.5, 10., 11.])
    z = np.array([0., 0.2, 0.6, 1.])
    k = assign_tully_fisher_kinematics(mass, q, z, scatter_dex=0., q0=q0)
    cos_i = np.sqrt(np.maximum(q**2 - q0**2, 0.) / (1 - q0**2))
    assert_allclose(k['inclination_deg'], np.rad2deg(np.arccos(cos_i)), atol=1e-12)
    assert_allclose(k['sin_i'], np.sqrt(1 - cos_i**2), atol=1e-12)
    assert_array_equal(k['inclination_deg'][[0, 2, 3]], [0., 90., 90.])
    assert_array_equal(k['sin_i'][[0, 2, 3]], [0., 1., 1.])
    assert_allclose(np.log10(k['vmax_km_s']), 2.18 + 0.27 * (mass - 10), rtol=0, atol=1e-12)
    assert_allclose(k['vproj_km_s'], k['vmax_km_s'] * k['sin_i'])
    assert_allclose(k['sigma_v_km_s'], 25. + 20. * z)
    assert np.all(np.diff(k['sigma_v_km_s']) > 0)


def test_seeded_intrinsic_scatter_and_velocity_clipping():
    def velocities(rng):
        return assign_tully_fisher_kinematics(
            np.full(32, 10.), 0.5, 0.2, rng=rng, scatter_dex=0.07)['vmax_km_s']

    speed = velocities(np.random.default_rng(76))
    assert_array_equal(speed, velocities(np.random.default_rng(76)))
    assert np.ptp(speed) > 0 and not np.array_equal(speed, velocities(77))
    clipped = assign_tully_fisher_kinematics(
        [7., 10., 13.], 0.5, 0., scatter_dex=0., vmax_bounds_km_s=(60., 250.))
    assert_allclose(clipped['vmax_km_s'], [60., 10**2.18, 250.], rtol=1e-14)


def test_exact_tully_fisher_fit():
    mass = np.linspace(8.5, 11.5, 61)
    speed = 10**(2.18 + 0.27 * (mass - 10.))
    fit = fit_tully_fisher_relation(mass, speed)
    assert fit['n_used'] == mass.size
    assert_allclose([fit['alpha'], fit['beta']], [2.18, 0.27], atol=1e-10, rtol=0)
    assert fit['rms_scatter_dex'] < 1e-10


def test_tully_fisher_velocity_selection_and_measurement_bias():
    # Centered residuals at each mass give exactly 0.07 dex intrinsic RMS.
    offsets = np.arange(-3., 4.)
    offsets *= 0.07 / np.std(offsets)
    masses = np.linspace(8.5, 11.5, 61)
    mass = np.repeat(masses, offsets.size)
    speed = 10**(2.18 + 0.27 * (mass - 10.) + np.tile(offsets, masses.size))
    selected = speed > 130.
    bias = compare_tully_fisher_bias(mass, speed, selected, speed[selected] * 10**0.05)
    assert bias['truth_all']['rms_scatter_dex'] == pytest.approx(0.07, abs=1e-12)
    assert bias['truth_selected']['n_used'] == bias['recovered_selected']['n_used'] == selected.sum()
    assert bias['selection_delta_alpha'] > 0
    assert bias['selection_delta_beta'] < 0
    assert bias['total_delta_alpha'] - bias['selection_delta_alpha'] == pytest.approx(0.05, abs=1e-12)
    assert bias['measurement_delta_alpha'] == pytest.approx(0.05, abs=1e-12)
    assert bias['measurement_delta_beta'] == pytest.approx(0., abs=1e-12)


# Physical inputs for the synthetic spectra, independent of the extraction windows.
# Rows 0/2/3/6 are respectively quiescent, flagged, high-n, and too faint.
CATALOG_Z = 0.20
F_LAMBDA = 2e-18  # erg cm^-2 s^-1 Angstrom^-1
CATALOG_LINES = {
    'Halpha': ('GI', 6562.80, [0., 40., 40., 40., 13., 31., 40.]),
    'OIII': ('GV', 5006.84, [0., 13., 45., 45., 45., 29., 45.]),
    'OII': ('GV', 3727.40, [0., 27., 27., 27., 10., 33., 27.]),
}


@pytest.fixture(params=['structured', 'legacy-flat'])
def emission_catalog(request, tmp_path):
    path = tmp_path / 'catalog.h5'
    fields = ('RA', 'Dec', 'z_best', 'MAG_G', 'MAG_R', 'MAG_Z', 'n', 'Re', 'PA',
              'baratio', 'str_mass')
    values = np.tile([150., 2., CATALOG_Z, 20.8, 20.5, 20., 1., 5., 90., 0.5, 10.], (7, 1))
    values[3, fields.index('n')] = 4.
    values[5, fields.index('n')] = 2.5
    values[6, fields.index('MAG_Z')] = 22.
    with h5py.File(path, 'w') as f:
        if request.param == 'structured':
            cat, spectra = f.create_group('catalog'), f.create_group('spectra')
            # Deliberately reorder the compound fields to exercise name-based lookup.
            table = np.empty(7, dtype=[(name, 'f8') for name in reversed(fields)])
            for name, column in zip(fields, values.T, strict=True):
                table[name] = column
            cat['parameters_desi'] = table
        else:
            cat = spectra = f
            cat['parameters_desi'] = values.T[:, :, None]
        cat['ID'] = np.arange(100, 107)
        cat['data_mask'] = [0, 0, 2, 0, 0, 1, 0]
        for band, start, stop in [('GV', 4000., 6500.), ('GI', 7100., 8500.)]:
            group = spectra.create_group(band)
            wave = np.arange(start, stop, 2.)
            group['wave'] = wave
            if request.param == 'structured':
                group['wave_edges'] = np.append(wave - 1., wave[-1] + 1.)
            flam = np.full((7, wave.size), F_LAMBDA)
            for line_band, rest, ew0 in CATALOG_LINES.values():
                if line_band == band:
                    flux = F_LAMBDA * (1 + CATALOG_Z) * np.asarray(ew0)
                    sigma = 4.  # observed Angstrom
                    profile = np.exp(-0.5 * ((wave - rest * (1 + CATALOG_Z)) / sigma)**2)
                    flam += flux[:, None] * profile / (sigma * np.sqrt(2 * np.pi))
            physical = flam * u.erg / (u.cm**2 * u.s * u.AA)
            group['flux_ujy'] = physical.to_value(u.uJy, equivalencies=u.spectral_density(wave * u.AA))
    return path


@pytest.mark.parametrize(('line', 'expected_rows'), [
    ('Halpha', [1, 5]), ('OIII', [4, 5]), ('OII', [1, 5]),
])
def test_catalog_line_selection_flux_and_rest_ew(emission_catalog, line, expected_rows):
    band, rest, ew = CATALOG_LINES[line]
    population = extract_cess_catalog_emission_population(
        emission_catalog, band=band, line=line, max_sersic_n=2.5, min_rest_ew_A=15.)
    assert population['n_total_valid'] == 5
    assert population['n_disks_in_z'] == 4
    assert population['n_selected'] == len(expected_rows)
    assert [row['product_row'] for row in population['rows']] == expected_rows
    for row in population['rows']:
        i = row['product_row']
        expected_flux = F_LAMBDA * ew[i] * (1 + CATALOG_Z)
        assert row['line_flux_erg_cm2_s'] == pytest.approx(expected_flux, rel=0.01, abs=0)
        assert row['rest_ew_A'] == pytest.approx(ew[i], rel=0.01)
        assert row['line_wavelength_obs_A'] == pytest.approx(rest * (1 + CATALOG_Z))
        assert row['re_arcsec'] == pytest.approx(5 * 0.074)
        if line == 'OII':
            assert row['companion_line_flux_erg_cm2_s'] is None
        else:
            companion = 'OIII' if line == 'Halpha' else 'Halpha'
            companion_flux = F_LAMBDA * (1 + CATALOG_Z) * CATALOG_LINES[companion][2][i]
            assert row['companion_line_flux_erg_cm2_s'] == pytest.approx(companion_flux, rel=0.01, abs=0)


def test_rest_ew_threshold_includes_equality(emission_catalog):
    options = dict(band='GI', line='Halpha')
    population = extract_cess_catalog_emission_population(emission_catalog, **options)
    boundary = next(row['rest_ew_A'] for row in population['rows'] if row['product_row'] == 5)
    for threshold, expected in [(boundary, [1, 5]), (np.nextafter(boundary, np.inf), [1])]:
        cut = extract_cess_catalog_emission_population(emission_catalog, min_rest_ew_A=threshold, **options)
        assert [row['product_row'] for row in cut['rows']] == expected


@pytest.mark.skipif(not LOCAL_PRODUCT.is_file(), reason='Local 1058 CESS product unavailable')
def test_real_gi_halpha_population():
    population = extract_cess_catalog_emission_population(LOCAL_PRODUCT, band='GI', line='Halpha')
    assert len(population['rows']) == population['n_selected'] > 1000
    for row in population['rows']:
        # The GV companion is available through z=0.25 in this product.
        if row['z'] <= 0.25:
            assert np.isfinite(list(row.values())).all()
        else:
            assert row['companion_line_flux_erg_cm2_s'] is None
            assert np.isfinite([v for k, v in row.items() if k != 'companion_line_flux_erg_cm2_s']).all()


def test_horvitz_thompson_catalog_fraction_and_survey_yields():
    # Inclusion probabilities are 10/300 and 20/40. Another 660 parent galaxies
    # are outside both emission-disk strata and remain in the catalog denominator.
    forecast = compute_survey_yield_forecast(
        [(300, 10, 2), (40, 20, 8)], total_valid_catalog_size=1000,
        reference_surface_density_per_deg2=2400., crowding_retention_factor=0.75)
    count = 2 * 30 + 8 * 2
    assert forecast['estimated_recovered'] == count
    assert forecast['n_emission_disks'] == 340
    assert [row['inverse_inclusion_probability'] for row in forecast['by_stratum']] == [30., 2.]
    count_ci = np.asarray(forecast['estimated_recovered_ci95'])
    assert 0 <= count_ci[0] < count < count_ci[1] <= 340
    density_factor = 2400. * 0.75 / 1000
    factors = {
        'recoverable_fraction_of_emission_disks': 1 / 340,
        'recoverable_fraction_of_valid_catalog': 1 / 1000,
        'surface_density_per_deg2': density_factor,
        'wide_total_yield': density_factor * 17500.,
        'deep_total_yield': density_factor * 400.,
    }
    for key, factor in factors.items():
        assert forecast[key] == pytest.approx(count * factor)
        lo, hi = forecast[f'{key}_ci95']
        assert lo <= forecast[key] <= hi
        assert_allclose([lo, hi], count_ci * factor)
