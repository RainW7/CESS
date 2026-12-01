"""PSF calibration and crowded-field recovery on deterministic GI electron stamps."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import gaussian_filter

from cess.slitless2d import (
    CSSTFieldDistortion, CSSTOpticalPSF, Component, EmissionLine, FastMultiLineRenderer,
    PSFKernel2D, Sampling, Sersic, Spectrum, build_contamination_mask,
    extract_target_cutout_and_contaminants, fit_crowded_kinematics_2d,
    fit_crowded_multiroll_kinematics_2d, fit_kinematics_2d, fit_multiroll_kinematics_2d,
    get_csst_preset, measure_psf_metrics, psf_wavefront_mismatch_metrics,
    render_ccd_field, render_static_separable_fft,
)
from cess.slitless2d.kinematics import _profile_amplitudes, _profile_linear_templates
from cess.slitless2d.observation import Galaxy


CENTER = (4608., 4616.)
GI_REFERENCE_A = 8100.


@pytest.fixture(scope='module')
def nominal_psf():
    return CSSTOpticalPSF(band='GI', chip_id=1)


def center_kernel(psf):
    return psf.kernel_2d(GI_REFERENCE_A, source_xy=CENTER, oversamp=4)


def test_defocus_perturbation_survives_nominal_calibration(nominal_psf):
    delta = (60., 0., 0., 0., 0., 0., 0., 0.)
    perturbed = CSSTOpticalPSF(band='GI', chip_id=1, zernike_delta_nm=delta)
    assert perturbed._defocus_nm == nominal_psf._defocus_nm
    nominal, broadened = center_kernel(nominal_psf), center_kernel(perturbed)
    scale = nominal.pixel_scale_arcsec / nominal.oversamp
    nominal_radius = measure_psf_metrics(nominal.image, scale)['ree80_arcsec']
    assert nominal_radius == pytest.approx(.19, abs=1e-6)
    assert measure_psf_metrics(broadened.image, scale)['ree80_arcsec'] > nominal_radius
    assert_array_equal(broadened.provenance['applied_zernike_delta_nm'], delta)


def test_dispersion_axis_coma_and_symmetric_defocus(nominal_psf):
    truth = center_kernel(nominal_psf)
    defocus = CSSTOpticalPSF(zernike_delta_nm=(40., 0., 0., 0., 0., 0., 0., 0.))
    coma = CSSTOpticalPSF(zernike_delta_nm=(0., 0., 0., 0., 40., 0., 0., 0.))
    even = psf_wavefront_mismatch_metrics(truth, center_kernel(defocus))
    odd = psf_wavefront_mismatch_metrics(truth, center_kernel(coma))
    assert even['l2_rel'] > .05
    assert even['odd_parity_x_l2_rel'] < 1e-6
    assert odd['odd_parity_x_l2_rel'] > .10
    dx, dy = odd['delta_centroid_xy_arcsec']
    assert dx > .02
    assert abs(dy) < 1e-6


@pytest.mark.parametrize('delta', [(0.,) * 7, (0.,) * 9, (np.nan,) + (0.,) * 7,
                                   (0.,) * 7 + (np.inf,)])
def test_invalid_wavefront_delta(delta):
    with pytest.raises(ValueError, match='zernike_delta_nm'):
        CSSTOpticalPSF(zernike_delta_nm=delta)


@pytest.mark.parametrize('position', [(0.,), (0., 1., 2.), (np.nan, 0.), (0., np.inf)])
def test_invalid_optical_calibration_position(position):
    with pytest.raises(ValueError, match='calibration_source_xy'):
        CSSTOpticalPSF(calibration_source_xy=position)


def test_calibration_position_overrides_corner(nominal_psf):
    corner = (9000., 9000.)
    locked = CSSTOpticalPSF(calibration_source_xy=CENTER)
    kernel = locked.kernel_2d(GI_REFERENCE_A, source_xy=corner, oversamp=4)
    assert kernel.provenance['effective_source_xy'] == CENTER
    assert_array_equal(kernel.image, center_kernel(nominal_psf).image)
    field_kernel = nominal_psf.kernel_2d(GI_REFERENCE_A, source_xy=corner, oversamp=4)
    assert not np.array_equal(kernel.image, field_kernel.image)


def test_preset_passes_calibration_to_rendered_optics():
    delta = (0., 0., 0., 0., 40., 0., 0., 0.)
    inst = get_csst_preset('GI', chip_id=1, psf_mode='csst_optical_2d',
                           zernike_delta_nm=delta, calibration_source_xy=CENTER)
    assert isinstance(inst.optics, CSSTOpticalPSF)
    info = inst.optics.kernel_2d(GI_REFERENCE_A, source_xy=(9000., 9000.)).provenance
    assert_array_equal(info['applied_zernike_delta_nm'], delta)
    assert info['effective_source_xy'] == CENTER


def test_self_mismatch_and_center_padding():
    # Pad y and x by different amounts around an asymmetric core.
    core = np.array([[0, 1, 0], [1, 3, 2], [0, 1, 0]])
    truth = PSFKernel2D(core, 2)
    padded = PSFKernel2D(np.pad(core, ((3, 3), (1, 1))), 2)
    for model in (truth, padded):
        m = psf_wavefront_mismatch_metrics(truth, model)
        for key in ('l2_rel', 'l1_diff', 'delta_ree80_arcsec', 'delta_e_amp',
                    'odd_parity_x_l2_rel'):
            assert m[key] == 0.
        assert m['delta_centroid_xy_arcsec'] == (0., 0.)

    # Neither rectangle contains the other. A one-sample x shift must survive padding.
    wide = PSFKernel2D(np.pad(core, ((0, 0), (3, 1))), 2)
    tall = PSFKernel2D(np.pad(core, ((2, 2), (0, 0))), 2)
    m = psf_wavefront_mismatch_metrics(tall, wide)
    aligned = np.pad(core / core.sum(), 2)
    diff = np.roll(aligned, 1, axis=1) - aligned
    assert m['l2_rel'] == pytest.approx(np.linalg.norm(diff) / np.linalg.norm(aligned))
    assert m['l1_diff'] == pytest.approx(np.abs(diff).sum())
    assert_allclose(m['delta_centroid_xy_arcsec'], [truth.pixel_scale_arcsec / 2, 0], atol=1e-14)


@pytest.mark.parametrize(('oversamp', 'scale'), [(4, .074), (2, .075)])
def test_mismatch_rejects_different_sampling(oversamp, scale):
    image = np.ones((3, 3))
    with pytest.raises(ValueError, match='oversampling|pixel scale'):
        psf_wavefront_mismatch_metrics(PSFKernel2D(image, 2, .074),
                                       PSFKernel2D(image, oversamp, scale))


@pytest.fixture
def linear_stamp():
    y, x = np.mgrid[-5:6, -8:9]
    line = np.exp(-.5 * ((x / 1.8)**2 + (y / 3.)**2))
    cont = np.exp(-.5 * ((y + 1.) / 1.5)**2) * (1 + .02*x)
    t1 = np.exp(-.5 * (((x - 2.) / 4.)**2 + ((y - 1.) / 2.)**2))
    t2 = np.exp(-.5 * (((x + 3.) / 2.)**2 + ((y + 2.) / 1.7)**2))
    slope = x / 8 * t1
    weights = 1 / (2 + line + cont + t1)
    return tuple(a.ravel() for a in (line, cont, t1, slope, t2, weights))


@pytest.mark.parametrize('all_true', [False, True], ids=['implicit-mask', 'all-true-mask'])
def test_no_extra_templates_matches_legacy(linear_stamp, all_true):
    line, cont, t1, _, _, w = linear_stamp
    data = 2.3*line + 1.1*cont + .4*t1 + 12.5
    expected = _profile_amplitudes(data, line, cont, w)
    mask = np.ones(data.size, dtype=bool) if all_true else None
    *profile, coeff = _profile_linear_templates(data, line, cont, w, active_mask=mask,
                                               extra_templates=())
    assert_allclose(profile, expected, rtol=0, atol=1e-12)
    assert coeff.size == 0


def test_linear_profile_recovers_two_neighbors_and_signed_slope(linear_stamp):
    line, cont, t1, slope, t2, w = linear_stamp
    data = 2.3*line + 1.1*cont + 1.45*t1 - .30*slope + .8*t2 + 12.5
    chi2, a, b, sky, coeff = _profile_linear_templates(
        data, line, cont, w, extra_templates=(t1, slope, t2),
        extra_bounds=[(0, np.inf), (-np.inf, np.inf), (0, np.inf)],
    )
    assert_allclose([a, b, *coeff, sky], [2.3, 1.1, 1.45, -.30, .8, 12.5], rtol=0, atol=1e-7)
    assert chi2 < 1e-12


@pytest.mark.parametrize('redundant', ['zero', 'duplicate'])
def test_rank_deficient_templates_preserve_residual(linear_stamp, redundant):
    line, cont, t1, _, t2, w = linear_stamp
    # The omitted, independent T2 leaves a measurable residual in both fits.
    data = line + .7*cont + .3*t2 + 4
    basis = ()
    if redundant == 'duplicate':
        basis = (t1,)
        data += 1.4*t1
    ref = _profile_linear_templates(data, line, cont, w, extra_templates=basis)
    extra = t1 if redundant == 'duplicate' else np.zeros_like(line)
    chi2, a, b, sky, coeff = _profile_linear_templates(
        data, line, cont, w, extra_templates=(*basis, extra))
    assert chi2 == pytest.approx(ref[0], rel=0, abs=1e-12)
    model = a*line + b*cont + sky + sum(c*t for c, t in zip(coeff, (*basis, extra)))
    assert np.sum(w*(data-model)**2) == pytest.approx(chi2)
    assert chi2 > 0


HALPHA_A = 6562.8 * 1.2
RE_PIX, RT_PIX = 4., 2.4
VPROJ = 200. * np.sin(np.deg2rad(60.))
V2RE = VPROJ * (2/np.pi) * np.arctan(2*RE_PIX / RT_PIX)
SAMPLING = Sampling(radial_order=12, azimuthal_order=24, cutoff_re=4., max_wave_step_A=16.)


def render_disk_visit(inst, side):
    """Return a noise-free target and a separately dispersed, displaced neighbor."""
    xy = (2800., 4616.) if side == 'left' else (6500., 4616.)
    morph = Sersic(RE_PIX, 1., .5, 70.)
    first_order = inst.make_order_factory(orders=(1,), side=side)
    order, = first_order(xy)
    dx, dy, valid = order.geometry.offsets(HALPHA_A)
    assert valid
    shape = (31, 35)
    origin = (round(xy[0] + dx) - shape[1]//2, round(xy[1] + dy) - shape[0]//2)
    exposure = dict(area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s, origin_xy=origin)
    renderer = FastMultiLineRenderer(
        base_morphology=morph, line_wavelengths_A=(HALPHA_A,), line_relative_fluxes=(1.,),
        reference_flux_erg_cm2_s=6e-14, order=order, source_xy=xy, shape_yx=shape,
        radial_order=12, azimuthal_order=24, cutoff_re=4., **exposure,
    )
    line = renderer.render(vproj_km_s=VPROJ, rt_pixel=RT_PIX)

    def dispersed_continuum(position, morphology, flux_ujy):
        o, = first_order(position)
        spectrum = Spectrum(o.response.wave_A[[0, -1]], [flux_ujy, flux_ujy])
        return render_static_separable_fft(
            Component(morphology, spectrum), o.response, o.optics, o.geometry,
            source_xy=position, shape=shape, sampling=SAMPLING, **exposure,
        )

    cont = dispersed_continuum(xy, morph, 12.)
    neighbor = dispersed_continuum((xy[0]+5., xy[1]+3.), Sersic(2., 1., .65, 35.), 100.)
    visit = dict(observed_minus_bkg=line + cont, renderer=renderer, continuum_template=cont,
                 background_e=inst.total_background_e, read_noise_e=inst.total_read_noise_e)
    return visit, neighbor


@pytest.fixture(scope='module')
def disk_visits():
    inst = get_csst_preset('GI', chip_id=1, n_exposures=1, exposure_time_s=600.)
    return tuple(render_disk_visit(inst, side) for side in ('left', 'right'))


def assert_nested(fit):
    assert fit['status'] == 'ok'
    assert fit['objective_rot'] <= fit['objective_null'] + 1e-9
    assert fit['delta_chi2_rot'] >= 0
    assert fit['delta_chi2_rot'] == pytest.approx(fit['objective_null'] - fit['objective_rot'],
                                                  abs=1e-9)


def test_masked_noisy_fit_marginalizes_overlapping_neighbor(disk_visits):
    visit, continuum_neighbor = disk_visits[0]
    # A second emission line with zero rotation shares the disk's sky position.
    blended_line = visit['renderer'].render(vproj_km_s=0., rt_pixel=RT_PIX)
    templates = [continuum_neighbor, blended_line]
    expected = visit['observed_minus_bkg'] + continuum_neighbor + .7*blended_line
    rng = np.random.default_rng(73)
    data = (rng.poisson(expected + visit['background_e']) - visit['background_e']
            + rng.normal(0., visit['read_noise_e'], expected.shape))
    mask = np.ones_like(data, dtype=bool)
    mask[4:7, 8:11] = False
    data[~mask] = np.nan
    args = dict(visit, observed_minus_bkg=data, nuisance_mode='oracle_fixed',
                pixel_mask=mask, contaminant_templates=templates, use_irls=False)
    loose = fit_kinematics_2d(**args, contaminant_priors=[(1., .02), None])
    # Center the calibration prior at the existing optimum and keep the same
    # pixel weights. This isolates its effect on the marginalized uncertainty.
    line_amp = loose['contaminant_amplitudes'][1]
    tight = fit_kinematics_2d(**args, contaminant_priors=[(1., .02), (line_amp, .001)])
    for fit in (tight, loose):
        assert_nested(fit)
        assert_array_equal(fit['pixel_mask_used'], mask)
        assert fit['n_valid_pixels'] == mask.sum()
        coeff = np.array(fit['contaminant_amplitudes'])
        assert coeff.shape == (2,)
        assert np.all(np.isfinite(coeff)) and np.all(coeff >= 0)
        assert_allclose(fit['contaminant_model'], coeff[0]*templates[0] + coeff[1]*templates[1])
        residual = (data - fit['model_rot'])[mask]
        chi2 = np.sum(residual**2 / fit['variance_used'][mask])
        penalty = ((coeff[0] - 1.) / .02)**2
        if fit is tight:
            penalty += ((coeff[1] - line_amp) / .001)**2
        assert fit['chi2_rot'] == pytest.approx(chi2)
        assert fit['objective_rot'] == pytest.approx(chi2 + penalty)
        assert np.isfinite(fit['v2re_err_km_s']) and fit['v2re_err_km_s'] > 0
    assert_allclose(tight['variance_used'][mask], loose['variance_used'][mask])
    assert tight['v2re_km_s'] == pytest.approx(loose['v2re_km_s'], abs=1.)
    assert loose['v2re_err_km_s'] > 2*tight['v2re_err_km_s']


def test_clipping_rejects_spike_and_freezes_stage_one_mask(disk_visits):
    visit, _ = disk_visits[0]
    clean = visit['observed_minus_bkg']
    floor = visit['background_e'] + visit['read_noise_e']**2
    spike = np.s_[19:21, 14:16]
    data = clean.copy()
    data[spike] += 15*np.sqrt(clean[spike] + floor)
    args = dict(visit, observed_minus_bkg=data, nuisance_mode='oracle_fixed', compute_covariance=False)
    plain = fit_kinematics_2d(**args)
    clipped = fit_kinematics_2d(**args, robust_sigma_clip=4.)

    # Reconstruct the Stage-1 null and its clipping mask before either final fit.
    null_line = visit['renderer'].render(vproj_km_s=0., rt_pixel=.7*RE_PIX)
    cont = visit['continuum_template']
    weights = 1 / (np.maximum(gaussian_filter(data, 1.), 0.) + floor)
    _, a, b, sky = _profile_amplitudes(data.ravel(), null_line.ravel(), cont.ravel(), weights.ravel())
    stage1 = a*null_line + b*cont + sky
    var = np.maximum(stage1, 0.) + floor
    expected_mask = np.abs(data-stage1) <= 4*np.sqrt(var)
    assert_array_equal(clipped['pixel_mask_used'], expected_mask)
    assert not expected_mask[spike].any()
    assert_nested(clipped)
    for hypothesis in ('rot', 'null'):
        residual = (data - clipped[f'model_{hypothesis}'])[expected_mask]
        chi2 = np.sum(residual**2 / var[expected_mask])
        assert clipped[f'objective_{hypothesis}'] == pytest.approx(chi2, rel=1e-7, abs=1e-8)
    clipped_error = abs(clipped['v2re_km_s'] - V2RE)
    plain_error = abs(plain['v2re_km_s'] - V2RE)
    assert clipped_error < 5.
    assert plain_error > 10.
    assert 10*clipped_error < plain_error


def test_multiroll_masks_and_amplitudes_are_per_visit(disk_visits):
    visits = []
    for i, (visit, neighbor) in enumerate(disk_visits):
        data = visit['observed_minus_bkg'].copy()
        mask = np.ones(data.shape, dtype=bool)
        mask[9:11+i, 12+i:16+i] = False
        if i == 0:
            data += 1.4*neighbor
        data[~mask] = np.nan
        visits.append(dict(visit, observed_minus_bkg=data, pixel_mask=mask,
                           contaminant_templates=[neighbor] if i == 0 else []))
    dispersions = [v['renderer'].order.geometry.dlambda_dp for v in visits]
    assert dispersions[0] > 0 > dispersions[1]
    fit = fit_multiroll_kinematics_2d(visits, nuisance_mode='oracle_fixed')
    assert_nested(fit)
    assert fit['n_visits'] == 2
    assert fit['n_valid_pixels_per_visit'] == [v['pixel_mask'].sum() for v in visits]
    assert_allclose(fit['masked_fraction_per_visit'], [1 - v['pixel_mask'].mean() for v in visits])
    assert fit['v2re_km_s'] == pytest.approx(V2RE, abs=5.)
    first, second = fit['contaminant_amplitudes_per_visit']
    assert_allclose(first, [1.4], rtol=0, atol=1e-3)
    assert second == []


def test_contamination_mask_threshold_and_unmasked_floor():
    image = np.arange(35.).reshape(5, 7)
    args = dict(background_e=5., read_noise_e=2., sigma_threshold=2.)
    # sigma = sqrt(5 + 2^2) = 3 electrons. Equality at six is retained.
    assert_array_equal(build_contamination_mask(image, **args, min_unmasked_fraction=0), image <= 6)
    floor = .35
    mask = build_contamination_mask(image, **args, min_unmasked_fraction=floor)
    nkeep = math.ceil(floor * image.size)
    assert mask.sum() == nkeep
    assert_array_equal(mask, image < nkeep)
    assert not mask[-1, -1]


def test_dual_grating_seam_contaminants_match_ccd_crop():
    options = dict(band='GI', chip_id=1, orders=(0, 1), psf_mode='csst_optical_2d',
                   apply_field_distortion=True, n_exposures=1, exposure_time_s=600.,
                   sampling=SAMPLING, inward_mode='paired')
    morphology = Sersic(2., 1., .7, 33.)
    line = Component(morphology, EmissionLine(HALPHA_A, 3e-14))
    cont = Component(morphology, Spectrum([1500., 20000.], [30., 30.]))
    target = Galaxy('target', (2790., 4589.), (cont, line))
    # The H-alpha window contains both zeroth-order images of the seam galaxy.
    seam = Galaxy('seam', (3685., 4616.), (cont, line))
    nearby = Galaxy('near', (2794., 4592.), (line,))
    far = Galaxy('far', (2790., 4900.), (line,))
    neighbors = [seam, nearby, far]
    cut = extract_target_cutout_and_contaminants(
        target, neighbors, line_wavelength_A=HALPHA_A, window_half_yx=(16, 30), **options)
    inst = cut['instrument']
    assert isinstance(inst.optics, CSSTOpticalPSF)
    assert isinstance(inst.field_distortion, CSSTFieldDistortion)
    records = cut['contaminant_records']
    assert {r['source_id']: r['orders_hit'] for r in records} == {'seam': [0], 'near': [1]}
    assert cut['target_continuum_template'].sum() > 0

    # Render the neighbors into a larger CCD region, then crop in detector coordinates.
    x0, y0 = cut['origin_xy']
    ny, nx = cut['shape_yx']
    margin = 9
    ccd = render_ccd_field(neighbors, origin_xy=(x0-margin, y0-margin),
                           ccd_shape_yx=(ny+2*margin, nx+2*margin), handle_split_seam=True,
                           track_contamination=False, seed=12, **options)
    window = np.s_[margin:margin+ny, margin:margin+nx]
    assert ccd['summary']['n_split_seam_sources'] == 1
    reference = ccd['source'][window]
    assert np.linalg.norm(cut['total_contaminant_image'] - reference) < 1e-4*np.linalg.norm(reference)
    for template, rec in zip(cut['contaminant_templates'], records, strict=True):
        number, = rec['orders_hit']
        order_ref = ccd['order_images'][number][window]
        assert np.linalg.norm(template - order_ref) < 1e-4*np.linalg.norm(order_ref)
        assert template.sum() == pytest.approx(rec['cutout_electrons'])
    zeroth = ccd['order_images'][0][window]
    for side in ('left', 'right'):
        order, = inst.make_order_factory(orders=(0,), side=side)(seam.source_xy)
        dx, dy, valid = order.geometry.offsets(HALPHA_A)
        assert valid
        x = round(seam.source_xy[0] + dx) - x0
        y = round(seam.source_xy[1] + dy) - y0
        assert 2 <= x < nx-2 and 2 <= y < ny-2
        assert zeroth[y-2:y+3, x-2:x+3].sum() > .01 * zeroth.sum()


@pytest.fixture(scope='module')
def tilted_visit(disk_visits):
    visit, neighbor = disk_visits[0]
    clean = visit['observed_minus_bkg']
    ux = np.linspace(-1., 1., clean.shape[1])
    data = clean + 1.35*neighbor*(1 + .30*ux)
    return dict(visit, observed_minus_bkg=data, contaminant_templates=[neighbor])


STRATEGIES = ('unmitigated', 'fixed_subtract', 'joint_deblend', 'contam_mask',
              'joint_deblend_plus_mask')


def test_crowded_strategies_recover_tilted_neighbor_continuum(tilted_visit):
    data = tilted_visit['observed_minus_bkg']
    neighbor, = tilted_visit['contaminant_templates']
    fits = {}
    for strategy in STRATEGIES:
        fit = fit_crowded_kinematics_2d(**tilted_visit, strategy=strategy, include_slope_basis=True,
                                        nuisance_mode='oracle_fixed', compute_covariance=False)
        assert_nested(fit)
        assert fit['strategy'] == strategy and fit['n_contaminants'] == 1
        mask = fit['pixel_mask_used']
        assert mask.dtype == bool and mask.shape == data.shape
        if strategy in ('contam_mask', 'joint_deblend_plus_mask'):
            assert .35 <= mask.mean() < 1
        else:
            assert mask.all()
        if strategy in ('joint_deblend', 'joint_deblend_plus_mask'):
            assert_allclose(fit['contaminant_amplitudes'], [1.35, 1.35*.30], atol=.01, rtol=0)
        else:
            assert fit['contaminant_amplitudes'] == []
        fitted_data = data - neighbor if strategy == 'fixed_subtract' else data
        residual = (fitted_data - fit['model_rot'])[mask]
        assert fit['chi2_rot'] == pytest.approx(np.sum(residual**2 / fit['variance_used'][mask]),
                                                abs=1e-8)
        fits[strategy] = fit
    error = abs(fits['joint_deblend']['v2re_km_s'] - V2RE)
    assert error < 5.
    for strategy in ('unmitigated', 'fixed_subtract'):
        assert 10*error < abs(fits[strategy]['v2re_km_s'] - V2RE)


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_crowded_multiroll_strategies(strategy, disk_visits, tilted_visit):
    second, _ = disk_visits[1]
    joint = fit_crowded_multiroll_kinematics_2d(
        [tilted_visit, dict(second, contaminant_templates=[])],
        strategy=strategy, include_slope_basis=True, nuisance_mode='oracle_fixed',
    )
    assert_nested(joint)
    assert joint['strategy'] == strategy
    assert joint['n_visits'] == 2 and joint['n_contaminants'] == 1
    assert joint['n_contaminants_per_visit'] == [1, 0]
    first_coeff, second_coeff = joint['contaminant_amplitudes_per_visit']
    assert second_coeff == []
    if strategy in ('joint_deblend', 'joint_deblend_plus_mask'):
        assert_allclose(first_coeff, [1.35, 1.35*.30], atol=.001, rtol=0)
        assert joint['v2re_km_s'] == pytest.approx(V2RE, abs=5.)
    else:
        assert first_coeff == []
    masked_first, masked_second = joint['masked_fraction_per_visit']
    assert masked_second == 0
    if strategy in ('contam_mask', 'joint_deblend_plus_mask'):
        assert 0 < masked_first <= .65
    else:
        assert masked_first == 0
