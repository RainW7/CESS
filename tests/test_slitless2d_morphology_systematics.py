"""Wave C2. Noiseless electron stamps and analytic source-plane morphology checks."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import gammaincinv

from cess.slitless2d import (
    BulgeDiskSpec, CSSTFieldDistortion, CSSTOpticalPSF, ClumpSpec, ClumpyDiskSpec,
    FastMultiLineRenderer, GaussianOptics, LinearGeometry, RadialNIIGradientSpec,
    Response, Rotation, Sersic, SpectralOrder, build_bulge_disk_fit_templates,
    effective_radial_nii_metrics, effective_single_sersic, fit_kinematics_2d,
    fit_multiroll_kinematics_2d, generate_random_clumps, get_csst_preset,
    make_line_complex_components, render_bulge_disk_continuum,
    render_clumpy_emission_line, render_radial_nii_halpha,
)
from cess.slitless2d.morphology import _render_weighted_line_samples
from cess.slitless2d.source import C_KMS, HC_ERG_A

Z = 0.2
HA = 6562.80 * (1 + Z)
FLUX = 6e-14  # Integrated primary line flux, erg cm^-2 s^-1.
DISK = Sersic(2., 1., 0.55, 80.)
BULGE = Sersic(0.5, 4., 0.92, 10.)
MIX = BulgeDiskSpec(DISK, BULGE, bulge_to_total=0.45, total_fnu_uJy=100.)
VPROJ = 160.
RT = 0.7 * DISK.re_pixel
V2RE = VPROJ * (2 / np.pi) * np.arctan(2 * DISK.re_pixel / RT)
QUAD = dict(radial_order=8, azimuthal_order=12, cutoff_re=4., line_gh_order=3)


def flat_stamp():
    """Constant throughput and linear trace for absolute electron and centroid tests."""
    order = SpectralOrder(1, Response([HA - 160, HA + 160], [1., 1.]),
                          LinearGeometry(HA, 4.), GaussianOptics(1.3, 1.1))
    return dict(order=order, source_xy=(0., 0.), origin_xy=(-44, -20),
                shape_yx=(41, 89), area_cm2=1e4, total_time_s=600.)


def grating_stamp(band, side, *, optical=False):
    xy = (2800., 4616.) if side == 'left' else (6500., 4616.)
    inst = get_csst_preset(band, preset='csst_msc_v3', chip_id=1 if band == 'GI' else 5,
                           psf_mode='csst_optical_2d' if optical else 'cess_ree80',
                           apply_field_distortion=optical)
    order, = inst.make_order_factory(orders=(1,), side=side)(xy)
    rest = [6548.05, 6583.45] if band == 'GI' else [4861.33, 5006.84]
    dx, dy, valid = order.geometry.offsets(np.asarray(rest) * (1 + Z))
    assert np.all(valid)
    assert np.sign(dx[1] - dx[0]) == (1 if side == 'left' else -1)
    origin = (round(xy[0] + min(dx)) - 10, round(xy[1] + dy.mean()) - 10)
    return dict(order=order, source_xy=xy, origin_xy=origin,
                shape_yx=(21, 21 + int(np.ceil(np.ptp(dx)))), area_cm2=inst.area_cm2,
                total_time_s=600., field_distortion=inst.field_distortion)


@pytest.fixture(scope='module')
def gi_pair():
    return [grating_stamp('GI', side) for side in ('left', 'right')]


def renderer(stamp, complex_name='Halpha_NII', ratio=0.35):
    components = make_line_complex_components(
        DISK, redshift=Z, primary_flux_erg_cm2_s=1., complex_name=complex_name, nii_to_ha=ratio)
    return FastMultiLineRenderer(
        base_morphology=DISK, line_wavelengths_A=[c.spectrum.wavelength_A for c in components],
        line_relative_fluxes=[c.spectrum.flux_erg_cm2_s for c in components],
        reference_flux_erg_cm2_s=FLUX, **QUAD, **stamp)


def clumpy_image(spec, stamp, **kwargs):
    return render_clumpy_emission_line(
        spec, redshift=Z, primary_flux_erg_cm2_s=FLUX, **stamp, **(QUAD | kwargs))


def radial_image(gradient, stamp, **kwargs):
    return render_radial_nii_halpha(
        DISK, gradient, redshift=Z, ha_flux_erg_cm2_s=FLUX, **stamp, **(QUAD | kwargs))


def visit(stamp, scale=1., *, complex_name='Halpha_NII', speed=VPROJ,
          line_amp=1., cont_amp=1., sigma=30.):
    # Set the injected doublet flux before constructing the renderer. Only the
    # fitter uses nii_scale, so a mistaken rescaling of Halpha is observable.
    line = renderer(stamp, complex_name, 0.35 * scale).render(
        vproj_km_s=speed, rt_pixel=RT, sigma_v_km_s=sigma)
    y, x = np.indices(line.shape)
    cont = 12 * np.exp(-0.5 * ((y - line.shape[0] // 2) / 2.1)**2) * (1 + .01 * x)
    return dict(renderer=renderer(stamp, complex_name), continuum_template=cont,
                observed_minus_bkg=line_amp * line + cont_amp * cont,
                background_e=100., read_noise_e=4.5)


def test_clump_validation():
    clump = ClumpSpec(1., 45., .3)
    for key, values in {
        'radius_re': [-1.], 'azimuth_deg': [np.nan], 'flux_fraction': [-.1, 0., 1., 1.1],
        're_over_disk_re': [0.], 're_pixel': [-1.], 'n': [.49, 8.1], 'axis_ratio': [0., 1.1],
        'delta_v_km_s': [-.05 * C_KMS, .05 * C_KMS], 'sigma_v_km_s': [-1., .05 * C_KMS],
        'nii_to_ha': [-.1, np.inf],
    }.items():
        for value in values:
            with pytest.raises(ValueError):
                replace(clump, **{key: value})


def test_clumpy_disk_validation():
    disk = ClumpyDiskSpec(DISK)
    for kw in [dict(disk_morphology=None), dict(clumps=[DISK]), dict(rotation=1)]:
        with pytest.raises(TypeError):
            replace(disk, **kw)
    c = ClumpSpec(1., 45., 0.5)
    assert replace(disk, clumps=[c, c]).total_clump_fraction == 1.
    with pytest.raises(ValueError, match='exceeds unity'):
        replace(disk, clumps=[c, c, c])
    for sigma in [-1., .1 * C_KMS]:
        with pytest.raises(ValueError, match='dispersion'):
            replace(disk, sigma_v_km_s=sigma)


def test_clump_projected_geometry_and_velocity():
    rotation = Rotation(200., 2., 60., systemic_velocity_km_s=-24.)
    # r=Rt=2 pixels and phi=60 degrees, hence V(r)=Vmax/2.
    u, v = 1., DISK.axis_ratio * np.sqrt(3.)
    angle = np.deg2rad(35.)
    for pa, xy in [(0., (u, v)), (90., (-v, u)),
                   (35., (u*np.cos(angle)-v*np.sin(angle), u*np.sin(angle)+v*np.cos(angle)))]:
        host = ClumpyDiskSpec(replace(DISK, pa_deg=pa), rotation=rotation)
        for offset in [0., -43.]:
            c = ClumpSpec(1., 60., .3, delta_v_km_s=offset)
            assert_allclose(host.clump_sky_offset(c), xy, atol=1e-14, rtol=0)
            assert host.clump_los_velocity(c) == pytest.approx(50*np.sqrt(3)/2 - 24 + offset)
            assert replace(host, rotation=None).clump_los_velocity(c) == offset


def test_clump_asymmetry_moments():
    host = ClumpyDiskSpec(replace(DISK, pa_deg=0.))
    assert host.morphology_asymmetry_metrics() == dict(
        n_clumps=0, total_clump_fraction=0., flux_centroid_offset_pix=[0., 0.],
        quadrupole_xy_over_re2=0., quadrupole_xx_minus_yy_over_re2=0.)
    for mode in ['opposite_pair', 'diagonal_shear']:
        clouds = generate_random_clumps(np.random.default_rng(20), quadrant_mode=mode)
        metrics = replace(host, clumps=clouds).morphology_asymmetry_metrics()
        if mode == 'opposite_pair':
            assert np.linalg.norm(metrics['flux_centroid_offset_pix']) < 1e-12
            assert abs(metrics['quadrupole_xy_over_re2']) > .01
        else:
            assert metrics['quadrupole_xy_over_re2'] > .01
        xy = np.array([host.clump_sky_offset(c) for c in clouds]) / DISK.re_pixel
        x, y = xy.T
        f = [c.flux_fraction for c in clouds]
        assert_allclose([metrics['quadrupole_xy_over_re2'], metrics['quadrupole_xx_minus_yy_over_re2']],
                        [f @ (x*y), f @ (x*x-y*y)])


def test_random_clump_budget_and_reproducibility():
    kwargs = dict(n_clumps=5, total_clump_fraction=.371, r_range_re=(.5, 1.3),
                  delta_v_sigma_km_s=25.)
    draws = {}
    for mode in ['random', 'exponential_disk', 'diagonal_shear', 'opposite_pair']:
        clouds = generate_random_clumps(np.random.default_rng(103), quadrant_mode=mode, **kwargs)
        draws[mode] = np.array([c.radius_re for c in clouds])
        assert clouds == generate_random_clumps(np.random.default_rng(103), quadrant_mode=mode, **kwargs)
        assert len(clouds) == (2 if mode == 'opposite_pair' else 5)
        assert all(.5 <= c.radius_re <= 1.3 for c in clouds)
        assert abs(sum(c.flux_fraction for c in clouds) - .371) < 1e-14
        if mode == 'opposite_pair':
            a, b = clouds
            assert a.radius_re == b.radius_re and a.flux_fraction == b.flux_fraction
            assert (b.azimuth_deg - a.azimuth_deg) % 360 == pytest.approx(180.)

    # With identical variates, the truncated exponential CDF must recover the
    # uniform radial quantiles of the random-mode control.
    def survival(r):
        return (1 + 1.678*r) * np.exp(-1.678*r)

    lo, hi = kwargs['r_range_re']
    quantiles = (survival(lo) - survival(draws['exponential_disk'])) / (survival(lo) - survival(hi))
    assert_allclose(quantiles, (draws['random'] - lo) / (hi - lo), atol=1e-12, rtol=0)


def test_clump_generator_empty_and_invalid_inputs():
    rng = np.random.default_rng(7)
    for kw in [dict(n_clumps=0), dict(total_clump_fraction=0.)]:
        assert generate_random_clumps(rng, **kw) == ()
    for kw in [dict(n_clumps=-1), dict(n_clumps=1.5), dict(total_clump_fraction=.96),
               dict(r_range_re=(1., .5)), dict(delta_v_sigma_km_s=-1.), dict(quadrant_mode='spiral')]:
        with pytest.raises(ValueError):
            generate_random_clumps(rng, **kw)


@pytest.mark.parametrize('optical', [False, True], ids=['gaussian', 'msc-v3-optical-distorted'])
def test_smooth_limits_match_fast_renderer(optical):
    stamp = grating_stamp('GI', 'right', optical=optical)
    assert isinstance(stamp['order'].optics, CSSTOpticalPSF if optical else GaussianOptics)
    if optical:
        assert isinstance(stamp['field_distortion'], CSSTFieldDistortion)
    rotation = Rotation(205., RT, 55., systemic_velocity_km_s=31.)
    ref = renderer(stamp).render(vproj_km_s=205*np.sin(np.deg2rad(55.)), rt_pixel=RT,
                                 v_sys_km_s=31., sigma_v_km_s=35.)
    norm = np.linalg.norm(ref)
    assert norm > 0
    for im in [clumpy_image(ClumpyDiskSpec(DISK, rotation=rotation), stamp),
               radial_image(RadialNIIGradientSpec(), stamp, rotation=rotation)]:
        assert np.linalg.norm(im - ref) / norm < 1e-12


def test_weighted_optical_packets_follow_detector_jacobian():
    stamp = grating_stamp('GI', 'right', optical=True)
    field = stamp['field_distortion']
    offsets = np.array([[1.4, -2.], [2., .7]])
    fluxes = FLUX * np.array([[.4, .6], [0., 0.]])
    options = dict(line_wavelengths_A=[HA, HA+10.], v_los=[57., -21.],
                   sigma_v_km_s=[0., 37.], weights_per_line=fluxes)
    for bad in [[0., -1.], [0., np.nan]]:
        with pytest.raises(ValueError, match='dispersion'):
            _render_weighted_line_samples(*offsets, **(options | dict(sigma_v_km_s=bad)), **stamp)
    actual = _render_weighted_line_samples(*offsets, **options, **stamp)
    # Compute the local linear map directly from the published coordinate transform.
    xy = np.array(stamp['source_xy'])
    steps = .05 * np.eye(2)
    jacobian = np.column_stack([
        (np.array(field.local_to_distorted_local(*(xy+d))) -
         np.array(field.local_to_distorted_local(*(xy-d)))) / .1 for d in steps])
    detector = jacobian @ offsets
    expected = _render_weighted_line_samples(
        *detector, **options, **(stamp | dict(field_distortion=None, order_num=1)))
    assert expected.sum() > 0
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-7


def test_clumps_conserve_electrons():
    stamp = flat_stamp()
    waves = np.array([6548.05, 6562.80, 6583.45]) * (1 + Z)
    fluxes = FLUX * np.array([.35 / 3.96, 1., .35 * 2.96 / 3.96])
    electrons = (waves @ fluxes) / HC_ERG_A * stamp['area_cm2'] * stamp['total_time_s']
    for fraction in [0., .25, .50]:
        clouds = (ClumpSpec(1., 45., fraction),) if fraction else ()
        image = clumpy_image(ClumpyDiskSpec(DISK, clouds), stamp, cutoff_re=6.)
        assert abs(image.sum() / electrons - 1) < .015


def test_clump_velocity_and_doublet_flux_override():
    stamp = flat_stamp()
    c = ClumpSpec(1., 45., .3, re_pixel=.7, sigma_v_km_s=0., nii_to_ha=0.)
    host = ClumpyDiskSpec(DISK, (c,), sigma_v_km_s=0.)
    # Remove the smooth host, then compare to a Doppler shift on the linear trace.
    smooth = (1-c.flux_fraction) * clumpy_image(replace(host, clumps=()), stamp)
    single = clumpy_image(host, stamp) - smooth
    shifted = clumpy_image(replace(host, clumps=(replace(c, delta_v_km_s=400.),)), stamp) - smooth
    x = np.arange(single.shape[1])
    centroid = lambda image: x @ image.sum(axis=0) / image.sum()
    assert centroid(shifted) - centroid(single) == pytest.approx(HA * 400 / C_KMS / 4., abs=1e-5)
    assert shifted.sum() == pytest.approx(single.sum(), rel=1e-12)
    doublet = clumpy_image(replace(host, clumps=(replace(c, nii_to_ha=.8),)), stamp) - smooth - single
    mean_wave = (6548.05 + 2.96*6583.45) * (1 + Z) / 3.96
    assert doublet.sum() / single.sum() == pytest.approx(.8 * mean_wave / HA, rel=1e-12)


def test_opposite_dispersion_suppresses_clump_false_rotation(gi_pair):
    clouds = generate_random_clumps(np.random.default_rng(14), n_clumps=1,
                                    total_clump_fraction=.30, quadrant_mode='diagonal_shear')
    host = ClumpyDiskSpec(DISK, clouds, Rotation(0., RT, 60.), sigma_v_km_s=30.)
    visits = []
    for stamp in gi_pair:
        obs = visit(stamp, complex_name='Halpha')
        obs['observed_minus_bkg'] = clumpy_image(host, stamp, complex_name='Halpha') + obs['continuum_template']
        visits.append(obs)
    one = fit_kinematics_2d(**visits[1], nuisance_mode='oracle_fixed', compute_covariance=False)
    both = fit_multiroll_kinematics_2d(visits, nuisance_mode='oracle_fixed')
    assert one['delta_chi2_rot'] > 25 and abs(one['v2re_km_s']) > 25
    assert abs(both['v2re_km_s']) < abs(one['v2re_km_s']) / 5
    assert 0 <= both['delta_chi2_rot'] < one['delta_chi2_rot'] / 5


def test_bulge_disk_validation():
    for key in ['disk_morphology', 'bulge_morphology', 'disk_rotation']:
        with pytest.raises(TypeError):
            replace(MIX, **{key: 1})
    for key, values in {
        'bulge_to_total': [-.1, 1.1], 'total_fnu_uJy': [0.], 'pivot_wave_A': [-1.],
        'balmer_rest_wave_A': [0.], 'bulge_spectral_slope': [np.nan], 'disk_spectral_slope': [np.inf],
        'disk_balmer_abs_ew_rest_A': [-1.], 'bulge_balmer_abs_ew_rest_A': [-1.],
        'disk_balmer_sigma_v_km_s': [-1.], 'bulge_balmer_sigma_v_km_s': [-1.],
    }.items():
        for value in values:
            with pytest.raises(ValueError):
                replace(MIX, **{key: value})
    for z, step in [(-.1, 16.), (Z, 0.)]:
        with pytest.raises(ValueError, match='wavelength step'):
            render_bulge_disk_continuum(MIX, redshift=z, max_wave_step_A=step, **flat_stamp())


def test_effective_single_sersic_limits_and_mixture():
    assert effective_single_sersic(replace(MIX, bulge_to_total=0.)) == DISK
    assert effective_single_sersic(replace(MIX, bulge_to_total=1.)) == BULGE
    effective = effective_single_sersic(replace(MIX, bulge_to_total=.35))
    assert BULGE.re_pixel < effective.re_pixel < DISK.re_pixel
    assert DISK.n < effective.n < BULGE.n
    assert effective.axis_ratio == .65 * DISK.axis_ratio + .35 * BULGE.axis_ratio


def test_zero_absorption_and_pure_disk_continuum():
    for fraction in [0., .45]:
        out = render_bulge_disk_continuum(replace(MIX, bulge_to_total=fraction), redshift=Z, **flat_stamp())
        assert_array_equal(out['balmer_absorption_deficit_e'], 0.)
        assert_array_equal(out['total_continuum_e'], out['smooth_total_continuum_e'])
        if fraction == 0:
            assert_array_equal(out['bulge_continuum_e'], 0.)
            for key in ['disk_continuum_e', 'effective_single_continuum_e']:
                assert_allclose(out['total_continuum_e'], out[key], rtol=1e-13, atol=0)


def test_balmer_deficit_wavelength_and_equivalent_width():
    stamp = flat_stamp()
    # Put Halpha off the stamp center to catch rest/observed wavelength and anchor errors.
    stamp['order'] = replace(stamp['order'], geometry=LinearGeometry(HA - 36., 4.))
    deficits = []
    for ew in [2., 4.]:
        spec = replace(MIX, disk_balmer_abs_ew_rest_A=ew, bulge_balmer_abs_ew_rest_A=ew,
                       disk_rotation=Rotation(180., RT, 55.))
        out = render_bulge_disk_continuum(spec, redshift=Z, **stamp, include_effective_single=False)
        assert out['effective_single_continuum_e'] is None
        assert np.min(out['total_continuum_e']) >= 0
        deficit = out['balmer_absorption_deficit_e']
        assert deficit.min() >= 0 and deficit.sum() > 0
        x = np.arange(deficit.shape[1])
        center = 9 - stamp['origin_xy'][0]
        profile = deficit.sum(axis=0)
        assert abs(x @ profile / profile.sum() - center) < .1
        assert profile[abs(x - center) <= 5].sum() > .95 * profile.sum()
        deficits.append(deficit)
        flam = MIX.total_fnu_uJy * 1e-29 * 2.99792458e18 / HA**2
        assert_allclose([out['disk_balmer_flux_erg_cm2_s'], out['bulge_balmer_flux_erg_cm2_s']],
                        flam * ew * (1 + Z) * np.array([.55, .45]), rtol=1e-12, atol=0)
    assert_allclose(deficits[1], 2*deficits[0], atol=1e-10, rtol=1e-10)


def test_red_bulge_slope_tilts_continuum():
    ratios = []
    for slope in [0., 3.]:
        out = render_bulge_disk_continuum(replace(MIX, bulge_spectral_slope=slope),
                                          redshift=Z, **flat_stamp(), include_effective_single=False)
        trace = out['bulge_continuum_e'].sum(axis=0)
        middle = len(trace) // 2
        ratios.append(trace[middle+1:].sum() / trace[:middle].sum())
    assert ratios[1] > 1.03 * ratios[0]


def test_bright_bulge_deblend_recovers_rotation_and_both_continua():
    stamp = flat_stamp()
    templates = build_bulge_disk_fit_templates(MIX, **stamp)
    cont = render_bulge_disk_continuum(MIX, redshift=Z, **stamp)
    assert_allclose(templates['effective_single_template_e'] * MIX.total_fnu_uJy,
                    cont['effective_single_continuum_e'], rtol=1e-12, atol=1e-12)
    model = renderer(stamp)
    data = cont['total_continuum_e'] + model.render(vproj_km_s=VPROJ, rt_pixel=RT)
    fit = fit_kinematics_2d(
        data, renderer=model, continuum_template=templates['disk_template_e'],
        contaminant_templates=[templates['bulge_template_e']], background_e=100., read_noise_e=4.5,
        nuisance_mode='oracle_fixed', compute_covariance=False)
    assert fit['v2re_km_s'] == pytest.approx(V2RE, abs=2.)
    assert_allclose([fit['continuum_amplitude'], *fit['contaminant_amplitudes']], [55., 45.], rtol=.001)


def test_radial_gradient_validation():
    for kw in [dict(nii_to_ha_at_re=-.01), dict(gradient_dex_per_re=np.nan),
               *[dict(ratio_bounds=b) for b in [(-.1, 1.), (.6, .5), (np.inf, np.inf), (0., np.nan)]]]:
        with pytest.raises(ValueError):
            RadialNIIGradientSpec(**kw)
    for cutoff in [0., -1., np.inf]:
        with pytest.raises(ValueError, match='cutoff_re'):
            effective_radial_nii_metrics(RadialNIIGradientSpec(), DISK, cutoff_re=cutoff)
    with pytest.raises(ValueError, match='ha_flux'):
        render_radial_nii_halpha(DISK, RadialNIIGradientSpec(), redshift=Z,
                                 ha_flux_erg_cm2_s=-FLUX, **flat_stamp())


def test_exponential_gradient_closed_form():
    # In units of Halpha Re, both profiles are exponentials. Integrate r exp(-k r)
    # to the same finite aperture used in the metrics, including the half-light radii.
    cutoff, gradient, ratio = 4., -.35, .7
    spec = RadialNIIGradientSpec(ratio, gradient, (0., np.inf))
    k_ha = gammaincinv(2., .5)
    k_nii = k_ha - gradient * np.log(10.)
    def mass(k):
        return 1 - np.exp(-k * cutoff) * (1 + k * cutoff)
    def half(k):
        return gammaincinv(2., mass(k)/2) / k
    expected = ratio * 10**(-gradient) * (k_ha/k_nii)**2 * mass(k_nii)/mass(k_ha)
    metrics = effective_radial_nii_metrics(spec, DISK, cutoff_re=cutoff)
    assert_allclose([metrics['integrated_nii_to_ha'], metrics['nii_re_over_ha_re']],
                    [expected, half(k_nii)/half(k_ha)], rtol=1e-10, atol=0)


def test_clipped_gradient_sizes_and_zero_emission():
    for gradient in [-.25, 0., .25]:
        spec = RadialNIIGradientSpec(.35, gradient, (.25, .5))
        metrics = effective_radial_nii_metrics(spec, DISK)
        if gradient:
            limits = [.5, .25] if gradient < 0 else [.25, .5]
            assert_allclose([metrics['nii_to_ha_center'], metrics['nii_to_ha_2re']], limits)
            assert np.sign(metrics['nii_re_over_ha_re'] - 1.) == np.sign(gradient)
            assert .25 < metrics['integrated_nii_to_ha'] < .5
        else:
            assert metrics['nii_re_over_ha_re'] == 1. and metrics['integrated_nii_to_ha'] == .35
    metrics = effective_radial_nii_metrics(RadialNIIGradientSpec(0., -.25), DISK)
    assert metrics['integrated_nii_to_ha'] == 0. and np.isnan(metrics['nii_re_over_ha_re'])


def test_negative_gradient_concentrates_isolated_nii_6583():
    stamp = flat_stamp()
    w = 6583.45 * (1 + Z)
    # A narrow, flat passband transmits only 6583. The static source puts all
    # photons at their systemic wavelength; aperture radii are detector pixels.
    stamp['order'] = replace(stamp['order'], response=Response([w-1, w+1], [1., 1.]),
                             geometry=LinearGeometry(w, 4.))
    gradient = RadialNIIGradientSpec(.35, -.35)
    ratio = effective_radial_nii_metrics(gradient, DISK)['integrated_nii_to_ha']
    y, x = np.indices(stamp['shape_yx'])
    r = np.hypot(x + stamp['origin_xy'][0], y + stamp['origin_xy'][1])
    totals, concentrations = [], []
    for spec in [gradient, RadialNIIGradientSpec(ratio)]:
        im = radial_image(spec, stamp, sigma_v_km_s=0., radial_order=40, cutoff_re=6.)
        totals.append(im.sum())
        concentrations.append(im[r <= 2].sum() / im[r > 2].sum())
    assert totals[0] == pytest.approx(totals[1], rel=2e-4)
    assert concentrations[0] > 1.15 * concentrations[1]


def test_ratio_fit_validation(gi_pair):
    good = visit(gi_pair[0])
    for value, obs, msg in [
        (1, good, 'boolean'),
        *[(True, visit(gi_pair[0], complex_name=name), 'Halpha') for name in ['OIII_Hbeta', 'OII', 'Halpha']],
    ]:
        with pytest.raises(ValueError, match=msg):
            fit_kinematics_2d(**obs, fit_nii_ratio=value)
        with pytest.raises(ValueError, match=msg):
            fit_multiroll_kinematics_2d([obs, obs], fit_nii_ratio=value)
    kw = dict(fit_nii_ratio=True, priors={'vproj_bounds': (1., 300.)})
    with pytest.raises(ValueError, match='include zero'):
        fit_kinematics_2d(**good, **kw)
    with pytest.raises(ValueError, match='include zero'):
        fit_multiroll_kinematics_2d([good, good], **kw)


def test_default_fixed_ratio(gi_pair):
    visits = [visit(stamp) for stamp in gi_pair]
    one = fit_kinematics_2d(**visits[1], nuisance_mode='oracle_fixed')
    both = fit_multiroll_kinematics_2d(visits, nuisance_mode='oracle_fixed')
    assert one['nii_scale'] == both['nii_scale'] == 1.
    assert np.isnan(one['nii_scale_err'])


@pytest.mark.parametrize('mode', ['oracle_fixed', 'free_kinematics', 'realistic'])
def test_free_ratio_static_null_exactly_nested(gi_pair, mode):
    visits = [visit(stamp, scale=1.4, speed=0.) for stamp in gi_pair]
    # Offset the turnover prior beyond its upper bound: its unavoidable
    # contribution (one squared sigma) must occur in both profiled objectives.
    kw = dict(nuisance_mode=mode, fit_nii_ratio=True, rt_prior=True, priors=dict(
        log_rt_over_re_prior_center=np.log(3.) + .4, log_rt_over_re_prior_sigma=.4,
        nii_scale_prior_center=1.4, nii_scale_prior_sigma=.5, sigma_v_prior_center=30.))
    for fit in [fit_kinematics_2d(**visits[1], compute_covariance=False, **kw),
                fit_multiroll_kinematics_2d(visits, **kw)]:
        assert fit['objective_rot'] <= fit['objective_null']
        assert_allclose([fit['objective_rot'], fit['objective_null']], 1., atol=1e-7, rtol=0)
        assert 0 <= fit['delta_chi2_rot'] < 1e-7
        assert fit['nii_scale'] == pytest.approx(1.4, abs=1e-5)


@pytest.mark.parametrize('scale', [.25, 2.])
def test_free_ratio_and_velocity_recovery(gi_pair, scale):
    visits = [visit(stamp, scale) for stamp in gi_pair]
    one = fit_kinematics_2d(**visits[1], fit_nii_ratio=True, nuisance_mode='oracle_fixed')
    both = fit_multiroll_kinematics_2d(visits, fit_nii_ratio=True, nuisance_mode='oracle_fixed')
    assert np.isfinite(one['nii_scale_err']) and one['nii_scale_err'] > 0
    for fit in (one, both):
        assert fit['nii_scale'] == pytest.approx(scale, rel=1e-4)
        assert fit['v2re_km_s'] == pytest.approx(V2RE, abs=.2)
        assert fit['delta_chi2_rot'] > 0


def test_gv_gi_independent_amplitudes_with_shared_free_ratio(gi_pair):
    visits = [visit(grating_stamp('GV', 'left'), complex_name='OIII_Hbeta', line_amp=.45, cont_amp=.70),
              visit(gi_pair[1], scale=1.65, line_amp=1.80, cont_amp=1.50)]
    fit = fit_multiroll_kinematics_2d(visits, fit_nii_ratio=True, independent_visit_amplitudes=True,
                                       nuisance_mode='oracle_fixed')
    assert fit['v2re_km_s'] == pytest.approx(V2RE, abs=.2)
    assert fit['nii_scale'] == pytest.approx(1.65, rel=1e-4)
    assert_allclose(fit['line_amplitudes_per_visit'], [.45, 1.80], rtol=1e-4)
    assert_allclose(fit['continuum_amplitudes_per_visit'], [.70, 1.50], rtol=1e-4)
