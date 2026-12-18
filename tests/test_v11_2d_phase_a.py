"""Track 2 phase A. Controlled noiseless recovery and analytic normalization tests."""
import math
import subprocess
import sys

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import gamma, gammainc, gammaincinv

import cess.slitless2d as sl
from cess.slitless2d import presets
from cess.slitless2d.kinematics import DEFAULT_PRIORS
from cess.slitless2d.source import C_KMS, _radial_quadrature, _sersic_cartesian_stamp


def renderer(sign=1, *, complex_name='Halpha', re=4., star=None, names=True, kernel=False):
    waves, flux, labels = sl.line_complex_specs(complex_name, .2)
    shape = (33, 47) if len(waves) == 1 else (49, 99)
    xy = (6450., 4616.)
    center = (min(waves)+max(waves))/2
    order = sl.SpectralOrder(
        1, sl.Response([7000., 8900.], [.6, .6]),
        sl.LinearGeometry(center, sign*4., slope=.04),
        sl.CSSTOpticalPSF() if kernel else sl.GaussianOptics(1.25, 1.25))
    return sl.FastMultiLineRenderer(
        base_morphology=sl.Sersic(re, 1., .6, 70. if sign > 0 else 110.),
        stellar_re_pixel=star, line_wavelengths_A=waves, line_relative_fluxes=flux,
        line_names=labels if names else None, reference_flux_erg_cm2_s=3.e-13,
        source_xy=xy, shape_yx=shape, origin_xy=(int(xy[0])-shape[1]//2, int(xy[1])-shape[0]//2),
        area_cm2=2.e4, total_time_s=600., order=order, radial_order=10, azimuthal_order=16,
        cutoff_re=3.5, line_gh_order=3)


def visit(r, v=160., rt=2.4, vsys=0., xy=(0., 0.), **options):
    y, x = np.indices(r.shape_yx)
    cont = 3500.*np.exp(-.5*((x-14.)**2/3.**2 + (y-14.)**2/2.**2))
    line = r.render(vproj_km_s=v, rt_pixel=rt, v_sys_km_s=vsys, dx_pix=xy[0], dy_pix=xy[1], **options)
    return dict(renderer=r, continuum_template=cont, background_e=80., read_noise_e=4.,
                observed_minus_bkg=1.2*line+.8*sl.shift_image_cubic(cont, xy)+3.)


def check_errors(fit):
    for key in ('vproj', 'v2re'):
        conditional = fit[key+'_err_conditional_km_s']
        marginal = fit[key+'_err_marginal_km_s']
        assert 0 < conditional <= marginal < np.inf
        assert marginal == fit[key+'_err_km_s']


@pytest.mark.parametrize('vsys', [-1200., 1200.])
def test_signed_blind_registration(vsys):
    offsets = np.array([[.35, -.40], [-.35, .40]])
    views = [visit(renderer(sign), vsys=vsys, xy=xy) for sign, xy in zip([1, -1], offsets)]
    fast = sl.fit_blind_recentered_profile(
        views, vproj_grid=[-160., 0., 120., 160., 200.], rt_grid=[1.8, 2.4, 3.2],
        re_pixel=4., prior_sigma_xy_pix=2.)
    joint = sl.fit_multiroll_kinematics_2d(
        views, nuisance_mode='oracle_fixed', blind_vsys_search=True, free_per_visit_vsys=False,
        fit_visit_offsets=True, visit_offset_prior_sigma_pix=(2., 2.), compute_covariance=True)
    assert not fast['edge_hit'] and fast['converged']
    assert abs(fast['coarse_v_sys_km_s']-vsys) <= 100.
    assert fast['chi2'] >= fast['D'] >= 0. and fast['dof'] == 2*33*47-12
    assert fast['gauss_newton_hessian'].shape == fast['nuisance_covariance'].shape == (10, 10)
    assert_allclose(fast['offsets_xy_pix'], offsets, atol=.03)
    assert_allclose(joint['visit_offsets_xy_pix'], offsets, atol=.002)
    assert_allclose(joint['v_sys_list_km_s'], vsys, atol=.2)
    assert abs(fast['v_sys_km_s']-vsys) < 5.
    assert joint['optimizer_success'] and joint['null_optimizer_success'] and not joint['bad_fit']
    for fit in (fast, joint):
        assert fit['vproj_km_s'] == pytest.approx(160., abs=1.)
        assert fit['rt_pixel'] == pytest.approx(2.4, abs=.05)
        check_errors(fit)


def test_single_blind_and_free_sigma():
    obs = visit(renderer(), vsys=-1500., xy=(-.35, .40), sigma_v_km_s=45.)
    result = sl.fit_kinematics_2d(**obs, blind_vsys_search=True, fit_xy_offset=True,
                                  xy_offset_prior_sigma_pix=2., nuisance_mode='free_kinematics')
    assert result['v_sys_km_s'] == pytest.approx(-1500., abs=.5)
    assert_allclose(result['xy_offset_pix'], [-.35, .40], atol=.003)
    assert result['sigma_v_km_s'] == pytest.approx(45., abs=2.)
    assert result['objective_null'] > result['objective_rot']
    check_errors(result)


def test_extended_sii_and_distinct_radii():
    assert DEFAULT_PRIORS['log_rt_over_re_bounds'] == (math.log(.15), math.log(3.))
    views = [visit(renderer(sign, complex_name='Halpha_NII_SII', re=12., star=9., names=sign > 0),
                   rt=5., nii_scale=.7, sii_scale=1.65) for sign in [1, -1]]
    opts = dict(nuisance_mode='oracle_fixed', fit_sii_ratio=True, fit_nii_ratio=True, compute_covariance=True)
    for fit in (sl.fit_kinematics_2d(**views[0], **opts), sl.fit_multiroll_kinematics_2d(views, **opts)):
        assert fit['sii_scale'] == pytest.approx(1.65, abs=.001)
        assert fit['nii_scale'] == pytest.approx(.7, abs=.001)
        assert 0 < fit['sii_scale_err'] < np.inf
        assert fit['re_star_pixel'] == 9. and fit['re_gas_pixel'] == 12.
        assert fit['rt_pixel'] == pytest.approx(5., abs=.01)
        assert fit['rt_over_re_star'] == fit['rt_over_re'] == fit['rt_pixel']/9.
        assert fit['rt_over_re_gas'] == fit['rt_pixel']/12.
        assert fit['v2re_km_s'] == fit['v2re_star_km_s']
        for key, re in [('star', 9.), ('gas', 12.)]:
            assert fit[f'v2re_{key}_km_s'] == pytest.approx(160.*2/np.pi*np.arctan(2*re/5), abs=.1)


@pytest.mark.parametrize('kernel', [False, True])
def test_custom_packet_optics_and_doublet_scaling(kernel):
    r = renderer(complex_name='Halpha_NII_SII', names=False, kernel=kernel)
    assert_array_equal(r._nii_lines, [1, 0, 1, 0, 0])
    assert_array_equal(r._sii_lines, [0, 0, 0, 1, 1])
    args = dict(vproj_km_s=-140., rt_pixel=3., dx_pix=.33, dy_pix=-.29, delta_pa_deg=-5.)
    image = r.render(**args)
    assert_allclose(r.render_custom_packets(r.u, r.v, r.w.copy(), r.r, r.cp, **args), image, atol=1.e-10)
    no_sii = r.render(**args, sii_scale=0.)
    assert image.sum() > no_sii.sum()
    assert_allclose(r.render(**args, sii_scale=2.), 2*image-no_sii, atol=1.e-9)


@pytest.mark.parametrize('n', [.2, .3, .49])
def test_low_index_mass_and_shape(n):
    morph = sl.Sersic(4., n, .65)
    assert sl.ClumpSpec(1., 45., .3, n=n).n == n
    assert sl.effective_single_sersic(sl.BulgeDiskSpec(morph, morph)).n == pytest.approx(n)
    b = gammaincinv(2*n, .5)
    expected_r2 = 16.*gamma(4*n)/gamma(2*n)/b**(2*n)
    for cutoff in (1., 8.):
        sampling = sl.Sampling(radial_order=12, cutoff_re=cutoff)
        enclosed = gammainc(2*n, b*cutoff**(1/n))
        radii, weights, mass = _radial_quadrature(n, 4., cutoff, 12)
        assert_allclose([weights.sum(), mass], enclosed, atol=2.e-13)
        assert_allclose(weights @ radii**2, expected_r2*gammainc(4*n, b*cutoff**(1/n)), rtol=1.e-8)
        for sampler in (sl.spatial_samples, sl.adaptive_spatial_samples):
            x, y, w, radius, cp, fraction = sampler(morph, sampling)
            assert np.isfinite([x, y, w, radius, cp]).all() and (w >= 0).all()
            assert_allclose([w.sum(), fraction, w@x, w@y], [enclosed, enclosed, 0., 0.], atol=2.e-12)
        stamp, x = _sersic_cartesian_stamp(morph, sampling, 4, (0., 0.), None)
        assert np.isfinite(stamp).all() and stamp.min() >= 0.
        assert stamp.sum() == pytest.approx(enclosed, abs=1.e-12)
        assert_allclose(stamp, stamp[::-1, ::-1], atol=1.e-15)
        if cutoff == 8.:
            assert (stamp@x**2).sum() == pytest.approx(expected_r2/2, rel=3.e-4)


def test_low_index_limits_and_unresolved_cusp():
    with pytest.raises(ValueError):
        sl.Sersic(1., .199)
    with pytest.raises(ValueError):
        sl.ClumpSpec(1., 0., .1, n=.19)
    stamp, _ = _sersic_cartesian_stamp(sl.Sersic(.002, .2, .5, 30.), sl.Sampling(), 2, (0., 0.), None)
    assert stamp[1, 1] == pytest.approx(1.)


@pytest.mark.parametrize('code,kind,n', [(1, 'REX', 1.), (2, 'EXP', 1.), (3, 'DEV', 4.), (4, 'SER', .2)])
def test_tractor_types_and_radius(code, kind, n):
    row = dict(TYPE=code, SHAPE_R=.012, SHAPE_E1=.0, SHAPE_E2=.25, SERSIC=.1,
               SHAPE_R_ERR=-99., SHAPE_R_IVAR=1.e4)
    with pytest.raises(ValueError, match='numeric_type_map'):
        sl.parse_tractor_morphology(row)
    a = sl.parse_tractor_morphology(row, numeric_type_map=sl.SEEDCAT2_TRACTOR_TYPE_MAP)
    assert a.tractor_type == kind and not a.unresolved_psf
    assert a.re_pixel == pytest.approx(.012/.074)
    assert a.sersic_n == n and a.shape_r_snr == pytest.approx(1.2)
    if kind == 'REX':
        assert a.morph_axis_ratio == 1. and a.kinematic_inclination_deg is None
    else:
        assert a.pa_deg == 45. and a.morph_axis_ratio == .6
        assert not a.inclination_decoupled
        assert_allclose(a.kinematic_sin_i, np.sqrt((1-.6**2)/(1-.2**2)))


@pytest.mark.parametrize('kind,radius', [(b' rex ', .12), ('PSF ', .5), ('EXP', np.nan), ('DEV', 0.)])
def test_round_types_are_not_face_on(kind, radius):
    row = dict(TYPE=kind, SHAPE_R=radius, SHAPE_R_ERR=-99.)
    a = sl.parse_tractor_morphology(row)
    assert a.inclination_decoupled and a.shape_r_snr is None
    assert a.kinematic_inclination_deg is a.kinematic_sin_i is a.kinematic_axis_ratio is None
    if a.tractor_type != 'REX':
        assert a.unresolved_psf and a.re_arcsec == .037
    b = sl.parse_tractor_morphology(row, rng=np.random.default_rng(44))
    cos_i = np.random.default_rng(44).uniform()
    assert_allclose(b.kinematic_axis_ratio, np.sqrt(cos_i**2+.04*(1.-cos_i**2)))
    rot = sl.Rotation(-200., .6, b.kinematic_inclination_deg)
    with pytest.raises(ValueError, match='allow_decoupled'):
        sl.validate_morphology_kinematics_consistency(b.morphology, rot)
    sl.validate_morphology_kinematics_consistency(b.morphology, rot, allow_decoupled=True)
    sl.validate_morphology_kinematics_consistency(a.morphology, sl.Rotation(10., .6, 90.))


def test_tully_fisher_isotropic_and_legacy():
    args = dict(log_mstar=10., redshift=.2, axis_ratio=np.ones(5000), rng=123)
    legacy = sl.assign_tully_fisher_kinematics(**args)
    assert 'inclination_decoupled' not in legacy
    types = np.tile([b' rex ', b'PSF ', b'EXP', b'SER'], 1250)
    new = sl.assign_tully_fisher_kinematics(**args, tractor_type=types)
    fixed = sl.assign_tully_fisher_kinematics(**args, tractor_type=types, decouple_round_types=False)
    for key, value in legacy.items():
        assert_array_equal(fixed[key], value)
    assert_array_equal(legacy['vmax_km_s'], new['vmax_km_s'])
    mask = new['inclination_decoupled']
    assert_array_equal(mask, np.arange(len(mask)) % 4 < 2)
    assert_allclose(new['sin_i'][~mask], 0.)
    assert np.cos(np.deg2rad(new['inclination_deg'][mask])).mean() == pytest.approx(.5, abs=.02)
    assert_allclose(new['kinematic_axis_ratio']**2, 1.-.96*new['sin_i']**2)


def test_product_bridge(tmp_path):
    product = tmp_path/'source.h5'
    with h5py.File(product, 'w') as h:
        h['ID'] = [b'src']
        ds = h.create_dataset('parameters_desi', data=[[.25, .2, 1., 4., .01]])
        ds.attrs['columns'] = ['n', 'Re', 'baratio', 'TYPE', 'SHAPE_R']
        h['GI/wave'] = [7100., 8300.]
        h['GI/flux_ujy'] = [[10., 12.]]
    legacy = sl.load_cess_1d_source(product, 0)
    assert legacy['morphology'] == sl.Sersic(.5, .25)
    assert 'tractor_morphology' not in legacy
    new = sl.load_cess_1d_source(product, 0, use_tractor_morphology=True,
        tractor_row=dict(TYPE='SER', SHAPE_R=.008, SERSIC=.3), pixel_scale_arcsec=.08)
    assert new['morphology'] is new['tractor_morphology'].morphology
    assert new['morphology'].re_pixel == pytest.approx(.1)


def test_complex_fluxes_and_names():
    args = dict(nii_to_ha=.4, sii_to_ha=.6, sii_doublet_ratio=1.5)
    waves, flux, names = sl.line_complex_specs('Halpha_NII_SII', .2, **args)
    assert_allclose(waves, 1.2*np.array([6548.05, 6562.8, 6583.45, 6716.44, 6730.82]))
    assert_allclose(flux, [.4/3.96, 1., .4*2.96/3.96, .36, .24])
    components = sl.make_line_complex_components(sl.Sersic(1.), redshift=.2,
        primary_flux_erg_cm2_s=2., complex_name='Halpha_NII_SII', **args)
    assert names == tuple(c.name for c in components)
    assert_allclose([c.spectrum.flux_erg_cm2_s for c in components], 2.*np.asarray(flux))
    with pytest.raises(ValueError):
        sl.line_complex_specs('Halpha_NII_SII', 0., sii_doublet_ratio=0.)
    for c in ('OIII_Hbeta', 'OII', 'Halpha'):
        r = renderer(complex_name=c, names=False)
        assert not r._nii_lines.any() and not r._sii_lines.any()
    obs = visit(renderer())
    with pytest.raises(ValueError, match='S II'):
        sl.fit_kinematics_2d(**obs, fit_sii_ratio=True)
    with pytest.raises(ValueError, match='S II'):
        sl.fit_multiroll_kinematics_2d([obs, obs], fit_sii_ratio=True)


@pytest.mark.parametrize('reference,explicit,expected', [('star', None, 6.), ('gas', None, 9.), ('gas', 4., 4.)])
def test_preset_balmer_before_render(monkeypatch, reference, explicit, expected):
    def capture(galaxies, *args, **kwargs):
        return galaxies[0].components, None, {}
    monkeypatch.setattr(presets, 'render_observation', capture)
    components, _, prov, _ = sl.simulate_parametric_galaxy(
        orders=(1,), line_complex='Halpha_NII_SII', gas_re_scale=1.5, re_arcsec=.74,
        rt_reference=reference, rt_pixel=explicit, v_sys_km_s=1200., balmer_absorption_ew_rest_A=3.)
    assert len(components) == 6
    assert components[-1].rotation.rt_pixel == pytest.approx(expected)
    spec = components[0].spectrum
    assert np.min(spec.fnu_ujy) > 0
    center = 6562.8*1.2*(1+1200./C_KMS)
    assert spec.wave_A[spec.fnu_ujy.argmin()] == pytest.approx(center)
    deficit = 1.-spec.fnu_ujy/spec.fnu_ujy[0]
    ew = np.sum(.5*(deficit[1:]+deficit[:-1])*np.diff(spec.wave_A))*6562.8/center
    assert ew == pytest.approx(3., rel=1.e-7)
    assert prov['balmer_absorption']['balmer_absorption_ew_rest_A'] == pytest.approx(3.)


@pytest.mark.parametrize('dispersion,slope', [(-4., .6), (3., -.7)])
def test_exact_velocity_vector(dispersion, slope):
    geom = sl.LinearGeometry(7000., dispersion, slope, 3., 12., -5.)
    w = 7875.
    vec = sl.dispersion_velocity_vector_pix_per_kms(geom, w)
    for v in (-1500., 1200.):
        shifted = np.array(geom.offsets(w*(1+v/C_KMS))[:2])
        assert_allclose(shifted-geom.offsets(w)[:2], v*vec, atol=1.e-11)
    curved = sl.PolynomialGeometry((1., slope, .001), (7000., dispersion), dx_range=(-400., 400.))
    local = [np.array(curved.offsets(w*(1+v/C_KMS))[:2]) for v in (10., -10.)]
    assert_allclose(sl.dispersion_velocity_vector_pix_per_kms(curved, w), (local[0]-local[1])/20.)


def test_keys_cubic_and_explicit_template_registration():
    y, x = np.indices((25, 41))
    line = np.exp(-.5*((x-21.)**2+(y-13.)**2)/2.**2)
    cont = np.exp(-.5*((x-8.)**2+(y-10.)**2)/3.**2)
    stack = np.stack([line, cont], axis=2)
    assert_array_equal(sl.shift_image_cubic(stack, (2., -1.))[:-1, 2:], stack[1:, :-2])
    shift = [.35, -.4]
    displaced = sl.shift_image_cubic(line, shift)
    assert_allclose([(displaced*x).sum(), (displaced*y).sum()], np.array([21.35, 12.6])*line.sum(), atol=1.e-5)
    view = dict(data=3.*sl.shift_image_cubic(line, (4.35, -.4))+sl.shift_image_cubic(cont, shift)+.22,
                line_template=line, continuum_template=cont, ivar=1.e4, dispersion_vector=(.004, 0.))
    reg = sl.solve_blind_recentering([view], prior_sigma_xy_pix=2., n_rounds=4)
    assert reg['converged'] and reg['n_rounds'] == 4
    assert reg['v_sys_km_s'] == pytest.approx(1000., abs=.1)
    assert_allclose(reg['offsets_xy_pix'][0], shift, atol=1.e-4)
    assert_allclose(reg['gauss_newton_hessian']@reg['nuisance_covariance'], np.eye(6), atol=1.e-7)
    edge = sl.solve_blind_recentering([view], v_sys_limit_km_s=500., fit_xy_offsets=False)
    assert edge['edge_hit'] and not edge['converged']
    assert_allclose(edge['offsets_xy_pix'], 0.)


def test_import_reads_no_cess_resources():
    code = r"""
import sys
from pathlib import Path
resources = []
def audit(event, args):
    if event == 'open' and isinstance(args[0], str):
        p = Path(args[0])
        if 'cess' in p.parts and ('src' in p.parts or 'data' in p.parts) and p.suffix not in ('.py', '.pyc'):
            resources.append(str(p))
sys.addaudithook(audit)
import cess.slitless2d
assert not resources, resources
"""
    subprocess.run([sys.executable, '-B', '-c', code], check=True)


def test_bank_profile_against_independent_bounded_solver():
    from scipy.optimize import lsq_linear

    rng = np.random.default_rng(42)
    views = []
    for j in range(3):
        templates = rng.random((8, 9, 6))
        cont = rng.random((8, 9))
        data = 1.7*templates[..., 4]+(j-1)*cont-.25*j+rng.normal(0., .01, cont.shape)
        views.append(dict(data=data, continuum_template=cont, ivar=rng.random(cont.shape),
                          dispersion_vector=(0., 0.), line_bank=templates))
    fit = sl.fit_blind_recentered_profile(
        views, vproj_grid=[-120., 0., 120.], rt_grid=[2., 3.], re_pixel=4.,
        fit_xy_offsets=False, compute_schur_covariance=False)
    assert fit['vproj_km_s'] == 120. and fit['rt_pixel'] == 2.
    design = np.zeros((3, 72, 7))
    for k, view in enumerate(views):
        design[k, :, 1+2*k] = view['continuum_template'].ravel()
        design[k, :, 2+2*k] = 1.
    y = np.ravel([view['data'] for view in views])
    w = np.sqrt(np.ravel([view['ivar'] for view in views]))
    for j in range(6):
        for k, view in enumerate(views):
            design[k, :, 0] = view['line_bank'][..., j].ravel()
        solution = lsq_linear(w[:, None]*design.reshape(-1, 7), w*y, method='bvls',
                              bounds=([0.]+[0., -np.inf]*3, np.inf))
        assert_allclose(fit['chi2_grid'].flat[j], 2.*solution.cost, atol=1.e-11)
        if j == 4:
            assert_allclose(fit['continuum_amplitudes'], solution.x[1::2], atol=1.e-11)
            assert_allclose(fit['background_offsets_e'], solution.x[2::2], atol=1.e-11)


def test_schur_matches_full_inverse_with_heterogeneous_units():
    from cess.slitless2d.recentering import _schur_covariance

    rng = np.random.default_rng(532)
    jac = rng.normal(size=(150, 12))*np.logspace(-6., 6., 12)
    jac[:, 2] += jac[:, 0]*1.e3
    h = jac.T@jac
    assert_allclose(_schur_covariance(h), np.linalg.inv(h)[:2, :2], rtol=1.e-9)


def test_nonrotating_sii_null_is_nested():
    obs = visit(renderer(complex_name='Halpha_NII_SII'), v=0., sii_scale=1.4)
    options = dict(nuisance_mode='oracle_fixed', fit_sii_ratio=True,
                   priors=dict(sii_scale_prior_sigma=.3, sii_scale_prior_center=1.4))
    for result in (sl.fit_kinematics_2d(**obs, **options),
                   sl.fit_multiroll_kinematics_2d([obs, obs], **options)):
        assert result['objective_rot'] <= result['objective_null'] < 1.e-7
        assert result['sii_scale'] == pytest.approx(1.4, abs=1.e-5)


def test_named_indices_override_wavelength_order_and_rest_ratio_fallback():
    from cess.slitless2d.kinematics import _doublet_masks

    waves, _, names = sl.line_complex_specs('Halpha_NII_SII', .8)
    indices = [4, 1, 3, 0, 2]
    for wave, labels in [(np.asarray(waves)[indices], None),
                         (np.arange(5.)+6000., [names[i] for i in indices])]:
        nii, sii = _doublet_masks(wave, labels)
        assert_array_equal(nii, [0, 0, 0, 1, 1])
        assert_array_equal(sii, [1, 0, 1, 0, 0])


def test_independent_blind_zero_points_and_fitted_gas_radius():
    obs = [visit(renderer(sign, star=3.), vsys=sign*1200., log_re_ratio=np.log(1.15))
           for sign in [1, -1]]
    fit = sl.fit_multiroll_kinematics_2d(
        obs, blind_vsys_search=True, compute_covariance=True, nuisance_mode='realistic',
        priors=dict(sigma_v_prior_center=30., log_re_ratio_prior_sigma=np.inf))
    assert_allclose(fit['v_sys_list_km_s'], [1200., -1200.], atol=.3)
    assert fit['re_gas_pixel'] == pytest.approx(4.6, abs=.005)
    assert fit['re_star_pixel'] == 3.
    assert fit['rt_over_re_star'] == pytest.approx(.8, abs=.005)
    check_errors(fit)
