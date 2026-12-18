"""Phase C independent profiles, deep contaminants and measured distortion residuals."""
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

import cess.slitless2d as sl
from cess.slitless2d import recentering
from cess.slitless2d.observation import Galaxy


def test_edge_first_reselection_and_id_ties():
    rows = [dict(usable=False), dict(core_safe=False, x=0, angle=1),
            dict(spectral_inside=False, x=2, angle=1),
            dict(source_xy=(0, 5), angle=179, obsID=21),
            dict(x=3685, angle=1, obs_id=9), dict(x=100, angle=359, obs_id=3)]
    out = sl.select_valid_band_exposures(rows)
    assert out == dict(selected=[rows[5], rows[4]], n_input=6, n_valid=3, n_rejected_geometry=3,
                       n_left_valid=2, n_right_valid=1, roll_span_deg=2., has_paired=True)
    assert not sl.select_valid_band_exposures(rows, max_roll_span_deg=1)['has_paired']
    assert not sl.select_valid_band_exposures(rows, min_per_side=2)['has_paired']
    out = sl.select_valid_band_exposures(rows, geometry_checker=lambda e: 'x' in e)
    assert out['roll_span_deg'] == 0 and out['n_valid'] == 4


def test_multi_epoch_wrap():
    rows = [dict(x=x, angle=a) for x, a in [(1, 350), (1, 358), (1, 0), (4000, 1), (4000, 181)]]
    out = sl.select_valid_band_exposures(rows, min_per_side=2)
    assert out['selected'] == rows[1:] and out['roll_span_deg'] == 3.


VG = np.array([-160., 0., 80., 160., 240.])
RG = np.array([1.6, 2.4, 3.2])
GRID = dict(vproj_grid=VG, rt_grid=RG, re_pixel=4.)


def _view(band, velocity=160., amplitude=1., side=1):
    waves, fluxes, names = sl.line_complex_specs('Halpha' if band == 'GI' else 'OIII_Hbeta', .2)
    order = sl.SpectralOrder(1, sl.Response([5200., 8650.], [.6, .6]),
                             sl.LinearGeometry((min(waves)+max(waves))/2, side*4.),
                             sl.GaussianOptics(1.1, 1.1))
    renderer = sl.FastMultiLineRenderer(
        base_morphology=sl.Sersic(4., 1., .6, 70.), line_wavelengths_A=waves,
        line_relative_fluxes=fluxes, line_names=names, reference_flux_erg_cm2_s=3.e-13,
        source_xy=(6100., 4400.), shape_yx=(31, 85), origin_xy=(6058, 4385),
        area_cm2=2.e4, total_time_s=600., order=order, radial_order=10, azimuthal_order=16,
        cutoff_re=3.5, line_gh_order=3)
    bank = np.stack([renderer.render(vproj_km_s=v, rt_pixel=r, sigma_v_km_s=30.)
                     for v in VG for r in RG], axis=-1)
    y, x = np.indices(renderer.shape_yx)
    c = 500.*np.exp(-.5*((x-19.)**2/4.**2+(y-15.)**2/2.**2))
    data = amplitude*bank[..., list(VG).index(velocity)*len(RG)+1] + .7*c + 4.
    return dict(observed_minus_bkg=data, continuum_template=c, line_bank=bank, renderer=renderer,
                ivar=1./(data+80.))


@pytest.fixture(scope='module')
def visits():
    return {'GI': [_view('GI', amplitude=1.5, side=s) for s in (1, -1)], 'GV': [_view('GV', amplitude=.6)]}


@pytest.mark.parametrize('blind', [False, True])
def test_additive_profiles_and_schur(visits, blind):
    options = dict(GRID, fit_blind_recentering=blind, prior_sigma_xy_pix=.5, compute_schur_covariance=True)
    fit = sl.fit_multiband_kinematics_2d(visits, joint_selection_rule=sl.SelectionRule(), **options)
    assert fit['ok'] and fit['selected_q'] and not fit['fallback_triggered']
    a, b = [sl.fit_multiband_kinematics_2d({k: v}, **options) for k, v in visits.items()]
    assert_allclose(fit['chi2_grid'], a['chi2_grid']+b['chi2_grid'], rtol=0, atol=1.e-10)
    assert fit['dof'] == a['dof']+b['dof']+2 == 3*31*85-(18 if blind else 10)
    assert fit['vproj_km_s'] == 160. and fit['rt_pixel'] == 2.4
    assert_allclose(list(fit['line_amplitudes'].values()), [1.5, .6], atol=.002)
    assert fit['D'] == max(fit['D_cross'], a['D'], b['D'])
    assert fit['delta_chi2_null'] == pytest.approx(a['delta_chi2_null']+b['delta_chi2_null'])
    fisher = np.linalg.inv(a['schur_covariance'])+np.linalg.inv(b['schur_covariance'])
    assert_allclose(fit['schur_covariance'], np.linalg.inv(fisher), rtol=1.e-7)
    assert 0 < fit['v2re_err_km_s'] < min(a['v2re_err_km_s'], b['v2re_err_km_s'])
    assert fit['multimodal']['n_interval_islands'] == 1


@pytest.mark.parametrize('bad,reason', [(None, 'edge'), ([], 'edge'), ([dict(usable=False)], 'edge'),
                                        ([{}, dict(geometry_ok=False)], 'edge'), ([{}], 'fit_failed')])
def test_fallback(visits, bad, reason):
    opts = dict(GRID, single_band_selection_rules={'GI': sl.SelectionRule()})
    inputs = dict(GV=bad, GI=visits['GI'])
    out = sl.fit_multiband_kinematics_2d(inputs, **opts)
    ref = sl.fit_multiband_kinematics_2d({'GI': visits['GI']}, **opts)
    assert out['fallback_triggered'] and reason in out['fallback_reason']
    assert out['active_bands'] == ['GI'] and out['failed_bands'] == {'GV': reason}
    assert out['selected_q'] and out['selection'] == ref['selection']
    assert_array_equal(out['chi2_grid'], ref['chi2_grid'])
    for k in ('v2re_km_s', 'dof', 'D', 'z_resid', 'v_sys_km_s', 'max_offset_pix'):
        assert out[k] == ref[k]
    for inputs in (inputs, {'GV': bad}):
        failure = sl.fit_multiband_kinematics_2d(inputs, fallback_to_single_band=False, **opts)
        assert failure['status'] == reason and failure['bad_fit'] and not failure['ok']


@pytest.mark.parametrize('failure', [dict(status='fit_failed'), dict(status='ok', bad_fit=True),
                                     dict(status='ok', line_amplitude=0.), np.linalg.LinAlgError,
                                     FloatingPointError, RuntimeError, ValueError])
def test_blind_failure_minimal_records(visits, monkeypatch, failure):
    original = recentering.fit_blind_recentered_profile

    def injected(views, **kw):
        if views[0]['renderer'] is visits['GV'][0]['renderer']:
            if isinstance(failure, dict):
                return failure
            raise failure()
        return original(views, **kw)

    monkeypatch.setattr(recentering, 'fit_blind_recentered_profile', injected)
    fit = sl.fit_multiband_kinematics_2d(visits, **GRID, fit_blind_recentering=True,
                                         prior_sigma_xy_pix=.5, single_band_selection_rules=sl.SelectionRule())
    assert fit['failed_bands'] == {'GV': 'fit_failed'} and fit['selected_q']


def test_ha_oiii_mismatch(visits):
    inputs = dict(visits, GV=[_view('GV', -160.)])
    fit = sl.fit_multiband_kinematics_2d(inputs, **GRID, compute_schur_covariance=True,
                                         joint_selection_rule=sl.SelectionRule())
    pair = fit['band_kinematic_mismatch']['GI', 'GV']
    assert not pair['sign_consistent'] and not pair['intervals_overlap']
    assert pair['delta_vproj_km_s'] == -320.
    assert pair['delta_v2re_km_s'] == pytest.approx(-320.*2/np.pi*np.arctan(8/2.4))
    assert pair['D_cross'] == fit['D_cross'] > 25. and pair['mismatch_sigma'] > 5.
    assert not fit['selected_q']
    with pytest.raises(ValueError):
        sl.fit_multiband_kinematics_2d(inputs, **GRID, independent_band_amplitudes=False)


def test_independent_static_calibration():
    out = sl.calibrate_multiband_fpr(np.arange(100.), [{'delta_chi2_null': i//2} for i in range(100)])
    assert out['detect_threshold_joint'] == 98 and out['joint_fpr'] == .01
    assert out['detect_threshold_single'] == 49 and out['single_band_fpr'] == 0.
    assert out['joint_rule'] != out['single_band_rule']


def test_independent_q_calibration():
    def row(dq, v=0.):
        return dict(delta_chi2_null=dq, true_v2_km_s=v, v2re_km_s=120.,
                    v2re_interval_km_s=(100., 150.), D=0., z_resid=.5)
    out = sl.calibrate_multiband_fpr([row(7.)], [row(4.)], detect_grid=[4., 7.],
                                     joint_rotators=[row(9., 120.)], single_band_rotators=[row(6., 120.)])
    assert out['joint_rule'].detect_threshold == 7.
    assert out['single_band_rule'].detect_threshold == 4.
    assert out['joint_fpr'] == out['single_band_fpr'] == 0.


def test_deep_integral_counts_and_latitude():
    assert 2000 < quad(sl.galaxy_surface_density_per_deg2, 14., 21.)[0] < 4000
    assert 30000 < quad(sl.galaxy_surface_density_per_deg2, 14., 24.)[0] < 70000
    assert 1500 < quad(sl.stellar_surface_density_per_deg2, 14., 24.)[0] < 4000
    b = np.array([-20., 50., 85.])
    densities = sl.stellar_surface_density_per_deg2(23., galactic_lat_deg=b)
    assert densities[0] > 2*densities[1] > 2*densities[2]
    assert_allclose(densities*np.sin(np.deg2rad(abs(b))), densities[1]*np.sin(np.deg2rad(50)))
    assert sl.stellar_surface_density_per_deg2(21., galactic_lat_deg=0.) == (
        sl.stellar_surface_density_per_deg2(21., galactic_lat_deg=-10.))


CENTER = (6100., 4400.)


@pytest.mark.parametrize('band,chip,limits', [('GI', 1, (6200., 10000.)), ('GV', 2, (4000., 6400.))])
def test_deep_scene(band, chip, limits):
    options = dict(seed=34, field_radius_arcsec=180., band=band, chip_id=chip)
    scene, info = sl.generate_realistic_crowding_field(CENTER, **options)
    area = math.pi*.05**2
    assert info['n_total'] == len(scene) == info['n_stars']+info['n_galaxies']
    assert info['field_area_deg2'] == pytest.approx(area)
    assert 30000 < info['n_galaxies']/area < 70000 and info['n_stars'] > 0
    assert info == sl.generate_realistic_crowding_field(CENTER, **options)[1]
    ews, radii = [], []
    for source, record in zip(scene, info['source_records'], strict=True):
        assert isinstance(source, Galaxy) and source.source_id == record['source_id']
        assert 16. <= record['mag_ab'] <= 24.
        radii.append(math.dist(CENTER, source.source_xy)*.074/180.)
        cont, *lines = source.components
        assert np.ptp(cont.spectrum.fnu_ujy) > 0
        if record['kind'] == 'star':
            assert not lines and cont.morphology == sl.Sersic(.5, .5, 1.)
        else:
            assert .05 <= record['z'] <= 2.2
        for comp in lines:
            assert isinstance(comp.spectrum, sl.EmissionLine)
            assert limits[0] <= comp.spectrum.wavelength_A <= limits[1]
            assert comp.spectrum.flux_erg_cm2_s > 0.
            if comp.name == 'Halpha':
                w = comp.spectrum.wavelength_A
                fnu = 10**(.4*(23.9-record['mag_ab']))*(w/7500.)**record['spectral_slope']
                ew = comp.spectrum.flux_erg_cm2_s/(fnu*1.e-29*2.99792458e18/w**2)/(1+record['z'])
                assert ew == pytest.approx(record['rest_ew_A']['Halpha_NII_SII'])
        ews.extend(record['rest_ew_A'].values())
    assert info['n_emission_line_galaxies'] == sum(len(s.components) > 1 for s in scene)
    assert 40. < np.median(ews) < 60.
    assert max(radii) <= 1. and np.mean(np.square(radii)) == pytest.approx(.5, abs=.06)


def test_catalog_depth_and_faint_tail():
    row = dict(MAG_Z=21., z=.2, re_arcsec=.37, sersic_n=1.2, axis_ratio=.67, pa_deg=41.,
               spectral_slope=-.2, line_flux_erg_cm2_s=1.2e-15)
    scene, meta = sl.generate_realistic_crowding_field(CENTER, field_radius_arcsec=150., seed=11,
                                                       catalog_rows=[row], include_stars=False, sf_fraction=0.)
    assert meta['n_catalog'] > 0 and meta['n_analytic'] > meta['n_catalog'] and meta['n_stars'] == 0
    for source, record in zip(scene, meta['source_records'], strict=True):
        if record['origin'] == 'catalog':
            assert record['mag_ab'] == 21. and record['spectral_slope'] == -.2
            assert source.components[0].morphology == sl.Sersic(5., 1.2, .67, 41.)
            ha, = [c.spectrum for c in source.components if c.name == 'Halpha']
            assert ha.wavelength_A == pytest.approx(6562.8*1.2)
            assert ha.flux_erg_cm2_s == pytest.approx(1.2e-15, abs=1.e-28)
        else:
            assert 21. < record['mag_ab'] <= 24. and len(source.components) == 1
    limited, info = sl.generate_realistic_crowding_field(CENTER, max_sources=5, rng=np.random.default_rng(1),
                                                         include_emission_lines=False)
    assert info['n_before_cap'] > len(limited) == 5 and info['n_emission_line_galaxies'] == 0


def test_field_cutout_matches_ccd():
    sources, _ = sl.generate_realistic_crowding_field(CENTER, seed=34, sf_fraction=1., include_stars=False)
    neighbor = next(s for s in sources if len(s.components) > 1)
    target = Galaxy('target', (neighbor.source_xy[0]+3., neighbor.source_xy[1]+1.), sources[0].components)
    options = dict(band='GI', chip_id=1, orders=(1,), psf_mode='cess_ree80', n_exposures=1,
                   exposure_time_s=600., apply_field_distortion=False,
                   sampling=sl.Sampling(radial_order=10, azimuthal_order=16, cutoff_re=4.))
    cut = sl.extract_target_cutout_and_contaminants(
        target, [neighbor], line_wavelength_A=neighbor.components[1].spectrum.wavelength_A,
        window_half_yx=(15, 27), **options)
    ccd = sl.render_ccd_field([neighbor], ccd_shape_yx=cut['shape_yx'], origin_xy=cut['origin_xy'],
                              track_contamination=False, **options)
    assert cut['contaminant_records'][0]['source_id'] == neighbor.source_id
    assert cut['total_contaminant_image'].sum() > 0
    assert_allclose(cut['total_contaminant_image'], ccd['source'], rtol=1.e-5, atol=1.e-5)


def test_live_residuals_and_provenance():
    spec = sl.measure_nominal_distortion_residuals()
    assert spec.chip_ids == (1, 2, 5, 10, 21, 26, 29, 30)
    path = Path(spec.provenance['model_path'])
    assert spec.source == path.name == 'FieldDistModel_v2.0.pickle'
    assert spec.provenance['model_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert 0 < spec.post_affine_rms_dxy_pix < spec.post_affine_max_dxy_pix < .01
    assert 0 < spec.residual_jacobian_offdiag_rms < spec.residual_jacobian_offdiag_max < .001
    assert 0 < spec.residual_shear_rms < spec.residual_shear_max < .001
    assert spec.chip_residual_dxy_rms_pix > .1
    draw = sl.nominal_distortion_perturbation(spec=spec, rng=np.random.default_rng(5))
    assert draw['spec'] is spec and draw['regime'] == 'nominal_v2'
    assert math.hypot(draw['dx_pix'], draw['dy_pix']) <= spec.post_affine_max_dxy_pix
    matrix = np.eye(2)+draw['j_residual']
    a, b, c, d = matrix.ravel()
    assert draw['gamma'] == pytest.approx(math.hypot(d-a, b+c)/(a+d))
    assert draw['gamma'] <= spec.residual_shear_max
    stress = sl.stress_test_distortion_perturbation(gamma=.008, shear_pa_deg=45., dx_pix=.3)
    assert stress['regime'] == 'stress_test' and stress['gamma'] > 100*spec.residual_shear_max
    assert_allclose(stress['j_residual'], [[0., -.008], [-.008, 0.]], atol=1.e-15)


def test_single_stamp_against_direct_affine_fit():
    spec = sl.measure_nominal_distortion_residuals([1], n_grid=1, wave_index=2, patch_half_pix=40.)
    model = sl.CSSTFieldDistortion(1, strict_bounds=True, default_wave_index=2)
    center = np.array([model.chip.npix_x-1, model.chip.npix_y-1])/2
    offset = np.array([(x, y) for x in range(-40, 41, 20) for y in range(-40, 41, 20)])
    xy = np.array(model.local_to_distorted_local(*(center+offset).T)).T
    design = np.column_stack((np.ones(len(xy)), offset))
    residual = xy-design@np.linalg.lstsq(design, xy, rcond=None)[0]
    assert_allclose(np.sqrt(np.mean(residual**2, axis=0)),
                    [spec.post_affine_rms_dx_pix, spec.post_affine_rms_dy_pix], atol=1.e-10)
    j = model.jacobian_and_shear(*(center+offset).T)['jacobian']
    rel = j@np.linalg.inv(model.jacobian_and_shear(*center)['jacobian'])-np.eye(2)
    assert spec.residual_jacobian_offdiag_max == pytest.approx(abs(rel[:, [1, 0], [0, 1]]).max())


@pytest.mark.parametrize('gamma', [-.01, np.nan, np.inf])
def test_invalid_stress(gamma):
    with pytest.raises(ValueError):
        sl.stress_test_distortion_perturbation(gamma=gamma)


def test_import_no_resource_reads():
    subprocess.run([sys.executable, '-B', '-c', """
import sys
from pathlib import Path
reads = []
def audit(event, args):
    if event == 'open' and isinstance(args[0], str):
        path = Path(args[0])
        if path.suffix in {'.pickle', '.fits', '.npz', '.h5', '.hdf5', '.conf'} or (
            'cess' in path.parts and 'src' in path.parts and path.suffix not in {'.py', '.pyc'}):
            reads.append(str(path))
sys.addaudithook(audit)
import cess.slitless2d
assert not reads, reads
"""], check=True)


def test_renderer_only_blind_bank_built_once(monkeypatch):
    view = _view('GI')
    view.pop('line_bank')
    renderer = view['renderer']
    calls = []
    original = renderer.render

    def counted(**kw):
        calls.append(kw)
        return original(**kw)

    monkeypatch.setattr(renderer, 'render', counted)
    fit = sl.fit_multiband_kinematics_2d({'GI': [view]}, **GRID, fit_blind_recentering=True,
                                         prior_sigma_xy_pix=.5, compute_schur_covariance=True)
    assert fit['ok'] and fit['vproj_km_s'] == 160.
    assert len(calls) == len(VG)*len(RG)+1  # one additional registration template
    assert 'line_bank' not in view


def test_grid_mismatch_and_zero_amplitude(visits):
    gv = visits['GV'][0]
    alternate = dict(gv, vproj_grid=VG+10.)
    with pytest.raises(ValueError, match='identical grids'):
        sl.fit_multiband_kinematics_2d({'GI': [dict(visits['GI'][0], vproj_grid=VG)],
                                        'GV': [alternate]}, rt_grid=RG)
    empty = dict(gv, observed_minus_bkg=np.zeros_like(gv['observed_minus_bkg']))
    mixed = sl.fit_multiband_kinematics_2d(dict(visits, GU=[empty]), **GRID,
                                           check_line_kinematic_mismatch=False)
    assert mixed['failed_bands'] == {'GU': 'fit_failed'} and mixed['fallback_triggered']
    assert mixed['active_bands'] == ['GI', 'GV'] and 'band_kinematic_mismatch' not in mixed
    assert_array_equal(mixed['chi2_grid'], sl.fit_multiband_kinematics_2d(visits, **GRID)['chi2_grid'])


def test_nominal_draw_without_spec_and_nondefault_plane():
    draw = sl.nominal_distortion_perturbation(chip_id=2, wave_index=4, n_grid=4,
                                              patch_half_pix=25., rng=np.random.default_rng(736))
    spec = draw['spec']
    assert spec.chip_ids == (2,) and spec.wave_index == 4 and spec.patch_half_pix == 25.
    repeat = sl.nominal_distortion_perturbation(chip_id=2, spec=spec, rng=np.random.default_rng(736))
    assert_array_equal(draw['j_residual'], repeat['j_residual'])
    assert 0 <= draw['gamma'] <= spec.residual_shear_max
