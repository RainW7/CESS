"""Phase B regression tests. All injections are synthetic, with fixed RNG keys."""
import math
import os
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest

import cess.slitless2d as sl
from cess.slitless2d.recovery import wilson_interval


def gi_pair():
    """Paired GI first orders with off-grid H II knots integrated at order 9."""
    p = sl.get_csst_preset('GI')
    views = []
    for side, sx in [('left', 2200.), ('right', 6500.)]:
        xy = sx, 4600.
        order = p.make_order_factory(side=side, orders=(1,))(xy)[0]
        dx, dy, valid = order.geometry.offsets(8000.)
        assert valid
        r = sl.FastMultiLineRenderer(
            base_morphology=sl.Sersic(5., 1., .58, 53.), order=order,
            line_wavelengths_A=(8000.,), line_relative_fluxes=(1.,),
            reference_flux_erg_cm2_s=6.e-14, source_xy=xy, shape_yx=(35, 41),
            origin_xy=(round(sx+dx)-20, round(xy[1]+dy)-17),
            area_cm2=p.area_cm2, total_time_s=p.total_exposure_s,
            radial_order=12, azimuthal_order=16, cutoff_re=4.)
        args = dict(vproj_km_s=210., rt_pixel=3.)
        line = .20*r.render(**args)
        nodes, w = np.polynomial.hermite.hermgauss(9)
        u, v = np.meshgrid(nodes, nodes)
        for x0, y0, hwhm, fraction in [(.14, 1.0, .24, .41), (-.16, -1.0, .25, .26),
                                        (.25, -1.28, .28, .13)]:
            x = x0 + u.ravel()*hwhm/math.sqrt(math.log(2))
            y = y0 + v.ravel()*hwhm/math.sqrt(math.log(2))
            rad = np.hypot(x, y)
            line += fraction*r.render_custom_packets(
                x, y*.58, np.outer(w, w).ravel()/math.pi, rad, x/rad, **args)
        iy, ix = np.indices(r.shape_yx)
        cont = 90*np.exp(-.5*((iy-17)/4)**2)*(1+ix/60)
        bg, noise = p.total_background_e, p.total_read_noise_e
        rng = sl.deterministic_rng(5851, side)
        y = rng.poisson(line+cont+bg)-bg+rng.normal(0., noise, size=line.shape)
        views.append(dict(renderer=r, observed_minus_bkg=y, continuum_template=cont,
                          read_noise_e=noise, background_e=bg))
    return views


def test_normalized_keys_and_streams():
    key = sl.normalize_rng_key
    for x in [90, 90., np.int64(90), np.float64(90), np.float32(90)]:
        assert key([x, (b'v', None)]) == key([90, (b'v', None)])
        assert sl.deterministic_rng(x, -0., 90).bytes(32) == sl.deterministic_rng(90, 0, x).bytes(32)
    assert key(True) != key(1) and key(np.bool_(True)) == key(True)
    assert key(2**60+1) != key(float(2**60))
    assert key('90') != key(b'90') != key(90)
    with pytest.raises(ValueError):
        key([np.nan])
    assert key('NaN')
    code = 'from cess.slitless2d import deterministic_rng as rng; print(rng(4, "GI", 90.).bytes(16).hex())'
    out = subprocess.check_output([sys.executable, '-c', code], env=dict(os.environ, PYTHONHASHSEED='12'))
    assert out.decode().strip() == sl.deterministic_rng(4, 'GI', 90).bytes(16).hex()


def test_islands_sign_and_barrier():
    v = np.arange(-120, 121, 40)
    one = sl.detect_multimodal_profile(v, ((v-80)/25)**2)
    assert one['interval_islands'] == [(40., 120.)]
    assert not one['is_multimodal'] and not one['sign_ambiguous']
    two = sl.detect_multimodal_profile(v, [8, 2, 5, 9, 6, 0, 2])
    assert two['n_interval_islands'] == two['n_local_minima'] == 2
    assert two['interval_islands'] == [(-80., -80.), (80., 120.)]
    assert two['primary_v_km_s'] == 80 and two['secondary_v_km_s'] == -80
    assert two['secondary_delta_chi2'] == 2 and two['interval_width_km_s'] == 200
    assert two['is_multimodal'] and two['sign_ambiguous']
    connected = sl.detect_multimodal_profile(v, [5, 0, 2, 3, 2, 1, 8])
    assert connected['n_interval_islands'] == 1 and connected['is_multimodal']
    shallow = sl.detect_multimodal_profile(v, [0, 0, 3, 4.1, 4, 6, 8])
    assert shallow['n_local_minima'] == 1 and not shallow['is_multimodal']
    for grid in (v[::-1], [1, 1], [0, np.nan], [], [[0, 1]]):
        with pytest.raises(ValueError):
            sl.detect_multimodal_profile(grid, grid)


def test_masked_multiple_stamps_edf_and_soft_floor():
    data = [np.array([[11., -3., np.nan]]), np.array([[3.]])]
    models = [np.array([[10., -1., np.nan]]), np.array([[0.]])]
    var = [np.array([[1., 2., 0.]]), np.array([[3.]])]
    args = dict(pixel_masks=[[[True, True, False]], [[True]]], dof=8, edf=3)
    res = sl.compute_soft_residual_z(data, models, var, soft_var_fraction=.1, **args)
    assert res['chi2_soft'] == pytest.approx(.5+2+3)
    assert res['dof_effective'] == 6
    assert res['z_soft'] == pytest.approx((5.5/6-1)*math.sqrt(3))
    with pytest.raises(ValueError):
        sl.compute_soft_residual_z(data, models, var, dof=8)


def record(**changes):
    return dict(dq=12., D=6., z_resid=1., v2re_km_s=110.,
                v2re_interval_km_s=(40., 170.), line_amplitude=1.) | changes


@pytest.mark.parametrize('failure', [dict(bad_fit=True), dict(map_failed=True), dict(early_stopped=True),
                                     dict(optimizer_success=False), dict(null_optimizer_success=False),
                                     dict(status='flat_velocity'), dict(line_amplitude=0), dict(D=np.nan),
                                     dict(z_resid=np.inf), dict(dq=np.nan), dict(v2re_km_s=np.nan)])
def test_strict_failure_flags(failure):
    out = sl.evaluate_selection_rule(record(**failure), sl.SelectionRule())
    assert not (out['ok'] or out['detected'] or out['selected_q'])


def test_joint_gates_and_softening():
    for val in (None, np.inf, np.nan):
        with pytest.raises(ValueError):
            sl.SelectionRule(max_discordance=val)
    mismatch = record(D=40.)
    assert sl.evaluate_selection_rule(mismatch, sl.SelectionRule())['failed_gates'] == ('discord_ok',)
    bypass = sl.SelectionRule(max_discordance=None, allow_unbounded_discordance=True)
    assert sl.evaluate_selection_rule(mismatch, bypass)['selected_q']
    clumpy = record(observations=np.full((5, 5), 110.), models=np.full((5, 5), 100.),
                    variances=np.ones((5, 5)), dof=24, z_resid=350.)
    assert not sl.evaluate_selection_rule(clumpy, sl.SelectionRule())['selected_q']
    assert sl.evaluate_selection_rule(clumpy, sl.SelectionRule(soft_var_fraction=.1))['selected_q']
    multi = record(multimodal={'is_multimodal': True})
    assert sl.evaluate_selection_rule(multi, sl.SelectionRule(reject_multimodal=True))['multimodal_ok'] is False
    assert not sl.evaluate_selection_rule(record(v2re_interval_km_s=(250., 360.)), bypass)['interior']
    assert not sl.evaluate_selection_rule(record(v2re_interval_km_s=(-80., 80.)), bypass)['interior']


def test_joint_calibration_all_cohorts():
    rot = [record(true_v2_km_s=120., D=14., weight=3., z_soft_by_fs={0.: 18., .03: 2.}),
           record(true_v2_km_s=100., weight=1., z_soft_by_fs={0.: 1., .03: .5}),
           record(true_v2_km_s=-100., weight=1., z_soft_by_fs={0.: 1., .03: .5})]
    static = [record(dq=5., weight=2., z_soft=1.), record(dq=1., weight=98., z_soft=1.)]
    # Broadband PA +5 deg proxy: only D differs from a passing smooth rotator.
    mismatch = [record(D=26., z_soft=1.)]
    reg = [record(true_v2_km_s=0., dq=7., z_soft=1.), record(true_v2_km_s=100., z_soft=1.)]
    args = dict(morphology_mismatches=mismatch, registration_perturbations=reg,
                max_reg_static_fpr=0., soft_fs_grid=(0., .03))
    res = sl.calibrate_selection_rule(rot, static, **args)
    rule, m = res['best_rule'], res['best_metrics']
    assert res['n_candidates'] == 162 and res['feasible_count'] > 0 and res['pareto_frontier']
    assert rule.soft_var_fraction == .03 and rule.max_discordance == 20.
    assert rule.max_interval_width_km_s == 160 and rule.detect_threshold == 9
    assert m['rotator_yield'] == pytest.approx(.8)
    assert m['mismatch_accept_rate'] == m['static_fpr'] == m['reg_static_fpr'] == 0
    assert m['reg_rotator_yield'] == 1.
    assert not sl.evaluate_selection_rule(mismatch[0], rule)['selected_q']
    none = sl.calibrate_selection_rule(rot, static, discord_grid=(30.,), **args)
    assert none['best_rule'] is None and none['feasible_count'] == 0
    with pytest.raises(ValueError):
        sl.calibrate_selection_rule(rot, static, discord_grid=(np.inf,))


def test_population_denominators_bias_and_common_q():
    rows = [dict(id=i, true_v2_km_s=t, v2re_km_s=f, selected_q=q, ok=ok,
                 interval_covers_truth=c, is_multimodal=i == 0)
            for i, (t, f, q, ok, c) in enumerate([
                (100., 120., True, True, True), (-100., -120., True, True, False),
                (100., 120., False, True, True), (-100., None, True, False, True),
                (0., 30., True, True, False), (0., None, True, False, False)])]
    assert np.mean([120-100, -120+100]) == 0
    assert_allclose(sl.sign_aligned_velocity_error([120, -120, 1, 2], [100, -100, 0, np.inf]),
                    [20, 20, np.nan, np.nan])
    stats = sl.summarize_kinematics_population(rows)
    all_r, valid, q, static = [stats[k] for k in ('all_opportunities', 'valid_fits', 'q_selected', 'static_controls')]
    assert all_r['n_total'] == 4 and valid['n_valid'] == 3 and q['n_selected_q'] == 2
    assert all_r['yield_all'] == .5 and q['accuracy_given_q'] == 1.
    assert all_r['yield_all_ci95'] == all_r['coverage_all_ci95'] == wilson_interval(2, 4)
    assert valid['coverage_valid_ci95'] == wilson_interval(2, 3)
    assert q['coverage_q_ci95'] == wilson_interval(1, 2)
    assert q['accuracy_given_q_ci95'] == wilson_interval(2, 2)
    assert q['sign_aligned_bias_mean_q_km_s'] == valid['sign_aligned_bias_median_valid_km_s'] == 20.
    assert q['sign_aligned_mad_q_km_s'] == 0. and q['multimodal_fraction_q'] == .5
    assert static['fpr_all_ci95'] == wilson_interval(1, 2) and static['fpr_valid_ci95'] == wilson_interval(1, 1)
    b = [dict(r, v2re_km_s=r['true_v2_km_s']*.9, selected_q=r['id'] in (1, 2)) for r in reversed(rows)]
    common = sl.compare_methods_common_q(rows, b)
    assert common['n_matched'] == 4 and common['n_q_a'] == common['n_q_b'] == 2
    assert common['n_common_q'] == common['n_only_a'] == common['n_only_b'] == 1
    assert common['common_q_delta_rmse_km_s'] == common['common_q_sign_aligned_bias_b_km_s'] == -10.
    with pytest.raises(ValueError):
        sl.compare_methods_common_q(rows+rows, b)


@pytest.mark.parametrize('mode,n', [('dense', 177), ('coarse_26', 26), ('hybrid_multiscale', 203)])
def test_dictionary_geometry_and_linearity(mode, n):
    basis = sl.build_emission_map_basis(mode=mode)
    assert basis.n_nodes == n and basis.n_atoms == n+1
    assert basis.w.shape == (n, 25)
    assert_allclose(basis.w.sum(axis=1), 1.)
    assert basis.atom_types[0] == 'smooth' and basis.regularization_weights[0] == 1.e-6
    centers = np.linalg.norm(basis.centers_re, axis=1)
    if mode != 'dense':
        assert_allclose(centers[:26], np.repeat([0., .55, 1.17, 1.88], [1, 5, 8, 12]))
    if mode != 'coarse_26':
        assert centers.max() == pytest.approx(2.4)
    assert_allclose((basis.x_disk*basis.w).sum(axis=1), basis.centers_re[:, 0], atol=1.e-14)
    assert_allclose(((basis.x_disk-basis.centers_re[:, :1])**2*basis.w).sum(axis=1),
                    basis.scales_re[1:]**2/(2*math.log(2)))
    r = gi_pair()[0]['renderer']
    args = dict(vproj_km_s=-160., rt_pixel=3., dx_pix=.3, dy_pix=-.4, v_sys_km_s=140.)
    matrix = basis.render_atom_matrix(r, **args)
    assert matrix.shape == (np.prod(r.shape_yx), n+1)
    assert_allclose(matrix[:, 0], r.render(**args).ravel())
    w = np.zeros(n+1)
    w[[0, 2, -1]] = [2., 4., 3.]
    image = r.render_custom_packets(*basis.combine_packets(w, r), **args)
    assert_allclose(image.ravel(), matrix@w/w.sum(), atol=1.e-10)


def smooth_baseline(visits, vg, rg):
    # Same public weights, exact joint amplitude profiler and fixed registration.
    from cess.slitless2d.emission_map import _visit
    from cess.slitless2d.recentering import _profile

    shots = [_visit(row, 30.) for row in visits]
    views = [s.view for s in shots]
    banks = [(np.stack([s.renderer.render(vproj_km_s=v, rt_pixel=rt)
                        for v in vg for rt in rg], axis=-1), s.view.cont) for s in shots]
    chi, _ = _profile(views, banks)
    independent = sum(_profile([v], [b])[0].min() for v, b in zip(views, banks))
    nu = sum(v.data.size for v in views)-7
    i, j = divmod(chi.argmin(), len(rg))
    return dict(v2re_km_s=vg[i]*2/np.pi*np.arctan(10/rg[j]), D=chi.min()-independent,
                z_resid=(chi.min()/nu-1)*np.sqrt(nu/2))


def test_clumpy_paired_gi_shared_map():
    visits = gi_pair()
    vg, rg = np.arange(-360., 361., 20.), np.array([1.5, 3., 5.])
    truth = 210.*2/np.pi*np.arctan(10/3.)
    args = dict(vproj_grid=vg, rt_grid=rg, lam=.001)
    smooth = smooth_baseline(visits, vg, rg)
    coarse = sl.fit_shared_emission_map(visits, mode='coarse_26', **args)
    dense = sl.fit_shared_emission_map(visits, compute_schur_covariance=True, **args)
    assert dense['ok'] and coarse['ok']
    assert abs(dense['v2re_km_s']-truth) < 12
    for other in (smooth, coarse):
        assert abs(other['v2re_km_s']-truth) > 25
        assert dense['z_resid'] < other['z_resid'] and dense['D'] < other['D']
    assert 1 <= dense['edf'] <= dense['n_active_atoms'] <= 178
    assert dense['n_active_atoms'] == np.count_nonzero(dense['weights'])
    assert dense['dof_effective'] == pytest.approx(dense['dof']-dense['edf']+1)
    assert dense['chi2'] == pytest.approx(dense['chi2_soft'])
    assert dense['v2re_err_km_s'] >= dense['v2re_err_conditional_km_s'] > 0
    assert dense['weights'].sum() == pytest.approx(1.)
    assert dense['fit_seconds'] < 20.
    assert dense['delta_chi2_null'] == pytest.approx(dense['null_chi2']-dense['chi2'])
    assert dense['null_chi2'] == dense['velocity_profile_chi2'][vg == 0][0]
    assert dense['delta_chi2_null'] > 0
    assert dense['discordance'] == dense['D']
    assert len(dense['model_images']) == 2
    q = sl.evaluate_selection_rule(dense, sl.SelectionRule())
    assert q['selected_q'] and not sl.evaluate_selection_rule(coarse, sl.SelectionRule())['selected_q']
    assert dense['is_multimodal']
    assert not sl.evaluate_selection_rule(dense, sl.SelectionRule(reject_multimodal=True))['selected_q']
    pop = sl.summarize_kinematics_population([dict(dense, **q, true_v2_km_s=truth)])
    assert pop['all_opportunities']['yield_all'] == 1.


def test_zero_signal_early_stop_and_masked_one_view():
    visit = gi_pair()[0]
    basis = sl.build_emission_map_basis(n_target_nodes=8, include_smooth_atom=False)
    args = dict(basis=basis, vproj_grid=[-200., 200.], rt_grid=[3.], multi_start_vproj=(-130.,))
    zero = np.zeros_like(visit['observed_minus_bkg'])
    failed = sl.fit_shared_emission_map([dict(visit, observed_minus_bkg=zero)], **args)
    assert failed['map_failed'] and not sl.evaluate_selection_rule(failed, sl.SelectionRule())['ok']
    mask = np.ones_like(zero, bool)
    mask[:3] = False
    visit['pixel_mask'] = mask
    visit['observed_minus_bkg'][~mask] = np.nan
    early = sl.fit_shared_emission_map([visit], max_alternating_iters=1, **args)
    assert early['early_stopped'] and not sl.evaluate_selection_rule(early, sl.SelectionRule())['detected']
    assert 0. in early['vproj_grid'] and early['D'] == pytest.approx(0.)
    assert early['dof'] == mask.sum()-5 and np.isfinite(early['z_soft'])


def test_edf_against_independent_hat_matrix_and_singular_fallback():
    from cess.slitless2d.emission_map import _solve_map, _visit

    visit = gi_pair()[0]
    s = _visit(visit, 30.)
    basis = sl.build_emission_map_basis(n_target_nodes=12)
    weights, edf, penalty = _solve_map([s], basis, 200., 3., .01)
    a = basis.render_atom_matrix(s.renderer, vproj_km_s=200., rt_pixel=3.)
    w = np.sqrt(s.view.weight.ravel())[:, None]
    nuisance = np.column_stack([np.ones(a.shape[0]), s.view.cont.ravel()])*w
    projected = a*w-nuisance@np.linalg.lstsq(nuisance, a*w, rcond=None)[0]
    g = projected.T@projected
    assert_allclose(penalty, .01*np.median(np.diag(g))*basis.regularization_weights)
    use = weights > 0
    aug = np.vstack([projected[:, use], np.diag(np.sqrt(penalty[use]))])
    singular = np.linalg.svd(aug, full_matrices=False)[0]
    assert edf == pytest.approx(np.sum(singular[:a.shape[0]]**2))
    # With order 1, coincident central coarse and fine nodes are identical.
    duplicate = sl.build_emission_map_basis(mode='hybrid_multiscale', n_target_nodes=1,
                                            n_coarse_nodes=1, quadrature_order=1, include_smooth_atom=False)
    weights, edf, _ = _solve_map([s], duplicate, 200., 3., 0.)
    assert weights.sum() == pytest.approx(1.) and edf == pytest.approx(1.)


def test_blind_profile_and_scorer_fields():
    from cess.slitless2d.recovery import score_recovery

    visit = gi_pair()[0]
    r, cont = visit['renderer'], visit['continuum_template']
    view = dict(renderer=r, observed_minus_bkg=r.render(vproj_km_s=-200., rt_pixel=3.)+cont,
                continuum_template=cont, ivar=1.)
    fit = sl.fit_blind_recentered_profile(
        [view], vproj_grid=[200., 0., -200.], rt_grid=[3., 4.], re_pixel=5.,
        fit_xy_offsets=False, compute_schur_covariance=False)
    assert_allclose(fit['velocity_profile_chi2'], fit['chi2_grid'].min(axis=1))
    assert fit['delta_chi2_null'] == pytest.approx(fit['chi2_grid'][1].min()-fit['chi2'])
    assert fit['v2re_interval_km_s'] == pytest.approx([fit['v2re_km_s']]*2)
    assert fit['discordance'] == fit['D'] == 0.
    assert sl.evaluate_selection_rule(fit, sl.SelectionRule())['selected_q']
    result = dict(fit, curve_radii_pixel=[10.], projected_curve_km_s=[fit['v2re_km_s']],
                  velocity_grid=[-200., 0., 200.], velocity_profile_chi2=fit['velocity_profile_chi2'][::-1],
                  velocity_boundary=False, rt_boundary=False, rt_interval_touches_edge=False,
                  vproj_interval_grid=(-200., -200.), rt_interval_grid=(3., 3.),
                  delta_chi2_rot=fit['delta_chi2_null'])
    args = dict(truth_vproj_km_s=-180., truth_rt_pixel=3., detection_threshold=9.)
    score = score_recovery(result, **args)
    assert score['sign_aligned_velocity_error_km_s'] == 20.
    assert score['multimodal'] == fit['multimodal']
    scored = sl.score_kinematics_fit(result, re_pixel=5., **args)
    assert scored['sign_aligned_vproj_error_km_s'] == 20.
    assert scored['sign_aligned_v2re_error_km_s'] == pytest.approx(20.*2/np.pi*np.arctan(10/3.))


def test_weighted_statistics_and_rule_aliases():
    row = dict(delta_chi2_rot=9., discordance=12., interval_lo_km_s=10., interval_hi_km_s=180.,
               z_soft=.5, v2re_km_s=100., true_v2_km_s=105., weight=3.)
    row.update(sl.evaluate_selection_rule(row, sl.SelectionRule()))
    assert row['selected_q']
    missed = dict(row, selected_q=False, v2re_km_s=40., weight=1.)
    stats = sl.summarize_kinematics_population([row, missed], weight_key='weight')
    assert stats['all_opportunities']['yield_all'] == .75
    assert stats['valid_fits']['sign_aligned_bias_mean_valid_km_s'] == -20.
    assert stats['static_controls']['fpr_all_ci95'] is None
    assert sl.calibrate_selection_rule([row, missed], [record(dq=1.)])['best_metrics']['rotator_yield'] == .75
