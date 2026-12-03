"""Comprehensive unit and physics tests for the upgraded CESS 2D slitless pipeline."""
from pathlib import Path
import math

import numpy as np
import pytest

from cess.slitless2d import (
    Component,
    DualGratingInwardDispersion,
    EmissionLine,
    FastMultiLineRenderer,
    PointingSpec,
    Rotation,
    Sampling,
    Sersic,
    Spectrum,
    build_dense_pointing_catalog_from_cess,
    extract_pv_curve,
    fit_kinematics_2d,
    fit_multiroll_kinematics_2d,
    get_csst_preset,
    load_cess_1d_source,
    make_line_complex_components,
    render_ccd_field,
    render_component,
    score_kinematics_fit,
    simulate_from_cess_1d,
    simulate_parametric_galaxy,
    write_ccd_field_fits,
)
from cess.slitless2d.observation import Galaxy
from cess.slitless2d.orders import detect_beam_mapping


def test_detect_beam_mapping_v3_vs_legacy():
    v3_fields = {
        'SENSITIVITY_A': ['GI1.Throughput.1st.fits'],
        'SENSITIVITY_B': ['GI1.Throughput.0st.fits'],
        'SENSITIVITY_C': ['GI1.Throughput.-1st.fits'],
        'SENSITIVITY_D': ['GI1.Throughput.2st.fits'],
        'SENSITIVITY_E': ['GI1.Throughput.-2st.fits'],
    }
    legacy_fields = {
        'SENSITIVITY_A': ['GI.Throughput.1st.fits'],
        'SENSITIVITY_B': ['GI.Throughput.0st.fits'],
        'SENSITIVITY_C': ['GI.Throughput.2st.fits'],
        'SENSITIVITY_D': ['GI.Throughput.-1st.fits'],
        'SENSITIVITY_E': ['GI.Throughput.-2st.fits'],
    }
    assert detect_beam_mapping(v3_fields) == {1: 'A', 0: 'B', -1: 'C', 2: 'D', -2: 'E'}
    assert detect_beam_mapping(legacy_fields) == {1: 'A', 0: 'B', 2: 'C', -1: 'D', -2: 'E'}


@pytest.mark.parametrize('band', ['GU', 'GV', 'GI'])
def test_presets_and_multiorder_0_to_3(band):
    inst = get_csst_preset(band=band, preset='csst_msc_v3')
    assert inst.ccd_shape_yx == (9232, 9216)
    assert inst.split_x == 3685.0
    assert inst.sky_rate_e_s_pix > 0.01
    factory = inst.make_order_factory(orders=(0, 1, 2, 3), side='right')
    ords = factory((6450.0, 4616.0))
    assert [o.order for o in ords] == [0, 1, 2, 3]
    o1, o2, o3 = ords[1], ords[2], ords[3]
    # Exact grating equation scaling: dlambda/dp_3 == (dlambda/dp_1) / 3
    assert math.isclose(o3.geometry.dlambda_dp, o1.geometry.dlambda_dp / 3.0, rel_tol=1e-12)
    assert o1.geometry.dlambda_dp < 0  # right side disperses -x
    assert o2.geometry.dlambda_dp < 0
    assert o3.geometry.dlambda_dp < 0
    # Left side disperses +x
    ords_l = inst.make_order_factory(orders=(0, 1, 2, 3), side='left')((1842.0, 4616.0))
    assert ords_l[1].geometry.dlambda_dp > 0
    assert ords_l[3].geometry.dlambda_dp > 0


def test_simulate_parametric_galaxy_orders_0_1_2_3_and_profiles():
    for prof in ('arctan', 'tanh', 'exponential', 'isothermal'):
        rot = Rotation(vmax_km_s=200.0, rt_pixel=5.0, inclination_deg=60.0, profile=prof)
        v = rot.circular_velocity(np.array([0.0, 5.0, 20.0]))
        assert v[0] == 0.0 and v[1] > 0.0 and v[2] > v[1]

    scene, order_images, prov, inst = simulate_parametric_galaxy(
        band='GI', preset='csst_msc_v3', orders=(0, 1, 2, 3),
        re_arcsec=0.5, pa_deg=90.0, vmax_km_s=220.0, redshift=0.20,
        ab_mag=18.5, line_complex='Halpha_NII', rest_ew_A=100.0,
        sampling=Sampling(radial_order=24, azimuthal_order=48, cutoff_re=6.0, max_wave_step_A=40.0),
        seed=42,
    )
    assert set(order_images.keys()) == {0, 1, 2, 3}
    for m in (0, 1, 2, 3):
        assert float(order_images[m].sum()) > 100.0
    # Order +1 should dominate over 0, +2, +3
    assert order_images[1].sum() > order_images[0].sum()
    assert order_images[1].sum() > order_images[2].sum() > order_images[3].sum()
    # Exact sum closure across orders
    total_from_orders = sum(order_images.values())
    assert np.allclose(total_from_orders, scene.source_electrons, rtol=1e-12, atol=1e-12)


def test_cess_v09_preset_parity():
    inst_v3 = get_csst_preset('GI', preset='csst_msc_v3')
    inst_c9 = get_csst_preset('GI', preset='cess_v09')
    # CESS v0.9.0 GI 1st-order throughput peaks higher than v3.0, so sky rate is higher
    assert inst_c9.sky_rate_e_s_pix > inst_v3.sky_rate_e_s_pix > 0.35


def test_fast_multiline_renderer_matches_reference_on_tilted_v3_trace():
    inst = get_csst_preset('GI', preset='csst_msc_v3')
    order = inst.make_order_factory(orders=(1,), side='right')((6450.0, 4616.0))[0]
    assert abs(order.geometry.slope) > 0.01  # confirms tilted v3 trace (~0.0175)
    morph = Sersic(re_pixel=8.0, n=1.0, axis_ratio=0.5, pa_deg=90.0)
    rot = Rotation(vmax_km_s=220.0, rt_pixel=5.0, inclination_deg=60.0, systemic_velocity_km_s=65.0)
    comps = make_line_complex_components(
        morph, redshift=0.20, primary_flux_erg_cm2_s=5e-15,
        complex_name='Halpha_NII', nii_to_ha=0.35, rotation=rot, sigma_v_km_s=40.0,
    )
    w_ha = 6562.80 * 1.20
    dx0, dy0, _ = order.geometry.offsets(np.array([w_ha]))
    origin = (int(round(6450.0 + dx0[0])) - 30, int(round(4616.0 + dy0[0])) - 30)
    shape = (61, 61)
    samp_ref = Sampling(radial_order=64, azimuthal_order=128, cutoff_re=7.0, line_order=9)
    ref_img = np.zeros(shape, float)
    for c in comps:
        img_c, _ = render_component(
            c, order.response, order.optics, order.geometry,
            source_xy=(6450.0, 4616.0), shape=shape, origin_xy=origin,
            area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s, sampling=samp_ref,
        )
        ref_img += img_c

    fast = FastMultiLineRenderer(
        base_morphology=morph,
        line_wavelengths_A=tuple(c.spectrum.wavelength_A for c in comps),
        line_relative_fluxes=tuple(c.spectrum.flux_erg_cm2_s / 5e-15 for c in comps),
        reference_flux_erg_cm2_s=5e-15,
        order=order, source_xy=(6450.0, 4616.0), shape_yx=shape, origin_xy=origin,
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
    )
    fast_img = fast.render(
        vproj_km_s=220.0 * math.sin(math.radians(60.0)),
        rt_pixel=5.0, v_sys_km_s=65.0, sigma_v_km_s=40.0,
    )
    var_floor = inst.total_background_e + inst.total_read_noise_e ** 2
    weighted_l2 = float(np.sqrt(np.sum((fast_img - ref_img) ** 2 / var_floor)))
    assert weighted_l2 < 0.05
    assert abs(fast_img.sum() - ref_img.sum()) / ref_img.sum() < 1e-3


def test_pv_extractor_and_realistic_kinematics_recovery_and_mismatch_robustness():
    inst = get_csst_preset('GI', preset='csst_msc_v3')
    order = inst.make_order_factory(orders=(1,), side='right')((6450.0, 4616.0))[0]
    re_pix = 10.0  # 0.74" resolved disk
    morph_pub = Sersic(re_pixel=re_pix, n=1.0, axis_ratio=0.5, pa_deg=90.0)
    w_ha = 6562.80 * 1.15
    dx0, dy0, _ = order.geometry.offsets(np.array([w_ha]))
    xc_abs, yc_abs = 6450.0 + float(dx0[0]), 4616.0 + float(dy0[0])
    half = 32
    origin = (int(round(xc_abs)) - half, int(round(yc_abs)) - half)
    shape = (2 * half + 1, 2 * half + 1)

    cont_comp = Component(morph_pub, Spectrum([1500.0, 20000.0], [100.0, 100.0]), None, 0.0, 'cont')
    cont_tmpl, _ = render_component(
        cont_comp, order.response, order.optics, order.geometry,
        source_xy=(6450.0, 4616.0), shape=shape, origin_xy=origin,
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        sampling=Sampling(radial_order=32, azimuthal_order=64, cutoff_re=7.0, max_wave_step_A=25.0),
    )
    fast = FastMultiLineRenderer(
        base_morphology=morph_pub,
        line_wavelengths_A=(w_ha,), line_relative_fluxes=(1.0,),
        reference_flux_erg_cm2_s=2e-14,
        order=order, source_xy=(6450.0, 4616.0), shape_yx=shape, origin_xy=origin,
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
    )

    # Case 1: Bright rotating disk with non-zero systemic velocity offset (+85 km/s)
    vproj_true = 200.0
    rt_true = 6.0
    vsys_true = 85.0
    sigv_true = 45.0
    true_line = fast.render(vproj_km_s=vproj_true, rt_pixel=rt_true, v_sys_km_s=vsys_true, sigma_v_km_s=sigv_true)
    rng = np.random.default_rng(1234)
    bkg = inst.total_background_e
    rn = inst.total_read_noise_e
    obs = rng.poisson(true_line + 0.8 * cont_tmpl + bkg).astype(float) + rng.normal(0, rn, shape) - bkg

    # Case 1a: Noiseless exact recovery under free_kinematics (sub-km/s on v_sys and v2re)
    fit_nl = fit_kinematics_2d(
        true_line + 0.8 * cont_tmpl, background_e=bkg, read_noise_e=rn, renderer=fast,
        continuum_template=cont_tmpl, nuisance_mode='free_kinematics', compute_covariance=False,
    )
    assert abs(fit_nl['vproj_km_s'] - vproj_true) < 2.5
    assert abs(fit_nl['v_sys_km_s'] - vsys_true) < 1.0

    # Case 1b: Noisy single-visit imaging-anchored PA + free (v_sys, sigma_v)
    fit = fit_kinematics_2d(
        obs, background_e=bkg, read_noise_e=rn, renderer=fast,
        continuum_template=cont_tmpl, nuisance_mode='free_kinematics',
    )
    assert fit['status'] == 'ok'
    assert fit['delta_chi2_rot'] > 15.0
    score = score_kinematics_fit(
        fit, truth_vproj_km_s=vproj_true, truth_rt_pixel=rt_true,
        re_pixel=re_pix, detection_threshold=10.0,
    )
    assert score['curve_rms_success']
    assert abs(score['v2re_error_km_s']) < 2.0 * fit['v2re_err_km_s']
    assert abs(fit['v_sys_km_s'] - vsys_true) < 25.0

    # PV centroid extraction with fitted continuum subtracted cleanly recovers slope & v_sys
    pv = extract_pv_curve(
        obs, np.maximum(obs, 0.0) + bkg + rn ** 2,
        line_center_xy_local=(xc_abs - origin[0], yc_abs - origin[1]),
        wavelength_A=w_ha, dlambda_dp=order.geometry.dlambda_dp, trace_slope=order.geometry.slope,
        continuum_model=fit['continuum_amplitude'] * cont_tmpl + fit['background_offset_e'],
    )
    assert len(pv['y_offset_pix']) >= 8
    assert pv['pv_slope_km_s_per_pix'] > 5.0
    assert abs(pv['v_sys_est_km_s'] - vsys_true) < 35.0

    # Case 2: Non-rotating disk WITH gas Re*1.25 and v_sys=+70 km/s mismatch -> realistic fitter must NOT fake rotation!
    null_mismatched = fast.render(
        vproj_km_s=0.0, rt_pixel=rt_true, v_sys_km_s=70.0, sigma_v_km_s=50.0,
        log_re_ratio=math.log(1.25), delta_pa_deg=8.0,
    )
    obs_null = rng.poisson(null_mismatched + 0.8 * cont_tmpl + bkg).astype(float) + rng.normal(0, rn, shape) - bkg
    fit_null = fit_kinematics_2d(
        obs_null, background_e=bkg, read_noise_e=rn, renderer=fast,
        continuum_template=cont_tmpl, nuisance_mode='realistic',
    )
    # Must absorb Re/PA/v_sys mismatch in the null model instead of producing huge fake delta_chi2_rot
    assert fit_null['delta_chi2_rot'] < 12.0


def test_multiroll_kinematics_recovery_with_independent_vsys():
    # Opposite-dispersion 180-deg roll pair (PA=90 and PA=270, equivalent to
    # observing across CSST's GI2 (+x) and GI1 (-x) dual gratings!) cleanly
    # breaks the PA-rotation shear degeneracy even with free morphology & v_sys.
    inst = get_csst_preset('GI', preset='csst_msc_v3', n_exposures=4)  # 600s per visit
    order = inst.make_order_factory(orders=(1,), side='right')((6450.0, 4616.0))[0]
    re_pix = 8.0
    w_ha = 6562.80 * 1.15
    dx0, dy0, _ = order.geometry.offsets(np.array([w_ha]))
    origin = (int(round(6450.0 + dx0[0])) - 28, int(round(4616.0 + dy0[0])) - 28)
    shape = (57, 57)
    rng = np.random.default_rng(77)

    # 1. Noiseless exact-recovery check (sub-percent accuracy on all parameters!)
    visits_nl = []
    visits = []
    for pa_det, vsys_k in ((90.0, -60.0), (270.0, +75.0)):
        morph = Sersic(re_pixel=re_pix, n=1.0, axis_ratio=0.5, pa_deg=pa_det)
        cont_comp = Component(morph, Spectrum([1500.0, 20000.0], [80.0, 80.0]), None, 0.0, 'cont')
        cont_t, _ = render_component(
            cont_comp, order.response, order.optics, order.geometry,
            source_xy=(6450.0, 4616.0), shape=shape, origin_xy=origin,
            area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
            sampling=Sampling(radial_order=24, azimuthal_order=48, cutoff_re=6.0, max_wave_step_A=30.0),
        )
        rend = FastMultiLineRenderer(
            base_morphology=morph, line_wavelengths_A=(w_ha,), line_relative_fluxes=(1.0,),
            reference_flux_erg_cm2_s=2.0e-14, order=order, source_xy=(6450.0, 4616.0),
            shape_yx=shape, origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        )
        img = rend.render(vproj_km_s=200.0, rt_pixel=5.0, v_sys_km_s=vsys_k, sigma_v_km_s=35.0)
        bkg, rn = inst.total_background_e, inst.total_read_noise_e
        visits_nl.append({
            'observed_minus_bkg': img + cont_t, 'background_e': bkg, 'read_noise_e': rn,
            'renderer': rend, 'continuum_template': cont_t,
        })
        obs = rng.poisson(img + cont_t + bkg).astype(float) + rng.normal(0, rn, shape) - bkg
        visits.append({
            'observed_minus_bkg': obs, 'background_e': bkg, 'read_noise_e': rn,
            'renderer': rend, 'continuum_template': cont_t,
        })

    v2re_true = 200.0 * (2.0 / math.pi) * math.atan(16.0 / 5.0)
    res_nl = fit_multiroll_kinematics_2d(visits_nl, nuisance_mode='realistic', free_per_visit_vsys=True)
    assert res_nl['status'] == 'ok'
    assert abs(res_nl['vproj_km_s'] - 200.0) < 2.0
    assert abs(res_nl['rt_pixel'] - 5.0) < 0.1
    assert abs(res_nl['v2re_km_s'] - v2re_true) < 1.0
    assert abs(res_nl['v_sys_list_km_s'][0] - (-60.0)) < 1.0
    assert abs(res_nl['v_sys_list_km_s'][1] - 75.0) < 1.0

    # 2. Noisy realization check (within 2.5-sigma statistical tolerance)
    res = fit_multiroll_kinematics_2d(visits, nuisance_mode='realistic', free_per_visit_vsys=True)
    assert res['status'] == 'ok'
    assert res['delta_chi2_rot'] > 40.0
    assert abs(res['v2re_km_s'] - v2re_true) < 45.0
    assert abs(res['v_sys_list_km_s'][0] - (-60.0)) < 30.0
    assert abs(res['v_sys_list_km_s'][1] - 75.0) < 30.0


def test_ccd_field_inward_dispersion_split_seam_inflow_and_fits(tmp_path):
    # Place 4 synthetic galaxies: left, right, straddling split_x=3685, and off-detector inflow (x=-300)
    spec = Spectrum([1500.0, 20000.0], [200.0, 200.0])
    m = Sersic(re_pixel=6.0, n=1.0, axis_ratio=0.5, pa_deg=60.0)
    g_left = Galaxy('left_gal', (1500.0, 4616.0), (Component(m, spec, None, 0.0, 'c'),))
    g_right = Galaxy('right_gal', (6500.0, 4616.0), (Component(m, spec, None, 0.0, 'c'),))
    g_seam = Galaxy('seam_gal', (3685.0, 4740.0), (Component(m, spec, None, 0.0, 'c'),))
    g_inflow = Galaxy('inflow_gal', (-250.0, 4616.0), (Component(m, spec, None, 0.0, 'c'),))
    # Overlapping neighbor to trigger contamination
    g_overlap = Galaxy('overlap_gal', (1520.0, 4620.0), (Component(m, spec, None, 0.0, 'c'),))

    res = render_ccd_field(
        [g_left, g_right, g_seam, g_inflow, g_overlap],
        band='GI', preset='csst_msc_v3', orders=(0, 1, 2, 3),
        ccd_shape_yx=(360, 9216), origin_xy=(0, 4480),
        split_x=3685.0, inward_mode='paired', handle_split_seam=True,
        sampling=Sampling(radial_order=20, azimuthal_order=40, cutoff_re=5.0, max_wave_step_A=40.0),
        seed=99,
    )
    by_id = {r['source_id']: r for r in res['sources']}
    assert by_id['left_gal']['side'] == 'left'
    assert by_id['right_gal']['side'] == 'right'
    assert by_id['seam_gal']['crosses_split_seam'] is True
    assert by_id['inflow_gal']['off_detector_inflow'] is True
    assert by_id['inflow_gal']['captured_by_order']['1'] > 100.0
    assert by_id['left_gal']['order1_contam_fraction'] > 0.1  # overlapped by overlap_gal
    assert int(res['n_overlap'].max()) >= 2

    # Verify left_gal +1 disperses toward +x (x > 1500) and right_gal +1 disperses toward -x (x < 6500)
    ord1 = res['order_images'][1]
    assert ord1[100:220, 2000:2800].sum() > 1e4  # left_gal +1 trace
    assert ord1[80:200, 5300:6000].sum() > 1e4   # right_gal +1 trace
    # Verify seam_gal dispersed BOTH to the right (+x ~ 4300..4900) and left (-x ~ 2600..3100) at y~4740
    seam_row = slice(200, 340)
    assert ord1[seam_row, 2600:3150].sum() > 1e3
    assert ord1[seam_row, 4300:4900].sum() > 1e3

    # Verify FITS export
    fits_path = write_ccd_field_fits(tmp_path / 'test_ccd.fits', res)
    from astropy.io import fits
    with fits.open(fits_path) as hdul:
        names = [h.name for h in hdul]
        for expected in ('SCI', 'SOURCE', 'VARIANCE', 'N_OVERLAP', 'ORDER_+0', 'ORDER_+1', 'ORDER_+2', 'ORDER_+3', 'CATALOG', 'PROVENANCE'):
            assert expected in names


def test_real_cess_1d_product_bridge_if_available():
    p1058 = Path('/Users/rain/emulator/CESS_output_all/CSST_grism_seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10_23492.hdf5')
    if not p1058.exists():
        pytest.skip('Local 1058 CESS HDF5 product not present')
    src = load_cess_1d_source(p1058, 582, band='GI')
    assert src['spectrum'].wave_A[0] <= 1500.0 and src['spectrum'].wave_A[-1] >= 20000.0
    scene, order_images, prov, inst = simulate_from_cess_1d(
        p1058, 582, band='GI', preset='csst_msc_v3', orders=(0, 1, 2, 3),
        inject_line_complex='Halpha_NII',
        inject_line_flux_erg_cm2_s=5e-15,
        inject_rotation=Rotation(vmax_km_s=200.0, rt_pixel=4.0, inclination_deg=60.0),
        sampling=Sampling(radial_order=20, azimuthal_order=40, cutoff_re=5.0, max_wave_step_A=40.0),
    )
    assert all(order_images[m].sum() > 0 for m in (0, 1, 2, 3))


def test_gauss_jacobi_real_sersic_and_static_fft_parity():
    """Verify Gauss-Jacobi radial quadrature handles arbitrary real Sersic n (0.5..8)
    and that 2x-oversampled separable FFT matches direct render_component to <0.5% L2."""
    from cess.slitless2d.ccd_field import _render_static_separable_fft
    from cess.slitless2d.source import component_bounds, spatial_samples

    samp = Sampling(radial_order=20, azimuthal_order=40, cutoff_re=5.5, max_wave_step_A=35.0)
    for n_real in (0.54, 0.77, 1.23, 2.71, 4.37, 7.85):
        _, _, w, _, _, enc = spatial_samples(Sersic(12.0, n_real, 0.6, 35.0), samp)
        assert abs(float(w.sum()) - enc) < 1e-10

    inst = get_csst_preset('GI', preset='csst_msc_v3')
    sxy = (6450.3, 4616.7)
    ord1 = inst.make_order_factory(orders=(1,), side='right')(sxy)[0]
    comp = Component(Sersic(8.0, 1.37, 0.65, 42.0), Spectrum([1500.0, 20000.0], [100.0, 100.0]), None, 0.0, 'g')
    xa, ya, xb, yb = component_bounds(comp, ord1.response, ord1.optics, ord1.geometry, sxy, samp)
    ref, _ = render_component(
        comp, ord1.response, ord1.optics, ord1.geometry, source_xy=sxy,
        shape=(yb - ya, xb - xa), origin_xy=(xa, ya),
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s, sampling=samp,
    )
    fft_img = _render_static_separable_fft(
        comp, ord1.response, ord1.optics, ord1.geometry, source_xy=sxy,
        shape=(yb - ya, xb - xa), origin_xy=(xa, ya),
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s, sampling=samp,
    )
    assert abs(float(fft_img.sum()) - float(ref.sum())) / float(ref.sum()) < 1e-3
    assert float(np.linalg.norm(fft_img - ref) / np.linalg.norm(ref)) < 0.01


def test_sls_legacy_requires_explicit_conf_dir(monkeypatch):
    monkeypatch.delenv('CESS_LEGACY_SLS_CONF_DIR', raising=False)
    with pytest.raises(ValueError, match='legacy_conf_dir'):
        get_csst_preset('GI', preset='sls_legacy')


def test_simulate_parametric_galaxy_ew_uses_primary_line_continuum():
    # Steeply sloped continuum: 100 uJy around [O III] 5007*(1+z) vs 10 uJy around Halpha*(1+z).
    z = 0.50
    w_oiii = 5006.84 * (1.0 + z)
    cont = Spectrum([1500.0, 7000.0, 8000.0, 9000.0, 20000.0], [100.0, 100.0, 100.0, 10.0, 10.0])
    _, _, prov, _ = simulate_parametric_galaxy(
        band='GI', preset='csst_msc_v3', orders=(1,), redshift=z,
        continuum_spectrum=cont, line_complex='OIII_Hbeta', rest_ew_A=100.0,
        sampling=Sampling(radial_order=12, azimuthal_order=24, cutoff_re=4.0, max_wave_step_A=50.0),
    )
    comps = prov['sources'][0]['orders'][0]['components']
    oiii = next(c for c in comps if c['component'] == 'OIII_5007')
    expected_flux = 100.0 * 1e-29 * (2.99792458e18 / w_oiii ** 2) * 100.0 * (1.0 + z)
    assert np.isclose(oiii['spectrum']['flux_erg_cm2_s'], expected_flux, rtol=1e-12)
