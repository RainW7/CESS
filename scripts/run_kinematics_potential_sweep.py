#!/usr/bin/env python3
"""Quantitative CSST 2D slitless kinematics potential sweep (Goal 2).

Evaluates rotation-curve detection and recovery rates across:
  1. Apparent magnitude / Halpha flux (AB 17.5 - 21.0)
  2. Redshift (fixed apparent props in GI Halpha + evolving L* disk + GV/GI [O III])
  3. Galaxy angular effective radius Re (0.20" - 1.50")
  4. Position angle PA relative to dispersion axis (0 - 90 deg), comparing
     free-(v_sys, sigma_v) imaging-anchored fits vs v1-style oracle-fixed fits
  5. Intrinsic circular velocity Vmax (0, 100, 150, 200, 250, 300 km/s)
  6. Survey strategy & systematics:
     - Single 600s vs equal-exposure 2x300s orthogonal (0+90) vs opposite-dispersion
       (90+270 / dual-grating GI2+GI1) under loose gas-morphology priors and mismatch
     - Halpha + [N II] 6548/6583 blending (naive single-line vs coupled multi-line fit)
     - Instrument presets (csst_msc_v3 vs cess_v09 vs sls_legacy vs REE80=0.30")

Uses official csst-sims/csst_msc_sim release_v3.0 parameters by default and
parallelizes independent Monte Carlo trials across CPU cores.
"""
from __future__ import annotations

import os
# Prevent BLAS/Accelerate thread oversubscription inside multiprocessing workers!
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import time

import numpy as np

from cess.slitless2d import (
    Component,
    FastMultiLineRenderer,
    Rotation,
    Sampling,
    Sersic,
    Spectrum,
    extract_pv_curve,
    fit_kinematics_2d,
    fit_multiroll_kinematics_2d,
    get_csst_preset,
    make_line_complex_components,
    render_component,
    score_kinematics_fit,
)
from cess.slitless2d.recovery import wilson_interval


def _cosmo_distances_mpc(z: float, H0: float = 70.0, Om: float = 0.3) -> tuple[float, float]:
    """Flat LCDM luminosity distance d_L [Mpc] and angular scale [kpc/arcsec]."""
    c_kms = 299792.458
    zs = np.linspace(0.0, float(z), 400)
    ez = np.sqrt(Om * (1.0 + zs) ** 3 + (1.0 - Om))
    dc = (c_kms / H0) * float(np.trapezoid(1.0 / ez, zs))
    dl = dc * (1.0 + z)
    da = dc / (1.0 + z)
    kpc_per_arcsec = da * 1000.0 * (math.pi / (180.0 * 3600.0))
    return dl, kpc_per_arcsec


def _build_line_spec(complex_name: str, z: float, nii_to_ha: float = 0.35, oiii_to_hb: float = 3.0):
    z1 = 1.0 + float(z)
    if complex_name == 'Halpha':
        return (6562.80 * z1,), (1.0,), 6562.80 * z1
    if complex_name == 'Halpha_NII':
        return (
            (6548.05 * z1, 6562.80 * z1, 6583.45 * z1),
            (nii_to_ha / 3.96, 1.0, nii_to_ha * 2.96 / 3.96),
            6562.80 * z1,
        )
    if complex_name == 'OIII_Hbeta':
        return (
            (4861.33 * z1, 4958.91 * z1, 5006.84 * z1),
            (1.0 / oiii_to_hb, 1.0 / 2.98, 1.0),
            5006.84 * z1,
        )
    raise ValueError(f'Unsupported complex {complex_name!r}')


def _run_single_visit_case(case: dict) -> dict:
    """Worker function executing null calibration + target recovery for one condition."""
    t0 = time.perf_counter()
    band = case.get('band', 'GI')
    preset = case.get('preset', 'csst_msc_v3')
    psf_mode = case.get('psf_mode', 'cess_ree80')
    n_exp = int(case.get('n_exposures', 4))
    expt = float(case.get('exposure_time_s', 150.0))
    inst = get_csst_preset(band=band, preset=preset, n_exposures=n_exp, exposure_time_s=expt, psf_mode=psf_mode)
    source_xy = (6450.0, 4616.0)
    order = inst.make_order_factory(orders=(1,), side='right')(source_xy)[0]

    re_arcsec = float(case['re_arcsec'])
    re_pix = re_arcsec / inst.pixel_scale_arcsec
    inc_deg = float(case.get('inclination_deg', 60.0))
    q = float(case.get('axis_ratio', math.cos(math.radians(inc_deg))))
    pa_deg = float(case['pa_deg'])
    z = float(case['redshift'])
    ab_mag = float(case['ab_mag'])
    rest_ew = float(case.get('rest_ew_A', 100.0))
    vmax = float(case['vmax_km_s'])
    rt_over_re = float(case.get('rt_over_re', 0.6))
    sig_v_true = float(case.get('sigma_v_km_s', 35.0))
    inj_complex = case.get('inject_complex', 'Halpha')
    fit_complex = case.get('fit_complex', inj_complex)
    nii_ratio = float(case.get('nii_to_ha', 0.35))
    nuisance_mode = case.get('nuisance_mode', 'free_kinematics')
    priors = case.get('priors', None)
    gas_re_scale = float(case.get('gas_re_scale', 1.0))
    gas_pa_offset = float(case.get('gas_pa_offset_deg', 0.0))
    vsys_jitter = float(case.get('vsys_jitter_km_s', 80.0))

    inj_waves, inj_rels, w_primary = _build_line_spec(inj_complex, z, nii_to_ha=nii_ratio)
    fit_waves, fit_rels, _ = _build_line_spec(fit_complex, z, nii_to_ha=nii_ratio)

    fnu_ujy = 10.0 ** ((23.9 - ab_mag) / 2.5)
    if 'line_flux_erg_cm2_s' in case and case['line_flux_erg_cm2_s'] is not None:
        line_flux = float(case['line_flux_erg_cm2_s'])
    else:
        line_flux = fnu_ujy * 1e-29 * (2.99792458e18 / w_primary ** 2) * rest_ew * (1.0 + z)

    dx0, dy0, _ = order.geometry.offsets(np.array([w_primary]))
    xc_abs, yc_abs = source_xy[0] + float(dx0[0]), source_xy[1] + float(dy0[0])
    half = max(20, min(58, int(math.ceil(2.8 * re_pix + 10))))
    origin = (int(round(xc_abs)) - half, int(round(yc_abs)) - half)
    shape = (2 * half + 1, 2 * half + 1)

    morph_pub = Sersic(re_pixel=re_pix, n=1.0, axis_ratio=q, pa_deg=pa_deg)
    cont_comp = Component(morph_pub, Spectrum([1500.0, 20000.0], [fnu_ujy, fnu_ujy]), None, 0.0, 'cont')
    cont_tmpl, _ = render_component(
        cont_comp, order.response, order.optics, order.geometry,
        source_xy=source_xy, shape=shape, origin_xy=origin,
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        sampling=Sampling(radial_order=24, azimuthal_order=48, cutoff_re=6.0, max_wave_step_A=35.0),
    )

    # Higher-order renderer for truth injection, public renderer for fitting
    inj_renderer = FastMultiLineRenderer(
        base_morphology=morph_pub, line_wavelengths_A=inj_waves, line_relative_fluxes=inj_rels,
        reference_flux_erg_cm2_s=line_flux, order=order, source_xy=source_xy,
        shape_yx=shape, origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        radial_order=32, azimuthal_order=64, cutoff_re=6.5,
    )
    fit_renderer = FastMultiLineRenderer(
        base_morphology=morph_pub, line_wavelengths_A=fit_waves, line_relative_fluxes=fit_rels,
        reference_flux_erg_cm2_s=max(line_flux, 1e-15), order=order, source_xy=source_xy,
        shape_yx=shape, origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        radial_order=20, azimuthal_order=40, cutoff_re=6.0,
    )

    bkg = inst.total_background_e
    rn = inst.total_read_noise_e
    vproj_true = vmax * math.sin(math.radians(inc_deg))
    rt_true = re_pix * rt_over_re
    v2re_true = vproj_true * (2.0 / math.pi) * math.atan(2.0 * re_pix / rt_true)

    n_null = int(case.get('n_null', 40))
    n_target = int(case.get('n_target', 50))
    seed_base = int(case['seed'])
    rng_null = np.random.default_rng(np.random.SeedSequence([seed_base, 0]))
    rng_targ = np.random.default_rng(np.random.SeedSequence([seed_base, 1]))

    # 1. Matched null calibration (Vproj = 0, with matched public morphology)
    null_dchi2 = []
    null_img_0 = fit_renderer.render(vproj_km_s=0.0, rt_pixel=rt_true, v_sys_km_s=0.0, sigma_v_km_s=sig_v_true)
    # Rescale fit_renderer template to exact line_flux for matched null
    null_scale = line_flux / max(line_flux, 1e-15)
    for _ in range(n_null):
        vsys_i = float(rng_null.uniform(-vsys_jitter, vsys_jitter)) if nuisance_mode != 'oracle_fixed' else 0.0
        if vsys_i == 0.0:
            exp_line = null_img_0 * null_scale
        else:
            exp_line = fit_renderer.render(vproj_km_s=0.0, rt_pixel=rt_true, v_sys_km_s=vsys_i, sigma_v_km_s=sig_v_true) * null_scale
        obs = rng_null.poisson(np.maximum(exp_line + cont_tmpl + bkg, 0.0)).astype(float) + rng_null.normal(0.0, rn, shape) - bkg
        f_res = fit_kinematics_2d(
            obs, background_e=bkg, read_noise_e=rn, renderer=fit_renderer,
            continuum_template=cont_tmpl, nuisance_mode=nuisance_mode,
            priors=priors, compute_covariance=False,
        )
        null_dchi2.append(f_res['delta_chi2_rot'])

    # Return raw per-trial records so main() can calibrate a low-variance pooled
    # empirical 98% null threshold per nuisance mode (eliminating single-case
    # sample-max jitter while also preserving per-case empirical FPR!).
    line_snr_tot = 0.0
    raw_targets = []
    for i_t in range(n_target):
        vsys_i = float(rng_targ.uniform(-vsys_jitter, vsys_jitter)) if nuisance_mode != 'oracle_fixed' else 0.0
        exp_line = inj_renderer.render(
            vproj_km_s=vproj_true, rt_pixel=rt_true, v_sys_km_s=vsys_i,
            sigma_v_km_s=sig_v_true, log_re_ratio=math.log(gas_re_scale),
            delta_pa_deg=gas_pa_offset,
        )
        if i_t == 0:
            var_tot = exp_line + cont_tmpl + bkg + rn ** 2
            line_snr_tot = float(math.sqrt(np.sum((exp_line ** 2) / var_tot)))
        obs = rng_targ.poisson(np.maximum(exp_line + cont_tmpl + bkg, 0.0)).astype(float) + rng_targ.normal(0.0, rn, shape) - bkg
        f_res = fit_kinematics_2d(
            obs, background_e=bkg, read_noise_e=rn, renderer=fit_renderer,
            continuum_template=cont_tmpl, nuisance_mode=nuisance_mode,
            priors=priors, compute_covariance=False,
        )
        raw_targets.append({
            'status': f_res['status'],
            'delta_chi2_rot': f_res['delta_chi2_rot'],
            'vproj_km_s': f_res['vproj_km_s'],
            'rt_pixel': f_res['rt_pixel'],
            'v2re_km_s': f_res['v2re_km_s'],
            'velocity_boundary': f_res['velocity_boundary'],
            'rt_boundary': f_res['rt_boundary'],
            'curve_radii_pixel': f_res['curve_radii_pixel'],
            'projected_curve_km_s': f_res['projected_curve_km_s'],
        })

    return {
        'case_id': case['case_id'],
        'group': case['group'],
        'label': case['label'],
        'is_multiroll': False,
        'band': band,
        'preset': preset,
        'psf_mode': psf_mode,
        'nuisance_mode': nuisance_mode,
        'ab_mag': ab_mag,
        'redshift': z,
        're_arcsec': re_arcsec,
        're_pix': re_pix,
        'pa_deg': pa_deg,
        'vmax_km_s': vmax,
        'vproj_true_km_s': vproj_true,
        'rt_true_pixel': rt_true,
        'v2re_true_km_s': v2re_true,
        'rest_ew_A': rest_ew,
        'line_flux_erg_cm2_s': line_flux,
        'line_integrated_snr': line_snr_tot,
        'inject_complex': inj_complex,
        'fit_complex': fit_complex,
        'gas_re_scale': gas_re_scale,
        'gas_pa_offset_deg': gas_pa_offset,
        'background_e': bkg,
        'read_noise_e': rn,
        'null_dchi2_raw': [float(v) for v in null_dchi2],
        'raw_targets': raw_targets,
        'elapsed_s': time.perf_counter() - t0,
    }


def _run_multiroll_case(case: dict) -> dict:
    """Worker for equal-exposure 2-visit multi-roll comparison (0+90 vs 90+270 vs single 600s)."""
    t0 = time.perf_counter()
    inst = get_csst_preset(band='GI', preset='csst_msc_v3', n_exposures=2, exposure_time_s=150.0)  # 300s per visit
    source_xy = (6450.0, 4616.0)
    order = inst.make_order_factory(orders=(1,), side='right')(source_xy)[0]

    re_arcsec = float(case['re_arcsec'])
    re_pix = re_arcsec / inst.pixel_scale_arcsec
    inc_deg = float(case.get('inclination_deg', 60.0))
    q = math.cos(math.radians(inc_deg))
    z = float(case['redshift'])
    ab_mag = float(case['ab_mag'])
    rest_ew = float(case.get('rest_ew_A', 100.0))
    vmax = float(case['vmax_km_s'])
    rt_true = re_pix * float(case.get('rt_over_re', 0.6))
    vproj_true = vmax * math.sin(math.radians(inc_deg))
    v2re_true = vproj_true * (2.0 / math.pi) * math.atan(2.0 * re_pix / rt_true)
    sig_v_true = 35.0
    roll_pas = tuple(case['roll_pas'])  # e.g. (0.0, 90.0) or (90.0, 270.0)
    nuisance_mode = case.get('nuisance_mode', 'realistic')
    gas_re_scale = float(case.get('gas_re_scale', 1.0))
    gas_pa_offset = float(case.get('gas_pa_offset_deg', 0.0))

    w_ha = 6562.80 * (1.0 + z)
    fnu_ujy = 10.0 ** ((23.9 - ab_mag) / 2.5)
    line_flux = fnu_ujy * 1e-29 * (2.99792458e18 / w_ha ** 2) * rest_ew * (1.0 + z)
    dx0, dy0, _ = order.geometry.offsets(np.array([w_ha]))
    xc_abs, yc_abs = source_xy[0] + float(dx0[0]), source_xy[1] + float(dy0[0])
    half = max(22, min(40, int(math.ceil(3.2 * re_pix + 10))))
    origin = (int(round(xc_abs)) - half, int(round(yc_abs)) - half)
    shape = (2 * half + 1, 2 * half + 1)

    cont_tmpls, inj_rends, fit_rends = [], [], []
    for pa_k in roll_pas:
        morph = Sersic(re_pixel=re_pix, n=1.0, axis_ratio=q, pa_deg=pa_k)
        c_comp = Component(morph, Spectrum([1500.0, 20000.0], [fnu_ujy, fnu_ujy]), None, 0.0, 'cont')
        ct, _ = render_component(
            c_comp, order.response, order.optics, order.geometry,
            source_xy=source_xy, shape=shape, origin_xy=origin,
            area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
            sampling=Sampling(radial_order=24, azimuthal_order=48, cutoff_re=6.0, max_wave_step_A=35.0),
        )
        cont_tmpls.append(ct)
        inj_rends.append(FastMultiLineRenderer(
            base_morphology=morph, line_wavelengths_A=(w_ha,), line_relative_fluxes=(1.0,),
            reference_flux_erg_cm2_s=line_flux, order=order, source_xy=source_xy,
            shape_yx=shape, origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
            radial_order=32, azimuthal_order=64, cutoff_re=6.5,
        ))
        fit_rends.append(FastMultiLineRenderer(
            base_morphology=morph, line_wavelengths_A=(w_ha,), line_relative_fluxes=(1.0,),
            reference_flux_erg_cm2_s=line_flux, order=order, source_xy=source_xy,
            shape_yx=shape, origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
            radial_order=20, azimuthal_order=40, cutoff_re=6.0,
        ))

    bkg, rn = inst.total_background_e, inst.total_read_noise_e
    n_null = int(case.get('n_null', 30))
    n_target = int(case.get('n_target', 40))
    seed_base = int(case['seed'])
    rng_null = np.random.default_rng(np.random.SeedSequence([seed_base, 0]))
    rng_targ = np.random.default_rng(np.random.SeedSequence([seed_base, 1]))

    null_dchi2 = []
    for _ in range(n_null):
        vis_list = []
        for k in range(len(roll_pas)):
            vsys_k = float(rng_null.uniform(-80.0, 80.0))
            img = fit_rends[k].render(vproj_km_s=0.0, rt_pixel=rt_true, v_sys_km_s=vsys_k, sigma_v_km_s=sig_v_true)
            obs = rng_null.poisson(np.maximum(img + cont_tmpls[k] + bkg, 0.0)).astype(float) + rng_null.normal(0.0, rn, shape) - bkg
            vis_list.append({'observed_minus_bkg': obs, 'background_e': bkg, 'read_noise_e': rn,
                             'renderer': fit_rends[k], 'continuum_template': cont_tmpls[k]})
        fr = fit_multiroll_kinematics_2d(vis_list, nuisance_mode=nuisance_mode, free_per_visit_vsys=True)
        null_dchi2.append(fr['delta_chi2_rot'])

    raw_targets = []
    for _ in range(n_target):
        vis_list = []
        for k in range(len(roll_pas)):
            vsys_k = float(rng_targ.uniform(-80.0, 80.0))
            img = inj_rends[k].render(
                vproj_km_s=vproj_true, rt_pixel=rt_true, v_sys_km_s=vsys_k, sigma_v_km_s=sig_v_true,
                log_re_ratio=math.log(gas_re_scale), delta_pa_deg=gas_pa_offset,
            )
            obs = rng_targ.poisson(np.maximum(img + cont_tmpls[k] + bkg, 0.0)).astype(float) + rng_targ.normal(0.0, rn, shape) - bkg
            vis_list.append({'observed_minus_bkg': obs, 'background_e': bkg, 'read_noise_e': rn,
                             'renderer': fit_rends[k], 'continuum_template': cont_tmpls[k]})
        fr = fit_multiroll_kinematics_2d(vis_list, nuisance_mode=nuisance_mode, free_per_visit_vsys=True)
        raw_targets.append({
            'status': fr['status'],
            'delta_chi2_rot': fr['delta_chi2_rot'],
            'vproj_km_s': fr['vproj_km_s'],
            'rt_pixel': fr['rt_pixel'],
            'v2re_km_s': fr['v2re_km_s'],
            'velocity_boundary': fr['velocity_boundary'],
            'rt_boundary': fr['rt_boundary'],
            'curve_radii_pixel': fr['curve_radii_pixel'],
            'projected_curve_km_s': fr['projected_curve_km_s'],
        })

    return {
        'case_id': case['case_id'],
        'group': case['group'],
        'label': case['label'],
        'is_multiroll': True,
        'roll_pas': list(roll_pas),
        'nuisance_mode': nuisance_mode,
        'ab_mag': ab_mag,
        'redshift': z,
        're_arcsec': re_arcsec,
        're_pix': re_pix,
        'vmax_km_s': vmax,
        'vproj_true_km_s': vproj_true,
        'rt_true_pixel': rt_true,
        'v2re_true_km_s': v2re_true,
        'gas_re_scale': gas_re_scale,
        'gas_pa_offset_deg': gas_pa_offset,
        'null_dchi2_raw': [float(v) for v in null_dchi2],
        'raw_targets': raw_targets,
        'elapsed_s': time.perf_counter() - t0,
    }


def _generate_showcase_example(out_dir: Path) -> None:
    """Save one rich showcase recovery example (2D SCI, model, residual, PV + forward curve)."""
    inst = get_csst_preset('GI', preset='csst_msc_v3', n_exposures=4)
    source_xy = (6450.0, 4616.0)
    order = inst.make_order_factory(orders=(1,), side='right')(source_xy)[0]
    re_arcsec = 0.65
    re_pix = re_arcsec / inst.pixel_scale_arcsec
    z = 0.15
    ab_mag = 17.2
    rest_ew = 100.0
    w_ha = 6562.80 * (1.0 + z)
    fnu_ujy = 10.0 ** ((23.9 - ab_mag) / 2.5)
    line_flux = fnu_ujy * 1e-29 * (2.99792458e18 / w_ha ** 2) * rest_ew * (1.0 + z)
    dx0, dy0, _ = order.geometry.offsets(np.array([w_ha]))
    xc_abs, yc_abs = source_xy[0] + float(dx0[0]), source_xy[1] + float(dy0[0])
    half = 34
    origin = (int(round(xc_abs)) - half, int(round(yc_abs)) - half)
    shape = (2 * half + 1, 2 * half + 1)

    morph = Sersic(re_pixel=re_pix, n=1.0, axis_ratio=0.5, pa_deg=90.0)
    cont_comp = Component(morph, Spectrum([1500.0, 20000.0], [fnu_ujy, fnu_ujy]), None, 0.0, 'cont')
    cont_tmpl, _ = render_component(
        cont_comp, order.response, order.optics, order.geometry,
        source_xy=source_xy, shape=shape, origin_xy=origin,
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        sampling=Sampling(radial_order=32, azimuthal_order=64, cutoff_re=7.0, max_wave_step_A=25.0),
    )
    rend = FastMultiLineRenderer(
        base_morphology=morph, line_wavelengths_A=(w_ha,), line_relative_fluxes=(1.0,),
        reference_flux_erg_cm2_s=line_flux, order=order, source_xy=source_xy,
        shape_yx=shape, origin_xy=origin, area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        radial_order=48, azimuthal_order=96, cutoff_re=7.5,
    )
    vproj_true = 220.0 * math.sin(math.radians(60.0))
    rt_true = 0.6 * re_pix
    vsys_true = 55.0
    rot_true = rend.render(vproj_km_s=vproj_true, rt_pixel=rt_true, v_sys_km_s=vsys_true, sigma_v_km_s=35.0)
    stat_true = rend.render(vproj_km_s=0.0, rt_pixel=rt_true, v_sys_km_s=vsys_true, sigma_v_km_s=35.0)
    bkg, rn = inst.total_background_e, inst.total_read_noise_e
    rng = np.random.default_rng(20261127)
    obs = rng.poisson(rot_true + cont_tmpl + bkg).astype(float) + rng.normal(0.0, rn, shape) - bkg

    radii_over_re = tuple(np.linspace(0.1, 2.5, 25))
    fit = fit_kinematics_2d(
        obs, background_e=bkg, read_noise_e=rn, renderer=rend,
        continuum_template=cont_tmpl, nuisance_mode='free_kinematics',
        curve_radii_over_re=radii_over_re, compute_covariance=True,
    )
    pv = extract_pv_curve(
        obs, np.maximum(obs, 0.0) + bkg + rn ** 2,
        line_center_xy_local=(xc_abs - origin[0], yc_abs - origin[1]),
        wavelength_A=w_ha, dlambda_dp=order.geometry.dlambda_dp, trace_slope=order.geometry.slope,
        continuum_model=fit['continuum_amplitude'] * cont_tmpl + fit['background_offset_e'],
    )
    np.savez_compressed(
        out_dir / 'showcase_recovery.npz',
        obs=obs,
        model_rot=fit['model_rot'],
        model_null=fit['model_null'],
        variance=fit['variance_used'],
        rot_minus_static_true=rot_true - stat_true,
        pv_y_pix=pv['y_offset_pix'],
        pv_v_centered=pv['v_los_centered_km_s'],
        pv_v_err=pv['v_err_km_s'],
        radii_over_re=np.asarray(radii_over_re),
        curve_fit=np.asarray(fit['projected_curve_km_s']),
        curve_err=np.asarray(fit['projected_curve_err_km_s']),
        curve_true=vproj_true * (2.0 / math.pi) * np.arctan(np.asarray(radii_over_re) * re_pix / rt_true),
    )
    meta = {
        're_arcsec': re_arcsec, 're_pix': re_pix, 'redshift': z, 'ab_mag': ab_mag,
        'line_flux_erg_cm2_s': line_flux, 'vproj_true': vproj_true, 'rt_true': rt_true,
        'vsys_true': vsys_true,
        'fit_vproj': fit['vproj_km_s'], 'fit_vproj_err': fit['vproj_err_km_s'],
        'fit_rt': fit['rt_pixel'], 'fit_v2re': fit['v2re_km_s'], 'fit_v2re_err': fit['v2re_err_km_s'],
        'fit_vsys': fit['v_sys_km_s'], 'fit_sigv': fit['sigma_v_km_s'],
        'delta_chi2_rot': fit['delta_chi2_rot'],
        'pv_vsys_est': pv['v_sys_est_km_s'], 'pv_slope_kms_pix': pv['pv_slope_km_s_per_pix'],
    }
    (out_dir / 'showcase_recovery.json').write_text(json.dumps(meta, indent=2) + '\n')


def build_experiment_matrix() -> tuple[list[dict], list[dict]]:
    """Define the full 5-dimensional physical sweep + multi-roll + blending + preset suites."""
    base = dict(
        band='GI', preset='csst_msc_v3', psf_mode='cess_ree80',
        ab_mag=18.5, redshift=0.20, re_arcsec=0.60, pa_deg=90.0,
        vmax_km_s=200.0, rest_ew_A=100.0, rt_over_re=0.6,
        nuisance_mode='free_kinematics', n_null=25, n_target=50,
    )
    single_cases = []
    idx = 0

    def add(group, label, **overrides):
        nonlocal idx
        c = dict(base, **overrides)
        c['case_id'] = f'S{idx:02d}'
        c['group'] = group
        c['label'] = label
        c['seed'] = 2026112700 + idx
        single_cases.append(c)
        idx += 1

    # 1. Apparent Magnitude / Halpha Brightness (AB 17.5 -> 21.0 at rest EW=100 A)
    for mag in (17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0):
        add('magnitude', f'AB={mag:.1f}', ab_mag=mag)

    # 2a. Redshift (fixed apparent AB=18.5, Re=0.6" across GI Halpha)
    for z in (0.05, 0.15, 0.25, 0.35, 0.45):
        add('redshift_fixed_app', f'z={z:.2f} (GI Hα)', redshift=z)

    # 2b. Redshift (physically realistic evolving L* disk: M_AB=-21.0, R_e=3.5 kpc, EW=60 A)
    for z in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        dl_mpc, kpc_as = _cosmo_distances_mpc(z)
        mu = 5.0 * math.log10(dl_mpc * 1e6 / 10.0)
        ab_lstar = -21.0 + mu  # approximate k-corrected apparent AB
        re_lstar = 3.5 / kpc_as
        add('redshift_lstar', f'L* z={z:.2f} (AB={ab_lstar:.1f}, Re={re_lstar:.2f}")',
            redshift=z, ab_mag=ab_lstar, re_arcsec=min(re_lstar, 2.0), rest_ew_A=60.0)

    # 2c. [O III]+Hbeta in GV (z=0.15) and GI (z=0.60)
    add('other_lines', 'GV [OIII]+Hβ z=0.15', band='GV', redshift=0.15, inject_complex='OIII_Hbeta', fit_complex='OIII_Hbeta')
    add('other_lines', 'GI [OIII]+Hβ z=0.60', band='GI', redshift=0.60, inject_complex='OIII_Hbeta', fit_complex='OIII_Hbeta')

    # 3. Galaxy Angular Size Re (0.20" to 1.50" — covering compact to extended disks!)
    for re_as in (0.20, 0.35, 0.60, 0.90, 1.20, 1.50):
        add('size', f'Re={re_as:.2f}"', re_arcsec=re_as)

    # 4. Position Angle PA (0 to 90 deg) — realistic free_(v_sys, sigma_v) vs oracle_fixed!
    for pa in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        add('pa_realistic', f'PA={int(pa)}° (free v_sys,σ_v)', pa_deg=pa, nuisance_mode='free_kinematics')
    for pa in (0.0, 30.0, 60.0, 90.0):
        add('pa_oracle', f'PA={int(pa)}° (v1 oracle fixed)', pa_deg=pa, nuisance_mode='oracle_fixed')

    # 5. Rotation Velocity Vmax (0 null control -> 300 km/s)
    for vm in (0.0, 100.0, 150.0, 200.0, 250.0, 300.0):
        add('velocity', f'Vmax={int(vm)} km/s', vmax_km_s=vm)

    # 6. Halpha + [N II] Blending (coupled multi-line fit vs naive single-line fit)
    add('blending', 'Hα+[NII] coupled fit (AB18.5)', ab_mag=18.5, inject_complex='Halpha_NII', fit_complex='Halpha_NII', nii_to_ha=0.35)
    add('blending', 'Hα+[NII] naive 1-line fit (AB18.5)', ab_mag=18.5, inject_complex='Halpha_NII', fit_complex='Halpha', nii_to_ha=0.35)
    add('blending', 'Hα+[NII] coupled fit (AB17.5)', ab_mag=17.5, inject_complex='Halpha_NII', fit_complex='Halpha_NII', nii_to_ha=0.50)
    add('blending', 'Hα+[NII] naive 1-line fit (AB17.5)', ab_mag=17.5, inject_complex='Halpha_NII', fit_complex='Halpha', nii_to_ha=0.50)

    # 7. Instrument Preset Sensitivity (csst_msc_v3 vs cess_v09 vs sls_legacy vs REE80=0.30")
    add('presets', 'csst_msc_v3 (REE80=0.19")', preset='csst_msc_v3', psf_mode='cess_ree80', ab_mag=19.0)
    add('presets', 'cess_v09 (CESS 1D TP/sky)', preset='cess_v09', psf_mode='cess_ree80', ab_mag=19.0)
    add('presets', 'csst_msc_v3 (REE80=0.30" spec)', preset='csst_msc_v3', psf_mode='csst_spec_ree80', ab_mag=19.0)
    if os.environ.get('CESS_LEGACY_SLS_CONF_DIR'):
        add('presets', 'sls_legacy (2021 conf/sky)', preset='sls_legacy', psf_mode='v1_compat', ab_mag=19.0)

    # 8. Single-visit under loose realistic gas-morphology prior & mismatch (baseline for multi-roll comparison!)
    add('strategy_single', 'Single 600s PA=90° (loose morph)', ab_mag=18.0, pa_deg=90.0, nuisance_mode='realistic', n_null=30, n_target=40)
    add('strategy_single', 'Single 600s PA=90° (Re×1.25,PA+8°)', ab_mag=18.0, pa_deg=90.0, nuisance_mode='realistic',
        gas_re_scale=1.25, gas_pa_offset_deg=8.0, n_null=30, n_target=40)
    add('strategy_single', 'Single 600s PA=90° null mismatch', ab_mag=18.0, pa_deg=90.0, vmax_km_s=0.0, nuisance_mode='realistic',
        gas_re_scale=1.25, gas_pa_offset_deg=8.0, n_null=30, n_target=40)

    # 9. Multi-Roll Equal-Exposure (2x300s) Comparisons under loose realistic morphology prior!
    multi_cases = [
        dict(case_id='M00', group='strategy_multiroll', label='2×300s Orthogonal 0°+90° (matched)',
             ab_mag=18.0, redshift=0.20, re_arcsec=0.60, vmax_km_s=200.0, roll_pas=(0.0, 90.0),
             nuisance_mode='realistic', n_null=30, n_target=40, seed=2026112800),
        dict(case_id='M01', group='strategy_multiroll', label='2×300s Opposite 90°+270° / GI2+GI1 (matched)',
             ab_mag=18.0, redshift=0.20, re_arcsec=0.60, vmax_km_s=200.0, roll_pas=(90.0, 270.0),
             nuisance_mode='realistic', n_null=30, n_target=40, seed=2026112801),
        dict(case_id='M02', group='strategy_multiroll', label='2×300s Orthogonal 0°+90° (Re×1.25,PA+8°)',
             ab_mag=18.0, redshift=0.20, re_arcsec=0.60, vmax_km_s=200.0, roll_pas=(0.0, 90.0),
             nuisance_mode='realistic', gas_re_scale=1.25, gas_pa_offset_deg=8.0, n_null=30, n_target=40, seed=2026112802),
        dict(case_id='M03', group='strategy_multiroll', label='2×300s Opposite 90°+270° / GI2+GI1 (Re×1.25,PA+8°)',
             ab_mag=18.0, redshift=0.20, re_arcsec=0.60, vmax_km_s=200.0, roll_pas=(90.0, 270.0),
             nuisance_mode='realistic', gas_re_scale=1.25, gas_pa_offset_deg=8.0, n_null=30, n_target=40, seed=2026112803),
        dict(case_id='M04', group='strategy_multiroll', label='2×300s Opposite 90°+270° (AB=19.0 matched)',
             ab_mag=19.0, redshift=0.20, re_arcsec=0.60, vmax_km_s=200.0, roll_pas=(90.0, 270.0),
             nuisance_mode='realistic', n_null=30, n_target=40, seed=2026112804),
        dict(case_id='M05', group='strategy_multiroll', label='2×300s Opposite 90°+270° null mismatch',
             ab_mag=18.0, redshift=0.20, re_arcsec=0.60, vmax_km_s=0.0, roll_pas=(90.0, 270.0),
             nuisance_mode='realistic', gas_re_scale=1.25, gas_pa_offset_deg=8.0, n_null=30, n_target=40, seed=2026112805),
    ]
    return single_cases, multi_cases


def main():
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

    out_dir = Path('results/v2_analysis/kinematics_sweep')
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print('1. Generating high-detail showcase recovery example...', flush=True)
    _generate_showcase_example(out_dir)

    single_cases, multi_cases = build_experiment_matrix()
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    print(f'2. Launching {len(single_cases)} single-visit + {len(multi_cases)} multi-roll cases on {n_workers} workers...', flush=True)

    raw_results = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_run_single_visit_case, c): c['case_id'] for c in single_cases}
        futs.update({pool.submit(_run_multiroll_case, c): c['case_id'] for c in multi_cases})
        done = 0
        total = len(futs)
        for fut in as_completed(futs):
            res = fut.result()
            raw_results.append(res)
            done += 1
            med_dq = float(np.median([t['delta_chi2_rot'] for t in res['raw_targets']]))
            print(
                f"  [{done:2d}/{total}] {res['case_id']} ({res['group']:18s}) {res['label']:46s} | "
                f"med_dq={med_dq:6.2f} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )

    # Pool matched null delta_chi2_rot across all cases sharing (is_multiroll, nuisance_mode)
    # to obtain a high-precision empirical 98% (alpha=0.02) threshold with minimal Monte Carlo jitter!
    pooled_nulls = {}
    for r in raw_results:
        key = (bool(r['is_multiroll']), str(r['nuisance_mode']))
        pooled_nulls.setdefault(key, []).extend(r['null_dchi2_raw'])

    mode_thresholds = {}
    print('\n3. Pooled Empirical 98% Null Calibration Thresholds (alpha=0.02):', flush=True)
    for key, vals in sorted(pooled_nulls.items()):
        arr = np.sort(np.asarray(vals, float))
        n_pool = len(arr)
        rank = min(n_pool, int(math.ceil((n_pool + 1) * 0.98)))
        thr = max(float(arr[rank - 1]), 4.0)
        q95 = float(np.quantile(arr, 0.95))
        emp_fpr = float(np.mean(arr > thr))
        mode_thresholds[key] = {'threshold_98': thr, 'q95': q95, 'n_null_pooled': n_pool, 'empirical_fpr': emp_fpr}
        print(f"  mode={key}: N_null={n_pool}, thr(98%)={thr:.2f}, q95={q95:.2f}, emp_FPR={emp_fpr*100:.2f}%", flush=True)

    # Score all target trials consistently against the pooled empirical 98% threshold
    results = []
    for r in raw_results:
        key = (bool(r['is_multiroll']), str(r['nuisance_mode']))
        thresh = mode_thresholds[key]['threshold_98']
        raw_t = r['raw_targets']
        n_t = len(raw_t)
        scores, v2re_errs, vproj_errs, rms_errs, dchi2_t = [], [], [], [], []
        for fr in raw_t:
            sc = score_kinematics_fit(
                fr, truth_vproj_km_s=r['vproj_true_km_s'], truth_rt_pixel=r['rt_true_pixel'],
                re_pixel=r['re_pix'], detection_threshold=thresh,
            )
            scores.append(sc)
            dchi2_t.append(fr['delta_chi2_rot'])
            if sc['v2re_error_km_s'] is not None:
                v2re_errs.append(sc['v2re_error_km_s'])
                vproj_errs.append(sc['vproj_error_km_s'])
                rms_errs.append(sc['curve_rms_km_s'])

        def _rate(kname):
            c = sum(1 for s in scores if s[kname])
            return {'count': c, 'n': n_t, 'fraction': c / n_t, 'wilson_95': wilson_interval(c, n_t)}

        null_arr = np.asarray(r['null_dchi2_raw'], float)
        rec = {k: v for k, v in r.items() if k not in ('null_dchi2_raw', 'raw_targets')}
        rec.update({
            'detection_threshold': thresh,
            'case_null_fpr_at_pooled_thr': float(np.mean(null_arr > thresh)),
            'median_delta_chi2_target': float(np.median(dchi2_t)),
            'detected_rotation': _rate('detected_rotation'),
            'v2re_success': _rate('v2re_success'),
            'curve_rms_success': _rate('curve_rms_success'),
            'full_param_success': _rate('full_param_success'),
            'false_positive': _rate('false_positive'),
            'v2re_abs_err_median_km_s': float(np.median(np.abs(v2re_errs))) if v2re_errs else None,
            'curve_rms_median_km_s': float(np.median(rms_errs)) if rms_errs else None,
        })
        results.append(rec)

    # Sort deterministically by case_id
    results.sort(key=lambda r: (0 if r['case_id'].startswith('S') else 1, int(r['case_id'][1:])))
    payload = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'total_elapsed_s': time.perf_counter() - t_start,
        'n_cases': len(results),
        'pooled_null_calibration': {f'{k[0]}_{k[1]}': v for k, v in mode_thresholds.items()},
        'results': results,
    }
    (out_dir / 'sweep_summary.json').write_text(json.dumps(payload, indent=2) + '\n')

    # Write readable TSV table
    header = ['case_id', 'group', 'label', 'ab_mag', 'z', 're_arcsec', 'pa_deg', 'vmax',
              'det_pct', 'v2re_pct', 'rms_pct', 'full_pct', 'fp_pct', 'med_v2re_err', 'med_dchi2']
    lines = ['\t'.join(header)]
    for r in results:
        lines.append('\t'.join([
            r['case_id'], r['group'], r['label'],
            f"{r.get('ab_mag', np.nan):.2f}", f"{r.get('redshift', np.nan):.2f}",
            f"{r.get('re_arcsec', np.nan):.2f}", f"{r.get('pa_deg', np.nan):.0f}",
            f"{r.get('vmax_km_s', np.nan):.0f}",
            f"{r['detected_rotation']['fraction']*100:.1f}",
            f"{r['v2re_success']['fraction']*100:.1f}",
            f"{r['curve_rms_success']['fraction']*100:.1f}",
            f"{r['full_param_success']['fraction']*100:.1f}",
            f"{r['false_positive']['fraction']*100:.1f}",
            f"{r['v2re_abs_err_median_km_s']:.1f}" if r['v2re_abs_err_median_km_s'] is not None else 'nan',
            f"{r['median_delta_chi2_target']:.2f}",
        ]))
    (out_dir / 'sweep_summary.tsv').write_text('\n'.join(lines) + '\n')
    print(f'\nCompleted {len(results)} cases in {time.perf_counter() - t_start:.1f}s -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
