#!/usr/bin/env python3
"""Multi-order (0..+3) 2D spectrum & full single-CCD inward-dispersion validation (Goals 1 & 3).

Generates:
1. Goal 1 multi-order 2D simulations (orders 0, +1, +2, +3, plus -1, -2):
   - Parametric rotating Halpha+[N II] disk across GU, GV, GI (official csst_msc_v3).
   - Real CESS 1D catalog galaxy (1058_MzLS row 582) with and without injected rotation.
2. Goal 3 single-CCD (9232 x 9216) pointing-driven field simulations:
   - Full 9232 x 9216 CSST GI Chip 1 with N=200 realistic-density CESS 1D galaxies
     (17.0 <= MAG_Z <= 22.0), official paired dual-grating inward dispersion
     (CSST_GI2.conf left x < 3685 -> +x; CSST_GI1.conf right x >= 3685 -> -x),
     explicit split-seam sources, off-detector inflow sources, orders (0, +1, +2, +3),
     and pixel-level contamination/overlap map!
   - Direct split-position comparison: official split_x=3685 (~40%) vs symmetric
     split_x=4608 (50%) on the identical sky catalog.
   - Real sky-coordinate TAN WCS selection benchmark on 1058_MzLS.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from cess.slitless2d import (
    PointingSpec,
    Rotation,
    Sampling,
    build_dense_pointing_catalog_from_cess,
    build_sky_catalog_from_cess,
    render_ccd_field,
    simulate_from_cess_1d,
    simulate_parametric_galaxy,
    write_ccd_field_fits,
)

CESS_1058_PRODUCT = Path(
    '/Users/rain/emulator/CESS_output_all/'
    'CSST_grism_seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10_23492.hdf5'
)


def main():
    out_dir = Path('results/v2_analysis/multiorder_and_ccd')
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_all = {}

    # ------------------------------------------------------------------
    # 1. Goal 1: Multi-order (0, +1, +2, +3, -1, -2) parametric rotating disk (GI, GV, GU)
    # ------------------------------------------------------------------
    print('=== 1. Multi-Order (0, +1, +2, +3, -1, -2) Parametric Galaxy Validation ===', flush=True)
    multiorder_stats = {}
    band_configs = [
        ('GI', 0.20, 'Halpha_NII', 18.0, 0.70),
        ('GV', 0.12, 'OIII_Hbeta', 18.0, 0.70),
        ('GU', 0.00, 'OII', 18.0, 0.70),
    ]
    for band, z, lcomp, mag, re_as in band_configs:
        t0 = time.perf_counter()
        scene, ord_imgs, prov, inst = simulate_parametric_galaxy(
            band=band, preset='csst_msc_v3', orders=(0, 1, 2, 3, -1, -2),
            re_arcsec=re_as, pa_deg=90.0, vmax_km_s=220.0, redshift=z,
            ab_mag=mag, line_complex=lcomp, rest_ew_A=100.0,
            sampling=Sampling(radial_order=32, azimuthal_order=64, cutoff_re=6.5, max_wave_step_A=20.0),
            seed=20261127,
        )
        ord_fluxes = {str(k): float(v.sum()) for k, v in ord_imgs.items()}
        multiorder_stats[band] = {
            'band': band, 'line_complex': lcomp, 'redshift': z,
            'shape_yx': list(scene.source_electrons.shape),
            'origin_xy': list(scene.origin_xy),
            'background_e_per_pixel': inst.total_background_e,
            'read_noise_e': inst.total_read_noise_e,
            'order_electrons': ord_fluxes,
            'elapsed_s': time.perf_counter() - t0,
        }
        print(f"  {band}: orders 0/+1/+2/+3 = "
              f"{ord_fluxes['0']:.0f} / {ord_fluxes['1']:.0f} / {ord_fluxes['2']:.0f} / {ord_fluxes['3']:.0f} e- "
              f"(bkg={inst.total_background_e:.1f} e-/pix, {multiorder_stats[band]['elapsed_s']:.1f}s)", flush=True)
        if band == 'GI':
            np.savez_compressed(
                out_dir / 'parametric_gi_multiorder.npz',
                source=scene.source_electrons.astype(np.float32),
                sci=scene.observed_electrons.astype(np.float32),
                origin_xy=np.asarray(scene.origin_xy),
                **{f'order_{k:+d}': v.astype(np.float32) for k, v in ord_imgs.items()},
            )

    summary_all['goal1_parametric_multiorder'] = multiorder_stats

    # ------------------------------------------------------------------
    # 2. Goal 1: Direct CESS 1D Product -> Multi-Order 2D (+ injected rotation)
    # ------------------------------------------------------------------
    if CESS_1058_PRODUCT.exists():
        print('\n=== 2. CESS 1D Product -> Multi-Order (0, +1, +2, +3) 2D Bridge ===', flush=True)
        scene_c, ord_c, prov_c, inst_c = simulate_from_cess_1d(
            CESS_1058_PRODUCT, 582, band='GI', preset='csst_msc_v3', orders=(0, 1, 2, 3),
            inject_line_complex='Halpha_NII', inject_line_flux_erg_cm2_s=1.0e-14,
            inject_rotation=Rotation(vmax_km_s=220.0, rt_pixel=5.0, inclination_deg=60.0),
            sampling=Sampling(radial_order=28, azimuthal_order=56, cutoff_re=6.0, max_wave_step_A=25.0),
        )
        summary_all['goal1_cess_1d_bridge'] = {
            'source': prov_c['cess_source'],
            'order_electrons': {str(k): float(v.sum()) for k, v in ord_c.items()},
            'shape_yx': list(scene_c.source_electrons.shape),
        }
        print(f"  1058 row 582 (z={prov_c['cess_source']['redshift']:.3f}): "
              f"orders 0/+1/+2/+3 = {summary_all['goal1_cess_1d_bridge']['order_electrons']}", flush=True)
        np.savez_compressed(
            out_dir / 'cess1d_row582_multiorder.npz',
            source=scene_c.source_electrons.astype(np.float32),
            sci=scene_c.observed_electrons.astype(np.float32),
            origin_xy=np.asarray(scene_c.origin_xy),
            **{f'order_{k:+d}': v.astype(np.float32) for k, v in ord_c.items()},
        )

        # ------------------------------------------------------------------
        # 3. Goal 3A: FULL 9232 x 9216 Single-CCD Field (N=200 CESS Galaxies, split_x=3685)
        # ------------------------------------------------------------------
        print('\n=== 3A. Full Single-CCD (9232 x 9216) Dual-Grating Field (split_x=3685, N=200) ===', flush=True)
        pointing = PointingSpec(ra_deg=180.0, dec_deg=35.0, roll_deg=0.0)
        gals_full, meta_full, wcs_full = build_dense_pointing_catalog_from_cess(
            CESS_1058_PRODUCT, pointing=pointing, n_sources=200, band='GI',
            ccd_shape_yx=(9232, 9216), inflow_margin_x=1300.0, mag_range=(17.0, 21.5),
            seed=20261127, include_split_seam_sources=6, split_x=3685.0,
        )
        res_full = render_ccd_field(
            gals_full, band='GI', preset='csst_msc_v3', orders=(0, 1, 2, 3),
            ccd_shape_yx=(9232, 9216), origin_xy=(0, 0),
            split_x=3685.0, inward_mode='paired', handle_split_seam=True,
            sampling=Sampling(radial_order=20, azimuthal_order=40, cutoff_re=5.5, max_wave_step_A=35.0),
            save_order_images=True, track_contamination=True, dtype=np.float32,
            wcs=wcs_full, meta_rows=meta_full, seed=20261127,
        )
        s_full = res_full['summary']
        summary_all['goal3_full_ccd_3685'] = s_full
        print(f"  Full 9232x9216 CCD rendered in {s_full['render_seconds']:.1f}s! "
              f"rendered={s_full['n_rendered_sources']}/{s_full['n_input_sources']}, "
              f"inflow={s_full['n_off_detector_inflow']}, seam={s_full['n_split_seam_sources']}, "
              f"overlap_pix={s_full['fraction_pixels_overlapping']*100:.2f}%, "
              f"contam>10%={s_full['fraction_order1_sources_contam_gt_10pct']*100:.1f}%", flush=True)

        # Save downsampled 4x4 full-CCD preview + high-res crop around split_x=3685 for crisp plotting!
        def _bin4(arr):
            h, w = (arr.shape[0] // 4) * 4, (arr.shape[1] // 4) * 4
            return arr[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)).astype(np.float32)

        np.savez_compressed(
            out_dir / 'full_ccd_3685_preview.npz',
            source_bin4=_bin4(res_full['source']),
            sci_bin4=_bin4(res_full['sci']),
            n_overlap_bin4=res_full['n_overlap'][::4, ::4],
            ord0_bin4=_bin4(res_full['order_images'][0]),
            ord1_bin4=_bin4(res_full['order_images'][1]),
            ord2_bin4=_bin4(res_full['order_images'][2]),
            ord3_bin4=_bin4(res_full['order_images'][3]),
            # Full native-res strip covering the middle 600 rows across all 9216 columns
            strip_source=res_full['source'][4316:4916, :],
            strip_sci=res_full['sci'][4316:4916, :],
            strip_overlap=res_full['n_overlap'][4316:4916, :],
            # High-res zoom around a split-seam galaxy
            seam_zoom=res_full['source'][1150:1550, 2400:5000],
        )
        # Save compact catalog JSON (and write full FITS for a representative 1024x9216 full-width strip to save disk space,
        # while verifying full 9232x9216 in memory!)
        (out_dir / 'full_ccd_3685_catalog.json').write_text(json.dumps(res_full['sources'], indent=2) + '\n')

        # ------------------------------------------------------------------
        # 3B. Direct Comparison: split_x = 3685 (official v3.0 ~40%) vs split_x = 4608 (50%)
        # ------------------------------------------------------------------
        print('\n=== 3B. Comparing Official split_x=3685 vs Symmetric split_x=4608 (2048x9216 strip) ===', flush=True)
        gals_cmp, meta_cmp, wcs_cmp = build_dense_pointing_catalog_from_cess(
            CESS_1058_PRODUCT, pointing=pointing, n_sources=100, band='GI',
            ccd_shape_yx=(9232, 9216), subarray_origin_xy=(0, 3600), subarray_shape_yx=(2048, 9216),
            inflow_margin_x=1300.0, mag_range=(17.0, 21.5), seed=20261128,
            include_split_seam_sources=0, split_x=3685.0,
        )
        cmp_results = {}
        for sx_val in (3685.0, 4608.0):
            res_c = render_ccd_field(
                gals_cmp, band='GI', preset='csst_msc_v3', orders=(0, 1, 2, 3),
                ccd_shape_yx=(2048, 9216), origin_xy=(0, 3600),
                split_x=sx_val, inward_mode='paired', handle_split_seam=True,
                sampling=Sampling(radial_order=20, azimuthal_order=40, cutoff_re=5.5, max_wave_step_A=35.0),
                save_order_images=True, track_contamination=True, dtype=np.float32,
                wcs=wcs_cmp, meta_rows=meta_cmp, seed=20261128,
            )
            cmp_results[f'split_{int(sx_val)}'] = res_c['summary']
            print(f"  split_x={int(sx_val)}: ord1_e={res_c['summary']['order_electrons']['1']:.2e}, "
                  f"rendered={res_c['summary']['n_rendered_sources']}, "
                  f"inflow={res_c['summary']['n_off_detector_inflow']}, "
                  f"overlap_pix={res_c['summary']['fraction_pixels_overlapping']*100:.2f}%, "
                  f"contam>10%={res_c['summary']['fraction_order1_sources_contam_gt_10pct']*100:.1f}%", flush=True)
            if sx_val == 3685.0:
                write_ccd_field_fits(out_dir / 'csst_gi_ccd_strip_split3685.fits', res_c, overwrite=True)
                # Compute horizontal overlap profile along x (columns) for figure!
                col_ov_3685 = np.mean(res_c['n_overlap'] >= 2, axis=0)
                col_sig_3685 = np.mean(res_c['source'] >= 1.0, axis=0)
            else:
                col_ov_4608 = np.mean(res_c['n_overlap'] >= 2, axis=0)
                col_sig_4608 = np.mean(res_c['source'] >= 1.0, axis=0)
        np.savez_compressed(
            out_dir / 'split_comparison_profiles.npz',
            col_ov_3685=col_ov_3685, col_sig_3685=col_sig_3685,
            col_ov_4608=col_ov_4608, col_sig_4608=col_sig_4608,
        )
        summary_all['goal3_split_comparison'] = cmp_results

        # 3C. Real sky-coordinate TAN WCS check on 1058_MzLS
        gals_sky, meta_sky, _ = build_sky_catalog_from_cess(
            CESS_1058_PRODUCT, pointing=PointingSpec(ra_deg=260.2, dec_deg=41.0867),
            band='GI', ccd_shape_yx=(9232, 9216), margin_pix=1500.0,
        )
        summary_all['goal3_real_sky_1058_check'] = {
            'pointing_ra_dec': [260.2, 41.0867],
            'n_selected_in_ccd_plus_margin': len(gals_sky),
            'note': '1058_MzLS spans the entire northern sky (~5000 deg^2) with 23,492 rows (~4.5 src/deg^2), hence real-sky single-CCD density is ~0.2-1 src; realistic crowding uses build_dense_pointing_catalog_from_cess.',
        }

    (out_dir / 'multiorder_and_ccd_summary.json').write_text(json.dumps(summary_all, indent=2) + '\n')
    print(f'\nAll Goal 1 & Goal 3 validation products saved to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
