#!/usr/bin/env python3
"""Generate publication-quality figures for the CESS 2D slitless & kinematics report."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'axes.linewidth': 0.9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
})

RES_ROOT = Path('results/v2_analysis')
FIG_DIR = RES_ROOT / 'figures'


def _err_bars(items, key):
    y = np.array([r[key]['fraction'] * 100.0 for r in items])
    lo = np.array([r[key]['wilson_95'][0] * 100.0 for r in items])
    hi = np.array([r[key]['wilson_95'][1] * 100.0 for r in items])
    return y, np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])


def make_fig1_multiorder():
    d_dir = RES_ROOT / 'multiorder_and_ccd'
    meta = json.loads((d_dir / 'multiorder_and_ccd_summary.json').read_text())
    gi = np.load(d_dir / 'parametric_gi_multiorder.npz')
    src = gi['source']
    ox, oy = gi['origin_xy']
    ny, nx = src.shape

    fig = plt.figure(figsize=(14.0, 9.8))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.05, 1.15, 1.15], hspace=0.42, wspace=0.42)

    # Row 1: full overview spanning all 4 columns (orders +3, +2, +1, 0, -1, -2)
    ax0 = fig.add_subplot(gs[0, :])
    img_log = np.log10(1.0 + np.maximum(src, 0.0))
    im0 = ax0.imshow(img_log, origin='lower', aspect='auto', cmap='viridis',
                     extent=[ox, ox + nx, oy, oy + ny], vmin=0.0, vmax=np.percentile(img_log[img_log > 0], 99.7))
    ax0.set_xlabel('Detector x (pixel)')
    ax0.set_ylabel('Detector y (pixel)')
    ax0.set_title(r'CSST GI Multi-Order 2D Simulation (csst_msc_sim v3.0): Rotating H$\alpha$+[N II] Disk (AB=18, z=0.20, $R_e$=0.70")')
    cb0 = plt.colorbar(im0, ax=ax0, pad=0.01, fraction=0.022)
    cb0.set_label(r'$\log_{10}(1 + e^-/\mathrm{pix})$')

    # Annotate order locations using flux-weighted x centroids (prevents badge overlap!)
    x_grid = np.arange(nx, dtype=float)
    for m, lbl, y_frac in [(3, '+3', 0.85), (2, '+2', 0.85), (1, '+1', 0.85), (0, '0', 0.85), (-1, '-1', 0.85), (-2, '-2', 0.85)]:
        om = gi[f'order_{m:+d}']
        if om.sum() > 0:
            xc_m = float(np.sum(om.sum(axis=0) * x_grid) / om.sum())
            if m == 2:
                xc_m -= 90.0
            elif m == 1:
                xc_m += 70.0
            ax0.text(ox + xc_m, oy + ny * y_frac, f'Order {lbl}', color='white', ha='center',
                     fontsize=8.5, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.60, ec='none'))

    # Row 2: Zoom on orders 0, +1, +2, +3 centered on Halpha emission line (or 0th-order core)!
    from cess.slitless2d import get_csst_preset
    inst_gi = get_csst_preset('GI', preset='csst_msc_v3')
    ords_gi = {o.order: o for o in inst_gi.make_order_factory(orders=(0, 1, 2, 3), side='right')((6450.0, 4616.0))}
    w_ha_z02 = 6562.80 * 1.20
    for col, m in enumerate((0, 1, 2, 3)):
        ax = fig.add_subplot(gs[1, col])
        om = gi[f'order_{m:+d}']
        if m == 0:
            iy_m, ix_m = np.unravel_index(np.argmax(om), om.shape)
            hw_x, hw_y = 32, 32
        else:
            dx_l, dy_l, _ = ords_gi[m].geometry.offsets(np.array([w_ha_z02]))
            ix_m = int(round(6450.0 + float(dx_l[0]) - ox))
            iy_m = int(round(4616.0 + float(dy_l[0]) - oy))
            hw_x, hw_y = (34 if m == 1 else (48 if m == 2 else 64)), 32
        x0z, x1z = max(0, ix_m - hw_x), min(nx, ix_m + hw_x + 1)
        y0z, y1z = max(0, iy_m - hw_y), min(ny, iy_m + hw_y + 1)
        patch = np.log10(1.0 + np.maximum(om[y0z:y1z, x0z:x1z], 0.0))
        im = ax.imshow(patch, origin='lower', aspect='auto', cmap='viridis',
                       extent=[ox + x0z, ox + x1z, oy + y0z, oy + y1z],
                       vmin=0.0, vmax=max(patch.max(), 0.5))
        lbl_ord = '0' if m == 0 else f'{m:+d}'
        sub_note = 'Direct' if m == 0 else r'H$\alpha$+[N II]'
        ax.set_title(f'Order {lbl_ord} ({sub_note}, {om.sum():.0f} e-)', fontsize=9.2)
        ax.set_xlabel('x (pix)')
        if col == 0:
            ax.set_ylabel('y (pix)')
        cb = plt.colorbar(im, ax=ax, fraction=0.052, pad=0.03)
        if col == 3:
            cb.set_label(r'$\log_{10}(1 + e^-)$')

    # Row 3 Left (2 cols): GU / GV / GI order flux comparison (bar chart in log scale)
    ax_b = fig.add_subplot(gs[2, :2])
    orders_plot = [0, 1, 2, 3, -1, -2]
    x_pos = np.arange(len(orders_plot))
    width = 0.25
    colors = {'GU': '#3b6fb6', 'GV': '#2ca02c', 'GI': '#d62728'}
    for j, band in enumerate(('GU', 'GV', 'GI')):
        vals = [max(meta['goal1_parametric_multiorder'][band]['order_electrons'].get(str(m), 0.0), 1.0) for m in orders_plot]
        ax_b.bar(x_pos + (j - 1) * width, vals, width=width, label=band, color=colors[band], alpha=0.88)
    ax_b.set_yscale('log')
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f'{m:+d}' if m != 0 else '0' for m in orders_plot])
    ax_b.set_xlabel('Diffraction Order')
    ax_b.set_ylabel('Total Captured Signal (e- in 600 s)')
    ax_b.set_title('Order Flux Budget (GU, GV, GI; csst_msc_v3)', fontsize=10.2)
    ax_b.legend(frameon=False, ncol=3)
    ax_b.grid(axis='y', alpha=0.25)

    # Row 3 Right (2 cols): Real CESS 1D Product (row 582) -> 2D Multi-order (+ injected rotation)
    ax_c = fig.add_subplot(gs[2, 2:])
    c_npz = d_dir / 'cess1d_row582_multiorder.npz'
    if c_npz.exists():
        cd = np.load(c_npz)
        csrc = cd['source']
        cox, coy = cd['origin_xy']
        cny, cnx = csrc.shape
        clog = np.log10(1.0 + np.maximum(csrc, 0.0))
        im_c = ax_c.imshow(clog, origin='lower', aspect='auto', cmap='magma',
                           extent=[cox, cox + cnx, coy, coy + cny],
                           vmin=0.0, vmax=np.percentile(clog[clog > 0], 99.6))
        cb_c = plt.colorbar(im_c, ax=ax_c, pad=0.02, fraction=0.04)
        cb_c.set_label(r'$\log_{10}(1 + e^-)$')
        cinfo = meta['goal1_cess_1d_bridge']['source']
        ax_c.set_title(f'CESS 1D Bridge (row 582, z={cinfo["redshift"]:.3f}): Orders 0 to +3', fontsize=10.2)
        ax_c.set_xlabel('Detector x (pixel)')
        ax_c.set_ylabel('Detector y (pixel)')

    fig.savefig(FIG_DIR / 'fig1_multiorder_0_to_3.png')
    plt.close(fig)


def make_fig2_showcase():
    k_dir = RES_ROOT / 'kinematics_sweep'
    d = np.load(k_dir / 'showcase_recovery.npz')
    meta = json.loads((k_dir / 'showcase_recovery.json').read_text())
    obs = d['obs']
    m_rot = d['model_rot']
    m_null = d['model_null']
    var = d['variance']
    diff_true = d['rot_minus_static_true']
    ny, nx = obs.shape
    ext = [-nx / 2, nx / 2, -ny / 2, ny / 2]

    fig = plt.figure(figsize=(14.5, 8.4))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.48)

    vmax_s = float(np.percentile(obs, 99.7))
    panels_top = [
        (obs, 'Observed (SCI - bkg)', 'inferno', -30, vmax_s, 'e-/pix'),
        (m_rot, f'Best Rotating Fit ($\\Delta\\chi^2={meta["delta_chi2_rot"]:.1f}$)', 'inferno', -30, vmax_s, 'e-/pix'),
        (diff_true, 'True Kinematics (Rot - Static)', 'coolwarm', -np.max(np.abs(diff_true)), np.max(np.abs(diff_true)), 'e-/pix'),
        ((obs - m_null) / np.sqrt(var), 'Residual: (Data - Null) / $\\sigma$', 'coolwarm', -3.5, 3.5, '$\\sigma$'),
    ]
    for col, (arr, title, cmap, vmin, vmax, unit) in enumerate(panels_top):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(arr, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, extent=ext)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel('Local $\\Delta x$ (pix)')
        if col == 0:
            ax.set_ylabel('Local $\\Delta y$ (pix)')
        else:
            ax.set_yticklabels([])
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(unit, fontsize=8.5)

    # Bottom left: Rotating residual (own tight subplot with extra space before curve panel)
    ax_r = fig.add_subplot(gs[1, 0])
    im_r = ax_r.imshow((obs - m_rot) / np.sqrt(var), origin='lower', cmap='coolwarm', vmin=-3.5, vmax=3.5, extent=ext)
    ax_r.set_title('Residual: (Data - Rot Fit) / $\\sigma$', fontsize=9.5)
    ax_r.set_xlabel('Local $\\Delta x$ (pix)')
    ax_r.set_ylabel('Local $\\Delta y$ (pix)')
    cb_r = plt.colorbar(im_r, ax=ax_r, fraction=0.046, pad=0.03)
    cb_r.set_label('$\\sigma$', fontsize=8.5)

    # Bottom middle-right (3 cols): Dual Rotation Curve Comparison (Forward Model + PV Centroid + Truth)
    ax_c = fig.add_subplot(gs[1, 1:])
    r_re = d['radii_over_re']
    c_true = d['curve_true']
    c_fit = d['curve_fit']
    c_err = d['curve_err']

    ax_c.plot(r_re, c_true, 'k--', lw=2.0, label=f'Injected Truth ($V_{{proj}}={meta["vproj_true"]:.0f}$ km/s, $R_t/R_e=0.60$)')
    ax_c.plot(r_re, c_fit, color='#1f77b4', lw=2.2, label=f'2D Forward Fit ($V(2R_e)={meta["fit_v2re"]:.0f}\\pm{meta["fit_v2re_err"]:.0f}$ km/s, $v_{{sys}}={meta["fit_vsys"]:.1f}$ vs {meta["vsys_true"]:.0f})')
    ax_c.fill_between(r_re, c_fit - c_err, c_fit + c_err, color='#1f77b4', alpha=0.22, label='Forward Fit $\\pm 1\\sigma$ Hessian Band')

    # Fold PV centroid points onto |y| / Re (signing by y so receding/approaching fold onto positive V(R))
    pv_y = d['pv_y_pix']
    pv_v = d['pv_v_centered']
    pv_e = d['pv_v_err']
    re_pix = meta['re_pix']
    r_pv = np.abs(pv_y) / re_pix
    v_pv_folded = pv_v * np.sign(pv_y)
    # Keep well-measured rows within 2.5 Re
    good_pv = (r_pv >= 0.15) & (r_pv <= 2.5) & (pv_e < 120.0)
    # Bin slightly or plot directly with clean alpha
    ax_c.errorbar(r_pv[good_pv], v_pv_folded[good_pv], yerr=pv_e[good_pv],
                  fmt='o', ms=4.0, color='#e67e22', alpha=0.75, elinewidth=0.9, capsize=2,
                  label=f'Model-Free PV Centroids (Row-by-Row, $v_{{sys,PV}}={meta["pv_vsys_est"]:.1f}$ km/s)')

    ax_c.axhline(0.0, color='gray', lw=0.7, ls=':')
    ax_c.set_xlim(0.0, 2.55)
    ax_c.set_ylim(-60, 290)
    ax_c.set_xlabel('Disk Radius $R / R_e$')
    ax_c.set_ylabel('Projected Rotation Velocity $V(R)\\sin i$ (km/s)')
    ax_c.set_title(f'Rotation Curve Recovery Showcase (GI 600 s, AB={meta["ab_mag"]:.1f}, z={meta["redshift"]:.2f}, $R_e$={meta["re_arcsec"]:.2f}", PA=90°)')
    ax_c.legend(loc='lower right', frameon=True, framealpha=0.92)
    ax_c.grid(alpha=0.25)

    fig.savefig(FIG_DIR / 'fig2_recovery_showcase_pv_and_forward.png')
    plt.close(fig)


def make_fig3_five_conditions():
    data = json.loads((RES_ROOT / 'kinematics_sweep' / 'sweep_summary.json').read_text())['results']
    by_grp = {}
    for r in data:
        by_grp.setdefault(r['group'], []).append(r)

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), sharey=True)
    fig.subplots_adjust(hspace=0.35, wspace=0.14)

    styles = [
        ('detected_rotation', 'Rotation Detected', '#2c3e50', 'o', '-'),
        ('v2re_success', '$V(2R_e)$ Recovered', '#1f77b4', 's', '-'),
        ('curve_rms_success', 'Curve RMSE $\\leq 40$ km/s', '#2ca02c', '^', '--'),
        ('full_param_success', 'Full $(V_{\\max}, R_t)$', '#d62728', 'D', ':'),
    ]

    def _plot_curve(ax, items, xvals, xlabel, title, show_legend=False, legend_loc='upper right'):
        for key, lbl, col, mk, ls in styles:
            y, yerr = _err_bars(items, key)
            ax.errorbar(xvals, y, yerr=yerr, fmt=mk + ls, color=col, lw=1.6, ms=5.0, capsize=2.5, label=lbl)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylim(-4, 108)
        ax.grid(alpha=0.25)
        if show_legend:
            ax.legend(loc=legend_loc, frameon=True, framealpha=0.92, fontsize=8)

    # Panel 1: Magnitude (with top axis log10 F_Ha)
    mags = sorted(by_grp['magnitude'], key=lambda r: r['ab_mag'])
    _plot_curve(axes[0, 0], mags, [r['ab_mag'] for r in mags],
                'Apparent Continuum AB Mag (rest EW = 100 Å)', r'1. Brightness / H$\alpha$ Flux',
                show_legend=True, legend_loc='upper right')
    axes[0, 0].set_ylabel('Conditional Recovery Rate (%)')
    ax_top = axes[0, 0].twiny()
    ax_top.set_xlim(axes[0, 0].get_xlim())
    t_mags = [17.5, 18.5, 19.5, 20.5]
    ax_top.set_xticks(t_mags)
    ax_top.set_xticklabels([f'{math.log10(10**((23.9-m)/2.5)*1e-29*(2.9979e18/(6562.8*1.2)**2)*100*1.2):.1f}' for m in t_mags], fontsize=8)
    ax_top.set_xlabel(r'$\log_{10} F_{\mathrm{H}\alpha}\ (\mathrm{erg\,s^{-1}\,cm^{-2}})$', fontsize=8.5)

    # Panel 2: Redshift (Fixed App vs Evolving Physical L* Disk)
    z_fix = sorted(by_grp['redshift_fixed_app'], key=lambda r: r['redshift'])
    z_lst = sorted(by_grp['redshift_lstar'], key=lambda r: r['redshift'])
    ax2 = axes[0, 1]
    y1, e1 = _err_bars(z_fix, 'v2re_success')
    y2, e2 = _err_bars(z_fix, 'detected_rotation')
    y3, e3 = _err_bars(z_lst, 'v2re_success')
    y4, e4 = _err_bars(z_lst, 'detected_rotation')
    ax2.errorbar([r['redshift'] for r in z_fix], y2, yerr=e2, fmt='o--', color='#7f8c8d', lw=1.4, ms=4.5, capsize=2.5, label='Fixed AB=18.5: Detected')
    ax2.errorbar([r['redshift'] for r in z_fix], y1, yerr=e1, fmt='s-', color='#1f77b4', lw=1.8, ms=5.0, capsize=2.5, label='Fixed AB=18.5: $V(2R_e)$')
    ax2.errorbar([r['redshift'] for r in z_lst], y4, yerr=e4, fmt='^--', color='#e67e22', lw=1.4, ms=4.5, capsize=2.5, label='Evolving $L^*$ (3.5 kpc): Detected')
    ax2.errorbar([r['redshift'] for r in z_lst], y3, yerr=e3, fmt='D-', color='#d62728', lw=1.8, ms=5.0, capsize=2.5, label='Evolving $L^*$ (3.5 kpc): $V(2R_e)$')
    # Add [O III]+Hbeta stars cleanly inside frame
    if 'other_lines' in by_grp:
        for ol in by_grp['other_lines']:
            zv = ol['redshift']
            vv = ol['v2re_success']['fraction'] * 100
            dv = ol['detected_rotation']['fraction'] * 100
            ax2.scatter([zv], [vv], marker='*', s=125, color='#8e44ad', zorder=6)
            ax2.scatter([zv], [dv], marker='*', s=85, facecolors='none', edgecolors='#8e44ad', lw=1.3, zorder=6)
            dx_off = -52 if zv > 0.5 else -14
            ax2.annotate(f"{ol['label'].replace(' z=', ', z=')}\n(det={dv:.0f}%, V={vv:.0f}%)",
                         (zv, vv), xytext=(dx_off, -28 if zv > 0.5 else 10),
                         textcoords='offset points', fontsize=7.0, color='#6c3483',
                         bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.82, ec='none'))
    ax2.set_xlim(0.01, 0.65)
    ax2.set_ylim(-4, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel('Redshift $z$')
    ax2.set_title('2. Redshift (Fixed Apparent vs Evolving $L^*$)')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.56, 0.99), frameon=True, framealpha=0.92, fontsize=6.9)
    ax2.grid(alpha=0.25)

    # Panel 3: Galaxy Angular Size Re
    sz = sorted(by_grp['size'], key=lambda r: r['re_arcsec'])
    _plot_curve(axes[0, 2], sz, [r['re_arcsec'] for r in sz],
                'Intrinsic Semi-Major $R_e$ (arcsec)', '3. Galaxy Angular Size (0.20" - 1.50")')

    # Panel 4: PA relative to dispersion axis (Free v_sys/sigma_v vs v1 Oracle Fixed!)
    pa_r = sorted(by_grp['pa_realistic'], key=lambda r: r['pa_deg'])
    pa_o = sorted(by_grp['pa_oracle'], key=lambda r: r['pa_deg'])
    ax4 = axes[1, 0]
    for key, lbl, col, mk, ls in styles[:3]:
        y, yerr = _err_bars(pa_r, key)
        ax4.errorbar([r['pa_deg'] for r in pa_r], y, yerr=yerr, fmt=mk + ls, color=col, lw=1.6, ms=5.0, capsize=2.5, label=lbl)
    yo, eo = _err_bars(pa_o, 'v2re_success')
    ax4.errorbar([r['pa_deg'] for r in pa_o], yo, yerr=eo, fmt='x:', color='#9b59b6', lw=1.8, ms=6.5, capsize=2.5, label='v1 Oracle Fixed: $V(2R_e)$')
    ax4.set_xlabel('Major-Axis PA from Dispersion Axis +x (deg)')
    ax4.set_ylabel('Conditional Recovery Rate (%)')
    ax4.set_title('4. Orientation Angle PA (Realistic vs v1 Oracle)')
    ax4.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=7.6)
    ax4.grid(alpha=0.25)

    # Panel 5: Rotation Speed Vmax
    vel = sorted(by_grp['velocity'], key=lambda r: r['vmax_km_s'])
    _plot_curve(axes[1, 1], vel, [r['vmax_km_s'] for r in vel],
                'Intrinsic $V_{\\max}$ (km/s; $i=60^\\circ$)', '5. Rotation Velocity (incl. $V_{\\max}=0$ Null)')

    # Panel 6: Instrument Preset Comparison at AB=19.0
    ax6 = axes[1, 2]
    pr = by_grp['presets']
    xp = np.arange(len(pr))
    w = 0.26
    yd, ed = _err_bars(pr, 'detected_rotation')
    yv, ev = _err_bars(pr, 'v2re_success')
    yr, er = _err_bars(pr, 'curve_rms_success')
    ax6.bar(xp - w, yd, width=w, yerr=ed, capsize=2.5, color='#2c3e50', alpha=0.85, label='Detected')
    ax6.bar(xp, yv, width=w, yerr=ev, capsize=2.5, color='#1f77b4', alpha=0.88, label='$V(2R_e)$')
    ax6.bar(xp + w, yr, width=w, yerr=er, capsize=2.5, color='#2ca02c', alpha=0.85, label='Curve RMSE')
    preset_short = [
        'csst_msc_v3\nREE80=0.19"\n(Official)',
        'cess_v09\nCESS 1D\nTP / sky',
        'csst_msc_v3\nREE80=0.30"\n(Spec)',
        'sls_legacy\n2021 conf\n& sky',
    ]
    ax6.set_xticks(xp)
    ax6.set_xticklabels(preset_short[:len(pr)], fontsize=8.0)
    ax6.set_title('6. Instrument Preset Sensitivity (AB=19.0)')
    ax6.legend(loc='upper right', frameon=False, fontsize=8)
    ax6.grid(axis='y', alpha=0.25)

    fig.suptitle('CSST GI Slitless 2D Kinematic Recovery Potential Across 5 Physical Dimensions (csst_msc_sim v3.0, 600 s)',
                 fontsize=12.5, fontweight='bold', y=0.98)
    fig.savefig(FIG_DIR / 'fig3_five_physical_conditions.png')
    plt.close(fig)


def make_fig4_strategy_and_blending():
    data = json.loads((RES_ROOT / 'kinematics_sweep' / 'sweep_summary.json').read_text())['results']
    by_id = {r['case_id']: r for r in data}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    # Left: Strategy comparison (Single 600s vs 2x300s 0+90 vs 2x300s 90+270 [GI2+GI1]) under loose morph priors!
    # Pick matching IDs from strategy_single + strategy_multiroll
    strat_single = [r for r in data if r['group'] == 'strategy_single']
    strat_multi = [r for r in data if r['group'] == 'strategy_multiroll']
    ordered_strat = [
        strat_single[0],  # Single 600s matched
        strat_multi[0],   # 0+90 matched
        strat_multi[1],   # 90+270 matched
        strat_single[1],  # Single 600s mismatch
        strat_multi[2],   # 0+90 mismatch
        strat_multi[3],   # 90+270 mismatch
    ]
    short_labels = [
        'Single 600s\nPA=90°\n(Matched)',
        '2×300s\n0°+90°\n(Matched)',
        '2×300s\n90°+270°\n(GI2+GI1)',
        'Single 600s\nPA=90°\n(Mismatch)',
        '2×300s\n0°+90°\n(Mismatch)',
        '2×300s\n90°+270°\n(Mismatch)',
    ]
    x = np.arange(len(ordered_strat))
    w = 0.25
    for offset, (key, lbl, col) in zip((-w, 0.0, w), [
        ('detected_rotation', 'Rotation Detected', '#2c3e50'),
        ('v2re_success', '$V(2R_e)$ Recovered', '#1f77b4'),
        ('curve_rms_success', 'Curve RMSE $\\leq 40$ km/s', '#2ca02c'),
    ]):
        y, yerr = _err_bars(ordered_strat, key)
        ax1.bar(x + offset, y, width=w, yerr=yerr, capsize=2.5, color=col, alpha=0.88, label=lbl)
    ax1.axvline(2.5, color='gray', ls='--', lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.2)
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel('Conditional Recovery Rate (%)')
    ax1.set_title('A. Breaking PA-Shear Degeneracy: Single vs Multi-Roll / Dual-Grating\n(Loose Gas Morph Prior $\\sigma_{PA}=10^\\circ, \\sigma_{\\ln R_e}=0.25$, Free Per-Visit $v_{sys}$; AB=18)')
    ax1.legend(loc='upper left', frameon=True, framealpha=0.94, fontsize=8.2)
    ax1.grid(axis='y', alpha=0.25)

    # Annotate null mismatch false positive rates!
    fp_s = strat_single[2]['false_positive']['fraction'] * 100.0
    fp_m = strat_multi[5]['false_positive']['fraction'] * 100.0
    ax1.text(0.98, 0.96, f'Null Mismatch FPR:\nSingle 600s: {fp_s:.1f}%\nOpposite 90°+270°: {fp_m:.1f}%',
             transform=ax1.transAxes, ha='right', va='top', fontsize=8.2,
             bbox=dict(boxstyle='round,pad=0.3', fc='#fef9e7', ec='#d4ac0d', lw=0.8))

    # Right: Halpha + [N II] Blending impact
    blend = [r for r in data if r['group'] == 'blending']
    xb = np.arange(len(blend))
    b_labels = [
        'AB=18.5\n[N II]/Hα=0.35\nCoupled Fit',
        'AB=18.5\n[N II]/Hα=0.35\nNaive 1-Line',
        'AB=17.5\n[N II]/Hα=0.50\nCoupled Fit',
        'AB=17.5\n[N II]/Hα=0.50\nNaive 1-Line',
    ]
    for offset, (key, lbl, col) in zip((-w, 0.0, w), [
        ('detected_rotation', 'Rotation Detected', '#2c3e50'),
        ('v2re_success', '$V(2R_e)$ Recovered', '#1f77b4'),
        ('curve_rms_success', 'Curve RMSE $\\leq 40$ km/s', '#2ca02c'),
    ]):
        y, yerr = _err_bars(blend, key)
        ax2.bar(xb + offset, y, width=w, yerr=yerr, capsize=2.5, color=col, alpha=0.88, label=lbl)
    ax2.axvline(1.5, color='gray', ls='--', lw=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_labels, fontsize=8.3)
    ax2.set_title(r'B. Effect of H$\alpha$ + [N II] 6548/6583 Blending at CSST GI $R\approx 207$' + '\n(Coupled Multi-Line Forward Fit vs Naive Single-Line Fit)')
    ax2.grid(axis='y', alpha=0.25)

    # Annotate median V2Re error for each blending bar
    for j, r in enumerate(blend):
        err_m = r['v2re_abs_err_median_km_s']
        if err_m is not None:
            ax2.text(j, 3.5, f'med $|\\Delta V|$\n={err_m:.0f} km/s', ha='center', va='bottom',
                     fontsize=7.5, bbox=dict(boxstyle='round,pad=0.18', fc='white', alpha=0.85, ec='gray', lw=0.5))

    fig.savefig(FIG_DIR / 'fig4_strategy_multiroll_and_blending.png')
    plt.close(fig)


def make_fig5_full_ccd():
    c_dir = RES_ROOT / 'multiorder_and_ccd'
    d = np.load(c_dir / 'full_ccd_3685_preview.npz')
    prof = np.load(c_dir / 'split_comparison_profiles.npz')
    meta = json.loads((c_dir / 'multiorder_and_ccd_summary.json').read_text())
    s_full = meta['goal3_full_ccd_3685']

    fig = plt.figure(figsize=(14.0, 10.2))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.25, 0.72, 1.0], hspace=0.35, wspace=0.22)

    # Top-left: Full 9232 x 9216 GI Chip 1 (4x4 binned for crisp display)
    ax1 = fig.add_subplot(gs[0, 0])
    src_b4 = np.log10(1.0 + np.maximum(d['source_bin4'], 0.0))
    im1 = ax1.imshow(src_b4, origin='lower', cmap='viridis', extent=[0, 9216, 0, 9232],
                     vmin=0.0, vmax=np.percentile(src_b4[src_b4 > 0], 99.3))
    ax1.axvline(3685, color='white', ls='--', lw=1.2, alpha=0.9)
    ax1.annotate('', xy=(3350, 8450), xytext=(450, 8450), arrowprops=dict(arrowstyle='->', color='cyan', lw=2.0))
    ax1.text(1850, 8720, 'GI2 (+1 -> +x)', color='cyan', ha='center', fontsize=8.2, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.18', fc='black', alpha=0.55, ec='none'))
    ax1.annotate('', xy=(4050, 8450), xytext=(8650, 8450), arrowprops=dict(arrowstyle='->', color='yellow', lw=2.0))
    ax1.text(6350, 8720, 'GI1 (+1 -> -x)', color='yellow', ha='center', fontsize=8.2, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.18', fc='black', alpha=0.55, ec='none'))
    ax1.set_title(f'Full 9232 × 9216 CSST GI CCD ({s_full["n_rendered_sources"]} CESS Galaxies, Orders 0 to +3)')
    ax1.set_xlabel('CCD x (pixel)')
    ax1.set_ylabel('CCD y (pixel)')
    plt.colorbar(im1, ax=ax1, fraction=0.044, pad=0.02, label=r'$\log_{10}(1 + e^-/\mathrm{pix})$')

    # Top-right: Full CCD Spectral Overlap Map (N_OVERLAP) with discrete high-contrast scale
    from matplotlib.colors import ListedColormap, BoundaryNorm
    ax2 = fig.add_subplot(gs[0, 1])
    ov_b4 = np.minimum(d['n_overlap_bin4'], 3)
    cmap_ov = ListedColormap(['#0b0d17', '#2b4c7e', '#ff8c00', '#ffe600'])
    norm_ov = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_ov.N)
    im2 = ax2.imshow(ov_b4, origin='lower', cmap=cmap_ov, norm=norm_ov, extent=[0, 9216, 0, 9232])
    ax2.axvline(3685, color='cyan', ls='--', lw=1.2, alpha=0.85)
    ax2.set_title(f'Spectral Overlap Count Map (Overlap Pix={s_full["fraction_pixels_overlapping"]*100:.2f}%, Max={s_full["max_pixel_overlap_count"]})')
    ax2.set_xlabel('CCD x (pixel)')
    ax2.set_ylabel('CCD y (pixel)')
    cb2 = plt.colorbar(im2, ax=ax2, fraction=0.044, pad=0.02, ticks=[0, 1, 2, 3])
    cb2.ax.set_yticklabels(['0 (sky)', '1 (clean)', '2 (overlap)', '≥3'])
    cb2.set_label('Active Source-Orders / pix')

    # Middle spanning 2 cols: Full-width native-res strip (600 x 9216)
    ax3 = fig.add_subplot(gs[1, :])
    strip_log = np.log10(1.0 + np.maximum(d['strip_source'], 0.0))
    im3 = ax3.imshow(strip_log, origin='lower', aspect='auto', cmap='viridis',
                     extent=[0, 9216, 4316, 4916], vmin=0.0, vmax=np.percentile(strip_log[strip_log > 0], 99.4))
    ax3.axvline(3685, color='white', ls='--', lw=1.3)
    ax3.set_title('Native-Resolution Full-Width Strip (y = 4316..4916, x = 0..9216): Inward Convergence Toward split_x = 3685')
    ax3.set_xlabel('CCD x (pixel)')
    ax3.set_ylabel('CCD y (pixel)')
    plt.colorbar(im3, ax=ax3, fraction=0.022, pad=0.01, label=r'$\log_{10}(1 + e^-)$')

    # Bottom-left: Zoom on Split-Seam Galaxy straddling x = 3685
    ax4 = fig.add_subplot(gs[2, 0])
    seam = np.log10(1.0 + np.maximum(d['seam_zoom'], 0.0))
    im4 = ax4.imshow(seam, origin='lower', aspect='auto', cmap='magma',
                     extent=[2400, 5000, 1150, 1550], vmin=0.0, vmax=np.percentile(seam[seam > 0], 99.6))
    ax4.axvline(3685, color='cyan', ls='--', lw=1.3)
    ax4.set_title('Split-Seam Extended Galaxy Straddling x = 3685\n(Left Pixels -> GI2 +x; Right Pixels -> GI1 -x)')
    ax4.set_xlabel('CCD x (pixel)')
    ax4.set_ylabel('CCD y (pixel)')
    plt.colorbar(im4, ax=ax4, fraction=0.044, pad=0.02, label=r'$\log_{10}(1 + e^-)$')

    # Bottom-right: Quantitative Split Position Comparison (3685 vs 4608) along x!
    ax5 = fig.add_subplot(gs[2, 1])
    x_cols = np.arange(9216)
    # Smooth with 128-pixel boxcar for clean spatial trend
    ker = np.ones(128) / 128.0
    ov3685 = np.convolve(prof['col_ov_3685'] * 100.0, ker, mode='same')
    ov4608 = np.convolve(prof['col_ov_4608'] * 100.0, ker, mode='same')
    sg3685 = np.convolve(prof['col_sig_3685'] * 100.0, ker, mode='same')
    sg4608 = np.convolve(prof['col_sig_4608'] * 100.0, ker, mode='same')

    ax5.plot(x_cols, sg3685, color='#1f77b4', lw=1.4, ls='--', alpha=0.7, label='Signal fill % (split_x=3685, v3.0)')
    ax5.plot(x_cols, sg4608, color='#e67e22', lw=1.4, ls='--', alpha=0.7, label='Signal fill % (split_x=4608, 50%)')
    ax5.plot(x_cols, ov3685, color='#1f77b4', lw=2.2, label='Overlap $\\geq 2$ % (split_x=3685, v3.0)')
    ax5.plot(x_cols, ov4608, color='#e67e22', lw=2.2, label='Overlap $\\geq 2$ % (split_x=4608, 50%)')
    ax5.axvline(3685, color='#1f77b4', ls=':', lw=1.2)
    ax5.axvline(4608, color='#e67e22', ls=':', lw=1.2)
    ax5.set_xlabel('CCD x Column (pixel)')
    ax5.set_ylabel('Fraction of Pixels Along Column (%)')
    ax5.set_title('Spatial Crowding Profile: Official split_x = 3685 vs Symmetric 4608')
    ax5.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=8)
    ax5.grid(alpha=0.25)

    fig.savefig(FIG_DIR / 'fig5_full_ccd_inward_dispersion.png')
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_multiorder()
    print('Saved fig1_multiorder_0_to_3.png')
    make_fig2_showcase()
    print('Saved fig2_recovery_showcase_pv_and_forward.png')
    make_fig3_five_conditions()
    print('Saved fig3_five_physical_conditions.png')
    make_fig4_strategy_and_blending()
    print('Saved fig4_strategy_multiroll_and_blending.png')
    make_fig5_full_ccd()
    print('Saved fig5_full_ccd_inward_dispersion.png')


if __name__ == '__main__':
    main()
