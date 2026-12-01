#!/usr/bin/env python3
"""Draw the three v5 forecast figures and audit all rendered text at export DPI."""
from __future__ import annotations

import os

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from generate_v4_figures import STYLE, audited_export
from run_v5_survey_forecast import FILES, MODES, OUT, ROADMAP

COLORS = ('#405772', '#b95420', '#00796e')
MARKERS = ('o', 's', '^')
LABELS = ('Wide 1 grating · 600 s', 'Wide 2 gratings · 600 s', 'Deep 2 gratings · 2400 s')
BANDS = ('#6c50a1', '#3c7195', '#9a6510', '#b64450', '#087665', '#565d2a')
NAMES = {'Halpha': 'Hα + [N II]', 'OIII': '[O III] + Hβ', 'OII': '[O II]'}


def title(fig, x, y, label):
    fig.text(x, y, label, fontsize=11, weight='bold', ha='left', va='center')


def label(fig, x, y, text, **kw):
    fig.text(x, y, text, fontsize=8.4, va='center', **kw)


def legend(fig, handles, x, y, ncol):
    fig.legend(
        handles=handles,
        loc='center left',
        bbox_to_anchor=(x, y),
        ncol=ncol,
        borderaxespad=0,
        handletextpad=0.5,
        columnspacing=1.2,
    )


def rate(row, metric):
    v = row['rates'][metric]['fraction']
    return np.nan if v is None else v * 100.0


def rate_axis(ax):
    ax.set(ylim=(-5, 105), yticks=[0, 25, 50, 75, 100])
    ax.grid(axis='y', alpha=0.18, lw=0.6)


def mode_handles(labels=LABELS):
    return [
        Line2D([], [], color=c, marker=m, lw=1.5, ms=4, label=l) for c, m, l in zip(COLORS, MARKERS, labels)
    ]


def figure_one(data, out):
    stats = data['summary']
    fig = plt.figure(figsize=(15.2, 8.6))
    grid = fig.add_gridspec(
        2, 3, left=0.061, right=0.979, bottom=0.105, top=0.873, hspace=0.58, wspace=0.28
    )
    axes = [fig.add_subplot(g) for g in grid]
    axes[5].axis('off')
    legend(
        fig,
        mode_handles(('Wide GI1 · 600 s', 'Wide GI2+GI1 · 600 s', 'Deep GI2+GI1 · 2400 s')),
        0.07,
        0.974,
        3,
    )
    legend(
        fig,
        [
            Line2D([], [], color='.25', label='Projected V(2Re)'),
            Line2D([], [], color='.25', ls='--', label='Curve RMSE ≤ 40 km/s'),
            Line2D([], [], color='.25', ls='', marker='x', label='Held-out null FPR'),
        ],
        0.56,
        0.974,
        3,
    )
    physical = [
        ('magnitude', 'A   Apparent brightness', 'Continuum AB magnitude'),
        ('size_re', 'B   Angular size', 'Effective radius (arcsec)'),
        ('orientation_pa', 'C   Sky orientation', 'Major-axis PA to dispersion (deg)'),
        ('velocity_vmax', 'D   Rotation amplitude', 'Intrinsic asymptotic speed (km/s)'),
    ]
    for ax, (axis, heading, xlabel) in zip(axes, physical):
        for mode, col, marker in zip(MODES, COLORS, MARKERS):
            rows = sorted(
                [r for r in stats if r['axis'] == axis and r['mode'] == mode], key=lambda r: r['value']
            )
            for metric, style in [('v2re_success', '-'), ('curve_rms_success', '--')]:
                y = [rate(r, metric) for r in rows]
                ax.plot(
                    [r['value'] for r in rows],
                    y,
                    color=col,
                    marker=marker,
                    ms=4,
                    lw=1.4,
                    ls=style,
                    mfc=col if style == '-' else 'white',
                )
            if axis == 'velocity_vmax':
                null = next(r for r in rows if r['value'] == 0)
                ax.plot(0, rate(null, 'false_positive'), marker='x', ls='', ms=7, color=col)
        ax.set_title(heading, loc='left', pad=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Recovery (%)')
        rate_axis(ax)
    # Exact flux conversion at the common EW and redshift; label at measured magnitudes.
    top = axes[0].twiny()
    top.set_xlim(axes[0].get_xlim())
    anchors = sorted(
        (r['value'], r['line_flux_erg_cm2_s'] * 1e15)
        for r in stats
        if r['axis'] == 'magnitude' and r['mode'] == MODES[0]
    )[::2]
    top.set_xticks([x for x, y in anchors], [f'{y:.1f}' for x, y in anchors])
    top.set_xlabel('Hα flux (10⁻¹⁵ erg s⁻¹ cm⁻²)', fontsize=8)
    # The auxiliary axis occupies the standard panel-title position.
    axes[0].title.set_visible(False)
    axes[0].set_title('', loc='left')
    title(fig, 0.062, 0.928, 'A   Apparent brightness')
    ax = axes[4]
    for i, (m, col) in enumerate(zip(MODES, COLORS)):
        row = next(r for r in stats if r['axis'] == 'loose_prior_strategy_check' and r['mode'] == m)
        for j, metric in enumerate(
            ('detected_rotation', 'v2re_success', 'curve_rms_success', 'false_positive')
        ):
            rr = row['rates'][metric]
            y = rate(row, metric)
            x = j + (i - 1) * 0.23
            ax.bar(x, y, 0.22, color=col)
            if rr['n']:
                lo, hi = np.array(rr['wilson95']) * 100
                ax.vlines(x, lo, hi, color=col, lw=1.2)
                ax.plot([x, x], [lo, hi], ls='', marker='_', ms=5, color=col)
    ax.set_title('E   Loose gas-morphology priors', loc='left', pad=9)
    ax.set_xticks(range(4), ['Detection', 'V(2Re)', 'Curve', 'Null FPR'])
    ax.set_ylabel('Rate with 95% Wilson interval (%)')
    rate_axis(ax)
    ax = axes[5]
    ax.set_title('F   50% projected-velocity recovery', loc='left', pad=9)
    cells = []
    for name, m in zip(('Wide 1v', 'Wide 2v', 'Deep 2v'), MODES):

        def reach(axis):
            rows = [
                r for r in stats if r['mode'] == m and r['axis'] == axis and rate(r, 'v2re_success') >= 50
            ]
            return max(rows, key=lambda r: r['value'], default=None)

        mag, size = reach('magnitude'), reach('size_re')
        cells.append(
            [
                name,
                f"{mag['value']:.1f}" if mag else '—',
                f"{mag['line_flux_erg_cm2_s']*1e15:.2f}" if mag else '—',
                f"{size['value']:.2f}" if size else '—',
            ]
        )
    tbl = ax.table(
        cellText=cells,
        colLabels=['Survey', 'AB mag', 'Hα flux¹', 'Re (″)'],
        cellLoc='center',
        bbox=[0, 0.33, 1, 0.55],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (i, j), cell in tbl.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#e9eff1' if i == 0 else ('#f3f5f5' if i % 2 else 'white'))
    ax.text(
        0, 0.21, 'Faintest and largest qualifying sampled values.', transform=ax.transAxes, fontsize=8.5
    )
    ax.text(
        0, 0.12, '¹ Flux in 10⁻¹⁵ erg s⁻¹ cm⁻².  Dash = none reached.', transform=ax.transAxes, fontsize=8.5
    )
    label(
        fig,
        0.063,
        0.035,
        f"GI Hα + [N II] at z = 0.20  ·  {data['metadata']['n_trials']} noise realizations per condition"
        f"  ·  {data['metadata']['n_null']} calibration nulls per pool  ·  150 s per detector read",
    )
    audited_export(fig, out, 'fig_v5_1_v3optics_5d_wide_vs_deep')


def figure_two(data, out):
    fig = plt.figure(figsize=(14.8, 5.2))
    title(fig, 0.065, 0.95, 'A   Redshift coverage at fixed line flux')
    title(fig, 0.637, 0.95, 'B   Joint GV + GI kinematics')
    ax = fig.add_axes([0.066, 0.22, 0.49, 0.51])
    handles = []
    for i, ((band, line), zs) in enumerate(ROADMAP.items()):
        color = BANDS[i]
        marker = ('o', 's', '^', 'D', 'v', 'P')[i]
        ax.axvspan(min(zs), max(zs), color=color, alpha=0.035, lw=0)
        for mode in MODES[1:]:
            rows = sorted(
                (
                    r
                    for r in data['summary']
                    if r['axis'] == 'roadmap'
                    and r['mode'] == mode
                    and r['band_config'] == band + '_' + line
                ),
                key=lambda r: r['value'],
            )
            deep = mode == 'deep_2v'
            ax.plot(
                [r['value'] for r in rows],
                [rate(r, 'curve_rms_success') for r in rows],
                color=color,
                marker=marker,
                ms=5,
                mfc=color if deep else 'white',
                ls='-' if deep else '--',
                lw=1.4,
            )
        handles.append(Line2D([], [], color=color, marker=marker, ms=4, label=band + ' ' + NAMES[line]))
    legend(fig, handles, 0.065, 0.842, 3)
    ax.set(xlim=(0, 1.4), xlabel='Redshift', ylabel='Curve RMSE ≤ 40 km/s (%)')
    rate_axis(ax)
    label(
        fig,
        0.066,
        0.077,
        'Open / dashed = Wide 600 s    ·    Filled / solid = Deep 2400 s    ·    Two gratings per band',
    )
    label(
        fig,
        0.066,
        0.035,
        f"Primary flux 2.5 × 10⁻¹⁵ erg s⁻¹ cm⁻²  ·  Rest EW 80 Å  ·  {data['metadata']['n_trials']} trials per speed",
    )
    joint = [r for r in data['summary'] if r['axis'] == 'joint_comparison']
    designs = [
        ('GV_OIII', '1v', 'GV 1v'),
        ('GI_Halpha', '1v', 'GI 1v'),
        ('GV_OIII+GI_Halpha', '1v', 'Joint 1+1'),
        ('GV_OIII', '2v', 'GV 2v'),
        ('GI_Halpha', '2v', 'GI 2v'),
        ('GV_OIII+GI_Halpha', '2v', 'Joint 2+2'),
    ]
    palette = ('#667c94', '#bc693d', '#138175')
    handles = [
        Patch(facecolor=palette[j % 3], hatch='///' if j >= 3 else '', edgecolor='white', label=d[2])
        for j, d in enumerate(designs)
    ]
    legend(fig, handles, 0.639, 0.839, 3)
    groups = [(z, s) for z in (0.12, 0.20) for s in ('wide', 'deep')]
    for k, (metric, ylabel) in enumerate(
        [
            ('v2re_success', 'V(2Re)\n(%)'),
            ('curve_rms_success', 'Curve\n(%)'),
            ('median_abs_v2re_error_km_s', 'Median |ΔV|\n(km/s)'),
        ]
    ):
        ax = fig.add_axes([0.659, 0.559 - 0.205 * k, 0.32, 0.158])
        for j, (band, nv, _) in enumerate(designs):
            for x, (z, depth) in enumerate(groups):
                r = next(
                    r
                    for r in joint
                    if r['band_config'] == band and r['value'] == z and r['mode'] == depth + '_' + nv
                )
                val = rate(r, metric) if k < 2 else r[metric]
                if val is not None:
                    ax.bar(
                        x + (j - 2.5) * 0.128,
                        val,
                        0.125,
                        color=palette[j % 3],
                        hatch='///' if j >= 3 else '',
                        edgecolor='white',
                        lw=0.2,
                    )
        ax.set_xlim(-0.48, 3.48)
        ax.grid(axis='y', alpha=0.16)
        ax.set_ylabel(ylabel, fontsize=8)
        if k < 2:
            ax.set(ylim=(0, 105), yticks=[0, 50, 100], xticks=[])
        else:
            ax.set_ylim(bottom=0)
            ax.set_xticks(range(4), [f'{d.title()}\nz = {z:.2f}' for z, d in groups], fontsize=8)
    label(fig, 0.64, 0.028, 'Exposure budget is per band.  Joint fits share the disk kinematics.')
    audited_export(fig, out, 'fig_v5_2_multiband_roadmap_and_gv_gi_joint')


def figure_three(data, out):
    fig = plt.figure(figsize=(15.2, 5.2))
    source = 'Seedcat2' if data['catalog']['source'] == 'real' else 'Synthetic'
    title(fig, 0.057, 0.945, 'A   ' + source + ' disk completeness')
    title(fig, 0.382, 0.945, 'B   Recoverable sky density')
    title(fig, 0.70, 0.945, 'C   Stellar-mass Tully–Fisher relation')
    legend(fig, mode_handles()[1:], 0.056, 0.858, 2)
    for i, (key, xlab) in enumerate(
        [('z', 'Redshift bin'), ('log_mstar', r'Stellar mass bin, $\log_{10}(M_\star/M_\odot)$')]
    ):
        ax = fig.add_axes([0.058, 0.562 - 0.38 * i, 0.25, 0.196])
        for j, mode in enumerate(MODES[1:]):
            rows = data['bins'][mode][key]
            for k, r in enumerate(rows):
                x = k + (j - 0.5) * 0.36
                if r['weighted_completeness'] is None:
                    ax.plot(x, 5, marker='x', color='.50', ms=4)
                else:
                    ax.bar(x, 100 * r['weighted_completeness'], 0.34, color=COLORS[j + 1])
        fmt = '.2f' if key == 'z' else '.1f'
        ax.set_xticks(range(len(rows)), [f"{r['lo']:{fmt}}–{r['hi']:{fmt}}" for r in rows], fontsize=7)
        ax.set(ylim=(0, 105), yticks=[0, 50, 100], ylabel='Recovery (%)', xlabel=xlab)
        ax.grid(axis='y', alpha=0.17)
    label(
        fig,
        0.057,
        0.034,
        f"{data['catalog']['sampled_unique_disks']} sampled disks  ·  Weighted rates  ·  × = empty bin",
    )
    ax = fig.add_axes([0.385, 0.234, 0.24, 0.525])
    populations = ('GI_Halpha', 'GI_OIII', 'GV_OIII')
    colors = ('#00776e', '#ba5e30', '#61789c')
    handles = [
        Patch(facecolor=c, label=g.replace('_', ' ').replace('Halpha', 'Hα').replace('OIII', '[O III]'))
        for g, c in zip(populations, colors)
    ]
    legend(fig, handles, 0.375, 0.857, 3)
    for j, mode in enumerate(MODES[1:]):
        rows = data['bins'][mode]['z']
        for k, r in enumerate(rows):
            base = 0.0
            for g, col in zip(populations, colors):
                v = r['by_group_density_per_deg2'][g]
                ax.bar(
                    k + (j - 0.5) * 0.37,
                    v,
                    0.34,
                    bottom=base,
                    color=col,
                    edgecolor='white',
                    lw=0.4,
                    hatch='///' if j else '',
                )
                base += v
    ax.set_xticks(range(len(rows)), [f"{r['lo']:.2f}–{r['hi']:.2f}" for r in rows], fontsize=7)
    ax.set(xlabel='Redshift bin', ylabel='Galaxies deg⁻² per bin')
    ax.grid(axis='y', alpha=0.17)
    for j, mode in enumerate(MODES[1:]):
        depth = mode.split('_')[0]
        forecast = data['forecasts'][mode]['isolated']
        area = forecast[depth + '_area_deg2']
        number = forecast[depth + '_total_yield']
        label(
            fig,
            0.378,
            0.112 - 0.054 * j,
            f"{depth.title()} ({'hatched' if j else 'solid'})   {number:,.0f} galaxies / {area:,.0f} deg²",
        )
    density = data['forecasts']['wide_2v']['isolated']['reference_surface_density_per_deg2']
    label(fig, 0.378, 0.022, f'Parent density scaled to {density:,.0f} galaxies deg⁻²')
    label(fig, 0.70, 0.019, 'GI Hα disks with inclination ≥ 30°')
    ax = fig.add_axes([0.704, 0.234, 0.276, 0.525])
    parent = [r for r in data['population'] if r['group'] == 'GI_Halpha' and r['inclination_deg'] >= 30]
    mass = np.array([r['log_mstar'] for r in parent])
    ax.scatter(
        mass, np.log10([r['v2re_true_km_s'] for r in parent]), s=3, color='#a6adb0', alpha=0.45, lw=0
    )
    truth = data['tfr'][MODES[1]]['at_2re']['truth_all']

    def line(coef, x, col, style):
        if coef is not None:
            ax.plot(
                x, coef['alpha'] + coef['beta'] * (x - coef['pivot_log_mstar']), color=col, ls=style, lw=1.6
            )

    line(truth, np.array([mass.min(), mass.max()]), '.32', ':')
    handles = [Line2D([], [], color='.35', ls=':', label='Input disks')]
    for j, mode in enumerate(MODES[1:]):
        selected = [
            r
            for r in data['trials']
            if r['mode'] == mode
            and r['group'] == 'GI_Halpha'
            and r['inclination_deg'] >= 30
            and r['v2re_success']
        ]
        xs = [r['log_mstar'] for r in selected]
        col = COLORS[j + 1]
        ax.scatter(
            xs,
            [np.log10(r['v_circ_rec_2re_km_s']) for r in selected],
            s=23,
            facecolors='none',
            edgecolors=col,
            marker=MARKERS[j + 1],
            lw=0.9,
        )
        fit = data['tfr'][mode]['at_2re']
        if xs:
            line(fit['recovered_selected'], np.array([min(xs), max(xs)]), col, '--' if j == 0 else '-')
        name = mode.split('_')[0].title()
        handles.append(
            Line2D(
                [],
                [],
                color=col,
                ls='--' if j == 0 else '-',
                marker=MARKERS[j + 1],
                ms=4,
                mfc='none',
                label=name,
            )
        )
        delta = (
            'insufficient selected masses'
            if fit['recovered_selected'] is None
            else f"Δα = {fit['total_delta_alpha']:+.3f} dex,    Δβ = {fit['total_delta_beta']:+.3f}"
        )
        label(fig, 0.70, 0.11 - 0.055 * j, f'{name}    {delta}    (n = {len(xs)})')
    legend(fig, handles, 0.698, 0.857, 3)
    ax.set(
        xlabel=r'$\log_{10}(M_\star/M_\odot)$', ylabel=r'$\log_{10}[V_{\rm circ}(2R_e)/(\rm km\,s^{-1})]$'
    )
    audited_export(fig, out, 'fig_v5_3_cess_catalog_yield_and_tully_fisher')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUT)
    args = parser.parse_args()
    data = [json.loads((args.input / (stem + '.json')).read_text()) for stem in FILES.values()]
    if any(d['metadata'] != data[0]['metadata'] for d in data[1:]):
        raise ValueError('A, B and C must share instrument, seed and trial settings')
    out = args.input / 'figures'
    out.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        for fn, d in zip((figure_one, figure_two, figure_three), data):
            fn(d, out)


if __name__ == '__main__':
    main()
