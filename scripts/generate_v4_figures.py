#!/usr/bin/env python3
"""Generate and audit the three Wave A3 figures at the exported 200 dpi."""
import os

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / 'results/v4_psf_tolerance_crowding'
STYLE = {
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'legend.frameon': False,
    'legend.handlelength': 1.8,
    'axes.axisbelow': True,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'figure.facecolor': 'white',
    'axes.unicode_minus': True,
}
TEAL, GOLD, RED, INK = '#00776d', '#a56a08', '#b53f48', '#263841'
RATE_KEYS = ('v2re_success', 'curve_rms_success', 'false_positive')
RATE_NAMES = (r'$V(2R_e)$ recovery', 'Curve RMSE ≤ 40 km/s', 'Null FPR')
RATE_STYLE = [('o', TEAL, '-'), ('s', GOLD, '-.'), ('^', RED, '--')]
METHODS = ('unmitigated', 'contam_mask', 'fixed_subtract', 'joint_deblend', 'joint_deblend_slope')
CCD = (*METHODS[:3], METHODS[-1], 'dual_gi2_gi1_joint_deblend')
METHOD_STYLE = dict(
    zip(
        (*METHODS, CCD[-1]),
        [
            ('o', '#555b66', '-'),
            ('s', '#3876a5', '--'),
            ('^', '#ad6909', '-.'),
            ('D', '#80588d', ':'),
            ('v', TEAL, '-'),
            ('P', '#984351', '--'),
        ],
    )
)
NAMES = dict(
    zip(
        (*METHODS, CCD[-1]),
        ('Unmitigated', 'Mask', 'Fixed subtraction', 'Joint amplitude', 'Joint + slope', 'GI2 + GI1 joint'),
    )
)
BINS = ('clean', 'moderate', 'heavy')


def read(folder, stem):
    return json.loads((folder / (stem + '.json')).read_text(encoding='utf8'))


def add_axes(fig, x, y, w, h):
    ax = fig.add_axes([x, y, w, h])
    ax.grid(axis='y', color='#dce2e2', linewidth=0.55)
    return ax


def title(fig, x, y, text):
    fig.text(x, y, text, ha='left', va='center', fontsize=11, fontweight='bold', color=INK)


def heading(fig, x, y, text):
    fig.text(x, y, text, ha='left', va='center', fontsize=8, color=INK)


def legend(fig, handles, labels, x, y, cols):
    return fig.legend(
        handles,
        labels,
        loc='center',
        bbox_to_anchor=(x, y),
        ncol=cols,
        columnspacing=1.3,
        handletextpad=0.5,
        borderaxespad=0.0,
    )


def proxy(style):
    marker, color, linestyle = style
    return Line2D([], [], marker=marker, color=color, ls=linestyle, ms=4, lw=1.4)


def rates(ax, x, rows, key, style, *, connect=True):
    marker, color, linestyle = style
    values = [r['rates'][key] for r in rows]
    y = np.array([v['fraction'] if v['n'] else np.nan for v in values]) * 100.0
    ci = np.array([v['wilson95'] or [np.nan, np.nan] for v in values]).T * 100.0
    ax.errorbar(
        x,
        y,
        yerr=np.maximum(0.0, [y - ci[0], ci[1] - y]),
        color=color,
        marker=marker,
        ms=3.6,
        lw=1.35,
        ls=linestyle if connect else 'none',
        elinewidth=0.75,
        capsize=1.8,
        capthick=0.75,
    )


def rate_axis(ax, ylabel='Rate (%)', small=False):
    ax.set(ylim=(-5, 105), yticks=[0, 50, 100] if small else [0, 25, 50, 75, 100], ylabel=ylabel)


def audited_export(fig, out, stem):
    """Audit the visible text actually drawn, including secondary axes, colorbars and legends."""
    boxes = {}
    draw = Text.draw

    def collect(artist, renderer):
        result = draw(artist, renderer)
        if artist.get_visible() and artist.get_text().strip():
            box = artist.get_window_extent(renderer).frozen()
            if box.width > 0 and box.height > 0:
                boxes[id(artist)] = (artist.get_text(), box)
        return result

    with patch.object(Text, 'draw', collect):
        fig.canvas.draw()
    overlaps = [
        (a, b)
        for (a, box_a), (b, box_b) in combinations(boxes.values(), 2)
        if box_a.x0 < box_b.x1 and box_a.x1 > box_b.x0 and box_a.y0 < box_b.y1 and box_a.y1 > box_b.y0
    ]
    clipped = [
        s for s, b in boxes.values() if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height
    ]
    if overlaps or clipped:
        raise ValueError(f'{stem}: overlaps={overlaps}, clipped={clipped}')
    fig.savefig(out / (stem + '.png'), dpi=200)
    print(f'{stem}: {len(boxes)} text boxes; 0 overlaps, 0 clipped')
    plt.close(fig)


def psf_figure(data, out):
    fig = plt.figure(figsize=(15.0, 4.9))
    xs, w = [0.057, 0.385, 0.714], 0.258
    for x, label in zip(
        xs, ('A   Off-axis aberration scale', 'B   Zernike calibration budget', 'C   Calibration-star distance')
    ):
        title(fig, x, 0.947, label)
    ax = add_axes(fig, xs[0], 0.235, w, 0.495)
    rows = data['aberration_scale_sweep']
    f = np.array([r['value'] for r in rows]) * 100
    for key, style in zip(RATE_KEYS, RATE_STYLE):
        rates(ax, f, rows, key, style)
    rate_axis(ax)
    ax.axhline(5, color=INK, lw=0.9, ls=':')
    ax.set(xlim=(-3, 103), xticks=[0, 25, 50, 75, 100], xlabel='Fractional aberration error (%)')
    top = ax.secondary_xaxis('top')
    ticks = [0, 2, 4, 5, 6]
    top.set_xticks(f[ticks], [f"{rows[i]['psf_wavefront_mismatch_metrics']['delta_e_amp']:.2f}" for i in ticks])
    top.set_xlabel(r'PSF ellipticity mismatch $|\Delta e|$')
    handles = [proxy(s) for s in RATE_STYLE]
    legend(fig, handles[:2], RATE_NAMES[:2], xs[0] + w / 2, 0.089, 2)
    legend(
        fig,
        [handles[2], Line2D([], [], color=INK, ls=':', lw=0.9)],
        [RATE_NAMES[2], '5% FPR tolerance'],
        xs[0] + w / 2,
        0.041,
        2,
    )

    upper = add_axes(fig, xs[1], 0.535, w, 0.258)
    lower = add_axes(fig, xs[1], 0.235, w, 0.232)
    rate_axis(upper, 'Null FPR (%)', small=True)
    upper.tick_params(labelbottom=False)
    lower.set(xlabel='Wavefront error (nm RMS OPD)', ylabel=r'Median $|\Delta V(2R_e)|$' + '\n(km/s)')
    upper.axhline(5, color=INK, lw=0.9, ls=':')
    modes = [
        ('Z8', 'ΔZ8 · axial coma', ('o', RED, '-')),
        ('Z7', 'ΔZ7 · cross coma', ('s', '#466da1', '--')),
        ('Z4', 'ΔZ4 · defocus', ('^', TEAL, '-.')),
        ('Z6', 'ΔZ6 · astigmatism', ('D', GOLD, ':')),
    ]
    baseline = next(r for r in data['zernike_mode_budget'] if r['value'] == 0)
    for mode, _, style in modes:
        series = [baseline] + [r for r in data['zernike_mode_budget'] if r['zmode'] == mode and r['value'] > 0]
        nm = [r['value'] for r in series]
        rates(upper, nm, series, 'false_positive', style)
        m, c, ls = style
        lower.plot(nm, [r['median_abs_v2re_error_km_s'] for r in series], marker=m, color=c, ls=ls, ms=4, lw=1.35)
    for a in (upper, lower):
        a.set(xlim=(-3, 103), xticks=[0, 25, 50, 75, 100])
    lower.set_ylim(bottom=0)
    legend(fig, [proxy(s) for _, _, s in modes], [n for _, n, _ in modes], xs[1] + w / 2, 0.066, 2)

    ax = add_axes(fig, xs[2], 0.235, w, 0.495)
    rows = data['calibration_star_offset']
    distance = np.array([r['value'] for r in rows])
    for i in (0, 2):
        rates(ax, distance, rows, RATE_KEYS[i], RATE_STYLE[i])
    rate_axis(ax)
    ax.axhline(5, color=INK, lw=0.9, ls=':')
    ax.set(xlim=(-200, 6400), xticks=[0, 2000, 4000, 6000], xlabel='Calibration-star separation (pixel)')
    top = ax.secondary_xaxis('top', functions=(lambda d: d * 0.074 / 60, lambda a: a * 60 / 0.074))
    top.set(xticks=[0, 2, 4, 6, 7.6], xlabel='Separation (arcmin)')
    # Use consecutive sampled distances from zero. Never extrapolate a tolerance,
    # particularly when even zero false positives has a Wilson upper bound >5%.
    passing = []
    for d, row in zip(distance, rows, strict=True):
        if row['rates']['false_positive']['fraction'] > 0.05:
            break
        passing.append(d)
    if data['quick']:
        note = 'Smoke sample · 2 rotators and 2 controls per setting'
    elif passing:
        note = f'Observed FPR ≤ 5% through {passing[-1]:.0f} pixels (tested grid)'
        ax.axvline(passing[-1], color=INK, lw=0.8, ls=':')
    else:
        note = 'Observed FPR exceeds 5% at the matched point'
    legend(fig, [handles[0], handles[2]], [RATE_NAMES[0], RATE_NAMES[2]], xs[2] + w / 2, 0.09, 2)
    fig.text(xs[2] + w / 2, 0.037, note, ha='center', va='center', fontsize=8)
    audited_export(fig, out, 'fig_v4_1_psf_wavefront_tolerance')


def stamp_row(fig, stamps):
    title(fig, 0.058, 0.957, 'A   Deblending a crowded Hα cutout')
    heading(fig, 0.058, 0.923, 'True neighbor continuum / target line = 0.70   ·   GI1, 600 s')
    keys = ('raw_crowded_e', 'public_neighbor_e', 'deblended_line_e', 'normalized_residual')
    names = ('Crowded data', 'Public neighbor template', 'Deblended Hα data', 'Normalized residual')
    images = [stamps[k] for k in keys]
    lo, hi = min(a.min() for a in images[:3]), max(a.max() for a in images[:3])
    norm = AsinhNorm(linear_width=max(1.0, (hi - lo) / 15), vmin=lo, vmax=hi)
    bound = max(1.0, np.ceil(np.abs(images[-1]).max()))
    for i, (a, label) in enumerate(zip(images, names, strict=True)):
        left = 0.07 + 0.224 * i
        ax = fig.add_axes([left, 0.604, 0.19, 0.242])
        im = ax.imshow(
            a,
            origin='lower',
            interpolation='nearest',
            cmap='RdBu_r' if i == 3 else 'cividis',
            norm=Normalize(-bound, bound) if i == 3 else norm,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, pad=6)
        if i in (1, 3):
            center = 0.384 if i == 1 else 0.84
            cax = fig.add_axes([center - 0.09, 0.568, 0.18, 0.012])
            bar = fig.colorbar(im, cax=cax, orientation='horizontal')
            label = 'Electrons / pixel · shared scale' if i == 1 else 'Residual / noise σ'
            if i == 1:
                ticks = np.linspace(0, hi, 4)
                bar.set_ticks(ticks, labels=[f'{v:.0f}' for v in ticks])
            bar.set_label(label, fontsize=8, labelpad=2)


def crowd_figure(ladder, inter, stamps, out):
    fig = plt.figure(figsize=(15.2, 8.8))
    stamp_row(fig, stamps)
    title(fig, 0.066, 0.459, 'B   Controlled continuum contamination')
    title(fig, 0.566, 0.459, 'C   Unmodeled compact emission line')
    heading(fig, 0.066, 0.434, '25% flux excess and a linear slope error · markers offset for visibility')
    heading(fig, 0.566, 0.434, 'Interloper flux = 0.35 × target Hα flux · 600 s total per strategy')
    upper = add_axes(fig, 0.067, 0.293, 0.398, 0.126)
    lower = add_axes(fig, 0.067, 0.128, 0.398, 0.126)
    rate_axis(upper, r'$V(2R_e)$ recovery (%)', small=True)
    rate_axis(lower, 'Null FPR (%)', small=True)
    upper.tick_params(labelbottom=False)
    lower.set_xlabel('True contaminating continuum / target line (%)')
    for i, method in enumerate(METHODS):
        rows = [r for r in ladder['ladder'] if r['strategy'] == method]
        f = np.array([r['value'] * 100 for r in rows]) + (i - 2) * 0.95
        for a, key in [(upper, 'v2re_success'), (lower, 'false_positive')]:
            rates(a, f, rows, key, METHOD_STYLE[method])
            a.set(xlim=(-5, 155), xticks=[0, 15, 35, 70, 100, 150])
    legend(fig, [proxy(METHOD_STYLE[m]) for m in METHODS], [NAMES[m] for m in METHODS], 0.266, 0.044, 3)
    ax = add_axes(fig, 0.566, 0.153, 0.403, 0.26)
    rows = inter['interloper']
    ticks = np.arange(len(rows))
    for i, (key, style) in enumerate(zip(RATE_KEYS, RATE_STYLE)):
        s = [r['rates'][key] for r in rows]
        y = 100 * np.array([v['fraction'] for v in s])
        ci = 100 * np.array([v['wilson95'] for v in s]).T
        ax.bar(
            ticks + (i - 1) * 0.24,
            y,
            width=0.225,
            color=style[1],
            yerr=np.maximum(0.0, [y - ci[0], ci[1] - y]),
            error_kw=dict(lw=0.8, capsize=2, ecolor=INK),
            hatch=['', '//', '..'][i],
            edgecolor=style[1],
        )
    rate_axis(ax)
    ax.set_xticks(ticks, ['Unmitigated', 'Joint', 'Joint\n+ clip', 'GI2 + GI1\njoint + clip'])
    legend(
        fig,
        [plt.Rectangle((0, 0), 1, 1, facecolor=s[1], hatch=h) for s, h in zip(RATE_STYLE, ['', '//', '..'])],
        RATE_NAMES,
        0.767,
        0.063,
        3,
    )
    n = rows[0]['rates']['false_positive']['n']
    heading(
        fig, 0.566, 0.031, f'{n} rotators and {n} held-out null controls per strategy · Wilson 95% intervals'
    )
    audited_export(fig, out, 'fig_v4_2_crowding_deblending_ladder')


def ccd_figure(data, out):
    fig = plt.figure(figsize=(14.4, 4.8))
    xs, ws = [0.059, 0.389, 0.716], [0.252, 0.245, 0.257]
    for x, label in zip(
        xs, ('A   Measured CCD crowding', 'B   Recovery by crowding', 'C   Overall pipeline performance')
    ):
        title(fig, x, 0.947, label)
    ax = add_axes(fig, xs[0], 0.249, ws[0], 0.544)
    targets = data['targets']
    vals = np.sort([100 * t['f_contam'] for t in targets])
    # Start at zero and preserve jumps for exact zeros.
    ax.step(
        np.r_[0.0, vals],
        np.r_[0.0, 100 * np.arange(1, len(vals) + 1) / len(vals)],
        where='post',
        color=TEAL,
        lw=2.0,
    )
    xmax = max(75.0, vals[-1] * 1.04)
    ax.set_xscale('symlog', linthresh=5, linscale=0.65)
    ticks = [v for v in (0, 5, 15, 35, 100, 300, 1000, 3000, 10000) if v <= xmax]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.set(
        xlim=(0, xmax), ylim=(0, 103), xlabel='True contaminant / target line (%)', ylabel='Cumulative targets (%)'
    )
    for v in (5, 35):
        ax.axvline(v, color=INK, lw=0.85, ls='--')
    counts = [sum(t['crowding_bin'] == b for t in targets) for b in BINS]
    heading(fig, xs[0], 0.855, f"{data['n_bg']} {data['catalog_type']} backgrounds · {len(vals)} injections")
    heading(fig, xs[0], 0.11, 'Clean < 5%   ·   Moderate 5–35%   ·   Heavy ≥ 35%')
    heading(fig, xs[0], 0.055, 'Target counts   ' + '  /  '.join(map(str, counts)))
    grid = np.arange(3)
    btop = add_axes(fig, xs[1], 0.57, ws[1], 0.232)
    bbot = add_axes(fig, xs[1], 0.249, ws[1], 0.232)
    for i, method in enumerate(CCD):
        rows = [data['methods'][method]['by_bin'][b] for b in BINS]
        for a, key in ((btop, 'v2re_success'), (bbot, 'curve_rms_success')):
            rates(a, grid + (i - 2) * 0.10, rows, key, METHOD_STYLE[method], connect=False)
    for a, lab in [(btop, r'$V(2R_e)$ recovery (%)'), (bbot, 'Curve recovery (%)')]:
        rate_axis(a, lab, small=True)
        a.set(xticks=grid, xlim=(-0.45, 2.45))
    btop.tick_params(labelbottom=False)
    bbot.set_xticklabels(['Clean', 'Moderate', 'Heavy'])
    legend(fig, [proxy(METHOD_STYLE[m]) for m in CCD], [NAMES[m] for m in CCD], 0.51, 0.088, 3)
    ctop = add_axes(fig, xs[2], 0.57, ws[2], 0.232)
    cbot = add_axes(fig, xs[2], 0.249, ws[2], 0.232)
    x = np.arange(5)
    rows = [data['methods'][k]['overall'] for k in CCD]
    for i, key in enumerate(RATE_KEYS):
        rates(ctop, x + (i - 1) * 0.15, rows, key, RATE_STYLE[i], connect=False)
    rate_axis(ctop, small=True)
    ctop.tick_params(labelbottom=False)
    cbot.bar(
        x,
        [r['median_abs_v2re_error_km_s'] if r['median_abs_v2re_error_km_s'] is not None else np.nan for r in rows],
        width=0.55,
        color=[METHOD_STYLE[m][1] for m in CCD],
    )
    cbot.set_ylabel(r'Median $|\Delta V(2R_e)|$' + '\n(km/s)')
    for a in (ctop, cbot):
        a.set(xlim=(-0.52, 4.52), xticks=x)
    cbot.set_xticklabels(['None', 'Mask', 'Fixed', 'Joint', 'Pair'])
    legend(fig, [proxy(s) for s in RATE_STYLE], RATE_NAMES, xs[2] + ws[2] / 2, 0.088, 2)
    audited_export(fig, out, 'fig_v4_3_realistic_ccd_crowding_recovery')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT)
    args = parser.parse_args()
    names = ('psf_tolerance_results', 'crowding_ladder_results', 'interloper_results', 'ccd_crowding_mc')
    psf, ladder, inter, ccd = datasets = [read(args.input, n) for n in names]
    if len({(d['quick'], d['seed'], d['product']) for d in datasets}) != 1:
        raise ValueError('Input sections belong to different benchmark runs')
    references = {}
    for d in datasets:
        for g, cal in d['calibration'].items():
            if references.setdefault(g, cal) != cal:
                raise ValueError(f'Mismatched calibration in group {g}')
    out = args.input / 'figures'
    out.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        psf_figure(psf, out)
        with np.load(args.input / 'crowding_showcase.npz') as stamps:
            if int(stamps['seed']) != ladder['seed'] or str(stamps['product']) != ladder['product']:
                raise ValueError('Showcase and crowding ladder use different inputs')
            crowd_figure(ladder, inter, stamps, out)
        ccd_figure(ccd, out)


if __name__ == '__main__':
    main()
