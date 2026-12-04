#!/usr/bin/env python3
"""Publication panels for the Wave C3 matched-null morphology experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from generate_v4_figures import STYLE
from run_v6_morphology_systematics import (
    BULGE,
    DEEP,
    FILES,
    NII,
    OUT,
    PA45,
    RE,
    SPEC,
    WIDE,
    XY,
    Cell,
    ClumpyDiskSpec,
    Sersic,
    clumps_for,
    render_clumpy_emission_line,
    stamp,
)

COLORS = ('#0072B2', '#D55E00', '#00866B', '#8C5285', '#605337', '#323B50')
MARKERS = ('o', 's', '^', 'D', 'v', 'P')
NAMES = (
    'fig_v6_1_clumpy_disks_parity_cancellation',
    'fig_v6_2_bulge_disk_and_balmer_absorption',
    'fig_v6_3_nii_ratio_and_metallicity_gradients',
)
CLUMP_LABELS = ('Deep GI1', 'Deep GI2+GI1', 'Deep pair + clip', 'Deep orthogonal', 'Wide GI1', 'Wide GI2+GI1')
BULGE_LABELS = ('Naive single Sérsic', 'Single + free gas size', 'Bulge + disk')
NII_LABELS = ('GI1 fixed', 'GI1 free', 'GI2+GI1 fixed', 'GI2+GI1 free')
VERR = r'$\Delta V(2R_{\rm e})$ (km/s)'
RT_RATIO = r'$R_{\rm t}/R_{\rm t,true}$'
GRAD = r'Gradient (dex per $R_{\rm e}$)'


def subset(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def family(figure, title):
    figure.suptitle(title, fontsize=17, weight='bold')
    panels = figure.subfigures(2, 2, wspace=0.04, hspace=0.06).ravel()
    return panels


def panel(sf, label, title):
    sf.suptitle(f'({label})  {title}', fontsize=12, weight='bold', x=0.04, ha='left')


def legend(sf, names, columns=3, styles=None):
    if styles is None:
        styles = [(i, '-') for i in range(len(names))]
    handles = [
        Line2D([], [], color=COLORS[i], marker=MARKERS[i], lw=1.4, ms=4, label=n, ls=line)
        for n, (i, line) in zip(names, styles, strict=True)
    ]
    sf.legend(handles=handles, loc='outside lower center', ncols=columns, fontsize=8, columnspacing=1.1)


def ordinate(ax, ylabel, ref=None):
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.18)
    if ref is not None:
        ax.axhline(ref, color='.44', lw=0.8, linestyle='--', zorder=0)


def percent(ax, ylabel, nominal=False):
    ordinate(ax, ylabel, 5.0 if nominal else None)
    ax.set(ylim=(-5, 105), yticks=[0, 25, 50, 75, 100])


def values(rows, metric, stat='median'):
    return np.array([r['measures'][metric][stat] for r in rows], dtype=float)


def series(ax, rows, xkey, metric, i, *, rate=False, band=False, offset=0, ls='-', scale=1.0, subtract=None):
    rows = sorted(rows, key=lambda r: r[xkey])
    x = np.array([r[xkey] for r in rows]) + offset
    kw = dict(color=COLORS[i], marker=MARKERS[i], ms=4, lw=1.3, ls=ls)
    if rate:
        p = np.array([r['rates'][metric]['fraction'] for r in rows]) * 100
        lo, hi = np.array([r['rates'][metric]['wilson95'] for r in rows]).T * 100
        ax.errorbar(x, p, yerr=np.maximum(0, [p - lo, hi - p]), capsize=2, elinewidth=0.75, **kw)
    else:
        shift = np.array([r[subtract] for r in rows]) if subtract else 0.0
        y = values(rows, metric) * scale - shift
        ax.plot(x, y, **kw)
        if band:
            ax.fill_between(
                x,
                values(rows, metric, 'q25') * scale - shift,
                values(rows, metric, 'q75') * scale - shift,
                color=COLORS[i],
                alpha=0.13,
                lw=0,
            )


def parity_demo(sf):
    panel(sf, 'a', 'Spatial shear under dispersion reversal')
    axes = sf.subplots(1, 2, sharex=True, sharey=True)
    c = Cell('1B-i', DEEP[0], fraction=0.30)
    disk = Sersic(RE, 1.0, 0.5, 90.0)
    shape = ClumpyDiskSpec(disk, clumps_for(c, 0))
    stamps = []
    for side in ('right', 'left'):
        kw = stamp(side, 90)

        def image(spec):
            return (
                render_clumpy_emission_line(
                    spec,
                    complex_name='Halpha',
                    redshift=0.2,
                    primary_flux_erg_cm2_s=SPEC.flux,
                    radial_order=40,
                    azimuthal_order=80,
                    **kw,
                )
                * 8
            )

        residual = image(shape) - image(ClumpyDiskSpec(disk))
        dx, dy, _ = kw['order'].geometry.offsets(6562.80 * 1.2)
        origin = np.array(XY) + [dx, dy] - kw['origin_xy']
        jac = kw['field_distortion'].jacobian_and_shear(*XY)['jacobian']
        stamps.append((residual, origin, jac, np.sign(kw['order'].geometry.dlambda_dp)))
    vmax = max(abs(s[0]).max() for s in stamps)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    for ax, (res, (x, y), jac, sgn), g in zip(axes, stamps, ('GI1', 'GI2')):
        im = ax.imshow(
            res,
            origin='lower',
            cmap='RdBu_r',
            norm=norm,
            interpolation='nearest',
            extent=(-x - 0.5, res.shape[1] - x - 0.5, -y - 0.5, res.shape[0] - y - 0.5),
        )
        for clump in shape.clumps:
            xc, yc = jac @ shape.clump_sky_offset(clump)
            ax.plot(xc, yc, 'o', mfc='none', mec='.15', mew=0.8, ms=7)
        ax.plot(0, 0, '+', ms=6, color='black')
        ax.annotate(
            '', xy=(sgn * 7, 11), xytext=(-sgn * 7, 11), arrowprops=dict(arrowstyle='-|>', color='.15')
        )
        ax.set(xlim=(-14, 14), ylim=(-14, 14), xlabel='Detector Δx (pix)')
        ax.text(0, 12.3, g + '   increasing λ', ha='center', va='center', fontsize=9)
    axes[0].set_ylabel('Detector Δy (pix)')
    sf.colorbar(
        im,
        ax=axes,
        orientation='horizontal',
        shrink=0.76,
        aspect=40,
        pad=0.07,
        label='Clumpy − smooth Hα (electrons/pixel, 1200 s)',
    )
    sf.supxlabel(
        'Circles mark clump centers. Static xy shear keeps its sign\nwhile the Doppler displacement reverses.',
        fontsize=8,
    )


def fig1(data):
    fig = plt.figure(figsize=(13.6, 10.2), layout='constrained')
    a, b, c, d = family(fig, 'Clumpy H II disks and rotation-curve recovery')
    parity_demo(a)
    rows = data['cells']
    for sf, tag, title, vm, metric in (
        (b, 'b', 'False detections in nonrotating disks', 0, 'fpr'),
        (c, 'c', 'Rotation-curve recovery', 200, 'curve_rms_success'),
    ):
        panel(sf, tag, title)
        ax = sf.subplots()
        for i, s in enumerate(DEEP + WIDE):
            series(
                ax,
                subset(rows, section='1A', vmax=vm, strategy=s),
                'fraction',
                metric,
                i,
                rate=True,
                offset=(i - 2.5) * 0.0028,
                ls='--' if i >= 4 else '-',
            )
        percent(ax, 'False positive rate (%)' if vm == 0 else 'Curve recovery (%)', not vm)
        ax.set(xlabel='Clump fraction of Hα flux', xticks=[0, 0.1, 0.2, 0.3, 0.4])
        legend(sf, CLUMP_LABELS, styles=[(i, '--' if i >= 4 else '-') for i in range(6)])
        if vm:
            vals = []
            for strategy in DEEP[:2]:
                sample = [
                    abs(r['v2re_error_km_s'])
                    for r in data['trials']
                    if r['section'] == '1A'
                    and r['strategy'] == strategy
                    and r['vmax'] == 200
                    and r['fraction'] >= 0.3
                    and r['numerical_ok']
                ]
                vals.append(np.median(sample) if sample else np.nan)
            ax.set_title(
                'At f = 0.30–0.40, median |ΔV|: ' + f'{vals[0]:.0f} (GI1), {vals[1]:.0f} (pair) km/s',
                fontsize=9,
            )
    panel(d, 'd', 'Geometry and clump velocity stress tests')
    ax = d.subplots()
    groups = [('1B-i', s, 0.0, l) for s, l in zip(DEEP, ('GI1', 'Pair', 'Clip', 'Ortho'))]
    groups += [('1B-ii', s, 0.0, l) for s, l in zip(PA45, ('GI1', 'Pair', 'Ortho'))]
    groups += [('1B-iii', s, v, l) for v in (0.0, 30.0, 60.0) for s, l in zip(DEEP[:2], ('GI1', 'Pair'))]
    positions = np.arange(len(groups), dtype=float)
    positions[4:] += 0.6
    positions[7:] += 0.6
    for j, (metric, vm, label) in enumerate(
        (('fpr', 0, 'Null FPR'), ('curve_rms_success', 200, 'Curve recovery'))
    ):
        records = [
            subset(rows, section=t, strategy=s, turbulence=v, vmax=vm)[0]['rates'][metric]
            for t, s, v, l in groups
        ]
        y = np.array([r['fraction'] for r in records]) * 100
        lo, hi = np.array([r['wilson95'] for r in records]).T * 100
        ax.bar(
            positions + (j - 0.5) * 0.4,
            y,
            width=0.38,
            color=COLORS[j],
            label=label,
            yerr=np.maximum(0, [y - lo, hi - y]),
            error_kw=dict(lw=0.7, capsize=1.2),
        )
    percent(ax, 'Fraction (%)')
    ax.set_xticks(positions, [g[-1] for g in groups], rotation=55, ha='right')
    ax.set_xlim(-0.7, positions[-1] + 0.7)
    tax = ax.secondary_xaxis('top')
    tax.set_xticks(
        [positions[:4].mean(), positions[4:7].mean(), *positions[7:].reshape(-1, 2).mean(axis=1)],
        ['Diagonal shear', 'PA 45°', '0', '30', '60'],
    )
    tax.tick_params(length=0, labelsize=8)
    ax.set_xlabel('Pair = GI2+GI1   ·   Rightmost groups: clump velocity scatter (km/s)', fontsize=8)
    d.legend(*ax.get_legend_handles_labels(), loc='outside lower center', ncols=2)
    return fig


def stacked(sf, n):
    axes = np.atleast_1d(sf.subplots(n, 1, sharex=True))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    return axes


def fig2(data):
    fig = plt.figure(figsize=(13.6, 10.2), layout='constrained')
    a, b, c, d = family(fig, 'Bulge light, stellar absorption and disk kinematics')
    rows = data['cells']
    panel(a, 'a', 'Recovery across bulge fraction')
    panel(b, 'b', 'Bias on the physical disk radii')
    aa = stacked(a, 2)
    bb = stacked(b, 2)
    for i, s in enumerate(BULGE):
        rot = subset(rows, section='2A', strategy=s, vmax=200)
        null = subset(rows, section='2A', strategy=s, vmax=0)
        series(aa[0], rot, 'bt', 'curve_rms_success', i, rate=True, offset=(i - 1) * 0.005)
        series(aa[1], null, 'bt', 'fpr', i, rate=True, offset=(i - 1) * 0.005)
        series(bb[0], rot, 'bt', 'v2re_error_km_s', i, band=True)
        series(bb[1], rot, 'bt', 'rt_over_rt_true', i)
    percent(aa[0], 'Curve recovery (%)')
    percent(aa[1], 'Null FPR (%)', True)
    ordinate(bb[0], VERR, 0)
    bb[0].set_title('Lines show medians; shading spans the interquartile range', fontsize=8)
    ordinate(bb[1], RT_RATIO, 1)
    aa[-1].set_xlabel('Bulge-to-total continuum fraction')
    bb[-1].set_xlabel('Bulge-to-total continuum fraction')
    top = aa[0].secondary_xaxis('top')
    top.set_xticks(
        [r['bt'] for r in rot], [f"{r['re_eff_over_re_disk']:.2f} / {r['n_eff']:.2f}" for r in rot]
    )
    top.set_xlabel(r'Effective profile: $R_{\rm e,eff}/R_{\rm e,disk}$  /  $n_{\rm eff}$', fontsize=8)
    top.tick_params(labelsize=8)
    for axes in (aa, bb):
        axes[-1].set_xticks([0, 0.15, 0.3, 0.45, 0.6])
    legend(a, BULGE_LABELS)
    legend(b, BULGE_LABELS)
    panel(c, 'c', 'Curve recovery with unmodeled absorption')
    ax = c.subplots()
    ems = (25.0, 45.0, 80.0)
    ab = (0.0, 2.0, 4.0, 6.0)
    grid = [[subset(rows, section='2B', vmax=200, ew=e, absorption=h)[0] for h in ab] for e in ems]
    p = np.array([[r['rates']['curve_rms_success']['fraction'] for r in row] for row in grid]) * 100
    im = ax.imshow(p, cmap='cividis', origin='lower', vmin=0, vmax=100, aspect='auto')
    for i, row in enumerate(grid):
        for j, r in enumerate(row):
            dv = r['measures']['v2re_error_km_s']['median']
            ax.text(
                j,
                i,
                f'{p[i,j]:.0f}%\n{dv:+.0f} km/s' if dv is not None else f'{p[i,j]:.0f}%\n—',
                ha='center',
                va='center',
                color='white' if p[i, j] < 53 else '#131516',
            )
    ax.set(
        xticks=range(4),
        xticklabels=[0, 2, 4, 6],
        yticks=range(3),
        yticklabels=[25, 45, 80],
        xlabel='Rest-frame absorption EW (Å)',
        ylabel='Rest-frame emission EW (Å)',
        title='B/T = 0.30   ·   Cells show recovery and median ΔV(2Rₑ)',
    )
    c.colorbar(im, ax=ax, label='Curve recovery (%)', shrink=0.85)
    panel(d, 'd', 'Recovered flux and rotation parameters')
    axes = stacked(d, 3)
    for ax, metric, label, ref in zip(
        axes,
        ('line_amplitude', 'rt_over_rt_true', 'v2re_error_km_s'),
        ('Hα flux fraction', RT_RATIO, VERR),
        (1, 1, 0),
    ):
        for i, e in enumerate(ems):
            series(ax, subset(rows, section='2B', vmax=200, ew=e), 'absorption', metric, i)
        ordinate(ax, label, ref)
    axes[-1].set(xlabel='Rest-frame absorption EW (Å)', xticks=ab)
    legend(d, [f'Emission EW {e:.0f} Å' for e in ems])
    return fig


def fig3(data):
    fig = plt.figure(figsize=(13.6, 10.2), layout='constrained')
    a, b, c, d = family(fig, '[N II]/Hα blending and radial line-ratio gradients')
    rows = data['cells']
    panel(a, 'a', 'Global ratio mismatch and velocity bias')
    aa = stacked(a, 2)
    for i, s in enumerate(NII):
        rot = subset(rows, section='3A', strategy=s, vmax=200)
        for ax, metric in zip(aa, ('v2re_error_km_s', 'v_sys_km_s')):
            series(ax, rot, 'ratio', metric, i, ls='--' if i % 2 == 0 else '-')
    ordinate(aa[0], VERR, 0)
    ordinate(aa[1], r'$\Delta v_{\rm sys}$ (km/s)', 0)
    aa[-1].set_xlabel('True total [N II]/Hα')
    legend(a, NII_LABELS, 4, [(i, '--' if i % 2 == 0 else '-') for i in range(4)])
    panel(b, 'b', 'Global doublet-to-Hα ratio recovery')
    ax = b.subplots()
    ax.plot([0, 1], [0, 1], color='.4', lw=1, linestyle='--')
    rms = []
    for i, s in enumerate(NII[1::2]):
        rot = subset(rows, section='3A', strategy=s, vmax=200)
        series(ax, rot, 'ratio', 'nii_to_ha_fit', 2 * i + 1, band=True)
        trial = subset(data['trials'], section='3A', strategy=s, vmax=200, numerical_ok=True)
        rms.append(np.sqrt(np.mean([(r['nii_to_ha_fit'] - r['ratio']) ** 2 for r in trial])))
    ax.set(
        xlabel='True total [N II]/Hα',
        ylabel='Recovered total [N II]/Hα',
        title=f'Per-realization RMS error: GI1 {rms[0]:.3f}  ·  GI2+GI1 {rms[1]:.3f}',
    )
    ax.grid(alpha=0.18)
    legend(b, ('GI1 free · median and IQR', 'GI2+GI1 free · median and IQR'), 2, [(1, '-'), (3, '-')])
    panel(c, 'c', 'Detection and recovery across gradients')
    panel(d, 'd', 'Bias from line-emitting size differences')
    cc = stacked(c, 2)
    dd = stacked(d, 3)
    strategies = (NII[0], NII[2], NII[3], NII[0] + '_pa45', NII[3] + '_pa45')
    styles = [(0, '-'), (2, '-'), (3, '-'), (4, '--'), (5, '--')]
    for i, s in enumerate(strategies):
        rot = subset(rows, section='3B', strategy=s, vmax=200)
        null = subset(rows, section='3B', strategy=s, vmax=0)
        color, ls = styles[i]
        for ax, rr, metric in zip(cc, (null, rot), ('fpr', 'curve_rms_success')):
            series(ax, rr, 'gradient', metric, color, rate=True, ls=ls, offset=(i - 2) * 0.003)
        for ax, metric in zip(dd, ('v2re_error_km_s', 'delta_sigma_v_km_s', 'nii_to_ha_fit')):
            series(
                ax,
                rot,
                'gradient',
                metric,
                color,
                ls=ls,
                subtract='integrated_nii_to_ha' if metric == 'nii_to_ha_fit' else None,
            )
    for ax, label in zip(dd, (VERR, r'$\Delta\sigma_v$ (km/s)', 'Fit − integrated ratio')):
        ordinate(ax, label, 0)
    for ax, label, nom in zip(cc, ('Null FPR (%)', 'Curve recovery (%)'), (True, False)):
        percent(ax, label, nom)
    ticks = [r['gradient'] for r in rot]
    top = dd[0].secondary_xaxis('top')
    top.set_xticks(ticks, [f"{r['nii_re_over_ha_re']:.2f}" for r in rot])
    top.set_xlabel(r'$R_{\rm e,[N\,II]}/R_{\rm e,H\alpha}$', fontsize=8)
    for axes in (cc, dd):
        axes[-1].set(xlabel=GRAD, xticks=ticks)
    labs = ('GI1 fixed 90°', 'Pair fixed 90°', 'Pair free 90°', 'GI1 fixed 45°', 'Pair free 45°')
    legend(c, labs, styles=styles)
    legend(d, labs, styles=styles)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir', type=Path, default=OUT, help='Read tables and write figures in this directory.'
    )
    args = parser.parse_args()
    with plt.rc_context(dict(STYLE, **{'figure.dpi': 100, 'savefig.dpi': 300, 'axes.titlepad': 6})):
        for exp, make, name in zip(FILES, (fig1, fig2, fig3), NAMES):
            data = json.loads((args.output_dir / (FILES[exp] + '.json')).read_text())
            fig = make(data)
            meta = data['metadata']
            fig.supxlabel(
                f"GI, chip 1   ·   z = 0.20   ·   {meta['n_real']} realizations per cell   ·   "
                f"{meta['n_null']} matched nulls per threshold   ·   Rate bars: Wilson 95% CI",
                fontsize=9,
                color='#383838',
            )
            dest = args.output_dir / (name + '.png')
            fig.savefig(dest, dpi=300, facecolor='white')
            plt.close(fig)
            print(dest, flush=True)


if __name__ == '__main__':
    main()
