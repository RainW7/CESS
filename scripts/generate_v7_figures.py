#!/usr/bin/env python3
"""Plot the saved Wave D3 measurements and audit text at the final PNG resolution."""
import os

for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.text import Text
import numpy as np
from PIL import Image

from generate_v4_figures import STYLE

OUT = Path(__file__).resolve().parents[1] / 'results/v7_ccd_extraction_snr'
BANDS = ('GU', 'GV', 'GI')
COLORS = ('#0072B2', '#009E73', '#D55E00')
SHAPES = ('o', 's', '^')
BLUE, GREEN, ORANGE = COLORS
GRAY, PURPLE = '#4C5056', '#AA528A'
NAMES = (
    'fig_v7_1_full_ccd_12chip_and_scaling',
    'fig_v7_2_2d_vs_cess1d_0th_1st_snr',
    'fig_v7_3_horne_optimal_and_crowded_extraction',
)
METHODS = ('raw_boxcar', 'dq_boxcar', 'decontam_boxcar', 'decontam_horne_optimal')


def canvas(title):
    fig = plt.figure(figsize=(14, 10.5), dpi=300, constrained_layout=True)
    fig.suptitle(title, fontsize=17, weight='bold')
    return fig, fig.subfigures(2, 2, wspace=0.045, hspace=0.055).ravel()


def panel(sf, title):
    sf.suptitle(title, fontsize=12, x=0.04, ha='left', weight='bold')


def legend(sf, handles, ncol):
    sf.legend(handles=handles, loc='outside lower center', ncols=ncol, columnspacing=1.15, fontsize=8.5)


def line(label, color, ls='-', marker=None):
    return Line2D([], [], label=label, color=color, ls=ls, marker=marker, ms=5)


def band_handles():
    return [line(b, c, '', m) for b, c, m in zip(BANDS, COLORS, SHAPES)]


def export(fig, dest):
    # Collect only the text drawn to the final raster, after the layout engine finishes.
    fig.canvas.draw()
    fig.set_layout_engine('none')
    boxes = {}
    draw = Text.draw

    def collect(artist, renderer):
        result = draw(artist, renderer)
        if artist.get_visible() and artist.get_text().strip():
            b = artist.get_window_extent(renderer).frozen()
            if b.width and b.height:
                boxes[id(artist)] = (artist.get_text(), b)
        return result

    with patch.object(Text, 'draw', collect):
        fig.savefig(dest, dpi=300)
    collisions = [(a, b) for (a, ba), (b, bb) in combinations(boxes.values(), 2) if ba.overlaps(bb)]
    outside = [
        a for a, b in boxes.values() if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height
    ]
    plt.close(fig)
    if collisions or outside:
        raise ValueError(f'{dest.name}: overlaps={collisions}, clipped={outside}')
    with Image.open(dest) as im:
        im.load()
        dpi = im.info['dpi']
        if im.size != (4200, 3150) or not np.allclose(dpi, 300, atol=0.01):
            raise ValueError(f'Unexpected PNG geometry: {im.size}, {dpi}')
    return dict(
        file=dest.name,
        width=4200,
        height=3150,
        dpi=dpi,
        visible_text=len(boxes),
        overlaps=len(collisions),
        clipped=len(outside),
    )


def detector_image(ax, image, origin, step, sf, label, equal=True):
    ny, nx = image.shape
    x, y = origin
    lo, hi = np.percentile(image, [1, 99.85])
    norm = AsinhNorm(linear_width=max(1.0, np.std(image[image < hi]) * 0.5), vmin=lo, vmax=hi)
    plotted = ax.imshow(
        image,
        cmap='gray',
        origin='lower',
        norm=norm,
        aspect='equal' if equal else 'auto',
        extent=(x - 0.5, x + step * nx - 0.5, y - 0.5, y + step * ny - 0.5),
        interpolation='nearest',
    )
    cb = sf.colorbar(plotted, ax=ax, shrink=0.85, pad=0.02, extend='both')
    ticks = [v for v in (-100, -20, -5, 0, 5, 20, 100, 500) if lo < v < hi]
    cb.set_ticks(ticks, labels=[str(v) for v in ticks])
    cb.set_label(label)
    ax.set(xlabel='Detector x (pixel)', ylabel='Detector y (pixel)')


def ccd(data, npz):
    fig, (a, b, c, d) = canvas('Multi-order imaging across the CSST spectroscopic focal plane')
    full = data['full_ccd']
    ny, nx = full['shape_yx']
    sx = full['split_x']
    panel(a, f'(a)  GI-1  ·  {nx:,} × {ny:,} pixels')
    ax = a.subplots()
    detector_image(ax, npz['full_binned_sci'], full['origin_xy'], 8, a, '8 × 8 mean SCI − BKG (e⁻/pixel)', ny > 2000)
    ax.axvline(sx, color='cyan', ls='--', lw=0.8)
    for x, text in [(sx - 2300, '+x (GI2)'), (sx + 2300, '−x (GI1)')]:
        ax.annotate(
            text,
            xy=(sx + np.sign(x - sx) * 250, 0.91),
            xytext=(x, 0.91),
            xycoords=('data', 'axes fraction'),
            textcoords=('data', 'axes fraction'),
            ha='center',
            va='center',
            color='white',
            bbox=dict(facecolor='.15', alpha=0.8, edgecolor='none', pad=2),
            arrowprops=dict(arrowstyle='-|>', color='cyan'),
        )
    panel(b, '(b)  Split-grating boundary and order footprints')
    top, bot = b.subplots(2, 1, gridspec_kw=dict(height_ratios=(1.9, 1)))
    im = npz['seam_zoom_sci']
    x, y = npz['seam_zoom_origin_xy']
    detector_image(top, im, (x, y), 1, b, 'SCI − BKG (e⁻/pixel)')
    top.set_xlabel('')
    top.axvline(sx, color='cyan', ls='--', lw=0.7)
    dq = npz['seam_zoom_dq']
    # The contours expose faint simulated traces while preserving the native noisy pixels.
    model = npz['full_binned_source']
    ox, oy = full['origin_xy']
    xc = ox + 3.5 + 8*np.arange(model.shape[1])
    yc = oy + 3.5 + 8*np.arange(model.shape[0])
    ix = (xc >= x) & (xc < x+im.shape[1])
    iy = (yc >= y) & (yc < y+im.shape[0])
    top.contour(xc[ix], yc[iy], model[np.ix_(iy, ix)], levels=[2.], colors=['#F0C65A'],
                linewidths=.65, alpha=.9)
    direct = next(r['source_xy'] for r in data['full_sources'] if r['source_id']==data['seam_source'])
    top.annotate('Direct position', xy=direct, xytext=(24, -25), textcoords='offset points',
                 color='white', fontsize=8, bbox=dict(facecolor='.16', edgecolor='none', pad=2),
                 arrowprops=dict(arrowstyle='->', color='white', lw=.7))
    yy, xx = np.where(dq & 4)
    top.scatter(x + xx, y + yy, s=4, c='#FF7777', lw=0, alpha=.8)
    yy, xx = np.where(dq & 2)
    top.scatter(x + xx, y + yy, s=1.2, c='#56B4E9', lw=0, alpha=0.48)
    for col in np.where((dq & 8).any(axis=0))[0]:
        top.axvline(x + col, color='#FF7777', lw=0.55)
    for i, (flux, color) in enumerate(zip(npz['seam_order_profiles_e'], (GRAY, BLUE, ORANGE, GREEN))):
        bot.plot(np.where(flux > 0, flux, np.nan), color=color, lw=1)
    bot.axvspan(x, x + im.shape[1], color='.85', alpha=0.45)
    bot.set(
        yscale='log', xlabel='Detector x (pixel)  ·  shaded interval is the crop', ylabel='Target e⁻/column'
    )
    bot.set_ylim(bottom=1)
    legend(
        b,
        [line(f'{i:+d}' if i else '0', color) for i, color in enumerate((GRAY, BLUE, ORANGE, GREEN))]
        + [line('CR', '#56B4E9', '', '.'), line('Bad pixel/column', '#CC6677', '', '.'),
           line('Source model · 2 e⁻/pixel', '#BE942B')],
        4,
    )
    panel(c, '(c)  Spectroscopic chips and median +1 contamination')
    ax = c.subplots()
    for ch in data['chips']:
        x, y, w, h = (ch[k] for k in ('x_cen_mm', 'y_cen_mm', 'width_mm', 'height_mm'))
        color = COLORS[BANDS.index(ch['band'])]
        ax.add_patch(
            Rectangle(
                (x - w / 2, y - h / 2),
                w,
                h,
                angle=ch['rotate_angle_deg'],
                rotation_point='center',
                facecolor=matplotlib.colors.to_rgba(color, 0.18),
                edgecolor=color,
                lw=1.2,
            )
        )
        frac = ch['median_order1_contam_fraction']
        val = '—' if frac is None else f'{100*frac:.1f}%'
        ax.text(x, y, f"{ch['chip_name']} (C{ch['chip_id']})\n{val}", ha='center', va='center', fontsize=8.5)
    height, width = data['chips'][0]['shape_yx']
    n_dense = sum(ch['dense_fallback'] for ch in data['chips'])
    ax.text(0, 0, f'{width} × {height} pixel windows\nDense placements on {n_dense}/{len(data["chips"])} chips',
            ha='center', va='center', fontsize=8.5, color=GRAY)
    ax.autoscale_view()
    ax.set(aspect='equal', xlabel='Focal-plane x (mm)', ylabel='Focal-plane y (mm)')
    panel(d, '(d)  Strong scaling on a fixed GI strip')
    ax = d.subplots()
    right = ax.twinx()
    rows = data['scaling']
    n = [r['n_workers'] for r in rows]
    ax.bar(n, [r['render_seconds'] for r in rows], color='#B6D8EB', edgecolor=BLUE, width=0.55)
    right.plot(n, [r['speedup'] for r in rows], color=ORANGE, marker='o')
    right.plot(n, n, '--', color=GRAY)
    ax.set(xticks=n, xlabel='Worker processes', ylabel='Render time (s)')
    right.set(ylabel='Speedup relative to serial', ylim=(0, max(n) * 1.12))
    ax.set_ylim(0, max(r['render_seconds'] for r in rows) * 1.28)
    err = max(r['max_abs_diff_vs_serial'] for r in rows)
    ax.text(
        0.5,
        0.96,
        f"{data['scaling_sources']} sources  ·  max |Δsource| = {err:g} e⁻  ·  "
        f"{full['n_input_sources']}-source image in {full['render_seconds']:.2f} s",
        fontsize=9,
        ha='center',
        va='top',
        transform=ax.transAxes,
    )
    legend(
        d,
        [
            Patch(facecolor='#B6D8EB', label='Wall time'),
            line('Speedup', ORANGE, '-', 'o'),
            line('Ideal', GRAY, '--'),
        ],
        3,
    )
    return fig


def vals(rows, key):
    return np.asarray([r[key] for r in rows], float)


def comparisons(data):
    fig, (a, b, c, d) = canvas('Extracted spectra and integrated photometry against CESS 1D')
    panel(a, f"(a)  Extended GI source  ·  row {data['showcase_row']}  ·  CESS v0.9 optics")
    ax, sub = a.subplots(2, 1, sharex=True)
    s = data['showcase']['cess_v09']
    w = np.asarray(s['wave_A'])
    for top, low, color, ls in [
        ('box_fnu_ujy', 'box_expected_snr', ORANGE, '-'),
        ('opt_fnu_ujy', 'opt_expected_snr', BLUE, '-'),
        ('ref_fnu_ujy', 'ref_unresampled_snr', GRAY, '--'),
    ]:
        for ar, k in [(ax, top), (sub, low)]:
            ar.plot(w, np.where(s['common_mask'], np.asarray(s[k], float), np.nan), color=color, ls=ls, lw=1)
    ax.set_ylabel('Flux density (μJy)')
    sub.set(xlabel='Observed wavelength (Å)', ylabel='Expected S/N per bin')
    legend(a, [line('CESS 1D', GRAY, '--'), line('Boxcar', ORANGE), line('Horne', BLUE)], 3)
    panel(b, '(b)  First-order S/N parity  ·  CESS v0.9 optics')
    ax = b.subplots()
    rows = data['rows']
    labels = ['Band    Boxcar    Horne']
    for band, color, marker in zip(BANDS, COLORS, SHAPES):
        group = [r for r in rows if r['band'] == band and r['preset'] == 'cess_v09']
        ref = vals(group, 'snr1_cess1d_unresampled_expected_mean')
        ratios = []
        for name in ('boxcar', 'optimal'):
            y = vals(group, f'snr1_{name}_expected_mean')
            ax.scatter(
                ref,
                y,
                marker=marker,
                s=19,
                linewidth=0.8,
                facecolor=color if name == 'optimal' else 'none',
                edgecolor=color,
                alpha=0.8,
            )
            ratios.append(np.median(y / ref))
        labels.append(f'{band}      {ratios[0]:.2f}      {ratios[1]:.2f}')
    ax.set(
        xscale='log',
        yscale='log',
        xlabel='CESS 1D expected S/N (WCE variance removed)',
        ylabel='2D extraction expected S/N',
    )
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], '--', lw=0.9, color=GRAY, zorder=0)
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ax.text(
        0.035,
        0.965,
        'Median 2D / CESS 1D\n' + '\n'.join(labels),
        transform=ax.transAxes,
        va='top',
        fontsize=8.5,
        bbox=dict(boxstyle='round,pad=.4', fc='white', ec='.8'),
    )
    legend(
        b,
        band_handles()
        + [
            Line2D([], [], ls='', marker='o', mfc='none', color=GRAY, label='Boxcar'),
            line('Horne', GRAY, '', 'o'),
        ],
        5,
    )
    panel(c, '(c)  Zero-order photometry  ·  MSC v3 and CESS 1D')
    ax = c.subplots()
    methods = [
        ('snr0_cess1d_expected', 'x', 'CESS 1D · 15 $R_{e,circ}$'),
        ('snr0_kron_expected', 'o', '2.5 $R_{e,maj}$'),
        ('snr0_optimal_expected', '^', 'Matched filter'),
    ]
    for band, color in zip(BANDS, COLORS):
        group = [r for r in rows if r['band'] == band and r['preset'] == 'csst_msc_v3']
        for key, marker, _ in methods:
            style = dict(color=color) if marker != 'o' else dict(facecolors='none', edgecolors=color)
            ax.scatter(
                vals(group, 'mag_band'), vals(group, key), marker=marker, s=16, lw=0.8, alpha=0.7, **style
            )
    ax.axhline(5, ls=':', lw=1, color=GRAY)
    ax.set(
        yscale='log',
        xlabel='Catalog AB magnitude (g for GU, r for GV, z for GI)',
        ylabel='Integrated expected S/N',
    )
    legend(
        c,
        [
            line(label, GRAY, '', m)
            if m != 'o'
            else Line2D([], [], marker='o', mfc='none', color=GRAY, ls='', label=label)
            for _, m, label in methods
        ]
        + [line('S/N = 5', GRAY, ':')],
        4,
    )
    panel(d, '(d)  Paired change in expected S/N  ·  median and IQR')
    ax = d.subplots()
    keys = [
        'snr1_optimal_expected_mean',
        'snr1_boxcar_expected_mean',
        'snr0_kron_expected',
        'snr0_optimal_expected',
    ]
    for j, (band, color, marker) in enumerate(zip(BANDS, COLORS, SHAPES)):
        group = {r['metric']: r for r in data['upgrade'] if r['band'] == band}
        for i, k in enumerate(keys):
            r = group[k]
            ax.errorbar(
                i + (j - 1) * 0.16,
                r['median'],
                yerr=[[r['median'] - r['q25']], [r['q75'] - r['median']]],
                fmt=marker,
                color=color,
                capsize=4,
                lw=1.4,
            )
    ax.axhline(1, color=GRAY, ls='--', lw=1)
    ax.set(
        xticks=range(4),
        xticklabels=['+1 Horne', '+1 boxcar', '0 Kron-like', '0 optimal'],
        ylabel='S/N ratio (MSC v3 / CESS v0.9)',
        xlim=(-0.5, 3.5),
    )
    legend(d, band_handles(), 3)
    return fig


def crowding(data, crowded):
    fig, (a, b, c, d) = canvas('Spatial weighting, source overlap and detector defects')
    rows = [r for r in data['rows'] if r['preset'] == 'csst_msc_v3']
    panel(a, '(a)  First-order gain versus galaxy size')
    ax = a.subplots()
    edges = np.quantile([r['re_arcsec'] for r in rows], np.linspace(0, 1, 5))
    for band, color, marker in zip(BANDS, COLORS, SHAPES):
        group = [r for r in rows if r['band'] == band]
        x, y = vals(group, 're_arcsec'), vals(group, 'snr1_optimal_over_boxcar_expected')
        ax.scatter(x, y, marker=marker, color=color, s=18, alpha=0.5, linewidth=0)
        bins = np.digitize(x, edges[1:-1])
        points = [(np.median(x[bins == i]), np.median(y[bins == i])) for i in np.unique(bins)]
        ax.plot(*np.array(points).T, color=color, marker=marker, lw=1.5, ms=4)
    ax.set(xlabel='Semimajor effective radius (arcsec)', ylabel='Expected S/N ratio (Horne / boxcar)')
    legend(a, band_handles() + [line('Size-quartile medians', GRAY)], 4)
    panel(b, '(b)  Zero-order gain versus size and concentration')
    ax = b.subplots()
    for band, m in zip(BANDS, SHAPES):
        group = [r for r in rows if r['band'] == band]
        p = ax.scatter(
            vals(group, 're_arcsec'),
            vals(group, 'snr0_optimal_over_kron'),
            marker=m,
            c=vals(group, 'sersic_n'),
            cmap='viridis',
            vmin=0.5,
            vmax=5.5,
            s=27,
            linewidths=0.4,
            edgecolors='.35',
        )
    b.colorbar(p, ax=ax, label='Sérsic index n', shrink=0.9)
    ax.set(xlabel='Semimajor effective radius (arcsec)', ylabel='Expected S/N ratio (optimal / Kron-like)')
    legend(b, [line(band, GRAY, '', m) for band, m in zip(BANDS, SHAPES)], 3)
    panel(c, '(c)  Crowding and DQ mitigation  ·  median and IQR')
    axes = c.subplots(2, 1, sharex=True)
    colors = [GRAY, ORANGE, GREEN, BLUE]
    for j, (method, color) in enumerate(zip(METHODS, colors)):
        for ax, metric in zip(axes, ['median_abs_rel_flux_err', 'max_rel_spike']):
            for i, t in enumerate(('clean', 'moderate', 'heavy')):
                r = next(
                    r
                    for r in crowded['summary']
                    if (r['tier'], r['strategy'], r['metric']) == (t, method, metric)
                )
                if not r['n']:
                    continue
                mid = r['median'] * 100
                ax.bar(i + (j - 1.5) * 0.19, mid, width=0.17, color=color, alpha=0.8)
                ax.errorbar(
                    i + (j - 1.5) * 0.19,
                    mid,
                    yerr=[[mid - r['q25'] * 100], [r['q75'] * 100 - mid]],
                    fmt='none',
                    ecolor='.18',
                    capsize=2,
                    lw=0.8,
                )
    axes[0].set_ylabel('Median |Δf|/f (%)')
    axes[1].set_ylabel('Peak |Δf|/f (%)')
    names = ['Clean <5%', 'Moderate 5–30%', 'Heavy >30%']
    counts = [
        sum(r['strategy'] == METHODS[0] and r['tier'] == t for r in crowded['spectra'])
        for t in ('clean', 'moderate', 'heavy')
    ]
    axes[1].set(xticks=range(3), xticklabels=[f'{k}\n(n = {n})' for k, n in zip(names, counts)])
    legend(
        c,
        [
            Patch(facecolor=color, label=m)
            for color, m in zip(
                colors, ['Raw boxcar', 'DQ boxcar', 'DQ + subtraction', 'DQ + subtraction + Horne']
            )
        ],
        2,
    )
    s = crowded['showcase']
    panel(d, f"(d)  GI row {s['row']}  ·  {s['contam_fraction']:.0%} contamination")
    ax, sub = d.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=(1, 1.25)))
    w = np.array(s['wave_A'])
    band = np.array(s['inband'])
    truth = np.array(s['true_fnu_ujy'])
    hit = (np.array(s['ribbon_dq_bits']) & (2 | 8)) != 0
    edges = (w[1:] + w[:-1]) / 2
    edges = np.r_[2 * w[0] - edges[0], edges, 2 * w[-1] - edges[-1]]
    for ar in (ax, sub):
        for i in np.where(band & hit)[0]:
            ar.axvspan(edges[i], edges[i + 1], color='#E69F00', alpha=0.24, lw=0)
    for ar, key, color in [(ax, METHODS[0], ORANGE), (sub, METHODS[-1], BLUE)]:
        ext = s['spectra'][key]
        ar.plot(w, np.where(ext['valid_mask'], np.asarray(ext['fnu_ujy'], float), np.nan), color=color, lw=0.8)
        ar.plot(w, np.where(band, truth, np.nan), color=GRAY, lw=1.2, ls='--')
        ar.set_ylabel('Flux density (μJy)')
    sub.set_xlabel('Observed wavelength (Å)')
    legend(
        d,
        [
            line('Input', GRAY, '--'),
            line('Raw boxcar', ORANGE),
            line('DQ + subtraction + Horne', BLUE),
            Patch(facecolor='#F2CD80', label='CR / bad column'),
        ],
        2,
    )
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--input-dir', type=Path)
    args = p.parse_args()
    out = args.input_dir or (OUT / 'quick' if args.quick else OUT)

    def load(name):
        return json.loads((out / (name + '.json')).read_text())

    plt.rcParams.update(
        {
            **STYLE,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'axes.labelsize': 10,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'axes.formatter.useoffset': False,
        }
    )
    snr = load('snr_2d_vs_cess1d')
    with np.load(out / 'full_ccd_previews.npz') as images:
        figures = (
            ccd(load('full_ccd_and_12chip'), images),
            comparisons(snr),
            crowding(snr, load('crowded_and_dq_extraction')),
        )
    report = [export(fig, out / (name + '.png')) for fig, name in zip(figures, NAMES)]
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / 'figure_layout_checks.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
