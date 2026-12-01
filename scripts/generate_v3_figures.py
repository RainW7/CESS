#!/usr/bin/env python3
"""Plot Wave 3B benchmark products. All quantities and intervals come from the saved run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np


DEFAULT = Path(__file__).resolve().parents[1] / 'results/v3_optics_distortion'
BLUE, RED, TEAL, GOLD, DARK = '#2166a2', '#ad3e35', '#13796b', '#a86510', '#263343'
MODELS = {
    'gaussian': ('Gaussian', DARK, '--'),
    'center': ('Optical center', BLUE, '-'),
    'corner': ('Optical corner', RED, '-.'),
    'fits': ('FITS demo', TEAL, ':'),
}
STYLE = {
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 10,
    'mathtext.fontset': 'dejavuserif', 'axes.labelsize': 10, 'axes.titlesize': 12,
    'axes.linewidth': .8, 'axes.edgecolor': DARK, 'axes.axisbelow': True,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'legend.fontsize': 9, 'legend.frameon': False,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
}


def read(folder, filename):
    return json.loads((folder/filename).read_text(encoding='utf-8'))


def heading(fig, slot, title):
    h = fig.add_subplot(slot)
    h.set_axis_off()
    h.text(0, .65, title, va='center', ha='left', transform=h.transAxes, fontsize=12,
           color=DARK, fontweight='bold')


def panel(fig, slot, title):
    sub = slot.subgridspec(2, 1, height_ratios=(.12, .88), hspace=.05)
    heading(fig, sub[0], title)
    return sub[1]


def export(fig, out, stem):
    fig.savefig(out/(stem+'.png'), dpi=200)
    plt.close(fig)


def numerical_figure(folder, out):
    data = read(folder, 'numerical_benchmarks.json')
    fig = plt.figure(figsize=(14.5, 4.6))
    grid = fig.add_gridspec(1, 3, left=.067, right=.983, top=.967, bottom=.145, wspace=.34)
    ax = fig.add_subplot(panel(fig, grid[0], 'A   Sérsic radial mass closure'))
    rows = data['mass_closure']
    ns = [r['n'] for r in rows]
    errors = np.array([[r[k] for r in rows] for k in ('legendre_error', 'jacobi_error')])
    floor = 10.**(np.floor(np.log10(errors[errors>0].min())) - 1.)
    for error, label, color, marker in zip(errors, ('Gauss–Legendre', 'Gauss–Jacobi'),
                                          (RED, BLUE), ('o', 's')):
        ax.semilogy(ns, np.maximum(error, floor), marker=marker, ms=3.5, lw=1.25,
                    color=color, label=label)
        zero = error == 0
        ax.scatter(np.asarray(ns)[zero], np.full(sum(zero), floor), marker='v', s=30,
                   facecolor='white', edgecolor=color, zorder=4)
    if np.any(errors == 0):
        ax.plot([], [], 'v', color=DARK, mfc='white', label='Exact zero at floor')
    ax.set(xlabel='Sérsic index $n$', ylabel='Absolute enclosed-mass error', xlim=(.32, 8.17))
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=.22)

    slot = panel(fig, grid[1], 'B   Rotating-disk sampling')
    sub = slot.subgridspec(2, 1, height_ratios=(1, 1), hspace=.17)
    upper = fig.add_subplot(sub[0])
    lower = fig.add_subplot(sub[1], sharex=upper)
    rows = data['anti_aliasing']
    radius = [r['re_arcsec'] for r in rows]
    for key, label, color, marker in [('uniform', 'Uniform 20 × 40', RED, 'o'),
                                      ('adaptive', 'Adaptive rings', BLUE, 's')]:
        style = dict(color=color, marker=marker, ms=4, lw=1.6, label=label)
        upper.semilogy(radius, [r[key]['l2'] for r in rows], **style)
        lower.plot(radius, [r[key]['delta_chi2_ratio'] for r in rows], **style)
    upper.set_ylabel('Relative image $L_2$')
    upper.tick_params(labelbottom=False)
    upper.legend(loc='best', fontsize=8)
    lower.axhline(1., color='0.45', lw=.8, ls=':', zorder=0)
    lower.set(xlabel='Effective radius (arcsec)', ylabel=r'$\Delta\chi^2 / \Delta\chi^2_{\rm ref}$')
    lower.yaxis.set_major_locator(MaxNLocator(5))
    for a in [lower, upper]:
        a.grid(axis='y', alpha=.22)

    slot = panel(fig, grid[2], 'C   Four-order continuum runtime')
    sub = slot.subgridspec(2, 1, height_ratios=(.72, .28), hspace=.37)
    ax = fig.add_subplot(sub[0])
    modes = [data['fft']['modes'][k] for k in ('gaussian', 'optical_distortion')]
    x = np.arange(2)
    for offset, key, label, color, hatch in [(-.17, 'direct_s', 'Direct', DARK, ''),
                                              (.17, 'fft_s', '2× FFT', TEAL, '//')]:
        ax.bar(x+offset, [m[key] for m in modes], .32, color=color, hatch=hatch, label=label,
               edgecolor='white', lw=.7)
    ax.set_yscale('log')
    ax.set(xlim=(-.6,1.6), xticks=x, xticklabels=['Gaussian', 'Optical + distortion'],
           ylabel='Wall time (s)')
    ax.grid(axis='y', alpha=.22)
    ax.legend(loc='upper right', ncols=2, fontsize=8)
    # Use a separate, aligned table for accuracy rather than drawing text on log bars.
    ax = fig.add_subplot(sub[1])
    ax.set_axis_off()
    table = ax.table(cellText=[[name, f"{m['speedup']:.1f}×", f"{m['flux_ratio']:.5f}", f"{m['l2']:.2g}"]
                              for name, m in zip(('Gaussian', 'Optical'), modes)],
                     colLabels=['Model', 'Speedup', 'Flux ratio', 'Rel. $L_2$'],
                     cellLoc='center', bbox=(0,0,1,1))
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0)
        if i == 0:
            cell.set_facecolor('#eef2f5')
    export(fig, out, 'fig_v3_1_numerical_and_fft_benchmarks')


def field_map(fig, slot, data, shear):
    title = 'B   Distortion shear' if shear else 'A   Chip GI-1 astrometry'
    sub = panel(fig, slot, title).subgridspec(2, 1, height_ratios=(1., .055), hspace=.37)
    ax = fig.add_subplot(sub[0])
    x, y = data['X'], data['Y']
    step = (x[0, 1]-x[0, 0])/2
    extent = (x.min()-step, x.max()+step, y.min()-step, y.max()+step)
    ij = np.s_[::3, ::3]
    if shear:
        amp = 100*data['SHEAR_AMP']
        field = ax.imshow(amp, origin='lower', extent=extent, cmap='viridis', interpolation='nearest')
        # Spin-2 shear sticks have no arrowheads and their length scales with |g|.
        phase = .5*np.arctan2(data['G2'][ij], data['G1'][ij])
        dr = 375*amp[ij]/amp.max()
        mid = np.stack((x[ij], y[ij]), axis=-1)
        vec = dr[..., None]*np.stack((np.cos(phase), np.sin(phase)), axis=-1)
        segments = np.stack((mid-vec, mid+vec), axis=-2).reshape(-1, 2, 2)
        ax.add_collection(LineCollection(segments, colors='white', linewidths=1.2))
        label = 'Shear amplitude |$g$| (%)'
    else:
        dx, dy = data['DX_shift'], data['DY_shift']
        field = ax.imshow(np.hypot(dx, dy), origin='lower', extent=extent, cmap='cividis',
                          interpolation='nearest')
        ax.quiver(x[ij], y[ij], dx[ij], dy[ij], angles='xy', scale_units='xy',
                  scale=np.hypot(dx, dy).max()/690., width=.0055, color='white', pivot='mid')
        ax.axvline(3685., color='#ffdc74', ls='--', lw=1.5)
        label = 'Astrometric shift (pixel)'
    xlabel = 'Detector $x$ (pixel)' if shear else 'Detector $x$ (pixel), split at 3685'
    ax.set(xlabel=xlabel, ylabel='Detector $y$ (pixel)',
           xticks=[0, 3000, 6000, 9000], yticks=[0, 3000, 6000, 9000],
           xlim=extent[:2], ylim=extent[2:])
    cb = fig.colorbar(field, cax=fig.add_subplot(sub[1]), orientation='horizontal')
    cb.set_label(label)
    cb.locator = MaxNLocator(5)
    cb.update_ticks()


def chip_summary(fig, slot, chips):
    sub = panel(fig, slot, 'C   Spectroscopic chip extrema').subgridspec(1, 2, wspace=.16)
    axes = [fig.add_subplot(sub[0]), fig.add_subplot(sub[1])]
    bands = ('GI', 'GV', 'GU')
    rows = sorted(chips, key=lambda r: (bands.index(r['chip'][:2]), r['chip']))
    yy = np.arange(len(rows))
    for ax, values, color, marker, label in [
        (axes[0], [r['max_shift_arcsec'] for r in rows], BLUE, 'o', 'Shift (arcsec)'),
        (axes[1], [100*r['max_shear'] for r in rows], TEAL, 's', 'Shear |$g$| (%)'),
    ]:
        ax.hlines(yy, 0, values, lw=1.4, color=color, alpha=.55)
        ax.scatter(values, yy, color=color, s=19, marker=marker)
        ax.set(xlabel=label, xlim=(0,max(values)*1.13), ylim=(len(rows)-.5,-.5), yticks=yy)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='x', alpha=.18)
    axes[0].set_yticklabels([r['chip'] for r in rows], fontsize=8.5)
    axes[1].tick_params(labelleft=False)


def stamp_strip(fig, slot, arrays, models, scale, fits_reference):
    keys = [k for k in ('center', 'corner', 'fits') if k in models]
    sub = panel(fig, slot, 'D   GI optical PSF stamps').subgridspec(
        3, 1, height_ratios=(.18,.71,.055), hspace=.12)
    text_ax = fig.add_subplot(sub[0])
    text_ax.set_axis_off()
    text_ax.text(0, .36, '8100 Å models · 1.4 arcsec field of view', fontsize=10, transform=text_ax.transAxes)
    row = sub[1].subgridspec(1, len(keys), wspace=.08)
    norm = LogNorm(1e-4, 1., clip=True)
    for i, k in enumerate(keys):
        ax = fig.add_subplot(row[i])
        stamp = arrays[models[k]['stamp_key']]
        cx, cy = models[k]['metrics']['centroid_xy_pix']
        ny, nx = stamp.shape
        extent = np.array([-.5-cx, nx-.5-cx, -.5-cy, ny-.5-cy]) * scale
        image = ax.imshow(stamp/stamp.max(), cmap='magma', norm=norm, extent=extent,
                          origin='lower', interpolation='nearest')
        fits_label = 'FITS · 8000 Å' if fits_reference else 'FITS reference'
        ax.set(title={'center':'Center', 'corner':'Corner', 'fits':fits_label}[k],
               xlim=(-.7,.7), ylim=(-.7,.7), xticks=[], yticks=[])
        ax.title.set_fontsize(10)
    fig.colorbar(image, cax=fig.add_subplot(sub[2]), orientation='horizontal',
                 label='Intensity / stamp peak')


def optics_figure(folder, out, psf, arrays):
    field = read(folder, 'field_distortion_summary.json')
    fig = plt.figure(figsize=(14.8, 9.2))
    grid = fig.add_gridspec(2, 3, left=.064, right=.979, bottom=.091, top=.975, wspace=.36, hspace=.43)
    with np.load(folder/'field_distortion_chip1_map.npz') as maps:
        field_map(fig, grid[0,0], maps, False)
        field_map(fig, grid[0,1], maps, True)
    chip_summary(fig, grid[0,2], field['chips'])
    models = psf['bands']['GI']['models']
    stamp_strip(fig, grid[1,0], arrays, models, psf['sample_arcsec'], psf.get('fits_reference'))
    profile = fig.add_subplot(panel(fig, grid[1,1], 'E   Radial surface brightness'))
    energy = fig.add_subplot(panel(fig, grid[1,2], 'F   Encircled energy'))
    r = np.asarray(psf['r_arcsec'])
    mid = (r + np.r_[0., r[:-1]])/2
    for k, m in models.items():
        label, color, ls = MODELS[k]
        brightness = np.asarray(m['profile_arcsec_m2'])
        profile.semilogy(mid, np.where(brightness > 0, brightness, np.nan),
                         label=label, color=color, ls=ls, lw=1.8)
        r80 = m['metrics']['ree80_arcsec']
        energy.plot(r, m['ee'], color=color, ls=ls, lw=1.8, label=f'{label}   {r80:.2f}″')
        if r[0] <= r80 <= r[-1]:
            energy.plot(r80, .80, 'o', color=color, ms=4)
    energy.axhline(.8, color='0.48', ls='--', lw=.9, zorder=0)
    profile.set(xlabel='Radius (arcsec)', ylabel=r'$I(r)$ (arcsec$^{-2}$)', xlim=(0,.60))
    energy.set(xlabel='Radius (arcsec)', ylabel='Enclosed flux fraction', xlim=(0,.60), ylim=(0,1.04))
    profile.grid(axis='y', alpha=.2)
    energy.grid(axis='y', alpha=.2)
    for ax in (profile, energy):
        ax.tick_params(axis='x', pad=7)
    profile.legend(loc='lower left')
    energy.legend(loc='lower right', title='Measured $R_{80}$', title_fontsize=9)
    export(fig, out, 'fig_v3_2_field_distortion_and_2d_psf')


def rate_and_interval(case, name):
    rate = case['rates'][name]
    value = 100 * rate['fraction']
    lo, hi = np.array(rate['wilson95'])*100.
    return value, (max(0., value-lo), max(0., hi-value))


def kinematic_figure(folder, out, psf, arrays):
    mc = read(folder, 'kinematics_v3_mc.json')
    cases = mc['cases']
    fig = plt.figure(figsize=(15., 4.9))
    grid = fig.add_gridspec(1, 3, left=.058, right=.977, top=.978, bottom=.245,
                            width_ratios=(.87, 1.22, 1.12), wspace=.14)
    slot = panel(fig, grid[0], 'A   Rotating H$\\alpha$ line residual')
    sub = slot.subgridspec(2, 1, height_ratios=(1.,.054), hspace=.45)
    ax = fig.add_subplot(sub[0])
    meta = psf['residual']
    diff = arrays['diff_2d_rot'] / meta['normalization_e']
    cx, cy = np.asarray(meta['line_center_xy']) - meta['origin_xy']
    ny, nx = diff.shape
    scale = psf['sample_arcsec']*psf['oversamp']
    extent = np.array([-.5-cx, nx-.5-cx, -.5-cy, ny-.5-cy])*scale
    lim = np.max(abs(diff))
    image = ax.imshow(diff, extent=extent, cmap='RdBu_r', norm=Normalize(-lim,lim),
                      interpolation='nearest', origin='lower')
    ax.set(xlabel='Dispersion-axis offset (arcsec)', ylabel='Cross-dispersion offset (arcsec)')
    cb = fig.colorbar(image, cax=fig.add_subplot(sub[1]), orientation='horizontal',
                      label='(Optical − Gaussian) / Gaussian peak')
    cb.locator = MaxNLocator(5)
    cb.update_ticks()

    slot = panel(fig, grid[1], 'B   Rotation recovery')
    ax = fig.add_subplot(slot.subgridspec(1, 2, width_ratios=(.27,.73), wspace=0)[1])
    target_ids = ['V01','V02','V05','V06','V09','V10']
    y = np.array([0,1,2.15,3.15,4.55,5.55])
    series = [('detected_rotation', 'Rotation detected', BLUE, ''),
              ('v2re_success', r'$V(2R_{\rm e})$ recovered', TEAL, '//'),
              ('curve_rms_success', 'Curve RMSE ≤ 40 km/s', GOLD, '..')]
    for offset, (key, label, color, hatch) in zip((-.24,0.,.24), series):
        estimates = [rate_and_interval(cases[k], key) for k in target_ids]
        values, errors = zip(*estimates)
        ax.barh(y+offset, values, height=.22, color=color, hatch=hatch, edgecolor='white',
                linewidth=.45, label=label)
        ax.errorbar(values, y+offset, xerr=np.array(errors).T, fmt='none', ecolor=DARK,
                    elinewidth=.8, capsize=1.65)
    ax.set(yticks=y, yticklabels=['0.35″  Gaussian','0.35″  Optical','0.60″  Gaussian',
                                 '0.60″  Optical','0.60″  1 visit','0.60″  2 visits'],
           ylim=(6.1,-.55), xlim=(-1.5,101.5), xlabel='Recovery rate (%)', xticks=[0,25,50,75,100])
    ax.axhline(3.86, color='.65', lw=.75, ls=':')
    ax.grid(axis='x', alpha=.2)
    ax.tick_params(axis='y', length=0)
    handles, labels = ax.get_legend_handles_labels()

    slot = panel(fig, grid[2], 'C   Null controls')
    sub = slot.subgridspec(1, 3, width_ratios=(.34,.34,.32), wspace=.17)
    fpr = fig.add_subplot(sub[1])
    bias = fig.add_subplot(sub[2], sharey=fpr)
    null_ids = ['V03','V04','V07','V08','V11']
    y = np.array([0, 1, 2.3, 3.3, 4.85])
    for i, key in enumerate(null_ids):
        c = cases[key]
        color, marker = (TEAL, 's') if c['optical_fit'] else (RED, 'o')
        x, errors = rate_and_interval(c, 'false_positive_at_matched_threshold')
        fpr.errorbar(x, y[i], xerr=np.asarray(errors)[:,None], marker=marker, color=color,
                     markersize=5, elinewidth=1.3, capsize=2.3, ls='none')
        median = c['median_abs_v2re_error_km_s']
        if median is not None:
            bias.plot(median, y[i], color=color, marker=marker, ms=5)
    fpr.axvline(2., color='.55', ls=':', lw=.9, zorder=0)
    fpr.set(yticks=y, yticklabels=['0.35″  Gaussian','0.35″  Optical','0.60″  Gaussian',
                                   '0.60″  Optical','0.60″  2 visits'],
            xlabel='False positives (%)', ylim=(5.4,-.55))
    hi = max(cases[k]['rates']['false_positive_at_matched_threshold']['wilson95'][1]*100 for k in null_ids)
    fpr.set_xlim(-.035*max(hi,5), max(5.,hi)*1.05)
    medians = [cases[k]['median_abs_v2re_error_km_s'] for k in null_ids]
    bias.set_xlim(-2, 1.12*max([5., *(v for v in medians if v is not None)]))
    bias.set_xlabel(r'Median $|\Delta V_{2R_{\rm e}}|$'+'\n(km/s)')
    bias.tick_params(labelleft=False)
    for a in (fpr, bias):
        a.axhline(4.05, color='.65', lw=.75, ls=':')
        a.grid(axis='x', alpha=.2)
        a.tick_params(axis='y', length=0)
        a.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    # Dedicated footer for keys and denominators, outside the data and axis labels.
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.51,.071),
               ncols=3, columnspacing=1.8, handlelength=1.7)
    n = mc['n_target_per_case']
    caption = (f'{n} noise draw{"s" if n != 1 else ""} per condition with 95% Wilson intervals.  '
               'B uses fit-specific thresholds. C uses matched-optics thresholds.\n'
               'Below the dividers, optical fits use loose gas priors with 1 × 600 s or 2 × 300 s (GI2 + GI1).')
    fig.text(.51,.041,caption, ha='center', va='center', fontsize=9, color=DARK)
    export(fig, out, 'fig_v3_3_kinematics_nongaussian_psf_and_distortion')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT, help='benchmark product directory')
    parser.add_argument('--out', type=Path, help='figure directory (default INPUT/figures)')
    args = parser.parse_args()
    out = args.out or args.input/'figures'
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        numerical_figure(args.input, out)
        psf = read(args.input, 'psf2d_characterization.json')
        with np.load(args.input/'psf2d_stamps.npz') as arrays:
            optics_figure(args.input, out, psf, arrays)
            kinematic_figure(args.input, out, psf, arrays)
    print(out)


if __name__ == '__main__':
    main()
