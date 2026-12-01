#!/usr/bin/env python3
"""Conditional CSST Wide/Deep rotation-curve forecasts from 2-D electron images.

Run with PYTHONPATH=src in the CESS worktree. All random streams are keyed by
physical case, realization and role, independently of worker scheduling.
"""
from __future__ import annotations

import os

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from copy import copy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
from scipy.special import gammainc, gammaincinv, gammaln

from cess.slitless2d import (
    Component,
    FastMultiLineRenderer,
    Sampling,
    Sersic,
    Spectrum,
    fit_multiroll_kinematics_2d,
    get_csst_preset,
    render_static_separable_fft,
    score_kinematics_fit,
)
from cess.slitless2d.forecast import (
    assign_tully_fisher_kinematics,
    compare_tully_fisher_bias,
    compute_survey_yield_forecast,
    extract_cess_catalog_emission_population,
    fit_tully_fisher_relation,
)
from cess.slitless2d.presets import _compute_sky_rate_from_v3
from cess.slitless2d.recovery import wilson_interval
from run_kinematics_potential_sweep import _build_line_spec
from run_v3_psf_distortion_validation import PRODUCT
from run_v4_psf_tolerance_and_crowding import summary

OUT = Path(__file__).resolve().parents[1] / 'results/v5_survey_forecast'
XY = (6900.0, 6900.0)
CHIPS = {'GI': 1, 'GV': 5, 'GU': 3}
MODES = ('wide_1v', 'wide_2v', 'deep_2v')
AXES = {
    'magnitude': (17.5, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0, 21.5),
    'size_re': (0.20, 0.35, 0.50, 0.75, 1.0, 1.40),
    'orientation_pa': (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0),
    'velocity_vmax': (0.0, 80.0, 120.0, 160.0, 200.0, 250.0, 300.0),
    'loose_prior_strategy_check': (0.0, 200.0),
}
ROADMAP = {
    ('GU', 'OII'): (0.03, 0.07),
    ('GV', 'OIII'): (0.04, 0.12, 0.22),
    ('GV', 'OII'): (0.18, 0.38, 0.58),
    ('GI', 'Halpha'): (0.05, 0.15, 0.25, 0.35, 0.45),
    ('GI', 'OIII'): (0.32, 0.50, 0.70, 0.90),
    ('GI', 'OII'): (0.75, 1.05, 1.35),
}
POPULATIONS = (('GI', 'Halpha', 0.02, 0.48), ('GI', 'OIII', 0.28, 0.95), ('GV', 'OIII', 0.02, 0.25))
Z_EDGES = (0.02, 0.15, 0.30, 0.48, 0.70, 0.95)
M_EDGES = (8.5, 9.5, 10.0, 10.5, 11.5)
SCALE = 0.074
ARC = 2 / np.pi * np.arctan(2 / 0.6)
FREE = 'free_kinematics'
JOINT_GRID_STEP = (1.0, 0.005, 1.0, 0.5)  # Vproj, ln(Rt/Re), systemic velocity, gas dispersion
FILES = dict(A='five_d_optics_sweep', B='multiband_roadmap', C='catalog_yield_and_tfr')


def rng_for(seed, *keys):
    digest = hashlib.blake2b(json.dumps(keys).encode(), digest_size=16).digest()
    return np.random.default_rng([seed, *np.frombuffer(digest, dtype='<u4').tolist()])


def lines(line, z):
    if line == 'OII':
        return (3727.40 * (1 + z),), (1.0,), 3727.40 * (1 + z)
    return _build_line_spec({'Halpha': 'Halpha_NII', 'OIII': 'OIII_Hbeta'}[line], z)


@dataclass(frozen=True)
class Disk:
    z: float = 0.2
    re: float = 0.5
    n: float = 1.0
    q: float = 0.5
    pa: float = 90.0
    incl: float = 60.0
    sigma: float = 35.0


@dataclass(frozen=True)
class Band:
    band: str
    line: str
    flux: float  # primary line flux in erg/s/cm²
    fnu: float  # locally flat continuum in microJy


def spectrum(band, line, z, mag=19.0, flux=None):
    _, _, wave = lines(line, z)
    factor = 1e-29 * 2.99792458e18 / wave ** 2 * 80.0 * (1 + z)
    if flux is None:
        fnu = 10.0 ** ((23.9 - mag) / 2.5)
        return Band(band, line, fnu * factor, fnu)
    return Band(band, line, flux, flux / factor)


def exposures(mode):
    depth, views = mode.split('_')
    sides = ('left', 'right') if views == '2v' else ('right',)
    return sides, (16 if depth == 'deep' else 4) // len(sides)


@lru_cache(maxsize=None)
def preset(band):
    return get_csst_preset(
        band=band,
        chip_id=CHIPS[band],
        preset='csst_msc_v3',
        n_exposures=1,
        exposure_time_s=150.0,
        psf_mode='csst_optical_2d',
        apply_field_distortion=True,
        field_aberration_strength=1.0,
    )


@lru_cache(maxsize=None)
def visit_instrument(band, side, reads):
    inst = preset(band)
    sky = inst.sky_rate_e_s_pix
    if side == 'left':
        sky = _compute_sky_rate_from_v3(
            inst.left_conf_path,
            inst.response_directory,
            (0, 1, 2, -1, -2),
            inst.area_cm2,
            inst.pixel_scale_arcsec,
        )
    return replace(inst, n_exposures=reads, sky_rate_e_s_pix=sky)


@lru_cache(maxsize=None)
def order_for(band, side):
    return preset(band).make_order_factory(orders=(1,), side=side)(XY)[0]


class LowIndexSersic(Sersic):
    """Catalog profile below n=0.5 for the Cartesian continuum integrator."""

    def __post_init__(self):
        if not math.isfinite(self.n) or not 0 < self.n < 0.5:
            raise ValueError('Low-index profile requires 0 < n < 0.5')
        # Retain the base class's checks for all other morphology variables.
        Sersic(self.re_pixel, 1.0, self.axis_ratio, self.pa_deg)


def apply_low_index_weights(renderer, morph):
    """Integrate the exact low-n light law on the native exponential disk rings.

    With n=1 the Jacobi variable is linear in R/Re, which resolves the broad
    core. Multiplication by the ratio of normalized Sérsic surface brightnesses
    leaves packet positions, Doppler velocities and optical convolution intact.
    """
    n, r = morph.n, renderer.r
    bn, b1 = gammaincinv(2 * n, 0.5), gammaincinv(2.0, 0.5)
    log_norm = 2 * n * np.log(bn) - np.log(n) - gammaln(2 * n) - 2 * np.log(b1)
    ratio = np.exp(log_norm + b1 * r - bn * r ** (1 / n))
    renderer.w = renderer.w * ratio
    renderer._packet_rates = tuple(rates * ratio for rates in renderer._packet_rates)
    renderer.base_morphology = morph
    enclosed = gammainc(2 * n, bn * 6.0 ** (1 / n))
    if abs(renderer.w.sum() - enclosed) > 1.0e-7:
        raise ValueError(f'Low-index Sérsic enclosed-flux quadrature failed at n={n}')


@lru_cache(maxsize=12)
def geometry_model(disk, band, line, side):
    """Unit-flux images per 150 s, retaining the entire dispersed complex."""
    inst = preset(band)
    order = order_for(band, side)
    waves, ratios, _ = lines(line, disk.z)
    dx, dy, _ = order.geometry.offsets(np.array(waves))
    profile = LowIndexSersic if disk.n < 0.5 else Sersic
    morph = profile(disk.re / SCALE, n=disk.n, axis_ratio=disk.q, pa_deg=disk.pa)
    rings = Sersic(morph.re_pixel, 1.0, disk.q, disk.pa) if disk.n < 0.5 else morph
    # Enclose two radii along the projected ellipse plus the optical core.
    angle = np.deg2rad(disk.pa)
    half = (
        2
        * morph.re_pixel
        * np.hypot([np.cos(angle), np.sin(angle)], disk.q * np.array([np.sin(angle), np.cos(angle)]))
        + 8
    )
    offsets = np.stack((dx, dy))
    origin = np.floor(XY + offsets.min(axis=1) - half).astype(int)
    end = np.ceil(XY + offsets.max(axis=1) + half).astype(int)
    shape = tuple((end - origin + 1)[::-1])
    kw = dict(
        source_xy=XY,
        origin_xy=tuple(origin),
        area_cm2=inst.area_cm2,
        total_time_s=inst.exposure_time_s,
        field_distortion=inst.field_distortion,
    )
    renderer_kw = dict(
        base_morphology=rings,
        line_wavelengths_A=waves,
        line_relative_fluxes=ratios,
        reference_flux_erg_cm2_s=1e-15,
        order=order,
        shape_yx=shape,
        cutoff_re=6.0,
        **kw,
    )
    fit = FastMultiLineRenderer(
        radial_order=48 if disk.n < 0.5 else 16, azimuthal_order=32, line_gh_order=3, **renderer_kw
    )
    truth = FastMultiLineRenderer(
        radial_order=80 if disk.n < 0.5 else 40, azimuthal_order=80, line_gh_order=5, **renderer_kw
    )
    if disk.n < 0.5:
        for renderer in (fit, truth):
            apply_low_index_weights(renderer, morph)
    cont = render_static_separable_fft(
        Component(morph, Spectrum([1500.0, 20000.0], [1.0, 1.0])),
        order.response,
        order.optics,
        order.geometry,
        shape=shape,
        sampling=Sampling(cutoff_re=6.0, max_wave_step_A=16.0),
        **kw,
    )
    return fit, truth, np.maximum(cont, 0.0)


@dataclass(frozen=True)
class Condition:
    section: str
    axis: str
    value: float
    mode: str
    disk: Disk
    bands: tuple[Band, ...]
    vmax: float
    nuisance: str = FREE
    row: int = -1
    stratum: str = ''

    @property
    def band_config(self):
        return '+'.join(b.band + '_' + b.line for b in self.bands)

    @property
    def pool(self):
        return '/'.join(
            (
                self.section,
                self.axis if self.section == 'B' else 'survey',
                self.band_config,
                self.mode,
                self.nuisance,
            )
        )


def cases_ab(section):
    cases = []
    if section == 'A':
        for axis, values in AXES.items():
            for v in values:
                disk = Disk(re=v if axis == 'size_re' else 0.5, pa=v if axis == 'orientation_pa' else 90.0)
                ha = spectrum('GI', 'Halpha', disk.z, mag=v if axis == 'magnitude' else 19.0)
                speed = v if axis in ('velocity_vmax', 'loose_prior_strategy_check') else 200.0
                nuisance = 'realistic' if axis == 'loose_prior_strategy_check' else FREE
                cases.extend(Condition('A', axis, v, m, disk, (ha,), speed, nuisance) for m in MODES)
    else:
        for (band, line), zs in ROADMAP.items():
            for z in zs:
                spec = spectrum(band, line, z, flux=2.5e-15)
                cases.extend(Condition('B', 'roadmap', z, m, Disk(z=z), (spec,), 200.0) for m in MODES[1:])
        for z in (0.12, 0.2):
            ha = spectrum('GI', 'Halpha', z, mag=19.5)
            o3 = Band('GV', 'OIII', 0.65 * ha.flux, ha.fnu)
            for bands in ((o3,), (ha,), (o3, ha)):
                for mode in ('wide_1v', 'deep_1v', 'wide_2v', 'deep_2v'):
                    for v in (0.0, 200.0):
                        cases.append(Condition('B', 'joint_comparison', z, mode, Disk(z=z), bands, v))
    # Independent held-out zeros measure the FPR at each magnitude, size, PA
    # and roadmap redshift. The velocity sweep has its own Vmax=0 grid point.
    controls = [
        replace(c, vmax=0.0)
        for c in cases
        if c.axis in ('magnitude', 'size_re', 'orientation_pa', 'roadmap')
    ]
    return cases + controls


def synthetic_population(band, line, lo, hi, seed):
    """Deterministic common parent with overlapping line populations and physical units."""
    n = 23488
    rng = rng_for(seed, 'synthetic parent')
    z = rng.uniform(0.02, 0.95, n)
    mag = rng.uniform(17.0, 21.0, n)
    size = rng.uniform(0.28, 1.55, n)
    mass = rng.normal(10.0, 0.62, n)
    index = rng.uniform(0.6, 3.2, n)
    q = rng.uniform(0.2, 1.0, n)
    ew = rng_for(seed, 'synthetic EW', band, line).lognormal(3.0, 0.9, n)
    rows = []
    for i in np.flatnonzero((lo <= z) & (z <= hi) & (index <= 2.5) & (ew >= 15)):
        spec = spectrum(band, line, z[i], mag=mag[i])
        rows.append(
            dict(
                product_row=int(i),
                z=z[i],
                mag_z=mag[i],
                re_arcsec=size[i],
                log_mstar=mass[i],
                sersic_n=index[i],
                axis_ratio=q[i],
                continuum_fnu_ujy=spec.fnu,
                line_flux_erg_cm2_s=spec.flux * ew[i] / 80,
                rest_ew_A=ew[i],
            )
        )
    return dict(rows=rows, n_total_valid=n, n_selected=len(rows))


def stratum_for(group, row):
    if group == 'GI_Halpha':
        return f'{group}/z{int(row["z"] >= .25)}/f{int(row["line_flux_erg_cm2_s"] >= 3e-15)}'
    if group == 'GI_OIII':
        return f'{group}/z{int(row["z"] >= .55)}'
    return group


def stratified_draw(groups, count, rng):
    """Balanced allocation across nonempty strata; redistribute exhausted quotas."""
    if count > sum(map(len, groups.values())) or count < len(groups):
        raise ValueError(f'Cannot allocate {count} objects across {[(k,len(v)) for k,v in groups.items()]}')
    allocation = Counter()
    for _ in range(count):
        h = min((h for h in sorted(groups) if allocation[h] < len(groups[h])), key=allocation.__getitem__)
        allocation[h] += 1
    return [
        groups[h][i] for h, n in allocation.items() for i in rng.choice(len(groups[h]), n, replace=False)
    ]


def coordinate_draws(population, selected, seed):
    """Preserve each cell's simple random sample and avoid duplicate galaxies.

    The initial independent draws give hypergeometric quotas in intersections
    of sampling cells. Conditional on these quotas, any subset of the required
    size in an intersection is equally likely. Give its cells disjoint slices
    of one fresh random permutation. Every cell retains its original marginal
    inclusion probability; a physical galaxy appears at most once.
    """
    memberships = defaultdict(list)
    by_key = {}
    for r in population:
        idx, cell = r['product_row'], r['sampling_cell']
        memberships[idx].append(cell)
        by_key[idx, cell] = r
    domains = defaultdict(list)
    for idx, cells in memberships.items():
        domains[tuple(sorted(cells))].append(idx)
    quotas = Counter((tuple(sorted(memberships[r['product_row']])), r['sampling_cell']) for r in selected)
    result = []
    for cells, ids in sorted(domains.items()):
        order = rng_for(seed, 'overlap allocation', cells).permutation(ids)
        offset = 0
        for cell in cells:
            n = quotas[cells, cell]
            if offset + n > len(ids):
                raise ValueError(f'Insufficient distinct galaxies for quotas in {cells}')
            result.extend(by_key[int(i), cell] for i in order[offset : offset + n])
            offset += n
    return result


def catalog_cases(path, quick, seed):
    population, raw_counts = [], {}
    priority = {}
    total = None
    for band, line, lo, hi in POPULATIONS:
        group = band + '_' + line
        data = (
            extract_cess_catalog_emission_population(
                path,
                band=band,
                line=line,
                z_range=(lo, hi),
                max_sersic_n=2.5,
                min_rest_ew_A=15.0,
                mag_z_max=21.0,
            )
            if path.is_file()
            else synthetic_population(band, line, lo, hi, seed)
        )
        if total is not None and total != data['n_total_valid']:
            raise ValueError('Inconsistent magnitude-limited catalog sizes')
        total = data['n_total_valid']
        if path.resolve() == PRODUCT.resolve() and total != 23488:
            raise ValueError(f'Seedcat2 denominator changed to {total}')
        raw_counts[group] = data['n_selected']
        for r in data['rows']:
            idx = r['product_row']
            first = priority.setdefault(idx, group)
            # Normalize the blended observed-frame ±110 Å window. Add Hβ
            # outside the [O III] window at the stated intrinsic line ratio.
            waves, ratios, primary = lines(line, r['z'])
            factor = sum(a for w, a in zip(waves, ratios) if abs(w - primary) <= 110.0)
            stratum = stratum_for(group, r)
            r.update(
                group=group,
                primary_group=first,
                stratum=stratum,
                sampling_cell=stratum + ('/primary' if group == first else '/secondary'),
                primary_flux=r['line_flux_erg_cm2_s'] / factor,
            )
            population.append(r)

    # One velocity and sky orientation per physical galaxy, shared by all lines.
    unique = {r['product_row']: r for r in population if r['group'] == r['primary_group']}
    ids = sorted(unique)
    objects = [unique[i] for i in ids]
    kin = assign_tully_fisher_kinematics(
        [r['log_mstar'] for r in objects],
        [r['axis_ratio'] for r in objects],
        [r['z'] for r in objects],
        rng=rng_for(seed, 'TF'),
        alpha_tf=2.18,
        beta_tf=0.27,
        scatter_dex=0.07,
        q0=0.20,
    )
    pa = rng_for(seed, 'PA').uniform(0, 180, len(ids))
    physical = {
        idx: dict(**{k: float(v[i]) for k, v in kin.items()}, pa_disp_deg=float(pa[i]))
        for i, idx in enumerate(ids)
    }
    for r in population:
        r.update(physical[r['product_row']])

    selected = []
    for group, count in zip(raw_counts, (14, 6, 2) if quick else (140, 60, 20)):
        strata = defaultdict(list)
        for r in population:
            if r['group'] == group:
                strata[r['sampling_cell']].append(r)
        selected.extend(stratified_draw(strata, count, rng_for(seed, 'catalog draw', group)))
    selected = coordinate_draws(population, selected, seed)
    controls = stratified_draw(
        {g: [r for r in selected if r['group'] == g] for g in raw_counts},
        6 if quick else 30,
        rng_for(seed, 'controls'),
    )
    control_keys = {(r['group'], r['product_row']) for r in controls}
    cases = []
    for r in selected:
        disk = Disk(
            r['z'],
            r['re_arcsec'],
            r['sersic_n'],
            r['axis_ratio'],
            r['pa_disp_deg'],
            r['inclination_deg'],
            r['sigma_v_km_s'],
        )
        band, line = r['group'].split('_')
        for m in MODES:
            c = Condition(
                'C',
                'catalog',
                r['z'],
                m,
                disk,
                (Band(band, line, r['primary_flux'], r['continuum_fnu_ujy']),),
                r['vmax_km_s'],
                row=r['product_row'],
                stratum=r['sampling_cell'],
            )
            cases.append(c)
            if (r['group'], r['product_row']) in control_keys:
                cases.append(replace(c, vmax=0.0))
    return (
        cases,
        population,
        dict(
            source='real' if path.is_file() else 'synthetic',
            product=str(path),
            total_valid_catalog_size=total,
            extracted_by_line=raw_counts,
            unique_counts=dict(Counter(priority.values())),
            unique_parent_disks=len(unique),
            sampled_line_entries=len(selected),
            sampled_unique_disks=len({r['product_row'] for r in selected}),
            allocation_priority=list(raw_counts),
            selection='n <= 2.5; EW_rest >= 15 Å; mag_z <= 21',
            strata='Halpha z=0.25 and blended flux=3e-15 splits; GI OIII z=0.55 split; GV OIII all. '
            'Within each, sample primary and overlapping targets separately to estimate both '
            'complete line populations and unique-galaxy yields.',
            aperture='incident signed excess within ±110 Å; primary flux divides by in-window component ratios',
        ),
    )


@lru_cache(maxsize=100)
def truth_line(disk, band, line, side, vmax):
    _, renderer, _ = geometry_model(disk, band, line, side)
    return renderer.render(
        vproj_km_s=vmax * math.sin(math.radians(disk.incl)),
        rt_pixel=0.6 * disk.re / SCALE,
        sigma_v_km_s=disk.sigma,
    )


@lru_cache(maxsize=8)
def joint_renderer(renderer):
    """Interpolate native optical images inside a four-dimensional simplex.

    Each vertex is a full chromatic, distorted, coupled-line render. The five
    nonnegative barycentric weights sum to unity. Caching the vertices lets
    the public multiroll optimizer differentiate without repeating the FFTs.
    """
    re = renderer.base_morphology.re_pixel
    increments = JOINT_GRID_STEP

    @lru_cache(maxsize=384)
    def node(v, rt, vs, sig):
        return renderer.render(
            vproj_km_s=v * increments[0],
            rt_pixel=re * math.exp(rt * increments[1]),
            v_sys_km_s=vs * increments[2],
            sigma_v_km_s=sig * increments[3],
        )

    def interpolate(*, vproj_km_s, rt_pixel, v_sys_km_s, sigma_v_km_s, log_re_ratio, delta_pa_deg):
        if log_re_ratio or delta_pa_deg:
            raise ValueError('The joint survey grid uses imaging-anchored morphology')
        p = (
            vproj_km_s / increments[0],
            math.log(rt_pixel / re) / increments[1],
            v_sys_km_s / increments[2],
            sigma_v_km_s / increments[3],
        )
        cell = list(map(math.floor, p))
        fractional = [x - i for x, i in zip(p, cell)]
        last = 1.0
        image = np.zeros(renderer.shape_yx)
        for axis in sorted(range(4), key=fractional.__getitem__, reverse=True):
            weight = last - fractional[axis]
            if weight:
                image += weight * node(*cell)
            cell[axis] += 1
            last = fractional[axis]
        if last:
            image += last * node(*cell)
        return image

    model = copy(renderer)
    model.render = interpolate
    return model


def initialize_visit(c, spec, side, reads, vmax):
    reference = 'GI' if c.axis == 'joint_comparison' else spec.band
    angle = math.degrees(math.atan(order_for(reference, 'right').geometry.slope))
    sky_disk = replace(c.disk, pa=c.disk.pa + angle)
    fit, _, cont = geometry_model(sky_disk, spec.band, spec.line, side)
    if len(c.bands) > 1:
        fit = joint_renderer(fit)
    line = truth_line(sky_disk, spec.band, spec.line, side, vmax)
    inst = visit_instrument(spec.band, side, reads)
    continuum = cont * (reads * spec.fnu)
    signal = line * (reads * spec.flux / 1e-15)
    return (
        dict(
            renderer=fit,
            continuum_template=continuum,
            background_e=inst.total_background_e,
            read_noise_e=inst.total_read_noise_e,
        ),
        signal + continuum + inst.total_background_e,
    )


def key_for(c):
    return (c.section, c.axis, c.value, c.band_config, c.mode, c.vmax, c.row)


def jobs_for(cases, seed, quick):
    """Randomized round-robin null mixture matches the physical cases in each pool."""
    pools = defaultdict(list)
    tasks = defaultdict(list)
    for c in cases:
        pools[c.pool].append(c)
        for trial in range(1 if c.section == 'C' else 2 if quick else 30):
            tasks[c].append(('test', trial))
    for pool, members in sorted(pools.items()):
        unique = list(dict.fromkeys(replace(c, vmax=0.0) for c in members))
        rng = rng_for(seed, 'pool allocation', pool)
        n = 6 if quick else 100
        indices = np.concatenate([rng.permutation(len(unique)) for _ in range(math.ceil(n / len(unique)))])
        for i, j in enumerate(indices[:n]):
            tasks[unique[j]].append(('calibration', i))
    # Keep all read budgets for one physical source on one process. The images
    # per 150 s and the optical response derivatives are reusable across depths.
    grouped = defaultdict(list)
    for c, repeats in tasks.items():
        grouped[(c.disk, tuple((b.band, b.line) for b in c.bands))].append((c, repeats))
    chunks = []
    for group in grouped.values():
        joint = len(group[0][0].bands) > 1
        limit = (3 if quick else 8) if joint else (20 if quick else 60)
        batch, count = [], 0
        for c, repeats in group:
            while repeats:
                part = repeats[: limit - count]
                batch.append((c, part))
                count += len(part)
                repeats = repeats[len(part) :]
                if count == limit:
                    chunks.append(batch)
                    batch, count = [], 0
        if batch:
            chunks.append(batch)

    def cost(g):
        return sum(
            len(t) * len(exposures(c.mode)[0]) * (35 if len(c.bands) > 1 else 1) * (1 + c.disk.re) ** 2
            for c, t in g
        )

    return [(g, seed) for g in sorted(chunks, key=cost, reverse=True)]


FIT_KEYS = (
    'status',
    'vproj_km_s',
    'v2re_km_s',
    'rt_pixel',
    'delta_chi2_rot',
    'velocity_boundary',
    'rt_boundary',
    'curve_radii_pixel',
    'projected_curve_km_s',
    'objective_rot',
    'objective_null',
    'rt_over_re',
    'sigma_v_km_s',
    'v_sys_list_km_s',
    'gas_re_ratio',
    'gas_pa_offset_deg',
)


# Dimensionless coordinates keep the bounded Gauss–Newton step well scaled.
# Optical images are evaluated at every accepted point. Cached secants only
# propose steps; the full pixel objective decides between them.
LOW = np.array([-2.25, np.log(0.2), -350 / 120, 5 / 60, np.log(0.55), -1.75])
HIGH = np.array([2.25, np.log(3.0), 350 / 120, 2.5, np.log(1.8), 1.75])
CENTER = np.array([0.0, np.log(0.7), 0.0, 35 / 60, 0.0, 0.0])
STEP = np.array([0.08, 0.10, 0.05, 0.10, 0.025, 0.07])


def optical_image(renderer, p):
    return renderer.render(
        vproj_km_s=200 * p[0],
        rt_pixel=renderer.base_morphology.re_pixel * np.exp(p[1]),
        v_sys_km_s=120 * p[2],
        sigma_v_km_s=60 * p[3],
        log_re_ratio=p[4],
        delta_pa_deg=20 * p[5],
    )


@lru_cache(maxsize=32)
def optical_anchor(renderer, sign, realistic):
    p = CENTER.copy()
    p[0] = sign
    base = optical_image(renderer, p)
    columns = []
    for j in range(6 if realistic else 4):
        p[j] += STEP[j]
        columns.append(((optical_image(renderer, p) - base) / STEP[j]).ravel())
        p[j] -= STEP[j]
    return base, np.column_stack(columns)


class PixelFit:
    """Variable projection on stacked optical images with a free sky per stamp.

    Line and continuum amplitudes are nonnegative. The exact two-column NNLS
    fits their common amplitudes after centering each weighted image separately.
    """

    def __init__(self, visits, realistic):
        self.visits = visits
        self.realistic = realistic
        self.cont = [v['continuum_template'].ravel() for v in visits]
        self.data = [v['observed_minus_bkg'].ravel() for v in visits]
        self.renderer = [v['renderer'] for v in visits]
        # First-pass, data-derived smooth weights, then a common null-model
        # Poisson/read variance for the final null and rotating comparisons.
        self.floor = [v['background_e'] + v['read_noise_e'] ** 2 for v in visits]
        self.set_weights([np.full(x.size, 1 / f) for x, f in zip(self.data, self.floor)])

    def set_weights(self, weights):
        self.w = weights
        self.root = np.sqrt(np.concatenate(weights))
        self.wn = [w / w.sum() for w in weights]
        self.cc = self.center(self.cont)
        self.y = self.center(self.data)
        self.cy = self.cc @ self.y
        self.cc2 = self.cc @ self.cc

    def center(self, images):
        return self.root * np.concatenate([x.ravel() - (wn @ x.ravel()) for x, wn in zip(images, self.wn)])

    def profile(self, p, images):
        line = self.center(images)
        ll = line @ line
        lc = line @ self.cc
        ly = line @ self.y
        det = ll * self.cc2 - lc * lc
        a = (ly * self.cc2 - self.cy * lc) / det if det > 1e-12 * ll * self.cc2 else -1.0
        b = (self.cy * ll - ly * lc) / det if det > 1e-12 * ll * self.cc2 else -1.0
        if min(a, b) < 0:
            a, b = max(ly, 0.0) / max(ll, 1e-300), max(self.cy, 0.0) / max(self.cc2, 1e-300)
            if a * ly > b * self.cy:
                b = 0.0
            else:
                a = 0.0
        resid = self.y - a * line - b * self.cc
        prior = (p[3] - CENTER[3]) ** 2 * (60 / 40) ** 2
        if self.realistic:
            prior += (p[4] / 0.35) ** 2 + p[5] ** 2
        return float(resid @ resid + prior), a, b, line, resid

    def solve(self, sign, null=False, limit=10):
        p = CENTER.copy()
        p[0] = sign
        active = np.arange(2 if null else 0, 6 if self.realistic else 4)
        anchors = [optical_anchor(r, sign, self.realistic) for r in self.renderer]
        images = [a[0] for a in anchors]
        jac = np.concatenate([j[:, active] - (w @ j[:, active]) for (_, j), w in zip(anchors, self.wn)])
        jac *= self.root[:, None]
        q, amp, cont, line, residual = self.profile(p, images)
        trust = 1.0
        prior_precision = np.array([0, 0, 0, (60 / 40) ** 2, 1 / 0.35 ** 2, 1.0])[active]
        for _ in range(limit):
            if amp < 1e-12:
                break
            # Remove fitted continuum/line directions from the shape Jacobian.
            # The matrix is tiny (four or six kinematic columns).
            nuisance = np.column_stack((line, self.cc)) if cont > 0 else line[:, None]
            gram = nuisance.T @ nuisance
            cross = nuisance.T @ jac
            proj = jac.T @ jac - cross.T @ (np.linalg.pinv(gram, hermitian=True) @ cross)
            hess = amp ** 2 * proj
            hess.flat[:: len(active) + 1] += prior_precision + 0.04 / trust ** 2
            grad = amp * (residual @ jac) - prior_precision * (p[active] - CENTER[active])
            # Enforce active bounds before solving for the remaining directions.
            movable = ~(
                ((p[active] <= LOW[active] + 1e-9) & (grad < 0))
                | ((p[active] >= HIGH[active] - 1e-9) & (grad > 0))
            )
            step = np.zeros(len(active))
            step[movable] = np.linalg.lstsq(hess[np.ix_(movable, movable)], grad[movable], rcond=1e-10)[0]
            step *= min(1.0, trust / max(1e-12, np.max(np.abs(step))))
            trial = p.copy()
            trial[active] = np.clip(p[active] + step, LOW[active], HIGH[active])
            step = trial[active] - p[active]
            if np.max(np.abs(step)) < 0.002:
                break
            new_images = [optical_image(r, trial) for r in self.renderer]
            new_q, a, b, new_line, new_resid = self.profile(trial, new_images)
            # Broyden's rank-one update uses actual optical images even when
            # the proposed update is rejected by the nonlinear objective.
            jac += np.outer(new_line - line - jac @ step, step / (step @ step))
            if new_q < q:
                gain = q - new_q
                p, q, images, amp, cont = trial, new_q, new_images, a, b
                line, residual = new_line, new_resid
                trust = min(1.5, trust * 1.5)
                if gain < 1e-4:
                    break
            else:
                trust *= 0.4
        return q, p, amp, cont, images

    def fit(self):
        _, _, a, b, images = self.solve(0, null=True, limit=4)
        model = [a * l.ravel() + b * c for l, c in zip(images, self.cont)]
        self.set_weights(
            [
                1 / (f + np.maximum(m + w @ (y - m), 0.0))
                for m, w, y, f in zip(model, self.wn, self.data, self.floor)
            ]
        )
        baseline = self.solve(0, null=True)
        best = min(baseline, self.solve(-1), self.solve(1), key=lambda s: s[0])
        q, p, a, _, _ = best
        radius = self.renderer[0].base_morphology.re_pixel
        rt = radius * np.exp(p[1])
        radii = radius * np.array([0.5, 1.0, 1.5, 2.0])
        curve = 200 * p[0] * 2 / np.pi * np.arctan(radii / rt)
        return dict(
            status='ok' if a > 1e-10 else 'flat_velocity',
            vproj_km_s=200 * p[0],
            v2re_km_s=curve[-1],
            rt_pixel=rt,
            delta_chi2_rot=baseline[0] - q,
            objective_rot=q,
            objective_null=baseline[0],
            rt_over_re=np.exp(p[1]),
            sigma_v_km_s=p[3] * 60,
            v_sys_list_km_s=[p[2] * 120] * len(self.visits),
            gas_re_ratio=np.exp(p[4]),
            gas_pa_offset_deg=20 * p[5],
            velocity_boundary=abs(p[0]) >= 2.245,
            rt_boundary=min(p[1] - LOW[1], HIGH[1] - p[1]) < 1e-3,
            curve_radii_pixel=radii.tolist(),
            projected_curve_km_s=curve.tolist(),
        )


def fit_group(job):
    group, seed = job
    output = []
    for c, repeats in group:
        sides, reads = exposures(c.mode)
        models = [
            (b, side, *initialize_visit(c, b, side, reads, c.vmax)) for b in c.bands for side in sides
        ]
        for role, trial in repeats:
            visits = []
            for spec, side, v, mean in models:
                # Reuse exactly the constituent observations in the joint comparison.
                key = (
                    (c.axis, c.value, c.mode, c.vmax, spec.band)
                    if role == 'test' and c.axis == 'joint_comparison'
                    else (key_for(c), spec.band)
                )
                rng = rng_for(seed, role, key, trial, side)
                image = (
                    rng.poisson(mean) + rng.normal(0.0, v['read_noise_e'], mean.shape) - v['background_e']
                )
                visits.append(dict(v, observed_minus_bkg=image))
            if len(c.bands) == 1:
                fit = PixelFit(visits, c.nuisance == 'realistic').fit()
            else:
                fit = fit_multiroll_kinematics_2d(
                    visits,
                    nuisance_mode=c.nuisance,
                    free_per_visit_vsys=False,
                    independent_visit_amplitudes=True,
                )
            output.append((c, role, trial, {k: fit[k] for k in FIT_KEYS}))
    return output


def score_records(records):
    nulls = defaultdict(list)
    for c, role, trial, fit in records:
        if role == 'calibration':
            # A fit with zero active line amplitude cannot trigger a detection.
            stat = fit['delta_chi2_rot'] if fit['status'] == 'ok' else 0.0
            nulls[c.pool].append(
                dict(
                    trial=trial,
                    statistic=stat,
                    status=fit['status'],
                    condition=key_for(c),
                    stratum=c.stratum,
                )
            )
    calibration = {}
    for pool, null in sorted(nulls.items()):
        null.sort(key=lambda r: r['trial'])
        calibration[pool] = dict(
            n_null=len(null),
            method='inverted_cdf',
            quantile=0.98,
            threshold=float(np.quantile([r['statistic'] for r in null], 0.98, method='inverted_cdf')),
            controls=null,
        )
    rows = []
    for c, role, trial, fit in records:
        if role != 'test':
            continue
        re = c.disk.re / SCALE
        threshold = calibration[c.pool]['threshold']
        score = score_kinematics_fit(
            fit,
            truth_vproj_km_s=c.vmax * math.sin(math.radians(c.disk.incl)),
            truth_rt_pixel=0.6 * re,
            re_pixel=re,
            detection_threshold=threshold,
        )
        sides, reads = exposures(c.mode)
        rows.append(
            dict(
                section=c.section,
                axis=c.axis,
                value=c.value,
                mode=c.mode,
                band_config=c.band_config,
                nuisance_mode=c.nuisance,
                product_row=c.row,
                stratum=c.stratum,
                trial=trial,
                vmax=c.vmax,
                z=c.disk.z,
                re_arcsec=c.disk.re,
                sersic_n=c.disk.n,
                axis_ratio=c.disk.q,
                inclination_deg=c.disk.incl,
                pa_disp_deg=c.disk.pa,
                sigma_v_true_km_s=c.disk.sigma,
                line_flux_erg_cm2_s=c.bands[0].flux,
                continuum_fnu_ujy=c.bands[0].fnu,
                bands=[asdict(b) for b in c.bands],
                n_visits=len(sides) * len(c.bands),
                reads_per_visit=reads,
                seconds_per_band=150.0 * reads * len(sides),
                independent_visit_amplitudes=len(c.bands) > 1,
                threshold=threshold,
                pool=c.pool,
                **fit,
                **score,
            )
        )
    return calibration, rows


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        # Combine matched rotating and held-out null controls in the prior and joint panels.
        value = 200.0 if r['axis'] == 'loose_prior_strategy_check' else r['value']
        if r['section'] == 'C':
            value = 0.0
        grouped[(r['axis'], value, r['mode'], r['band_config'], r['nuisance_mode'])].append(r)
    results = []
    for (axis, value, mode, band, nuisance), data in sorted(grouped.items()):
        results.append(
            dict(
                axis=axis,
                value=value,
                mode=mode,
                band_config=band,
                nuisance_mode=nuisance,
                line_flux_erg_cm2_s=data[0]['line_flux_erg_cm2_s'] if data[0]['section'] != 'C' else None,
                n_visits=data[0]['n_visits'],
                pool=data[0]['pool'],
                threshold=data[0]['threshold'],
                **summary(data),
            )
        )
    return results


def domain_bins(data, pop, key, edges, denominator):
    """Hájek domain completeness and additive Horvitz–Thompson density per bin."""
    groups = sorted({r['group'] for r in pop})
    out = []
    for j, (lo, hi) in enumerate(zip(edges, edges[1:])):

        def inside(r):
            return lo <= r[key] and (r[key] < hi or (j == len(edges) - 2 and r[key] == hi))

        subset = [r for r in data if inside(r)]
        weight = sum(r['survey_weight'] for r in subset)
        recovered = [r for r in subset if r['v2re_success']]
        total_rec = sum(r['survey_weight'] for r in recovered)
        out.append(
            dict(
                lo=lo,
                hi=hi,
                n_population=sum(inside(r) for r in pop),
                n_tested=len(subset),
                n_recovered=len(recovered),
                weighted_completeness=total_rec / weight if weight else None,
                tested_wilson95=wilson_interval(len(recovered), len(subset)),
                trial_metrics=summary(subset),
                by_group_density_per_deg2={
                    g: sum(r['survey_weight'] for r in recovered if r['group'] == g) * 2600.0 / denominator
                    for g in groups
                },
            )
        )
    return out


def tfr_analysis(sample, population):
    parent = [r for r in population if r['group'] == 'GI_Halpha' and r['inclination_deg'] >= 30.0]
    index = {r['product_row']: i for i, r in enumerate(parent)}
    mass = np.array([r['log_mstar'] for r in parent])
    truth = np.array([r['v2re_true_km_s'] for r in parent])
    measured = np.full(len(parent), np.nan)
    weights = np.zeros(len(parent))
    for r in sample:
        if r['group'] == 'GI_Halpha' and r['product_row'] in index and r['v2re_success']:
            i = index[r['product_row']]
            measured[i] = r['v_circ_rec_2re_km_s']
            weights[i] = r['survey_weight']
    selected = weights > 0
    fits = {}
    for name, factor in [('at_2re', 1.0), ('asymptotic', 1 / ARC)]:
        opts = dict(min_velocity_km_s=0.0)
        if len(np.unique(mass[selected])) < 2:
            fits[name] = dict(
                truth_all=fit_tully_fisher_relation(mass, truth * factor, **opts),
                truth_selected=None,
                recovered_selected=None,
                total_delta_alpha=None,
                total_delta_beta=None,
                reason='fewer than two distinct selected masses',
            )
            continue
        raw = compare_tully_fisher_bias(mass, truth * factor, selected, measured * factor)
        # Stratification is non-proportional. Inverse inclusion weights separate
        # the selection effect from the deliberately unequal trial allocation.
        design = dict(truth_all=raw['truth_all'])
        for label, velocity in [('truth_selected', truth), ('recovered_selected', measured)]:
            design[label] = fit_tully_fisher_relation(
                mass[selected], velocity[selected] * factor, weights=weights[selected], **opts
            )
        for k in ('alpha', 'beta'):
            design['selection_delta_' + k] = design['truth_selected'][k] - design['truth_all'][k]
            design['measurement_delta_' + k] = design['recovered_selected'][k] - design['truth_selected'][k]
            design['total_delta_' + k] = design['recovered_selected'][k] - design['truth_all'][k]
        fits[name] = dict(**design, unweighted_comparison=raw)
    return dict(n_parent=len(parent), n_selected=int(selected.sum()), **fits)


def catalog_results(rows, population, info):
    lookup = {(r['group'], r['product_row']): r for r in population}
    primary = [r for r in population if r['primary_group'] == r['group']]
    n_pop = Counter(r['sampling_cell'] for r in population)
    forecasts, per_line, bins, tfr = {}, {}, {}, {}
    for mode in MODES:
        trials = [r for r in rows if r['mode'] == mode]
        sample = [r for r in trials if r['vmax'] != 0.0]
        tested = Counter(r['stratum'] for r in sample)
        recovered = Counter(r['stratum'] for r in sample if r['v2re_success'])
        for r in trials:
            obj = lookup[r['band_config'], r['product_row']]
            vc = abs(r['v2re_km_s']) / obj['sin_i'] if obj['sin_i'] > 0 and r['numerical_ok'] else None
            r.update(
                sampling_cell=r['stratum'],
                physical_stratum=obj['stratum'],
                group=obj['group'],
                primary_group=obj['primary_group'],
                log_mstar=obj['log_mstar'],
                mag_z=obj['mag_z'],
                measured_window_flux_erg_cm2_s=obj['line_flux_erg_cm2_s'],
                rest_ew_A=obj['rest_ew_A'],
                v_circ_rec_2re_km_s=vc,
                vmax_rec_km_s=vc / ARC if vc is not None else None,
                v_circ_true_2re_km_s=ARC * r['vmax'],
                survey_weight=n_pop[r['stratum']] / tested[r['stratum']],
            )
        counts = {h: (n, tested[h], recovered[h]) for h, n in n_pop.items()}
        total = info['total_valid_catalog_size']

        def forecast(cells):
            return {
                name: compute_survey_yield_forecast(
                    cells,
                    total_valid_catalog_size=total,
                    reference_surface_density_per_deg2=2600.0,
                    crowding_retention_factor=ret,
                )
                for name, ret in [('isolated', 1.0), ('crowded', 0.85)]
            }

        forecasts[mode] = forecast({h: v for h, v in counts.items() if h.endswith('/primary')})
        per_line[mode] = {
            g: forecast({h: v for h, v in counts.items() if h.split('/')[0] == g})
            for g in info['extracted_by_line']
        }
        unique_trials = [r for r in sample if r['group'] == r['primary_group']]
        bins[mode] = {
            k: domain_bins(unique_trials, primary, k, ed, total)
            for k, ed in [('z', Z_EDGES), ('log_mstar', M_EDGES)]
        }
        tfr[mode] = tfr_analysis(sample, population)
    return dict(
        catalog=info,
        population=population,
        forecasts=forecasts,
        forecasts_per_line=per_line,
        bins=bins,
        tfr=tfr,
        recovery='v2re_success',
        density_normalization='Scalable reference of 2600 galaxies/deg² at z_AB <= 21',
        bin_estimator='Inverse-inclusion weighted completeness; tested_wilson95 covers the unweighted trial rate. '
        'Densities are per redshift bin, isolated; empty trial bins have no completeness estimate.',
        tfr_definition='GI Halpha, i >= 30 deg. At 2Re: abs(V_fit)/sin(i). Asymptotic: divide again '
        'by (2/pi)*atan(2/0.6). Both truth and measurement use the same radius convention.',
    )


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [clean_json(x) for x in obj]
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(clean_json(obj), allow_nan=False, separators=(',', ':')) + '\n')
    tmp.replace(path)


def write_tsv(path, rows):
    tmp = path.with_suffix('.tsv.tmp')
    with tmp.open('w', newline='') as stream:
        w = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), delimiter='\t'
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: json.dumps(clean_json(v), separators=(',', ':'))
                    if isinstance(v, (list, dict, tuple))
                    else v
                    for k, v in r.items()
                }
            )
    tmp.replace(path)


def metadata(args):
    return dict(
        schema='cess.v5.survey_forecast.1',
        seed=args.seed,
        quick=args.quick,
        n_trials=2 if args.quick else 30,
        n_null=6 if args.quick else 100,
        exposure_time_s=150.0,
        xy=XY,
        chips=CHIPS,
        pixel_scale_arcsec=SCALE,
        psf_mode='csst_optical_2d',
        apply_field_distortion=True,
        field_aberration_strength=1.0,
        preset='csst_msc_v3',
        budgets={
            mode: dict(
                sides=exposures(mode)[0],
                n_exposures_per_visit=exposures(mode)[1],
                exposure_time_s=150.0,
                seconds_per_band=len(exposures(mode)[0]) * exposures(mode)[1] * 150.0,
            )
            for mode in (*MODES, 'deep_1v')
        },
        instrumental_config={
            b: dict(
                sky_e_s_pix_by_side={
                    s: visit_instrument(b, s, 1).sky_rate_e_s_pix for s in ('left', 'right')
                },
                dark_e_s_pix=preset(b).dark_current_e_s_pix,
                read_noise_per_read_e=preset(b).read_noise_per_exp_e,
                left=preset(b).left_conf_path.name,
                right=preset(b).right_conf_path.name,
                provenance=preset(b).provenance,
            )
            for b in CHIPS
        },
        nuisance='common systemic velocity per galaxy, arctan rotation; local flat fnu; coupled fixed line ratios',
        ratios='[N II] sum / Halpha=0.35; 6583/6548=2.96; 5007/Hbeta=3; 5007/4959=2.98; unresolved [O II]',
        fitting=dict(
            single_band='Bounded, two-sided Gauss-Newton with Broyden secants; exact optical images; '
            'positive line/continuum amplitudes, per-visit sky, null IRLS weights',
            multiband='fit_multiroll_kinematics_2d; independent visit amplitudes; simplex interpolation of native optical images',
            joint_grid_step=dict(
                zip(('vproj_km_s', 'log_rt_over_re', 'v_sys_km_s', 'sigma_v_km_s'), JOINT_GRID_STEP)
            ),
            rt_over_re=0.6,
            loose_log_re_sigma=0.35,
            loose_pa_sigma_deg=20.0,
            truth_quadrature=[40, 80, 5],
            fit_quadrature=[16, 32, 3],
            cutoff_re=6.0,
            low_index='n<0.5: exact Sérsic/exponential weight ratio; 48/80 minimum fit/truth radial nodes',
            detector_pa='relative PA + reference right grating trace angle; joint-comparison reference GI1',
        ),
        threshold='strict > empirical 98th percentile; independent calibration streams, matched within pool',
        noise='Poisson(line + continuum + sky + dark) + Gaussian read noise, sky/dark mean subtracted',
        software=dict(
            python=platform.python_version(),
            arch=platform.machine(),
            numpy=np.__version__,
            scipy=scipy.__version__,
        ),
    )


def flat_summary(section, result):
    rows = []
    for r in result['summary']:
        entry = dict(section=section, kind='recovery', **{k: v for k, v in r.items() if k != 'rates'})
        for key, rate in r['rates'].items():
            entry.update({key + '_' + k: v for k, v in rate.items()})
        rows.append(entry)
    if section != 'C':
        return rows
    for mode in MODES:
        for pop, estimates in [
            ('unique', result['forecasts'][mode]),
            *result['forecasts_per_line'][mode].items(),
        ]:
            for scenario, estimate in estimates.items():
                rows.append(
                    dict(
                        section=section,
                        kind='yield',
                        mode=mode,
                        population=pop,
                        crowding=scenario,
                        **{k: v for k, v in estimate.items() if k != 'by_stratum'},
                    )
                )
        for axis, bins in result['bins'][mode].items():
            rows.extend(dict(section=section, kind='completeness', mode=mode, axis=axis, **r) for r in bins)
        for convention in ('at_2re', 'asymptotic'):
            tf = result['tfr'][mode][convention]
            for sample in ('truth_all', 'truth_selected', 'recovered_selected'):
                rows.append(
                    dict(
                        section=section,
                        kind='tully_fisher',
                        mode=mode,
                        velocity=convention,
                        sample=sample,
                        **(tf[sample] or {}),
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', '--out', type=Path, default=OUT)
    parser.add_argument('--product', '--catalog', type=Path, default=PRODUCT)
    parser.add_argument('--only', nargs='+', choices=list(FILES), default=list(FILES))
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--seed', type=int, default=20261202)
    args = parser.parse_args()
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = metadata(args)
    flat = []
    cases = []
    for section in dict.fromkeys(args.only):
        if section == 'C':
            chosen, population, info = catalog_cases(args.product, args.quick, args.seed)
            cases.extend(chosen)
        else:
            cases.extend(cases_ab(section))
    jobs = jobs_for(cases, args.seed, args.quick)
    print(f'{len(jobs)} batches, {sum(len(t) for g,_ in jobs for _,t in g)} fits', flush=True)
    with ProcessPoolExecutor(max_workers=7) as pool:
        records = [r for batch in pool.map(fit_group, jobs) for r in batch]
    for section in dict.fromkeys(args.only):
        calibration, rows = score_records(
            sorted(
                (r for r in records if r[0].section == section), key=lambda r: (key_for(r[0]), r[1], r[2])
            )
        )
        stats = summarize(rows)
        result = dict(metadata=meta, calibration=calibration, summary=stats, trials=rows)
        if section == 'C':
            result.update(catalog_results(rows, population, info))
            write_tsv(args.output / 'catalog_trials.tsv', rows)
        write_json(args.output / (FILES[section] + '.json'), result)
        flat.extend(flat_summary(section, result))
    # Preserve compatible sections when benchmarks are run incrementally.
    for section, stem in FILES.items():
        path = args.output / (stem + '.json')
        if section not in args.only and path.is_file():
            previous = json.loads(path.read_text())
            if previous['metadata'] == clean_json(meta):
                flat.extend(flat_summary(section, previous))
    write_tsv(args.output / 'summary_v5.tsv', flat)
    print(f'Elapsed {perf_counter()-start:.2f} s', flush=True)


if __name__ == '__main__':
    main()
