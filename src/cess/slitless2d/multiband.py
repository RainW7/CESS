"""Independent line amplitudes and registration, shared projected rotation grid."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import combinations, islice
import math

import numpy as np

from . import recentering as rec
from .diagnostics import SelectionRule, calibrate_selection_rule, evaluate_selection_rule
from .source import ROTATION_PROFILES

__all__ = ['select_valid_band_exposures', 'fit_multiband_kinematics_2d', 'calibrate_multiband_fpr']


def select_valid_band_exposures(exposures, *, min_per_side=1, max_roll_span_deg=5.,
                                 split_x=3685., geometry_checker=None) -> dict:
    """Select equal left/right samples on the shortest arc of roll axes (mod 180)."""
    if (not isinstance(min_per_side, (int, np.integer)) or min_per_side < 1
            or not np.isfinite([split_x, max_roll_span_deg]).all() or max_roll_span_deg < 0):
        raise ValueError('Require positive integer min_per_side and finite split and nonnegative span')
    rows = list(exposures)
    valid = []
    for index, exp in enumerate(rows):
        ok = (geometry_checker(exp) if geometry_checker is not None else
              exp.get('usable', exp.get('core_safe', True) and exp.get('spectral_inside', True)))
        if not ok:
            continue
        x = float(exp['x'] if 'x' in exp else exp['source_xy'][0])
        angle = float(exp['angle'])
        if not np.isfinite([x, angle]).all():
            raise ValueError('Valid exposures require finite x and angle')
        obs = exp.get('obs_id', exp.get('obsID', index))
        key = (0, int(obs), index) if isinstance(obs, (int, np.integer)) else (1, str(obs), index)
        valid.append((key, x >= split_x, angle % 180.))
    valid.sort()
    n_right = sum(right for _, right, _ in valid)
    best = None
    # Every minimum arc starts on an observed axis. Include ties at both ends
    # before selecting by ID, without enumerating combinations of exposures.
    if min(n_right, len(valid)-n_right) >= min_per_side:
        for start in sorted({angle for _, _, angle in valid}):
            sides = [[((a-start) % 180., key) for key, right, a in valid if right == side]
                     for side in (False, True)]
            span = max(sorted(side)[min_per_side-1][0] for side in sides)
            if span <= max_roll_span_deg:
                keys = tuple(k for side in sides
                             for k in islice((key for d, key in side if d <= span), min_per_side))
                if best is None or (span, keys) < best:
                    best = span, keys
    return dict(selected=[] if best is None else [rows[k[-1]] for k in best[1]],
                n_input=len(rows), n_valid=len(valid), n_rejected_geometry=len(rows)-len(valid),
                n_left_valid=len(valid)-n_right, n_right_valid=n_right,
                roll_span_deg=None if best is None else best[0], has_paired=best is not None)


def _summary(chi, vg, rg, re, profile, dof, discord):
    i, j = np.unravel_index(chi.argmin(), chi.shape)
    v, rt, minimum = float(vg[i]), float(rg[j]), float(chi[i, j])
    return dict(rec._grid_diagnostics(vg, rg, chi, re, profile), status='ok', ok=True, bad_fit=False,
                vproj_km_s=v, rt_pixel=rt, rt_over_re=rt/re, re_pixel=re,
                v2re_km_s=float(rec._rotation_curve_eval(2*re, v, rt, profile)),
                chi2_grid=chi, chi2=minimum, dof=dof, D=discord, discordance=discord,
                z_resid=(minimum-dof)/math.sqrt(2*dof))


def _amplitudes(views, result, index):
    """Use the fitted coefficients or profile only the newly selected joint cell."""
    if index == result['chi2_grid'].argmin():
        pairs = np.column_stack((result['continuum_amplitudes'], result['background_offsets_e']))
        return np.r_[result['line_amplitude'], pairs.ravel()]
    chosen = [replace(view, line=view.bank[..., index]) for view in views]
    shifted = rec._shifted(chosen, result['v_sys_km_s'], result['offsets_xy_pix'])
    return rec._profile(chosen, shifted)[1][:, 0]


def _fisher(views, result, amplitudes, index, blind):
    """Fisher at one *common* grid cell, ordered V, ln Rt, then local nuisances."""
    vg, rg = result['vproj_grid'], result['rt_grid']
    i, j = divmod(index, len(rg))
    chosen, derivatives = [], []
    for view in views:
        bank = view.bank.reshape(*view.data.shape, len(vg), len(rg))
        dv = np.gradient(bank[..., j], vg, axis=-1)[..., i]
        dr = np.gradient(bank[..., i, :], np.log(rg), axis=-1)[..., j]
        derivatives.append(np.stack((dv, dr), axis=-1))
        chosen.append(replace(view, line=bank[..., i, j]))
    jac, _ = rec._registration_system(
        chosen, result['v_sys_km_s'], result['offsets_xy_pix'], amplitudes,
        result.get('prior_sigmas_xy_pix'), np.inf, blind, derivatives)
    if not blind:
        jac = np.delete(jac, 3, axis=1)  # systemic velocity is fixed
    return jac.T @ jac


def _covariance(result, fishers, profile):
    # Embed each block with common leading columns and disjoint nuisance columns.
    size = 2 + sum(len(h)-2 for h in fishers)
    total = np.zeros((size, size))
    start = 2
    for h in fishers:
        stop = start+len(h)-2
        indices = np.r_[0:2, start:stop]
        total[np.ix_(indices, indices)] += h
        start = stop
    result.update(rec._velocity_errors(total, result['vproj_km_s'], result['rt_pixel'],
                                       np.array([2*result['re_pixel']]), profile),
                  schur_covariance=rec._schur_covariance(total))


def _fit_band(views, vg, rg, re, profile, blind, limit, prior, covariance):
    """Prepare templates once, retaining them for evaluation at the common minimum."""
    first = views[0]
    if re is None:
        re = first.get('re_pixel', getattr(first.get('renderer'), 'stellar_re_pixel', None))
    if re is None or not 0 < re < np.inf:
        raise ValueError('A positive stellar re_pixel is required')
    if vg is None:
        vg = first.get('vproj_grid', np.arange(-360., 361., 30.))
    if rg is None:
        rg = first.get('rt_grid', re*np.array([.3, .6, 1., 1.6]))
    vg, rg = np.asarray(vg, float), np.asarray(rg, float)
    if (any(a.ndim != 1 or not a.size or not np.isfinite(a).all() or np.unique(a).size != a.size
            for a in (vg, rg)) or np.any(rg <= 0) or covariance and min(len(vg), len(rg)) < 2):
        raise ValueError('Require distinct finite grid points, positive Rt and two points per axis for errors')
    for view in views:
        if any(not np.array_equal(view.get(k, g), g) for k, g in [('rt_grid', rg), ('vproj_grid', vg)]):
            raise ValueError('Inconsistent template grid in band')
        if getattr(view.get('renderer'), 'rotation_profile', profile) != profile:
            raise ValueError('Renderer and requested rotation profiles differ')
    if blind:
        prepared = [rec._prepare(view, (vg, rg)) for view in views]
        # Pass pre-rendered templates so registration and Fisher calculations
        # share exactly the same bank, including renderer-only inputs.
        cached = [dict(view, line_bank=p.bank, line_template=p.line)
                  for view, p in zip(views, prepared)]
        result = rec.fit_blind_recentered_profile(
            cached, vproj_grid=vg, rt_grid=rg, re_pixel=re, rotation_profile=profile,
            v_sys_limit_km_s=limit, prior_sigma_xy_pix=prior, compute_schur_covariance=False)
        if (result.get('status') != 'ok' or not result.get('ok', True) or result.get('bad_fit')
                or result.get('line_amplitude') is None or not 0 < result['line_amplitude'] < np.inf):
            raise ValueError('Blind fit failed')
        result.update(ok=True, re_pixel=re)
    else:
        prepared = [rec._prepare({'dispersion_vector': (0., 0.), **view}, (vg, rg)) for view in views]
        shifted = [(p.bank, p.cont) for p in prepared]
        costs, amps = rec._profile(prepared, shifted)
        best = int(costs.argmin())
        dof = sum(np.count_nonzero(p.weight) for p in prepared)-3-2*len(prepared)
        if dof <= 0 or not 0 < amps[0, best] < np.inf or not np.isfinite(costs).all():
            raise ValueError('Invalid fixed-registration profile')
        independent = sum(rec._profile([p], [s])[0].min() for p, s in zip(prepared, shifted))
        result = _summary(costs.reshape(len(vg), len(rg)), vg, rg, re, profile, dof,
                          max(0., float(costs[best]-independent)))
        result.update(line_amplitude=float(amps[0, best]), continuum_amplitudes=amps[1::2, best],
                      background_offsets_e=amps[2::2, best], v_sys_km_s=0., max_offset_pix=0.,
                      offsets_xy_pix=np.zeros((len(views), 2)))
    if covariance:
        best = int(result['chi2_grid'].argmin())
        h = _fisher(prepared, result, _amplitudes(prepared, result, best), best, blind)
        _covariance(result, [h], profile)
    return result, prepared


def _mismatch(a, b):
    dv = b['v2re_km_s']-a['v2re_km_s']
    sigma = math.hypot(a.get('v2re_err_km_s', math.nan), b.get('v2re_err_km_s', math.nan))
    lo, hi = a['v2re_interval_km_s']
    left, right = b['v2re_interval_km_s']
    return dict(delta_v2re_km_s=dv, delta_vproj_km_s=b['vproj_km_s']-a['vproj_km_s'],
                D_cross=max(0., float((a['chi2_grid']+b['chi2_grid']).min()-(a['chi2']+b['chi2']))),
                sign_consistent=bool(np.sign(a['v2re_km_s']) == np.sign(b['v2re_km_s'])),
                intervals_overlap=max(left, lo) <= min(right, hi),
                mismatch_sigma=abs(dv)/sigma if 0 < sigma < np.inf else None)


def fit_multiband_kinematics_2d(
    band_visits, *, vproj_grid=None, rt_grid=None, re_pixel=None, rotation_profile='arctan',
    independent_band_amplitudes=True, fallback_to_single_band=True, fit_blind_recentering=False,
    v_sys_limit_km_s=1800., prior_sigma_xy_pix=None, compute_schur_covariance=False,
    check_line_kinematic_mismatch=True, joint_selection_rule=None, single_band_selection_rules=None,
) -> dict:
    """Profile signed V (km/s) and Rt (pix) for independent bands.

    Views follow fit_blind_recentered_profile. Supply stellar Re explicitly or
    via the renderer or view. Include V=0 in the grid for null detection.
    Pair keys follow the input mapping order. Blind grids condition on each
    band's recovered registration, with registration marginalized for errors.
    """
    if not independent_band_amplitudes or rotation_profile not in ROTATION_PROFILES:
        raise ValueError('Require independent band amplitudes and a supported rotation profile')
    bands, banks, failed = {}, {}, {}
    for name, views in band_visits.items():
        if not views or any(not v.get('usable', True) or not v.get('geometry_ok', True) for v in views):
            failed[name] = 'edge'
        else:
            try:
                fit, prepared = _fit_band(
                    views, vproj_grid, rt_grid, re_pixel, rotation_profile, fit_blind_recentering,
                    v_sys_limit_km_s, prior_sigma_xy_pix, compute_schur_covariance)
                bands[name] = fit
                banks[name] = prepared
            except (np.linalg.LinAlgError, FloatingPointError, ValueError, RuntimeError) as exc:
                failed[name] = 'fit_failed'
                bands[name] = dict(reason=str(exc))
        if name in failed:
            bands.setdefault(name, {}).update(status=failed[name], bad_fit=True, ok=False)
    active = list(banks)
    fallback = bool(active and failed and fallback_to_single_band)
    meta = dict(active_bands=active, failed_bands=failed, band_results=bands,
                fallback_triggered=fallback, fallback_reason=', '.join(
                    f'{k}: {v}' for k, v in failed.items()) if fallback else None)
    if not active or failed and not fallback:
        return dict(meta, status='fit_failed' if 'fit_failed' in failed.values() else 'edge',
                    ok=False, bad_fit=True, selected_q=False)
    first = bands[active[0]]
    if len(active) == 1:
        result = dict(first, D_cross=0.)
        rule = single_band_selection_rules
        if isinstance(rule, Mapping):
            rule = rule.get(active[0])
    else:
        fits = [bands[b] for b in active]
        if any(not np.array_equal(fit[k], first[k]) for fit in fits[1:]
               for k in ('vproj_grid', 'rt_grid', 're_pixel')):
            raise ValueError('Joint profiles require identical grids and stellar Re')
        joint = sum(f['chi2_grid'] for f in fits)
        cross = max(0., float(joint.min()-sum(f['chi2'] for f in fits)))
        dof = sum(f['dof'] for f in fits)+2*(len(active)-1)
        result = _summary(joint, first['vproj_grid'], first['rt_grid'], first['re_pixel'],
                          rotation_profile, dof, max(cross, *(f['D'] for f in fits)))
        best = int(joint.argmin())
        amplitudes = {b: _amplitudes(banks[b], bands[b], best) for b in active}
        result.update(D_cross=cross, line_amplitudes={b: float(amplitudes[b][0]) for b in active})
        if compute_schur_covariance:
            fishers = [_fisher(banks[b], bands[b], amplitudes[b], best, fit_blind_recentering)
                       for b in active]
            _covariance(result, fishers, rotation_profile)
        if check_line_kinematic_mismatch:
            result['band_kinematic_mismatch'] = {
                (a, b): _mismatch(bands[a], bands[b]) for a, b in combinations(active, 2)}
        rule = joint_selection_rule
    if rule is not None:
        selection = evaluate_selection_rule(result, rule)
        result.update(selection=selection, selected_q=selection['selected_q'])
    return dict(result, **meta)


def _null_calibration(statics, target, domain):
    # With a strict '>' detector, ties at the empirical quantile are rejected.
    rows = list(statics)
    values = []
    for row in rows:
        if isinstance(row, Mapping):
            if row.get('status', 'ok') != 'ok' or row.get('bad_fit') or not row.get('ok', True):
                continue
            row = row.get('delta_chi2_null', row.get('delta_chi2', row.get('delta_chi2_rot', row.get('dq'))))
        if row is not None and np.isfinite(row):
            values.append(float(row))
    if not values:
        raise ValueError('Require finite static null statistics')
    values.sort(reverse=True)
    allowed = math.floor(target*len(rows))
    cut = max(0., values[allowed]) if allowed < len(values) else 0.
    rule = SelectionRule(detect_threshold=cut, velocity_domain_km_s=domain)
    count = sum(x > cut for x in values)
    return dict(best_rule=rule, best_metrics=dict(static_fpr=count/len(rows)),
                method='empirical_null', n_total=len(rows), n_valid=len(values), n_detected=count)


def calibrate_multiband_fpr(joint_statics, single_band_statics, *, target_fpr=.01,
                            detect_grid=None, width_grid=None, discord_grid=None, z_max_grid=None,
                            joint_rotators=None, single_band_rotators=None,
                            velocity_domain_km_s=(-360., 360.)) -> dict:
    """Calibrate separate detection-only (static) or full-Q (with rotators) rates.

    Static-only inputs may also be numeric delta chi-square samples. Rates
    include failed opportunities in the denominator, as in Phase B.
    """
    if not 0 <= target_fpr <= 1:
        raise ValueError('target_fpr must lie in [0,1]')
    grids = dict(detect_grid=detect_grid, width_grid=width_grid,
                 discord_grid=discord_grid, z_max_grid=z_max_grid)
    options = {k: tuple(v) for k, v in grids.items() if v is not None}
    out = {}
    for key, statics, rotators in [('joint', joint_statics, joint_rotators),
                                    ('single_band', single_band_statics, single_band_rotators)]:
        if rotators is None:
            cal = _null_calibration(statics, target_fpr, velocity_domain_km_s)
        else:
            cal = calibrate_selection_rule(rotators, statics, target_static_fpr=target_fpr,
                                           velocity_domain_km_s=velocity_domain_km_s, **options)
        rule = cal['best_rule']
        if rule is None:
            raise ValueError(f'No feasible {key} selection rule in calibration grid')
        out[key+'_calibration'] = cal
        out[key+'_rule'] = rule
        out[key+'_fpr'] = cal['best_metrics']['static_fpr']
        out['detect_threshold_'+('joint' if key == 'joint' else 'single')] = rule.detect_threshold
    return out
