"""Truth-free profile diagnostics and selection, followed by injection scoring.

Velocities are signed and in km/s. Profile intervals are discrete grid
envelopes. Selection calibration and validation should use disjoint samples.
"""
from dataclasses import dataclass
import hashlib
from itertools import product
import math

import numpy as np


def normalize_rng_key(*key_parts) -> tuple:
    """Lossless typed keys. Use a literal string tag for a missing/NaN value."""
    def encode(x):
        if x is None:
            return ('none',)
        if isinstance(x, (bool, np.bool_)):
            return ('bool', bool(x))
        if isinstance(x, (int, np.integer)):
            return ('number', int(x), 1)
        if isinstance(x, (float, np.floating)):
            if not np.isfinite(x):
                raise ValueError('Use an explicit string tag for nonfinite RNG keys')
            a, b = x.as_integer_ratio()
            return ('number', int(a), int(b))
        if isinstance(x, str):
            return ('str', str(x))
        if isinstance(x, bytes):
            return ('bytes', bytes(x))
        if isinstance(x, (tuple, list)):
            return ('tuple' if isinstance(x, tuple) else 'list', normalize_rng_key(*x))
        raise TypeError(f'Unsupported RNG key type {type(x).__name__}')
    return tuple(map(encode, key_parts))


def deterministic_rng(seed, *key_parts) -> np.random.Generator:
    """Derive an independent stream from the complete key, without process state."""
    key = normalize_rng_key(seed), normalize_rng_key(*key_parts)
    digest = hashlib.sha256(repr(key).encode('utf-8')).digest()
    return np.random.default_rng(int.from_bytes(digest, 'big'))


def detect_multimodal_profile(velocity_grid, profile_chi2, *, interval_delta=3.841459,
                              secondary_delta=6.0, min_separation_km_s=60.0,
                              min_barrier_delta=0.5) -> dict:
    """Find discrete interval islands and distinct wells, including endpoints.

    A flat minimum is represented by its central sample. Retain wells in
    increasing chi-square order, requiring separation from every deeper well.
    """
    v, chi = np.asarray(velocity_grid, float), np.asarray(profile_chi2, float)
    cuts = np.array([interval_delta, secondary_delta, min_separation_km_s, min_barrier_delta])
    if (v.ndim != 1 or not v.size or v.shape != chi.shape or not np.isfinite([v, chi]).all()
            or np.any(np.diff(v) <= 0) or not np.isfinite(cuts).all() or np.any(cuts < 0)):
        raise ValueError('Require increasing finite velocities, matching chi2 and nonnegative cuts')
    d = chi - chi.min()
    inside = np.flatnonzero(d <= interval_delta)
    islands = [(float(v[g[0]]), float(v[g[-1]]))
               for g in np.split(inside, np.flatnonzero(np.diff(inside) > 1)+1)]
    lo, hi = islands[0][0], islands[-1][1]
    edges = np.r_[0, np.flatnonzero(np.diff(d))+1, len(d)]
    candidates = [(a+b-1)//2 for a, b in zip(edges, edges[1:])
                  if d[a] <= secondary_delta and (not a or d[a] < d[a-1])
                  and (b == len(d) or d[a] < d[b])]
    minima = []
    for i in sorted(candidates, key=d.__getitem__):
        if all(abs(v[i]-v[j]) >= min_separation_km_s and
               d[min(i, j):max(i, j)+1].max()-d[i] >= min_barrier_delta for j in minima):
            minima.append(i)
    second = minima[1] if len(minima) > 1 else None
    return dict(interval_islands=islands, n_interval_islands=len(islands),
                interval_lo_km_s=lo, interval_hi_km_s=hi, interval_width_km_s=hi-lo,
                n_local_minima=len(minima), primary_v_km_s=float(v[minima[0]]),
                secondary_v_km_s=None if second is None else float(v[second]),
                secondary_delta_chi2=None if second is None else float(d[second]),
                sign_ambiguous=lo < 0 < hi, is_multimodal=len(islands) > 1 or second is not None)


def _stamps(values):
    if isinstance(values, np.ndarray) and values.ndim == 2:
        return [values]
    if isinstance(values, (list, tuple)) and len(values) and np.ndim(values[0]) == 1:
        return [np.asarray(values)]
    return list(values)


def compute_soft_residual_z(observations, models, variances, *, dof, soft_var_fraction=0.0,
                            pixel_masks=None, edf=1.0) -> dict:
    """Pearson residual statistic on included pixels in electrons and electron²."""
    if not np.isfinite([dof, soft_var_fraction, edf]).all() or min(soft_var_fraction, edf) < 0:
        raise ValueError('Require finite dof, nonnegative edf and fractional softening')
    obs = _stamps(observations)
    masks = [None]*len(obs) if pixel_masks is None else _stamps(pixel_masks)
    chi, count = 0., 0
    for y, m, var, mask in zip(obs, _stamps(models), _stamps(variances), masks, strict=True):
        y, m, var = (np.asarray(x, float) for x in (y, m, var))
        use = np.ones_like(y, bool) if mask is None else np.asarray(mask, bool)
        if y.ndim != 2 or not y.shape == m.shape == var.shape == use.shape:
            raise ValueError('Require matching 2D stamps and masks')
        y, m, var = y[use], m[use], var[use]
        if not np.isfinite([y, m, var]).all() or (var <= 0).any():
            raise ValueError('Active pixels require finite values and positive variance')
        chi += float(np.sum((y-m)**2 / (var + (soft_var_fraction*np.maximum(m, 0.))**2)))
        count += y.size
    if not count:
        raise ValueError('No included pixels')
    nu = max(1., float(dof)-max(0., float(edf)-1.))
    return dict(chi2_soft=chi, dof_effective=nu, reduced_chi2_soft=chi/nu,
                z_soft=(chi/nu-1.)*math.sqrt(nu/2.))


@dataclass(frozen=True)
class SelectionRule:
    """Joint quality cuts. Disabling cross-view consistency requires explicit opt-in."""
    detect_threshold: float = 3.841459
    max_interval_width_km_s: float = 200.
    max_discordance: float | None = 25.
    max_z_resid: float = 3.
    soft_var_fraction: float = 0.
    require_interior: bool = True
    velocity_domain_km_s: tuple[float, float] = (-360., 360.)
    reject_multimodal: bool = False
    allow_unbounded_discordance: bool = False

    def __post_init__(self):
        d = self.max_discordance
        if d is None or not np.isfinite(d):
            if not self.allow_unbounded_discordance:
                raise ValueError('max_discordance must be finite unless explicitly disabled')
        elif d < 0:
            raise ValueError('max_discordance must be nonnegative')
        lo, hi = self.velocity_domain_km_s
        cuts = [self.detect_threshold, self.max_interval_width_km_s, self.soft_var_fraction]
        if not np.isfinite([*cuts, lo, hi, self.max_z_resid]).all() or min(cuts) < 0 or lo >= hi:
            raise ValueError('Invalid thresholds or velocity domain')


def _number(value):
    return math.nan if value is None else float(value)


def _interval(row):
    pair = row.get('v2re_interval_km_s')
    if pair is None:
        pair = row.get('interval_lo_km_s'), row.get('interval_hi_km_s')
    return tuple(map(_number, pair))


def _fit_ok(row, ok_key='ok'):
    amp = _number(row.get('line_amplitude', 1.))
    return (row.get('status') in ('ok', None) and math.isfinite(amp) and amp > 0
            and not any(row.get(k, False) for k in ('bad_fit', 'map_failed', 'early_stopped'))
            and all(row.get(k, True) for k in (ok_key, 'optimizer_success', 'null_optimizer_success'))
            and all(math.isfinite(_number(row[k])) for k in
                    ('v2re_km_s', 'vproj_km_s', 'rt_pixel', 'chi2', 'interval_width_km_s')
                    if k in row))


def _residual(row, fs):
    # Precomputed values can be supplied for a calibration sweep without images.
    table = row.get('z_soft_by_fs', row.get('z_soft_by_fraction'))
    if table is not None:
        return _number(table.get(fs, table.get(str(fs))))
    if 'z_soft' in row and row.get('soft_var_fraction', fs) == fs:
        return _number(row['z_soft'])
    if fs == 0 and 'z_resid' in row:
        return _number(row['z_resid'])
    if 'observations' in row and 'variances' in row:
        return compute_soft_residual_z(
            row['observations'], row.get('models', row.get('model_images')), row['variances'],
            dof=row['dof'], soft_var_fraction=fs, pixel_masks=row.get('pixel_masks'),
            edf=row.get('edf', 1.))['z_soft']
    return math.nan


def _quality_metrics(r, fs, domain, bounded=True):
    dq = _number(r.get('delta_chi2_null', r.get('delta_chi2_rot', r.get('dq'))))
    d = _number(r.get('discordance', r.get('D')))
    lo, hi = _interval(r)
    z = _residual(r, fs) if _fit_ok(r) else math.nan
    ok = (all(map(math.isfinite, (dq, lo, hi, z))) and lo <= hi
          and (not bounded or math.isfinite(d) and d >= 0))
    multi = r.get('multimodal', False)
    multi = bool(r.get('is_multimodal', multi.get('is_multimodal') if isinstance(multi, dict) else multi))
    a, b = domain
    interior = (lo * hi > 0) and (a < lo <= hi < b) and not r.get('velocity_boundary', False)
    return ok, interior, multi, dq, hi-lo, d, z


def evaluate_selection_rule(record, rule: SelectionRule) -> dict:
    """Apply Q without truth information. Invalid fits cannot be detections."""
    bounded = rule.max_discordance is not None and math.isfinite(rule.max_discordance)
    ok, interior, multi, dq, width, d, z = _quality_metrics(
        record, rule.soft_var_fraction, rule.velocity_domain_km_s, bounded)
    gates = dict(ok=ok, detected=bool(ok and dq > rule.detect_threshold),
                 interior=bool(interior), width_ok=bool(0 <= width <= rule.max_interval_width_km_s),
                 discord_ok=bool(not bounded or 0 <= d <= rule.max_discordance),
                 z_ok=bool(z <= rule.max_z_resid), multimodal_ok=not (rule.reject_multimodal and multi))
    failed = tuple(k for k, passed in gates.items() if not passed and (k != 'interior' or rule.require_interior))
    return dict(**gates, multimodal=multi, selected_q=not failed, failed_gates=failed)


def sign_aligned_velocity_error(v_fit, v_true) -> np.ndarray:
    """Positive values mean overestimated speeds for either rotation sign."""
    fit, truth = np.broadcast_arrays(np.asarray(v_fit, float), np.asarray(v_true, float))
    valid = np.isfinite(fit) & np.isfinite(truth) & (truth != 0)
    return np.sign(truth)*np.subtract(fit, truth, out=np.full(truth.shape, np.nan), where=valid)


def _accurate(fit, truth, absolute, relative):
    return (fit*truth > 0) & (np.abs(fit-truth) <= np.maximum(absolute, relative*np.abs(truth)))


def _weights(rows, key):
    w = np.array([_number(r.get(key, 1.)) if key else 1. for r in rows], float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Weights must be finite and nonnegative')
    return w


def _median(x, w):
    order = np.argsort(x)
    c = np.cumsum(w[order])
    i = np.searchsorted(c, c[-1]/2)
    j = np.searchsorted(c, c[-1]/2, side='right')
    return float((x[order[i]]+x[order[j]])/2)


def summarize_kinematics_population(records, *, truth_key='true_v2_km_s', fit_key='v2re_km_s',
                                    q_key='selected_q', ok_key='ok', cover_key='interval_covers_truth',
                                    multimodal_key='is_multimodal', weight_key=None,
                                    accuracy_abs_tol_km_s=35., accuracy_rel_tol=.20) -> dict:
    """Count opportunities, valid fits and selections separately.

    Counts are rows. Rates and error summaries use optional nonnegative weights.
    Wilson limits use actual trials for equal weights and the Kish effective
    sample size approximation for unequal weights. Missing coverage counts as
    a miss unless recoverable from interval endpoints.
    """
    from .recovery import wilson_interval

    rows = list(records)
    t = np.array([float(r[truth_key]) for r in rows])
    if not np.isfinite(t).all():
        raise ValueError('Population truth must be finite')
    f = np.array([_number(r.get(fit_key)) for r in rows])
    w = _weights(rows, weight_key)
    ok = np.isfinite(f) & np.array([_fit_ok(r, ok_key) for r in rows], bool)
    q = ok & np.array([r.get(q_key, False) for r in rows], bool)
    def covered(r, truth):
        if cover_key in r:
            return r[cover_key]
        lo, hi = _interval(r)
        return lo <= truth <= hi

    cov = ok & np.array([covered(r, truth) for r, truth in zip(rows, t)], bool)
    multi = np.array([r.get(multimodal_key, False) for r in rows], bool)
    accurate = q & _accurate(f, t, accuracy_abs_tol_km_s, accuracy_rel_tol)
    rot, static = t != 0, t == 0
    valid, chosen = rot & ok, rot & q
    err = sign_aligned_velocity_error(f, t)

    def rate(name, event, base):
        weights = w[base & (w > 0)]
        hits = event[base & (w > 0)]
        if not weights.size:
            p, ci = math.nan, None
        elif np.ptp(weights) == 0:
            p, ci = float(hits.mean()), wilson_interval(int(hits.sum()), hits.size)
        else:
            p = float(np.average(hits, weights=weights))
            n = weights.sum()**2/(weights@weights)
            z = 1.959963984540054
            center = (p*n+z*z/2)/(n+z*z)
            half = z*math.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
            ci = [float(max(0., center-half)), float(min(1., center+half))]
        return {name: p, name+'_ci95': ci}

    def errors(tag, use):
        use = use & (w > 0)
        x, wt = err[use], w[use]
        med = _median(x, wt) if x.size else math.nan
        return {f'rmse_{tag}_km_s': math.sqrt(np.average(x*x, weights=wt)) if x.size else math.nan,
                f'sign_aligned_bias_median_{tag}_km_s': med,
                f'sign_aligned_bias_mean_{tag}_km_s': float(np.average(x, weights=wt)) if x.size else math.nan,
                f'sign_aligned_mad_{tag}_km_s': _median(abs(x-med), wt) if x.size else math.nan}

    return dict(
        all_opportunities=dict(n_total=int(rot.sum()), n_valid=int(valid.sum()), n_selected_q=int(chosen.sum()),
                               n_accurate_q=int(accurate.sum()), **rate('yield_all', accurate, rot),
                               **rate('coverage_all', cov, rot)),
        valid_fits=dict(n_valid=int(valid.sum()), **rate('coverage_valid', cov, valid), **errors('valid', valid)),
        q_selected=dict(n_selected_q=int(chosen.sum()), **rate('accuracy_given_q', accurate, chosen),
                        **rate('coverage_q', cov, chosen), **errors('q', chosen),
                        multimodal_fraction_q=rate('multi', multi, chosen)['multi']),
        static_controls=dict(n_static_total=int(static.sum()), n_static_valid=int((static & ok).sum()),
                             n_static_selected_q=int((static & q).sum()), **rate('fpr_all', q, static),
                             **rate('fpr_valid', q, static & ok)))


def compare_methods_common_q(records_a, records_b, *, id_keys=('id',), truth_key='true_v2_km_s',
                             fit_key='v2re_km_s', q_key='selected_q') -> dict:
    """Paired rotating targets only. Delta is B minus A and bias is the median."""
    def index(records):
        result = {}
        for r in records:
            key = tuple(r[k] for k in id_keys)
            if key in result:
                raise ValueError(f'Duplicate target {key}')
            result[key] = r
        return result

    a, b = index(records_a), index(records_b)
    ids = []
    for k in a:
        if k in b:
            if not np.isfinite(a[k][truth_key]) or a[k][truth_key] != b[k][truth_key]:
                raise ValueError(f'Inconsistent truth for {k}')
            if a[k][truth_key] != 0:
                ids.append(k)
    qa, qb = ({k for k in ids if rows[k].get(q_key, False) and _fit_ok(rows[k])
               and math.isfinite(_number(rows[k].get(fit_key)))} for rows in (a, b))
    both = [k for k in ids if k in qa and k in qb]
    out = dict(n_matched=len(ids), n_q_a=len(qa), n_q_b=len(qb), n_common_q=len(both),
               n_only_a=len(qa-qb), n_only_b=len(qb-qa))
    for label, rows in [('a', a), ('b', b)]:
        err = sign_aligned_velocity_error([rows[k][fit_key] for k in both], [a[k][truth_key] for k in both])
        out[f'common_q_rmse_{label}_km_s'] = math.sqrt(np.mean(err**2)) if both else math.nan
        out[f'common_q_sign_aligned_bias_{label}_km_s'] = float(np.median(err)) if both else math.nan
        out[f'common_q_mae_{label}_km_s'] = float(abs(err).mean()) if both else math.nan
    out['common_q_delta_rmse_km_s'] = out['common_q_rmse_b_km_s']-out['common_q_rmse_a_km_s']
    return out


def calibrate_selection_rule(rotators, statics, *, morphology_mismatches=None,
                             registration_perturbations=None, detect_grid=(3.841459, 6.634897, 9.),
                             width_grid=(160., 200., 260.), discord_grid=(10., 20., 30.),
                             z_max_grid=(3., 5., 8.), soft_fs_grid=(0.,), target_static_fpr=.02,
                             max_mismatch_accept_rate=.05, max_reg_static_fpr=None,
                             accuracy_abs_tol_km_s=35., accuracy_rel_tol=.20,
                             velocity_domain_km_s=(-360., 360.), reject_multimodal=False) -> dict:
    """Maximize weighted accurate yield subject to all supplied control rates.

    Rows accept a 'weight' and signed 'true_v2_km_s'. Registration rows are
    split by truth. For an f_s sweep provide z_soft_by_fs or observations,
    models, variances and dof. All rates include failed opportunities.
    """
    reg = list(registration_perturbations) if registration_perturbations is not None else []

    def truth(r):
        return _number(r.get('true_v2_km_s', r.get('v2re_true_km_s')))

    cohorts = dict(rotators=list(rotators), statics=list(statics),
                   morphology_mismatches=[] if morphology_mismatches is None else list(morphology_mismatches),
                   reg_statics=[r for r in reg if truth(r) == 0],
                   reg_rotators=[r for r in reg if truth(r) != 0])
    weights = {k: _weights(rows, 'weight') for k, rows in cohorts.items()}
    diagnostics = {}
    accurate = {}
    for k, rows in cohorts.items():
        total = float(weights[k].sum())
        if not total and (rows or k in ('rotators', 'statics')):
            raise ValueError(f'{k} requires positive total weight')
        diagnostics[k] = dict(n_total=len(rows), weight_sum=total)
        if k == 'statics' and any(truth(r) != 0 for r in rows
                                  if 'true_v2_km_s' in r or 'v2re_true_km_s' in r):
            raise ValueError('Static controls require zero velocity truth')
        if k in ('rotators', 'reg_rotators'):
            t = np.array([truth(r) for r in rows])
            if not np.isfinite(t).all() or (t == 0).any():
                raise ValueError(f'{k} requires finite rotating truth')
            f = np.array([_number(r.get('v2re_km_s')) for r in rows])
            accurate[k] = _accurate(f, t, accuracy_abs_tol_km_s, accuracy_rel_tol)
    limits = [target_static_fpr, max_mismatch_accept_rate, max_reg_static_fpr]
    if any(x is not None and not 0 <= x <= 1 for x in limits):
        raise ValueError('Rate constraints must lie in [0,1]')
    if max_reg_static_fpr is not None and not cohorts['reg_statics']:
        raise ValueError('Registration FPR constraint requires perturbed static controls')
    grid = list(product(detect_grid, width_grid, discord_grid, z_max_grid))
    feasible, candidates = [], []
    for fs in soft_fs_grid:
        # Compute pixel statistics once per softening value. The remaining
        # thresholds operate on aligned arrays, including failed opportunities.
        prepared = {}
        for k, rows in cohorts.items():
            if not rows:
                continue
            features = [_quality_metrics(r, fs, velocity_domain_km_s) for r in rows]
            ok, interior, multi, dq, widths, ds, zs = map(np.asarray, zip(*features))
            eligible = ok & interior
            if reject_multimodal:
                eligible &= ~multi
            if k in accurate:
                eligible &= accurate[k]
            prepared[k] = eligible, dq, widths, ds, zs
        for det, width, d, z in grid:
            rule = SelectionRule(det, width, d, z, fs, velocity_domain_km_s=velocity_domain_km_s,
                                 reject_multimodal=reject_multimodal)
            rates = dict.fromkeys(cohorts)
            for k, (eligible, dq, widths, ds, zs) in prepared.items():
                selected = eligible & (dq > det) & (widths <= width) & (ds <= d) & (zs <= z)
                rates[k] = float(weights[k][selected].sum()/diagnostics[k]['weight_sum'])
            metrics = dict(rotator_yield=rates['rotators'], static_fpr=rates['statics'],
                           mismatch_accept_rate=rates['morphology_mismatches'],
                           reg_static_fpr=rates['reg_statics'], reg_rotator_yield=rates['reg_rotators'])
            controls = [rates['statics'], rates['morphology_mismatches'], rates['reg_statics']]
            allowed = all(x is None or cap is None or x <= cap for x, cap in zip(controls, limits))
            item = dict(rule=rule, metrics=metrics, feasible=allowed)
            candidates.append(item)
            if allowed:
                feasible.append(item)

    def rank(item):
        m, r = item['metrics'], item['rule']
        return -m['rotator_yield'], r.max_discordance, r.max_interval_width_km_s, m['static_fpr']

    best = min(feasible, key=rank, default=None)
    if best:
        for k, rows in cohorts.items():
            flags = [evaluate_selection_rule(r, best['rule']) for r in rows]
            diagnostics[k].update(n_valid=sum(f['ok'] for f in flags),
                                  n_selected_q=sum(f['selected_q'] for f in flags))
    # One representative per distinct nondominated performance vector.
    frontier = {}
    for item in sorted(candidates, key=rank):
        m = item['metrics']
        point = (-m['rotator_yield'], m['static_fpr'], m['mismatch_accept_rate'] or 0.,
                 m['reg_static_fpr'] or 0., -(m['reg_rotator_yield'] or 0.))
        if any(all(a <= b for a, b in zip(p, point)) for p in frontier):
            continue
        frontier = {p: x for p, x in frontier.items() if not all(a <= b for a, b in zip(point, p))}
        frontier[point] = item
    return dict(best_rule=best and best['rule'], best_metrics=best and best['metrics'],
                feasible_count=len(feasible), n_candidates=len(candidates),
                pareto_frontier=list(frontier.values()), cohort_diagnostics=diagnostics)
