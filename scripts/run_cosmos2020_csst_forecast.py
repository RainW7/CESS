#!/usr/bin/env python3
"""WP-3A.3. Stream COSMOS2020 compact shards through CSST Wide and Deep.

Run with CESS 1.1.0. Each survey uses the same sample and seed. CESS
seeds depend on the exact chunk input, so retain the recorded chunk size.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import glob
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import h5py
import numpy as np

GRISMS = ("GU", "GV", "GI")
PHOTO = ("nuv", "u", "g", "r", "i", "z", "y")
# Summary label, forced name, integrated input wavelengths and short flux key.
LINES = {
    "Ha": (b"Halpha+[NII]", (6562.81,), "Ha"),
    "OIII_5007": (b"[OIII]5007", (5006.84,), "OIII5007"),
    "OII_3727": (b"[OII]", (3726.03, 3728.81), "OII3727"),
    "Hbeta": (b"Hbeta", (4861.33,), "Hbeta"),
}
SCIENCE = tuple(LINES)[:3]
CATALOG = ("ID", "z", "log_mstar", "log_sfr", "MAG_I", "MAG_Z", "Z_AB_GT_21", "SHAPE_R")
SLICES = {
    "Ha": ("Ha", 0.15, 0.50, "Ha_z0404"),
    "OIII_5007": ("OIII", 0.55, 0.92, "OIII_z0840"),
    "OII_3727": ("OII", 0.80, 1.35, "OII_z1193"),
}


def resolve_shards(inputs):
    files = set()
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            found = list(path.glob("*_shard_*.hdf5"))
            if not found:
                found = list(path.glob("*.hdf5"))
        else:
            found = [path] if path.is_file() else list(map(Path, glob.glob(item)))
        if not found:
            raise FileNotFoundError(item)
        files.update(p.resolve() for p in found)
    return sorted(files)


def stratified_sample(z, mag, target, seed):
    """Draw SRS without replacement per cell and return sorted rows and N_h/n_h.

    Coarsen both axes until every occupied stratum gets at least one draw.
    Largest remainders distribute remaining draws in proportion to capacity.
    """
    n = len(z)
    if not n or target <= 0 or not (np.isfinite(z).all() and np.isfinite(mag).all()):
        raise ValueError("Need a positive target and finite, nonempty (z, MAG_I)")
    target = min(n, target)
    z_edges = np.arange(0.25, 2.0, 0.25)
    i_edges = np.arange(19.5, 26.0, 1.0)
    while True:
        cells = np.searchsorted(z_edges, z)
        mags = np.searchsorted(i_edges, mag)
        keys, idx, pop = np.unique(cells * 10 + mags, return_inverse=True, return_counts=True)
        if len(keys) <= target:
            break
        z_edges, i_edges = z_edges[1::2], i_edges[1::2]
    left = target - len(pop)
    ideal = (pop - 1) * left / max(n - len(pop), 1)
    size = 1 + np.floor(ideal).astype(int)
    size[np.argsort(-(ideal % 1))[: target - size.sum()]] += 1
    rng = np.random.default_rng(seed)
    take = np.zeros(n, bool)
    for j, k in enumerate(size):
        members = np.flatnonzero(idx == j)
        take[members if k == len(members) else rng.choice(members, k, replace=False)] = True
    weights = (pop / size)[idx[take]]
    if not np.isclose(weights.sum(), n, rtol=1e-13):
        raise ArithmeticError("Stratum weights do not recover parent")
    return np.flatnonzero(take), weights


def flux_stratified_sample(z, max_flux, target, seed):
    """Flux-importance SRS without replacement across (flux_tier, z) strata.

    Prioritizes a 100% census (w=1) of bright emission-line galaxies
    (max_flux >= 5e-16 cgs) when budget allows, then allocates remaining draws
    55% / 30% / 15% across [1.5e-16, 5e-16), [5e-17, 1.5e-16) and < 5e-17 so
    CSST Wide detections have near-zero sampling variance while Deep z > 1
    completeness and dN/dz remain tightly constrained with exact HT weights.
    """
    n = len(z)
    if not n or target <= 0 or not (np.isfinite(z).all() and np.isfinite(max_flux).all()):
        raise ValueError("Need a positive target and finite, nonempty (z, max_flux)")
    target = min(n, target)
    if target == n:
        return np.arange(n, dtype=int), np.ones(n, dtype=float)
    f_edges = np.array([5.0e-17, 1.5e-16, 5.0e-16])
    z_edges = np.array([0.35, 0.50, 0.72, 0.92, 1.25, 1.65])
    while True:
        ft = np.searchsorted(f_edges, max_flux)  # 0:<5e-17, 1:5e-17..1.5e-16, 2:1.5e-16..5e-16, 3:>=5e-16
        zb = np.searchsorted(z_edges, z)
        keys, idx, pop = np.unique(ft * 20 + zb, return_inverse=True, return_counts=True)
        if len(keys) <= target:
            break
        if len(z_edges) > 1:
            z_edges = z_edges[1::2]
        elif len(f_edges) > 1:
            f_edges = f_edges[1::2]
        else:
            ft = np.zeros(n, dtype=int)
            zb = np.zeros(n, dtype=int)
            keys, idx, pop = np.unique(ft, return_inverse=True, return_counts=True)
            break
    tier_of = keys // 20
    size = np.ones(len(pop), dtype=int)
    left = target - int(size.sum())
    if left > 0:
        # Tier 3 (brightest): take 100% census if budget covers at least 1.5x Tier 3
        top_tier = int(tier_of.max())
        top_mask = tier_of == top_tier
        top_need = int((pop[top_mask] - size[top_mask]).sum())
        if top_tier == 3 and top_need > 0 and left >= top_need + int(0.35 * target):
            size[top_mask] = pop[top_mask]
            left -= top_need
        # Distribute remaining budget with importance shares across remaining tiers
        shares = {3: 0.55, 2: 0.55, 1: 0.30, 0: 0.15}
        rem_cap = pop - size
        active_tiers = [t for t in sorted(set(tier_of.tolist()), reverse=True) if rem_cap[tier_of == t].sum() > 0]
        if active_tiers and left > 0:
            raw_w = np.array([shares.get(t, 0.25) for t in active_tiers], dtype=float)
            raw_w /= raw_w.sum()
            tier_alloc = {}
            rem = left
            for t, w_t in zip(active_tiers, raw_w):
                cap_t = int(rem_cap[tier_of == t].sum())
                want = min(cap_t, int(np.floor(left * w_t)))
                tier_alloc[t] = want
                rem -= want
            # Distribute any rounding/capped remainder to highest-flux tiers with spare capacity
            for t in active_tiers:
                if rem <= 0:
                    break
                spare = int(rem_cap[tier_of == t].sum()) - tier_alloc[t]
                add = min(rem, spare)
                tier_alloc[t] += add
                rem -= add
            for t, alloc in tier_alloc.items():
                if alloc <= 0:
                    continue
                m = tier_of == t
                cap = rem_cap[m]
                ideal = cap * alloc / max(int(cap.sum()), 1)
                add = np.floor(ideal).astype(int)
                add = np.minimum(add, cap)
                short = alloc - int(add.sum())
                if short > 0:
                    order = np.argsort(-(ideal - add))
                    for k in order:
                        if short <= 0:
                            break
                        if add[k] < cap[k]:
                            add[k] += 1
                            short -= 1
                size[m] += add
    rng = np.random.default_rng(seed)
    take = np.zeros(n, bool)
    for j, k in enumerate(size):
        members = np.flatnonzero(idx == j)
        take[members if k == len(members) else rng.choice(members, k, replace=False)] = True
    weights = (pop / size)[idx[take]]
    if not np.isclose(weights.sum(), n, rtol=1e-13):
        raise ArithmeticError("Stratum weights do not recover parent")
    return np.flatnonzero(take), weights


def _shard_max_line_flux(path, n):
    with h5py.File(path) as f:
        group = f["sed/emission_lines"]
        src = group["source_row"][:]
        wave = group["wave_rest_aa"][:]
        flux = group["flux_cgs"][:]
    best = np.zeros(n, dtype=float)
    for line in SCIENCE:
        centers = np.asarray(LINES[line][1], dtype=float)
        hit = np.any(np.abs(wave[:, None] - centers[None, :]) < 0.05, axis=1)
        if hit.any():
            tot = np.bincount(src[hit], weights=flux[hit], minlength=n)
            best = np.maximum(best, tot)
    return best


def plan(paths, args):
    zs, ms, fs = [], [], []
    cosmologies = set()
    for path in paths:
        with h5py.File(path) as f:
            z_arr = f["catalog/z"][:]
            zs.append(z_arr)
            ms.append(f["catalog/MAG_I"][:])
            cosmologies.add((float(f.attrs.get("H0", 70)), float(f.attrs.get("Om0", 0.3))))
        if args.mode == "stratified" and getattr(args, "stratify", "flux_z") == "flux_z":
            fs.append(_shard_max_line_flux(path, len(z_arr)))
    if len(cosmologies) != 1:
        raise ValueError("Inconsistent shard cosmologies")
    edges = np.cumsum([0] + list(map(len, zs)))
    total = int(edges[-1])
    if args.mode == "full":
        rows, weights = np.arange(total, dtype=int), np.ones(total, dtype=float)
    elif getattr(args, "stratify", "flux_z") == "flux_z":
        rows, weights = flux_stratified_sample(
            np.concatenate(zs), np.concatenate(fs), args.target_n, args.seed
        )
    else:
        rows, weights = stratified_sample(
            np.concatenate(zs), np.concatenate(ms), args.target_n, args.seed
        )
    tasks = []
    # Bound concurrent raw HDF5 bytes even for a large --chunk-size.
    chunk = min(args.chunk_size, 400 // args.active_workers)
    for j, path in enumerate(paths):
        start, stop = np.searchsorted(rows, edges[j : j + 2])
        for lo in range(start, stop, chunk):
            hi = min(lo + chunk, stop)
            tasks.append((path, j, rows[lo:hi] - edges[j], weights[lo:hi], int(lo)))
    return tasks, total, len(rows), cosmologies.pop(), chunk


def overrides(survey):
    n = 4 if survey == "wide" else 16
    return dict(
        expt=150.0 if n == 4 else 250.0,
        expnum=n,
        zero_order_exposures=dict.fromkeys(GRISMS, n),
        photometry_exposures={b: n if b in ("nuv", "y") else n // 2 for b in PHOTO},
        template_lsf=dict(mode="resolving_power", value=1500.0),
    )


def gather(path, index, rows, weights, dest):
    """Materialize only compact selected rows. Reindex the sorted sparse table."""
    out = dict(weight=weights, shard_index=np.full(len(rows), index, "i4"), source_row=rows)
    with h5py.File(path) as f, h5py.File(dest, "x") as h:
        span = slice(rows[0], rows[-1] + 1)

        def subset(ds):
            return ds[span][rows - rows[0]]

        for k, ds in f["catalog"].items():
            value = subset(ds)
            if k in CATALOG:
                out[k] = value
            if k == "TYPE":
                # v1.1.0 resamples REX inclinations. Preserve resolved round
                # profiles via explicit SER(n=1,q=1) in the simulation copy.
                value[value == b"REX"] = b"SER"
            h["catalog/" + k] = value
        h["sed/continuum_coeffs"] = subset(f["sed/continuum_coeffs"])
        for key in ("continuum_basis", "continuum_wavelength_rest_aa"):
            h["sed/" + key] = f["sed/" + key][:]
        group = f["sed/emission_lines"]
        src = group["source_row"][:]
        if np.any(src[1:] < src[:-1]) or (
            len(src) and (src[0] < 0 or src[-1] >= len(f["catalog/ID"]))
        ):
            raise ValueError("Expected sorted in-range source_row")
        lo, hi = np.searchsorted(src, [rows[0], rows[-1] + 1])
        lookup = np.full(span.stop - span.start, -1, dtype=int)
        lookup[rows - rows[0]] = np.arange(len(rows))
        mapped = lookup[src[lo:hi] - rows[0]]
        keep = mapped >= 0
        local = mapped[keep]
        sparse = h.create_group("sed/emission_lines")
        sparse["source_row"] = local
        for k in ("wave_rest_aa", "flux_cgs", "sigma_kms"):
            sparse[k] = group[k][lo:hi][keep]
        wave, flux = sparse["wave_rest_aa"][:], sparse["flux_cgs"][:]
        for _, centers, key in LINES.values():
            hit = np.any(abs(wave[:, None] - centers) < 0.01, axis=1)
            out["intrinsic_flux_" + key] = np.bincount(local[hit], flux[hit], minlength=len(rows))
    return out


def extract(product, out, tolerance):
    """All row references in structured products are local, including detect_el_id."""
    n = len(out["ID"])
    shape = (n, 3)
    with h5py.File(product) as h:
        if not np.array_equal(h["catalog/ID"][:], out["ID"]):
            raise ValueError("CESS changed source order")
        out["data_mask"] = h["catalog/data_mask"][:]
        out["input_quality_flags"] = h["catalog/input_quality_flags"][:]
        for group, bands, keys in [
            ("photometry", PHOTO, ("observed_mag", "snr")),
            ("zero_order", GRISMS, ("snr",)),
        ]:
            for key in keys:
                out[group + "/" + key] = np.column_stack(
                    [h[f"{group}/{b}/{key}"][:] for b in bands]
                ).astype("f4")
        out["blind/candidate_count"] = np.zeros(shape, "i4")
        out["blind/matched_count"] = np.zeros(shape, "i4")
        for line in LINES:
            for k in ("snr", "flux", "flux_error"):
                out[f"forced/{line}/{k}"] = np.full(shape, np.nan, "f4")
            out[f"forced/{line}/valid"] = np.zeros(shape, bool)
            out[f"blind/{line}/count"] = np.zeros(shape, "i4")
            out[f"blind/{line}/best_snr"] = np.full(shape, np.nan, "f4")
        lookup = {v[0]: k for k, v in LINES.items()}
        for j, band in enumerate(GRISMS):
            g = h["lines/" + band]
            forced = g["forced_lines"][:]
            for name, line in lookup.items():
                a = forced[forced["line_name"] == name]
                for k in ("flux", "flux_error", "snr", "valid"):
                    out[f"forced/{line}/{k}"][a["source_row"], j] = a[k]
            candidates = g["el_diagnostics/candidates"]
            out["blind/candidate_count"][candidates["id"][:], j] = candidates[
                "candidate_el_number"
            ][:]
            pairs = g["el_diagnostics/pairs"][:]
            for row, snrs in zip(g["detect_el_id"][:], g["detect_el_snr"][:], strict=True):
                matches = pairs[pairs["id"] == row]
                out["blind/matched_count"][row, j] = len(matches)
                transitions = forced[forced["source_row"] == row]
                for match, snr in zip(matches, snrs, strict=True):
                    if not len(transitions):
                        continue
                    # Assign once, to the nearest known transition, including
                    # non-target competitors such as [O III] 4959.
                    t = transitions[
                        np.argmin(abs(transitions["obs_wave"] - match["intrinsic_wave"]))
                    ]
                    line = lookup.get(t["line_name"])
                    if (
                        line is None
                        or max(
                            abs(match[k] - t["obs_wave"]) for k in ("intrinsic_wave", "noisy_wave")
                        )
                        > tolerance * t["fwhm_eff_aa"]
                    ):
                        continue
                    out[f"blind/{line}/count"][row, j] += 1
                    best = out[f"blind/{line}/best_snr"]
                    best[row, j] = np.fmax(best[row, j], snr)
    return out


def worker(task, survey, args, stage):
    from cess.config.loader import load_config
    from cess.pipeline.standard import simulate_file

    path, j, rows, w, offset = task
    config = load_config(preset="csst_1d_v11")
    config.update(overrides(survey))
    config["line_detection"]["noisy_snr_threshold"] = args.snr_threshold
    options = dict(apply_photometric=True, apply_el_detect=True, apply_morphology_effect=True)
    with TemporaryDirectory(prefix="cess_chunk_", ignore_cleanup_errors=True) as tmp:
        dest = Path(tmp) / f"{survey}_{offset:08d}.hdf5"
        data = gather(path, j, rows, w, dest)
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            product = Path(
                simulate_file(
                    tmp, dest.name, output_dir=tmp, config=config, options=options, seed=args.seed
                )
            )
        data = extract(product, data, config["line_detection"]["match_tolerance_fwhm"])
        raw_bytes = product.stat().st_size
        if args.keep_spectra:
            shutil.move(str(product), str(stage / (args.prefix + "_spectra") / product.name))
        else:
            product.unlink()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e6 if sys.platform == "darwin" else 1e3
    )
    return offset, data, raw_bytes, rss


def simulate(tasks, survey, args, stage, n, pool):
    path = stage / f"{args.prefix}_{survey}_summary.hdf5"
    peak_bytes = peak_rss = written = 0
    with h5py.File(path, "x") as h:
        h.attrs.update(
            survey=survey,
            grisms=",".join(GRISMS),
            photometry_bands=",".join(PHOTO),
            flux_unit="erg s^-1 cm^-2",
            Ha_forced="Halpha+[NII]",
            area_deg2=args.area_deg2,
        )
        datasets = {}
        # Limit in-flight work and keep a single summary writer.
        for first in range(0, len(tasks), args.active_workers):
            jobs = [
                pool.submit(worker, t, survey, args, stage)
                for t in tasks[first : first + args.active_workers]
            ]
            for job in jobs:
                offset, data, size, rss = job.result()
                if offset != written:
                    raise ValueError("Discontinuous summary")
                if not datasets:
                    for key, v in data.items():
                        datasets[key] = h.create_dataset(
                            key,
                            shape=(n, *v.shape[1:]),
                            dtype=v.dtype,
                            chunks=(min(n, 512), *v.shape[1:]),
                            compression="gzip",
                            compression_opts=4,
                            shuffle=True,
                        )
                written += len(data["ID"])
                for key, v in data.items():
                    datasets[key][offset:written] = v
                peak_bytes = max(peak_bytes, size)
                peak_rss = max(peak_rss, rss)
        if written != n:
            raise ValueError("Incomplete summary")
    return path, dict(
        max_raw_chunk_bytes=peak_bytes,
        peak_worker_rss_mb=peak_rss,
        summary_bytes=path.stat().st_size,
    )


def histogram(x, w, mask, edges, scale):
    """Weighted counts with the requested quadrature count error, including empty bins."""

    def hist(weights):
        return np.histogram(x[mask], edges, weights=weights)[0]

    counts = hist(w[mask])
    n = hist(None)
    return dict(
        edges=edges,
        n=n,
        weighted=counts,
        value=counts / scale,
        error=np.sqrt(hist(w[mask] ** 2)) / scale,
        outside=int(mask.sum() - n.sum()),
    )


def ratio(x, w, parent, hit, edges):
    den = histogram(x, w, parent, edges, 1.0)
    num = histogram(x, w, parent & hit, edges, 1.0)
    total = den["weighted"]
    f = np.divide(num["weighted"], total, out=np.full(len(total), np.nan), where=total > 0)
    var = (1 - f) ** 2 * num["error"] ** 2 + f**2 * np.maximum(
        0.0, den["error"] ** 2 - num["error"] ** 2
    )
    return dict(
        edges=edges,
        n=den["n"],
        parent=total,
        detected=num["weighted"],
        value=f,
        error=np.sqrt(var) / np.where(total > 0, total, np.nan),
        outside=den["outside"],
    )


def flux_limit(curve):
    """Interpolate a bracketed 50% point after weighted isotonic regression."""
    from scipy.optimize import isotonic_regression

    ok = curve["parent"] > 0
    if not ok.any():
        return None
    y = isotonic_regression(curve["value"][ok], weights=curve["parent"][ok]).x
    x = centers(curve)[ok]
    if (y == 0.5).any():
        return 10.0 ** x[y == 0.5].mean()
    if y[0] < 0.5 < y[-1]:
        return 10.0 ** np.interp(0.5, y, x)
    return None


def centers(curve):
    return (curve["edges"][1:] + curve["edges"][:-1]) / 2


def luminosity_function(line, z, w, truth, measured, hit, area, cosmo, log_area):
    import validate_intrinsic_catalog as ref

    key, lo, hi, anchor = SLICES[line]
    shell = (z >= lo) & (z < hi)
    edges = np.arange(36.0, 47.01, 0.25)
    sky_deg2 = 4 * np.pi * (180 / np.pi) ** 2
    volume = np.diff(cosmo.comoving_volume([lo, hi]).value)[0] * area / sky_deg2

    def lf(flux, mask):
        with np.errstate(divide="ignore", invalid="ignore"):
            lum = log_area + np.log10(flux)
        return histogram(lum, w, shell & mask & (flux > 0), edges, volume * np.diff(edges))

    result = dict(
        z_range=[lo, hi],
        volume_mpc3=volume,
        intrinsic=lf(truth, truth > 0),
        detected_input=lf(truth, hit),
        recovered=lf(measured, hit),
    )
    grid = centers(result["intrinsic"])
    result["Hayashi"] = dict(
        z=ref.LF[anchor][0], value=ref.phi(grid, **ref.lf_parameters(anchor, cosmo))
    )
    if key in ref.COMPARAT:
        mid = (lo + hi) / 2
        result["Comparat"] = dict(z=mid, value=ref.phi(grid, **ref.lf_parameters(key, cosmo, mid)))
    return result


def forecast(path, args, cosmology, total):
    import validate_intrinsic_catalog as ref

    cosmo = ref.cosmology(*cosmology)
    area = args.area_deg2
    with h5py.File(path) as h:
        z, mag, faint, w, mask = (
            h[k][:] for k in ("z", "MAG_I", "Z_AB_GT_21", "weight", "data_mask")
        )
        faint = faint.astype(bool)
        if not np.isclose(w.sum(), total, rtol=1e-13):
            raise ValueError("Summary does not conserve parent weights")
        log_area = ref.log_area(cosmo, z)
        edges = np.linspace(0, max(2.0, np.ceil(z.max())), 21)

        def counts(hit):
            return dict(
                n=int(hit.sum()),
                weighted=w[hit].sum(),
                deg2=w[hit].sum() / area,
                error_deg2=np.linalg.norm(w[hit]) / area,
            )

        def by_z(hit):
            return dict(
                total=counts(hit),
                z_ab_gt_21=counts(hit & faint),
                z_ab_gt_21_z_gt_1=counts(hit & faint & (z > 1)),
                dndz=histogram(z, w, hit, edges, area * np.diff(edges)),
                faint_dndz=histogram(z, w, hit & faint, edges, area * np.diff(edges)),
                faint_fraction=ratio(z, w, hit, faint, edges),
            )

        union = np.zeros(len(z), bool)
        result = dict(
            weight_sum=w.sum(), simulated=len(z), invalid_or_masked=int((mask != 1).sum()), lines={}
        )
        for line in SCIENCE:
            _, waves, short = LINES[line]
            truth = h["intrinsic_flux_" + short][:]
            snr = h[f"forced/{line}/snr"][:]
            blind = h[f"blind/{line}/best_snr"][:]
            flux = h[f"forced/{line}/flux"][:]
            valid = (
                h[f"forced/{line}/valid"][:]
                & (snr >= args.snr_threshold)
                & (blind >= args.snr_threshold)
                & np.isfinite(flux)
                & (flux > 0)
            )
            obs = (3727.42 if line == "OII_3727" else waves[0]) * (1 + z)
            eligible = (truth > 0) & (obs >= 2550) & (obs <= 10000)
            hit = eligible & (mask == 1) & valid.any(axis=1)
            union |= hit
            best = np.argmax(np.where(valid, snr, -np.inf), axis=1)
            measured = flux[np.arange(len(z)), best]
            with np.errstate(divide="ignore"):
                curve = ratio(np.log10(truth), w, eligible, hit, np.arange(-21.0, -11.99, 0.25))
            entry = dict(
                **by_z(hit),
                eligible=counts(eligible),
                flux_completeness=curve,
                F_50=flux_limit(curve),
                i_completeness=ratio(mag, w, eligible, hit, np.arange(14.0, 28.01, 0.5)),
                luminosity_function=luminosity_function(
                    line, z, w, truth, measured, hit, area, cosmo, log_area
                ),
            )
            if line == "OII_3727":
                hi_z = eligible & (z >= 0.5)
                with np.errstate(divide="ignore"):
                    curve_hi = ratio(np.log10(truth), w, hi_z, hit & (z >= 0.5), np.arange(-21.0, -11.99, 0.25))
                entry["flux_completeness_z_ge_05"] = curve_hi
                entry["F_50_z_ge_05"] = flux_limit(curve_hi)
            result["lines"][line] = entry
        result["any_line"] = by_z(union)
    return result


def diagnostics(surveys, stem):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colors = ["#ae422a", "#2460a5", "#007962"]
    labels = [r"H$\alpha$", r"[O III] 5007", r"[O II] 3727"]
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 8.6), layout="constrained")
        styles = {"wide": "--", "deep": "-"}
        lf_range = [39.0, 43.5]
        for name, report in surveys.items():
            style = styles[name]
            frac = report["any_line"]["faint_fraction"]
            c.plot(
                centers(frac),
                frac["value"],
                ls=style,
                marker="o" if name == "deep" else "s",
                ms=3,
                label=name.title(),
                color="#152d4e" if name == "wide" else "#9b3267",
            )
            for line, color in zip(SCIENCE, colors):
                item = report["lines"][line]
                dn, sub = item["dndz"], item["faint_dndz"]
                comp = item.get("flux_completeness_z_ge_05", item["flux_completeness"]) if line == "OII_3727" else item["flux_completeness"]
                f50_val = item.get("F_50_z_ge_05", item["F_50"]) if line == "OII_3727" else item["F_50"]
                a.stairs(dn["value"], dn["edges"], color=color, ls=style, baseline=None)
                a.stairs(
                    sub["value"],
                    sub["edges"],
                    color=color,
                    alpha=0.15,
                    fill=True,
                    hatch="//" if name == "wide" else None,
                )
                b.plot(centers(comp), comp["value"], color=color, ls=style, marker=".", ms=3)
                if f50_val is not None:
                    b.scatter(
                        np.log10(f50_val),
                        0.5,
                        color=color,
                        marker="s" if name == "wide" else "o",
                        s=28,
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=5,
                    )
                if line == "Ha":
                    continue
                lf = item["luminosity_function"]
                x = centers(lf["intrinsic"])

                def points(key, marker, fill):
                    y = lf[key]["value"]
                    if np.any(y > 0):
                        lf_range[0] = min(lf_range[0], x[y > 0].min() - 0.25)
                        lf_range[1] = max(lf_range[1], x[y > 0].max() + 0.25)
                    d.plot(x[y > 0], y[y > 0], ls="none", marker=marker, ms=4, mfc=fill, mec=color)

                points("recovered", "s" if name == "wide" else "o", color)
                if name == next(iter(surveys)):
                    points("intrinsic", "^", "none")
                    for key, ls in [("Hayashi", "-"), ("Comparat", ":")]:
                        y = lf[key]["value"]
                        d.plot(x, np.where(y > 1.0e-9, y, np.nan), ls=ls, color=color, lw=1.4)
        legend = [Line2D([], [], color=k, label=l) for k, l in zip(colors, labels)]
        legend.extend(Line2D([], [], color=".2", ls=styles[n], label=n.title()) for n in surveys)
        legend.append(Patch(facecolor=".85", label=r"$z_{\rm AB}>21$"))
        a.legend(handles=legend, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False)
        a.set(xlabel="Redshift", ylabel=r"$dN/dz$ [deg$^{-2}$]", ylim=(0, None))
        b.set(
            xlabel=r"$\log_{10}(F_{\rm line}$ / erg s$^{-1}$ cm$^{-2}$)",
            ylabel="Detection completeness",
            xlim=(-17.2, -13.8),
            ylim=(-0.04, 1.07),
        )
        b.axhline(0.5, color=".6", ls=":", lw=0.8)
        b.set_title(r"Squares (Wide) / circles (Deep) mark $F_{50}$ ([O II] for $z \geq 0.5$)", fontsize=9.5)
        c.axvspan(1.0, frac["edges"][-1], color="#eee2d4", alpha=0.55, zorder=-1)
        c.set(
            xlabel="Redshift",
            ylabel=r"$f(z_{\rm AB}>21)$ among detected ELGs",
            ylim=(-0.04, 1.06),
            xlim=(0, frac["edges"][-1]),
        )
        c.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2)
        c.set_title("DESI faint tail at z > 1", loc="right", fontsize=10)
        d.set(
            yscale="log",
            xlim=(max(39.5, lf_range[0]), min(43.5, lf_range[1])),
            ylim=(1.0e-7, 2.0e-1),
            xlabel=r"$\log_{10}(L$ / erg s$^{-1}$)",
            ylabel=r"$\Phi$ [Mpc$^{-3}$ dex$^{-1}$]",
        )
        d.set_title("[O III]  0.55–0.92     •     [O II]  0.80–1.35", fontsize=10)
        keys = [
            Line2D([], [], color=".2", ls=s, label=l)
            for s, l in [("-", "Hayashi+20"), (":", "Comparat+16")]
        ]
        for label, marker in [("Input", "^"), ("Wide", "s"), ("Deep", "o")]:
            if label == "Input" or label.lower() in surveys:
                keys.append(Line2D([], [], ls="none", marker=marker, color=".2", ms=4, label=label))
        d.legend(handles=keys, frameon=False, ncol=2, loc="best")
        for ax, letter in zip((a, b, c, d), "abcd"):
            ax.text(
                0.98,
                0.95,
                f"({letter})",
                transform=ax.transAxes,
                ha="right",
                va="top",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
            )
            ax.tick_params(direction="in")
        for ext in ("png", "pdf"):
            fig.savefig(str(stem) + "." + ext, dpi=300)
        plt.close(fig)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def pbs(args):
    return f"""#!/usr/bin/env bash
#PBS -N cosmos_csst
#PBS -q normal
#PBS -l nodes=1:ppn=4
#PBS -l mem=8gb,walltime=72:00:00
#PBS -j oe
# Submit with qsub -V from the checkout in the CESS 1.1.0 Python environment.
set -euo pipefail
cd "${{CESS_REPO:-$PBS_O_WORKDIR}}"
export PYTHONPATH="$PWD/src:${{PYTHONPATH:-}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${{CESS_PYTHON:-python}}" scripts/run_cosmos2020_csst_forecast.py \\
  --shards "${{CESS_INPUT:-$PWD/cosmos2020_shards}}" \\
  --output-dir "${{CESS_OUTPUT:-$PWD/cosmos2020_archive}}" \\
  --prefix {shlex.quote(args.prefix)} --mode full --keep-spectra --surveys wide,deep \\
  --area-deg2 {args.area_deg2} --workers 4 --chunk-size {args.chunk_size} \\
  --seed {args.seed} --snr-threshold {args.snr_threshold}
"""


def run(args, stage, paths):
    import cess

    if cess.__version__ != "1.1.0":
        raise RuntimeError(f"Expected CESS 1.1.0, found {cess.__version__}")
    # CESS plus its science dependencies use about 250 MB before chunk
    # arrays. Reserve the balance for four workers and the summary writer.
    args.active_workers = min(args.workers, 4)
    tasks, total, n, cosmo, chunk = plan(paths, args)
    args.active_workers = min(args.active_workers, len(tasks))
    surveys = {}
    report = dict(
        parameters=vars(args),
        shards=list(map(str, paths)),
        parent_rows=total,
        sample_rows=n,
        effective_chunk_size=chunk,
        cess_version=cess.__version__,
        preset="csst_1d_v11",
        H0=cosmo[0],
        Om0=cosmo[1],
        surveys=surveys,
        sampling=(
            "Full parent census (all rows, w=1)."
            if args.mode == "full"
            else (
                "Flux-importance SRS without replacement in (flux_tier, z) cells "
                "(100% census for max_F >= 5e-16 cgs when budget permits, exact HT weights). "
                "Weighted count errors exclude cosmic variance."
                if getattr(args, "stratify", "flux_z") == "flux_z"
                else "SRS without replacement in (z, i_AB) cells, coarsened for small samples. "
                "Weighted count errors exclude cosmic variance and are not design-based sampling errors."
            )
        ),
        axes=dict(
            dndz="redshift, deg^-2 per unit z",
            flux_completeness="log10 input flux (erg s^-1 cm^-2)",
            i_completeness="i_AB mag",
            faint_fraction="redshift",
            luminosity_function="log10 L (erg s^-1)",
        ),
        detection="data_mask=1, same-band valid forced and truth-matched blind SNR >= threshold; nearest transition within 1.5 FWHM; one count per source per line",
        completeness="Positive input line in 2550-10000 Angstrom including failed rows. F_50 from weighted isotonic interpolation in log10 cgs flux. Empty bins are null.",
        uncertainty="HT weights N_cell/n_cell. Count error sqrt(sum w^2) divided by area, bin width or volume as applicable. Ratio error uses weighted Bernoulli residuals.",
        luminosity="Input dust-attenuated line vs detected forced flux at highest valid SNR, erg/s. Ha forced includes [NII]. Shell volume, Mpc^-3 dex^-1, no completeness correction.",
        references=["Hayashi et al. (2020) Table 6", "Comparat et al. (2016) Table 7"],
    )
    if args.keep_spectra:
        (stage / (args.prefix + "_spectra")).mkdir()
    products = {}
    with ProcessPoolExecutor(max_workers=args.active_workers) as pool:
        for survey in args.surveys:
            products[survey] = simulate(tasks, survey, args, stage, n, pool)
    report["parent_simulation_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e6 if sys.platform == "darwin" else 1e3
    )
    for survey, (path, metrics) in products.items():
        surveys[survey] = forecast(path, args, cosmo, total)
        surveys[survey].update(metrics, config=overrides(survey))
    diagnostics(surveys, stage / (args.prefix + "_diagnostics"))
    if args.emit_gravity_pbs:
        (stage / (args.prefix + "_gravity.pbs")).write_text(pbs(args))
    (stage / (args.prefix + "_report.json")).write_text(
        json.dumps(clean(report), indent=2, allow_nan=False, default=str) + "\n"
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--prefix", default="cosmos2020_csst_forecast")
    p.add_argument("--area-deg2", type=float, default=1.27)
    p.add_argument("--mode", choices=("stratified", "full"), default="stratified")
    p.add_argument("--stratify", choices=("flux_z", "z_mag"), default="flux_z")
    p.add_argument("--surveys", default="wide,deep")
    p.add_argument("--target-n", type=int, default=4000)
    p.add_argument("--chunk-size", type=int, default=250)
    p.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 1),
        help="Worker budget (at most four simultaneous CESS processes for RSS)",
    )
    p.add_argument("--snr-threshold", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--keep-spectra", action="store_true")
    p.add_argument("--emit-gravity-pbs", action="store_true")
    args = p.parse_args(argv)
    args.surveys = list(dict.fromkeys(s.strip() for s in args.surveys.split(",")))
    if (
        set(args.surveys) - {"wide", "deep"}
        or min(args.workers, args.target_n, args.chunk_size) <= 0
        or not 0 < args.area_deg2 < np.inf
        or not 0 < args.snr_threshold < np.inf
        or not args.prefix
        or Path(args.prefix).name != args.prefix
    ):
        p.error("Invalid survey, count, threshold, area or prefix")
    paths = resolve_shards(args.shards)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(x.name.startswith(args.prefix + "_") for x in out.iterdir()):
        p.error("Choose an unused output prefix")
    with TemporaryDirectory(dir=out, prefix=".staging-", ignore_cleanup_errors=True) as tmp:
        stage = Path(tmp)
        run(args, stage, paths)
        for path in sorted(stage.iterdir(), key=lambda x: x.suffix == ".json"):
            path.rename(out / path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
