#!/usr/bin/env python3
"""WP-3A.4b. Conditional DESI hp10 / Tractor GI two-roll kinematic forecast.

Input line fluxes already include APERCORR. Selection, orientation, noise keys
and the native calibration rule are held fixed across the two validation arms.
All speeds refer to signed projected rotation at twice the stellar major Re.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from glob import glob
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
import cess
import cess.slitless2d as sl
from cess.slitless2d.observation import Galaxy
from scripts.prepare_desi_modern_catalog import sersic_fiber_enclosed_fraction

DATA = ROOT / "results/track3_stage3a"
DEFAULT = DATA / "wp3a2_desi_dr1/modern_shards/desi_dr1_hp10_bgs_shard_*.hdf5"
COSMOS = DATA / "wp3a3_cosmos2020/modern_shards/cosmos2020_farmer_i255_shard_*.hdf5"
PREFIX = "desi_2d_kinematics_pilot"
ARMS = ("apercorr", "sersic_gas_125")
STRATEGIES = ("unmitigated", "joint_deblend")
REST = (6548.05, 6562.81, 6583.45, 6716.44, 6730.82)
FS = (0.0, 0.02, 0.05)
XY = (6000.0, 4600.0)
ROLLS = (0, 90)
EXPOSURES = {"wide": (2, 150.0), "deep": (8, 250.0)}
VG = np.arange(-400.0, 401.0, 40.0)
RT = np.array([0.3, 0.6, 1.2])
rng = sl.deterministic_rng


def continuum_spectrum(d):
    """Adapter coefficients already encode observed f_nu [µJy]. Redshift only Å."""
    with h5py.File(d["path"]) as h:
        sed = h["sed"]
        wave = np.asarray(sed["continuum_wavelength_rest_aa"], float)
        coeff = sed["continuum_coeffs"][d["row"]].astype(float)
        flux = coeff @ np.asarray(sed["continuum_basis"], float)
    return sl.Spectrum(wave * (1 + d["z"]), flux)


def _line_fluxes(group, n):
    idx, w, f = (group[k][:] for k in ("source_row", "wave_rest_aa", "flux_cgs"))
    if idx.dtype.kind not in "iu" or np.any((idx < 0) | (idx >= n)):
        raise ValueError("Invalid emission line source_row")
    out = np.zeros((n, 5))
    for j, center in enumerate(REST):
        good = (abs(w - center) < 0.1) & np.isfinite(f) & (f > 0)
        np.add.at(out[:, j], idx[good], f[good])
    return out


def load_parent(paths, *, seed=1214, z_min=0.02, z_max=0.45, min_re_arcsec=0.4, min_ha_flux=5e-16):
    """Return unique eligible disks, with lazy SED references and per-shard areas."""
    if not (0 <= z_min <= z_max < np.inf and 0 < min_re_arcsec < np.inf and 0 < min_ha_flux < np.inf):
        raise ValueError("Invalid parent cuts")
    disks = []
    areas = {}
    for path in sorted(paths):
        with h5py.File(path) as h:
            area = float(h.attrs["area_deg2"])
            if not 0 < area < np.inf or h.attrs["aperture_mode"] not in ("apercorr", b"apercorr"):
                raise ValueError(f"Expected positive area and native apercorr in {path}")
            areas[str(path)] = area
            c = {
                k: h["catalog"][k][:]
                for k in "TARGETID TYPE SHAPE_R SHAPE_E1 SHAPE_E2 SERSIC z MAG_R MAG_Z log_mstar APERCORR PSFSIZE_R".split()
            }
            flux = _line_fluxes(h["sed/emission_lines"], len(c["z"]))
        kind = np.char.upper(np.char.strip(c["TYPE"].astype(str)))
        keep = (
            np.isfinite([c[k] for k in ("MAG_R", "MAG_Z", "log_mstar", "SHAPE_R")]).all(axis=0)
            & (c["z"] >= z_min)
            & (c["z"] <= z_max)
            & (c["SHAPE_R"] >= min_re_arcsec)
            & (flux[:, 1] >= min_ha_flux)
            & (
                np.isin(kind, ["EXP", "REX"])
                | ((kind == "SER") & np.isfinite(c["SERSIC"]) & (c["SERSIC"] <= 2.5))
            )
        )
        for i in np.flatnonzero(keep):
            tid = int(c["TARGETID"][i])
            row = {k: a[i] for k, a in c.items()}
            m = sl.parse_tractor_morphology(row, pixel_scale_arcsec=0.074, rng=rng(seed, tid, "tractor"))
            tf = sl.assign_tully_fisher_kinematics(
                float(row["log_mstar"]),
                m.morph_axis_ratio,
                float(row["z"]),
                tractor_type=m.tractor_type,
                decouple_round_types=True,
                rng=rng(seed, tid, "tf"),
            )
            inc = float(tf["inclination_deg"])
            rex = m.tractor_type == "REX"
            if rex and not (
                m.inclination_decoupled
                and tf["inclination_decoupled"]
                and m.morph_axis_ratio == 1
                and 0 < inc <= 90
            ):
                raise ValueError(f"REX forced inclination for {tid}")
            # The TF draw is the single inclination used for injection and truth.
            sign = int(rng(seed, tid, "spin").choice([-1, 1]))
            a, ha, b, s1, s2 = flux[i]
            disks.append(
                dict(
                    id=tid,
                    path=str(path),
                    row=int(i),
                    z=float(row["z"]),
                    kind=m.tractor_type,
                    group="REX" if rex else "EXP_SER",
                    re=m.re_arcsec,
                    n=m.sersic_n,
                    morph_axis_ratio=m.morph_axis_ratio,
                    pa=rng(seed, tid, "pa").uniform(0, 180) if rex else m.pa_deg,
                    inclination_decoupled=bool(tf["inclination_decoupled"]),
                    kinematic_inclination_deg=inc,
                    vproj=sign * float(tf["vproj_km_s"]),
                    v2=sign * float(tf["v2re_proj_km_s"]),
                    sigma=float(tf["sigma_v_km_s"]),
                    ha=ha,
                    relative=flux[i] / ha,
                    nii_to_ha=(a + b) / ha,
                    sii_to_ha=(s1 + s2) / ha,
                    sii_doublet_ratio=s1 / s2 if s2 > 0 else None,
                    apercorr=float(row["APERCORR"]),
                    seeing=float(row["PSFSIZE_R"]),
                )
            )
    if not disks or len({d["id"] for d in disks}) != len(disks):
        raise ValueError("Empty parent or duplicate TARGETID")
    re, n, q, seeing, ap = np.array(
        [[d[k] for d in disks] for k in ("re", "n", "morph_axis_ratio", "seeing", "apercorr")]
    )
    valid = np.isfinite(seeing) & (seeing > 0) & np.isfinite(ap) & (ap > 0)
    # DESI spectra are PSF-calibrated, so APERCORR already removes point-source fiberloss
    # and corrects the stellar profile. Match WP-3A.2b audit_desi_fiber_aperture.py exactly:
    # differential gas-vs-star aperture scaling = clip(f_fib(Re) / f_fib(1.25 Re), 1.0, 2.5).
    star_frac = sersic_fiber_enclosed_fraction(re[valid], n[valid], q[valid], seeing[valid])
    gas_frac = sersic_fiber_enclosed_fraction(1.25 * re[valid], n[valid], q[valid], seeing[valid])
    scales = np.full(len(disks), np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scales[valid] = np.clip(star_frac / gas_frac, 1.0, 2.5)
    for d, s in zip(disks, scales):
        d["scale"] = float(s) if 0 < s < np.inf else None
    return disks, areas


def sample_parent(disks, n_cal, n_val, seed, *, min_draw=None):
    """SRS without replacement within cells. Opposite permutation ends give disjoint HT draws."""
    if min(n_cal, n_val) < 1 or n_cal + n_val > len(disks):
        raise ValueError("Need enough unique parents for both splits")
    for nf, nr, by_type in [
        (5, 2, True),
        (4, 2, True),
        (3, 2, True),
        (2, 2, True),
        (2, 1, True),
        (1, 1, True),
        (1, 1, False),
    ]:

        def bins(k, n):
            x = [d[k] for d in disks]
            q = np.array([0.50, 0.80, 0.93, 0.98]) if (k == "ha" and n == 5) else np.arange(1, n) / n
            return np.searchsorted(np.quantile(x, q), x)

        cells = {}
        for d, i, j in zip(disks, bins("ha", nf), bins("re", nr)):
            cells.setdefault((int(i), int(j), d["group"] if by_type else "all"), []).append(d)
        if len(cells) <= (min_draw or min(n_cal, n_val)) and min(map(len, cells.values())) >= 2:
            break
    keys = sorted(cells)
    sizes = np.array([len(cells[k]) for k in keys])
    # Strongly tilt sampling fraction towards the bright, resolved H-alpha tail
    # where CSST 2D rotation curves are detectable, while preserving exact HT weights.
    priority = np.sqrt(sizes) * np.array([(i + 1) ** 2 * (j + 1) for i, j, _ in keys])
    counts = np.ones((2, len(keys)), int)
    for row, total in zip(counts, (n_cal, n_val)):
        for _ in range(total - len(keys)):
            row[np.argmax(np.where(counts.sum(axis=0) < sizes, priority / (row + 1), -1))] += 1
    samples = [[], []]
    for k, size, (nc, nv) in zip(keys, sizes, counts.T):
        order = rng(seed, "sample", k).permutation(size)
        for dest, idx in zip(samples, (order[:nc], order[-nv:])):
            dest.extend(dict(cells[k][j], weight=float(size / len(idx)), stratum=str(k)) for j in idx)
    return samples


def subset(disks, n, seed, tag):
    """Random-start systematic subsample in stratum order. Every slot has probability n/N."""
    if not 0 <= n <= len(disks):
        raise ValueError(f"{tag} needs 0..{len(disks)} validation or calibration disks")
    if not n:
        return {}
    step = len(disks) / n
    idx = ((rng(seed, tag).random() + np.arange(n)) * step).astype(int)
    return {disks[i]["id"]: disks[i]["weight"] * step for i in idx}


def instrument_options(args, depth):
    count, seconds = EXPOSURES[depth]
    return dict(
        chip_id=1,
        psf_mode="cess_ree80" if args.psf_mode == "gaussian" else args.psf_mode,
        apply_field_distortion=args.apply_field_distortion,
        n_exposures=count,
        exposure_time_s=seconds,
    )


def line_specs(d):
    """Keep the measured doublets, including single detections and non-theoretical [N II]."""
    waves, _, names = sl.line_complex_specs(
        "Halpha_NII_SII",
        d["z"],
        nii_to_ha=d["nii_to_ha"],
        sii_to_ha=d["sii_to_ha"],
        sii_doublet_ratio=d["sii_doublet_ratio"] or 1.0,
    )
    wave = list(waves)
    wave[1] = REST[1] * (1 + d["z"])
    return tuple(wave), tuple(d["relative"]), names


def templates(d, args):
    inst = sl.get_csst_preset("GI", preset="csst_msc_v3", **instrument_options(args, args.survey_depth))
    order = inst.make_order_factory(side="right", orders=(1,))(XY)[0]
    waves, rel, names = line_specs(d)
    spectrum = continuum_spectrum(d)
    re = d["re"] / 0.074
    dx, dy, _ = order.geometry.offsets(np.array(waves))
    # Finite central extraction, capped for very extended nearby disks.
    half = min(60, math.ceil(2.5 * re + 5))
    hx = half + math.ceil(np.ptp(dx) / 2)
    shape = (2 * half + 1, 2 * hx + 1)
    origin = (round(XY[0] + np.mean([min(dx), max(dx)])) - hx, round(XY[1] + np.mean(dy)) - half)
    kw = dict(
        source_xy=XY,
        origin_xy=origin,
        area_cm2=inst.area_cm2,
        total_time_s=inst.total_exposure_s,
        field_distortion=inst.field_distortion,
    )
    # Restrict the continuum integral to wavelengths reaching this cutout,
    # allowing the entire truncated source and a PSF halo on either side.
    margin = 4 * re + 40
    edge = order.geometry.wavelength(
        np.array([origin[0] - XY[0] - margin, origin[0] - XY[0] + shape[1] + margin])
    )
    wave = order.response.wave_A
    lo = max(min(edge), wave[0], spectrum.wave_A[0])
    hi = min(max(edge), wave[-1], spectrum.wave_A[-1])
    sample = np.r_[lo, wave[(wave > lo) & (wave < hi)], hi]
    response = sl.Response(sample, np.interp(sample, wave, order.response.efficiency))
    result = []
    for roll in ROLLS:
        morph = sl.Sersic(re, d["n"], d["morph_axis_ratio"], d["pa"] + roll)
        component = sl.Component(morph, spectrum)
        cont, _ = sl.render_component(
            component,
            response,
            order.optics,
            order.geometry,
            shape=shape,
            sampling=sl.Sampling(radial_order=12, azimuthal_order=32, cutoff_re=4.0, max_wave_step_A=6.0),
            **kw,
        )
        opts = dict(
            **kw,
            order=order,
            shape_yx=shape,
            radial_order=12,
            azimuthal_order=24,
            cutoff_re=4.0,
            line_gh_order=3,
        )
        renderer = sl.FastMultiLineRenderer(
            base_morphology=morph,
            line_wavelengths_A=waves,
            line_relative_fluxes=rel,
            line_names=names,
            reference_flux_erg_cm2_s=d["ha"],
            **opts,
        )
        bank = np.stack(
            [renderer.render(vproj_km_s=v, rt_pixel=t * re, sigma_v_km_s=d["sigma"]) for v in VG for t in RT],
            axis=-1,
        )
        result.append(
            dict(
                renderer=renderer,
                continuum_template=cont,
                line_bank=bank,
                dispersion_vector=sl.dispersion_velocity_vector_pix_per_kms(order.geometry, waves[1]),
                background_e=inst.total_background_e,
                read_noise_e=inst.total_read_noise_e,
                sigma_v_km_s=d["sigma"],
                options=opts,
                component=component,
            )
        )
    return result


def clumpy_line(d, view, clumps, v):
    """Render each measured transition separately since the clump API fixes doublets."""
    r = view["renderer"]
    spec = sl.ClumpyDiskSpec(
        r.base_morphology, clumps, sl.Rotation(v, 0.6 * r.stellar_re_pixel, 90.0), d["sigma"]
    )
    image = np.zeros(r.shape_yx)
    for wave, relative in zip(r.line_waves, r.line_rel_flux):
        if relative > 0:
            image += sl.render_clumpy_emission_line(
                spec,
                complex_name="Halpha",
                redshift=wave / 6562.8 - 1,
                primary_flux_erg_cm2_s=d["ha"] * relative,
                clump_radial_order=14,
                clump_azimuthal_order=16,
                **view["options"],
            )
    return image


def expose(view, line, continuum, key):
    """Independent line and continuum+sky Poisson draws plus coadded Gaussian read noise."""
    bg, read = view["background_e"], view["read_noise_e"]
    noise = rng(*key, "detector")
    data = noise.poisson(np.maximum(continuum, 0) + bg) - bg + noise.normal(0, read, line.shape)
    data += rng(*key, "line").poisson(np.maximum(line, 0))
    return dict(
        view, observed_minus_bkg=data, variance=np.maximum(gaussian_filter(data, 1.0), 0) + bg + read ** 2
    )


def inject(d, base, args, cohort, scale, spec):
    reg = cohort.startswith("reg_")
    key = (args.seed, d["id"], cohort)
    v = 0.0 if cohort in ("static", "reg_static", "mismatch") else d["vproj"]
    vsys = rng(*key, "velocity").normal(0, 250) if reg else 0.0
    clumps = sl.generate_random_clumps(rng(*key, "clumps")) if cohort in ("clump", "mismatch") else ()
    visits = []
    meta = {"v_sys_true_km_s": vsys}
    for roll, view in zip(ROLLS, base):
        r = view["renderer"]
        xy = np.zeros(2)
        if reg:
            perturb = sl.nominal_distortion_perturbation(chip_id=1, spec=spec, rng=rng(*key, roll, "dist"))
            delta = np.array([perturb["dx_pix"], perturb["dy_pix"]])
            xy = rng(*key, roll, "xy").normal(0, 0.35, 2) + delta
            meta[f"distortion_{roll}_pix"] = delta
            meta[f"gamma_{roll}"] = perturb["gamma"]
        meta[f"true_xy_{roll}_pix"] = xy
        cont = sl.shift_image_cubic(view["continuum_template"], xy) if reg else view["continuum_template"]
        if clumps:
            line = clumpy_line(d, view, clumps, v)
        else:
            line = r.render(
                vproj_km_s=v,
                rt_pixel=0.6 * r.stellar_re_pixel,
                sigma_v_km_s=d["sigma"],
                v_sys_km_s=vsys,
                dx_pix=xy[0],
                dy_pix=xy[1],
            )
        visits.append(expose(view, line * scale, cont, (*key, roll)))
    return visits, meta


def fit_profile(visits, meta, dense=False):
    """Rebuild the registered best model using the same shifts, weights and fitted amplitudes."""
    re = visits[0]["renderer"].stellar_re_pixel
    grid = dict(vproj_grid=VG, rt_grid=RT * re)
    if dense:
        fit = sl.fit_shared_emission_map(
            visits, mode="dense", n_target_nodes=177, sigma_v_km_s=visits[0]["sigma_v_km_s"], **grid
        )
        models = fit["model_images"]
    else:
        fit = sl.fit_blind_recentered_profile(
            visits,
            re_pixel=re,
            prior_sigma_xy_pix=0.35,
            v_sys_prior_sigma_km_s=250.0,
            compute_schur_covariance=False,
            **grid,
        )
        meta["dv_sys_km_s"] = fit["v_sys_km_s"] - meta["v_sys_true_km_s"]
        models = []
        best = fit["chi2_grid"].argmin()
        for j, (view, roll, xy) in enumerate(zip(visits, ROLLS, fit["offsets_xy_pix"])):
            meta[f"residual_xy_{roll}_pix"] = xy - meta[f"true_xy_{roll}_pix"]
            offset = xy + fit["v_sys_km_s"] * view["dispersion_vector"]
            models.append(
                fit["line_amplitude"] * sl.shift_image_cubic(view["line_bank"][..., best], offset)
                + fit["continuum_amplitudes"][j] * sl.shift_image_cubic(view["continuum_template"], xy)
                + fit["background_offsets_e"][j]
            )
    fields = (
        "status bad_fit vproj_km_s v2re_km_s rt_pixel v_sys_km_s chi2 dof line_amplitude "
        "delta_chi2_null D discordance v2re_interval_km_s interval_width_km_s is_multimodal z_resid "
        "n_basis_atoms n_active_atoms edf"
    ).split()
    row = {k: fit[k] for k in fields if k in fit}
    row.update(meta, ok=not fit["bad_fit"], velocity_boundary=abs(fit["vproj_km_s"]) >= VG[-1])
    row["z_soft_by_fs"] = (
        {
            fs: sl.compute_soft_residual_z(
                [v["observed_minus_bkg"] for v in visits],
                models,
                [v["variance"] for v in visits],
                dof=fit["dof"],
                edf=fit.get("edf", 1.0),
                soft_var_fraction=fs,
            )["z_soft"]
            for fs in FS
        }
        if models
        else {}
    )
    return row


@lru_cache(maxsize=2)
def cosmos_pool(paths):
    """Bound the empirical donor pool. Use i-band AB, photo-z and Tractor-like morphology."""
    rows = []
    for path in paths:
        with h5py.File(path) as h:
            c = h["catalog"]
            mag, z, re, n, e1, e2 = (
                c[k][:] for k in ("MAG_I", "z", "SHAPE_R", "SERSIC", "SHAPE_E1", "SHAPE_E2")
            )
            e = np.hypot(e1, e2)
            valid = np.flatnonzero(
                np.isfinite([mag, z, re, n, e]).all(axis=0)
                & (mag >= 16)
                & (mag <= 24)
                & (z > 0)
                & (re > 0)
                & (e < 1)
                & (n >= 0.2)
                & (n <= 8)
            )
            for i in rng(1214, "cosmos", Path(path).name).choice(valid, min(1024, len(valid)), replace=False):
                rows.append(
                    dict(
                        mag_ab=float(mag[i]),
                        z=float(z[i]),
                        re_arcsec=float(re[i]),
                        sersic_n=float(n[i]),
                        axis_ratio=float((1 - e[i]) / (1 + e[i])),
                    )
                )
    return rows


def rotate_neighbor(g):
    x, y = np.array(g.source_xy) - XY
    components = tuple(
        replace(c, morphology=replace(c.morphology, pa_deg=c.morphology.pa_deg + 90)) for c in g.components
    )
    return replace(g, source_xy=(XY[0] - y, XY[1] + x), components=components)


def crowded(d, base, args):
    """Deep benchmark. Reuse one sky and one realization for both estimators."""
    key = (args.seed, d["id"], "crowding")
    neighbors, info = sl.generate_realistic_crowding_field(
        XY,
        mag_range_ab=(16.0, 24.0),
        include_stars=True,
        include_emission_lines=True,
        catalog_rows=cosmos_pool(tuple(args.cosmos_paths)),
        rng=rng(*key),
    )
    visits = []
    meta = {k: info[k] for k in ("n_stars", "n_catalog", "n_analytic", "n_emission_line_galaxies")}
    for view, roll in zip(base, ROLLS):
        old = view["renderer"]
        # Extract neighbors only. Target continuum is the same DESI render scaled to Deep.
        target = Galaxy(
            str(d["id"]),
            XY,
            sl.make_line_complex_components(
                old.base_morphology, redshift=d["z"], primary_flux_erg_cm2_s=d["ha"], complex_name="Halpha"
            ),
        )
        cut = sl.extract_target_cutout_and_contaminants(
            target,
            neighbors if not roll else list(map(rotate_neighbor, neighbors)),
            line_wavelength_A=old.line_waves[1],
            origin_xy=old.origin_xy,
            shape_yx=old.shape_yx,
            sampling=sl.Sampling(radial_order=16, azimuthal_order=24, cutoff_re=4.0, max_wave_step_A=15.0),
            **instrument_options(args, "deep"),
        )
        t = cut["instrument"].total_exposure_s
        opts = dict(view["options"], total_time_s=t, order=cut["order1"])
        r = sl.FastMultiLineRenderer(
            base_morphology=old.base_morphology,
            line_wavelengths_A=old.line_waves,
            line_relative_fluxes=old.line_rel_flux,
            line_names=old.line_names,
            reference_flux_erg_cm2_s=d["ha"],
            **opts,
        )
        cont = view["continuum_template"] * (t / old.total_time_s)
        field = cut["total_contaminant_image"]
        meta[f"contamination_{roll}_e"] = float(field.sum())
        line = r.render(vproj_km_s=d["vproj"], rt_pixel=0.6 * r.stellar_re_pixel, sigma_v_km_s=d["sigma"])
        visits.append(
            expose(
                dict(
                    renderer=r,
                    continuum_template=cont,
                    background_e=cut["background_e"],
                    read_noise_e=cut["read_noise_e"],
                    contaminant_templates=cut["contaminant_templates"],
                ),
                line,
                cont + field,
                (*key, roll),
            )
        )
    rows = []
    for strategy in STRATEGIES:
        try:
            fit = sl.fit_crowded_multiroll_kinematics_2d(
                visits,
                strategy=strategy,
                include_slope_basis=True,
                flux_prior_sigma=0.35,
                slope_prior_sigma=0.5,
                nuisance_mode="oracle_fixed",
                free_per_visit_vsys=False,
            )
        except NUMERIC_ERRORS as exc:
            rows.append(dict(meta, method=strategy, ok=False, status="failed", error=str(exc)))
            continue
        rows.append(
            dict(
                meta,
                method=strategy,
                ok=fit["status"] == "ok" and not fit["bad_fit"],
                **{k: fit[k] for k in ("status", "bad_fit", "v2re_km_s", "delta_chi2_rot", "n_contaminants")},
            )
        )
    return rows


NUMERIC_ERRORS = (FloatingPointError, ValueError, RuntimeError, np.linalg.LinAlgError)


def trials(job):
    d, split, cohorts, args, spec = job
    output = []
    try:
        base = templates(d, args)
    except NUMERIC_ERRORS as exc:
        base = None
        error = str(exc)
    for cohort, weight in cohorts.items():
        for arm in ARMS if split == "validation" and cohort == "rotator" else ARMS[:1]:
            scale = 1.0 if arm == ARMS[0] else d["scale"]
            truth = 0.0 if cohort in ("static", "reg_static", "mismatch") else d["v2"]
            common = {
                k: d[k]
                for k in (
                    "id",
                    "kind",
                    "group",
                    "stratum",
                    "z",
                    "ha",
                    "re",
                    "pa",
                    "n",
                    "sigma",
                    "nii_to_ha",
                    "sii_to_ha",
                    "sii_doublet_ratio",
                    "inclination_decoupled",
                    "kinematic_inclination_deg",
                    "morph_axis_ratio",
                )
            }
            common.update(
                split=split, cohort=cohort, arm=arm, flux_scale=scale, weight=weight, true_v2_km_s=truth
            )
            methods = (
                STRATEGIES
                if cohort == "crowding"
                else (("smooth", "dense") if cohort == "clump" else ("smooth",))
            )
            try:
                if base is None or scale is None:
                    raise ValueError(error if base is None else "invalid aperture scale")
                if cohort == "crowding":
                    output.extend(dict(common, **row) for row in crowded(d, base, args))
                    continue
                visits, meta = inject(d, base, args, cohort, scale, spec)
            except NUMERIC_ERRORS as exc:
                output.extend(
                    dict(common, method=m, status="failed", ok=False, error=str(exc)) for m in methods
                )
                continue
            for method in methods:
                try:
                    row = fit_profile(visits, meta if method == "smooth" else {}, method == "dense")
                except NUMERIC_ERRORS as exc:
                    row = dict(status="failed", ok=False, error=str(exc))
                output.append(dict(common, method=method, **row))
    return output


def nested_weights(sample, n):
    """Take fixed prefixes per stratum, preserving the exact parent sum for smaller cohorts."""
    groups = {}
    for d in sample:
        groups.setdefault(d["stratum"], []).append(d)
    cells = list(groups.values())
    caps = np.array(list(map(len, cells)))
    counts = np.ones(len(cells), int)
    for _ in range(n - len(cells)):
        counts[np.argmax(np.where(counts < caps, caps / (counts + 1), -1))] += 1
    return {
        d["id"]: float(d["weight"] * len(cell) / count)
        for cell, count in zip(cells, counts)
        for d in cell[:count]
    }


def jobs(disks, args, spec):
    counts = [(args.n_cal_rot, args.n_cal_static), (args.n_val_rot, args.n_val_static)]
    sizes = [max(n, s, args.n_mismatch, args.n_reg) for n, s in counts]
    draws = sample_parent(disks, *sizes, args.seed, min_draw=min(map(min, counts)))
    for split, sample, (nr, ns) in zip(("calibration", "validation"), draws, counts):
        rot = nested_weights(sample, nr)
        reg = subset(sample, args.n_reg, args.seed, split + "reg")
        cohorts = dict(
            rotator=rot,
            static=nested_weights(sample, ns),
            mismatch=subset(sample, args.n_mismatch, args.seed, split + "mis"),
            reg_rotator=reg,
            reg_static=reg,
        )
        if split == "validation":
            val = [dict(d, weight=rot[d["id"]]) for d in sample if d["id"] in rot]
            # Draw clumpy-map and Deep-crowding sub-benchmarks from the bright resolved
            # validation tail (highest F_Ha * sqrt(Re)) so SNR is in the detectable regime.
            bright_val = sorted(val, key=lambda d: (-d["ha"] * math.sqrt(d["re"]), d["id"]))
            clump_pool = bright_val[: min(len(bright_val), max(args.n_clump_map, int(2 * args.n_clump_map)))]
            crowd_pool = bright_val[: min(len(bright_val), max(args.n_crowd, int(2 * args.n_crowd)))]
            cohorts.update(
                clump=subset(clump_pool, args.n_clump_map, args.seed, "map"),
                crowding=subset(crowd_pool, args.n_crowd, args.seed, "crowd"),
            )
        for d in sample:
            active = {k: v[d["id"]] for k, v in cohorts.items() if d["id"] in v}
            if active:
                yield d, split, active, args, spec


def population(rows):
    return {
        name: sl.summarize_kinematics_population(rows, weight_key=key)
        for name, key in (("unweighted", None), ("ht_weighted", "weight"))
    }


def stats(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, median=None, rms=None, p16=None, p84=None)
    a, b, c = np.percentile(x, [16, 50, 84])
    return dict(n=len(x), median=b, rms=np.sqrt(np.mean(x * x)), p16=a, p84=c)


def accurate(r):
    y, t = r.get("v2re_km_s", np.nan), r["true_v2_km_s"]
    return bool(r["ok"] and y * t > 0 and abs(y - t) <= max(35, 0.2 * abs(t)))


def crowd_summary(rows):
    valid = [r for r in rows if r["ok"]]
    err = [np.sign(r["true_v2_km_s"]) * (r["v2re_km_s"] - r["true_v2_km_s"]) for r in valid]
    hits = sum(map(accurate, valid))
    return dict(
        n=len(rows),
        n_valid=len(valid),
        n_accurate=hits,
        rmse_km_s=stats(err)["rms"],
        bias_km_s=np.mean(err) if err else None,
        accuracy_valid=hits / len(valid) if valid else None,
        recovery_yield=hits / len(rows) if rows else None,
    )


def calibrate(rows):
    def group(*names):
        return [r for r in rows if r["cohort"] in names]

    reg = group("reg_static", "reg_rotator")
    # Include a finite conservative endpoint for small control samples.
    thresholds = [3.841459, 6.634897, 9.0, 16.0, 25.0, 50.0]
    endpoint = max((r["delta_chi2_null"] for r in rows if r["ok"]), default=0.0)
    if endpoint > thresholds[-1]:
        thresholds.append(endpoint)
    return sl.calibrate_selection_rule(
        rotators=group("rotator"),
        statics=group("static"),
        morphology_mismatches=group("mismatch"),
        registration_perturbations=reg,
        target_static_fpr=0.02,
        max_mismatch_accept_rate=0.05,
        max_reg_static_fpr=0.02 if reg else None,
        detect_grid=thresholds,
        soft_fs_grid=FS,
        velocity_domain_km_s=(-400.0, 400.0),
    )


def flux_bins(rows, area):
    logf = np.log10([r["ha"] for r in rows])
    edges = np.linspace(np.floor(logf.min() * 2) / 2, np.floor(logf.max() * 2) / 2 + 0.5, 7)
    output = []
    for arm in ARMS:
        for group in ("EXP_SER", "REX"):
            for lo, hi in zip(edges, edges[1:]):
                sub = [
                    r for r, f in zip(rows, logf) if r["arm"] == arm and r["group"] == group and lo <= f < hi
                ]
                total = sum(r["weight"] for r in sub)
                good = sum(r["weight"] for r in sub if r["accurate_q"])
                output.append(
                    dict(
                        arm=arm,
                        group=group,
                        lo=lo,
                        hi=hi,
                        n=len(sub),
                        ht_total=total,
                        efficiency=good / total if total else None,
                        yield_deg2=good / area if total else None,
                    )
                )
    return output


def report_results(rows, disks, areas, args, spec):
    cal = [r for r in rows if r["split"] == "calibration"]
    val = [r for r in rows if r["split"] == "validation"]
    ids = [{r["id"] for r in sample} for sample in (cal, val)]
    if ids[0] & ids[1]:
        raise ValueError("TARGETID overlap")
    calibration = calibrate(cal)
    rule = calibration["best_rule"]
    for r in val:
        if r["cohort"] != "crowding":
            decision = sl.evaluate_selection_rule(r, rule)
            r.update(
                selected_q=decision["selected_q"],
                failed_gates=decision["failed_gates"],
                z_soft=r.get("z_soft_by_fs", {}).get(rule.soft_var_fraction),
            )
            r["accurate_q"] = r["selected_q"] and accurate(r)

    def group(*names):
        return [r for r in val if r["cohort"] in names]

    rot = group("rotator")
    area = math.fsum(areas.values())
    arms = {}
    for arm in ARMS:
        sample = [r for r in rot if r["arm"] == arm]
        total = math.fsum(r["weight"] for r in sample)
        if not math.isclose(total, len(disks)):
            raise ValueError("HT weights do not close")
        summary = population(sample + (group("static") if arm == ARMS[0] else []))
        block = summary["ht_weighted"]["all_opportunities"]
        summary.update(
            weight_sum=total,
            yield_deg2=sum(r["weight"] for r in sample if r["accurate_q"]) / area,
            yield_ci95_deg2=np.asarray(block["yield_all_ci95"]) * total / area,
            q_deg2=sum(r["weight"] for r in sample if r["selected_q"]) / area,
        )
        summary["delta_vs_legacy_deg2"] = (
            summary["yield_deg2"] - {"wide": 41.0, "deep": 92.4}[args.survey_depth]
        )
        arms[arm] = summary
    reg = group("reg_static", "reg_rotator")
    valid_reg = [r for r in reg if r["ok"]]
    crowd = group("crowding")
    smooth, dense = ([r for r in group("clump") if r["method"] == m] for m in ("smooth", "dense"))
    rex = [d for d in disks if d["kind"] == "REX"]
    cosines = np.cos(np.deg2rad([d["kinematic_inclination_deg"] for d in rex]))
    n, seconds = EXPOSURES[args.survey_depth]
    return dict(
        cess_version=cess.__version__,
        seed=args.seed,
        config=vars(args),
        shard_areas_deg2=areas,
        area_deg2=area,
        n_parent_disks=len(disks),
        interpretation="Conditional TF injections on DESI hp10. Signed projected V(2 stellar Re). "
        "Yield counts correct-sign Q within max(35 km/s,20%) per all rotating opportunities. "
        "Kish Wilson intervals condition on the calibrated rule and sampled sky.",
        survey=dict(
            band="GI",
            preset="csst_msc_v3",
            pixel_scale_arcsec=0.074,
            **instrument_options(args, args.survey_depth),
            roll_deg=ROLLS,
            per_roll_s=n * seconds,
            total_s=2 * n * seconds,
            exposures_per_roll=n,
            source_xy_pix=XY,
            continuum="observed fnu [microJy] = coeffs @ basis, wavelength = rest A * (1+z)",
            vproj_grid_km_s=VG,
            rt_grid_over_re=RT,
            prior_sigma_xy_pix=0.35,
            v_sys_prior_sigma_km_s=250.0,
            dispersion="TF sigma_v(z) shared across transitions",
            soft_fs=FS,
            line_complex="Halpha_NII_SII, individual measured fluxes, missing or invalid components zero",
            extraction="Right +1 order, half-height min(60, ceil(2.5 Re + 5)) pix plus line span along x",
            noise="Poisson source + sky/dark, coadded Gaussian read noise. Smoothed data variance.",
            rotation="arctan, Rt=0.6 stellar Re, random spin sign, native Tractor profile for stars and gas",
        ),
        sampling=dict(
            n_records=len(rows),
            calibration_ids=sorted(ids[0]),
            validation_ids=sorted(ids[1]),
            disjoint=True,
            design="Flux and size quantiles x morphology, coarsened to cover every stratum. Opposite random permutation ends. HT Nh/nh.",
            n_failed=sum(not r["ok"] for r in rows),
            n_exceptions=sum(r["status"] == "failed" for r in rows),
        ),
        rex=dict(
            n=len(rex),
            n_decoupled=sum(d["inclination_decoupled"] for d in rex),
            n_round=sum(d["morph_axis_ratio"] == 1 for d in rex),
            n_forced_face_on=sum(d["kinematic_inclination_deg"] == 0 for d in rex),
            isotropic_prior="uniform cos(i) on [0,1]",
            mean_cos_i=np.mean(cosines) if rex else None,
            cos_i_histogram=np.histogram(cosines, bins=10, range=(0, 1))[0],
        ),
        aperture=dict(
            parent_flux_scale_median=stats([d["scale"] for d in disks])["median"],
            invalid_scales=sum(d["scale"] is None for d in disks),
            arms=arms,
            paired_shift_deg2=arms[ARMS[1]]["yield_deg2"] - arms[ARMS[0]]["yield_deg2"],
            legacy_uncalibrated_ApJS_R3_deg2=dict(wide=41.0, deep=92.4),
            bins=flux_bins(rot, area),
            pairing="Fixed APERCORR parent and calibration, same sky and read draws. Only validation rotators rescaled.",
        ),
        calibration=dict(
            **calibration, target_static_fpr=0.02, max_mismatch_accept_rate=0.05, max_reg_static_fpr=0.02
        ),
        validation=population(group("static") + [r for r in rot if r["arm"] == ARMS[0]]),
        morphology_mismatches=population(group("mismatch")),
        registration=dict(
            perturbation="Measured post-affine dx, dy plus independent 0.35 pix shifts per roll, shared 250 km/s systemic scatter",
            distortion=asdict(spec),
            population=population(reg),
            dv_sys_km_s=stats([r["dv_sys_km_s"] for r in valid_reg]),
            **{
                name: stats([r[f"residual_xy_{roll}_pix"][j] for r in valid_reg for roll in ROLLS])
                for j, name in enumerate(("dx_pix", "dy_pix"))
            },
        ),
        clumpy=dict(
            mode="dense",
            n_target_nodes=177,
            smooth=population(smooth),
            dense=population(dense),
            common_q=sl.compare_methods_common_q(smooth, dense),
            registration="Smooth blind, dense fixed at nominal registration",
            paired_valid=[
                dict(
                    id=a["id"],
                    abs_error_smooth_km_s=abs(a["v2re_km_s"] - a["true_v2_km_s"]),
                    abs_error_dense_km_s=abs(b["v2re_km_s"] - b["true_v2_km_s"]),
                    z_soft_smooth=a["z_soft"],
                    z_soft_dense=b["z_soft"],
                )
                for a, b in zip(smooth, dense, strict=True)
                if a["ok"] and b["ok"]
            ],
        ),
        crowding=dict(
            depth="deep",
            exposures_per_roll=8,
            exposure_time_s=250,
            total_s=4000,
            mag_range_ab=[16, 24],
            n_catalog=sum(r.get("n_catalog", 0) for r in crowd if r["method"] == STRATEGIES[0]),
            n_stars=sum(r.get("n_stars", 0) for r in crowd if r["method"] == STRATEGIES[0]),
            n_analytic=sum(r.get("n_analytic", 0) for r in crowd if r["method"] == STRATEGIES[0]),
            flux_prior_sigma=0.35,
            slope_prior_sigma=0.5,
            include_slope_basis=True,
            model="COSMOS2020 counts + high-latitude stars, fixed geometry, valid and accurate / all, no Q",
            nuisance_mode="oracle_fixed",
            contamination_e_per_roll=stats(
                [
                    r[f"contamination_{roll}_e"]
                    for r in crowd
                    if r["method"] == STRATEGIES[0] and "contamination_0_e" in r
                    for roll in ROLLS
                ]
            ),
            **{m: crowd_summary([r for r in crowd if r["method"] == m]) for m in STRATEGIES},
        ),
    )


def finite(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return finite(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): finite(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list, np.ndarray)):
        return [finite(v) for v in obj]
    if isinstance(obj, np.generic):
        return finite(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return str(obj) if isinstance(obj, Path) else obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-shards", nargs="+", default=[str(DEFAULT)])
    parser.add_argument("--cosmos-shards", nargs="+", default=[str(COSMOS)])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--survey-depth", choices=EXPOSURES, default="wide")
    parser.add_argument("--psf-mode", choices=("csst_optical_2d", "gaussian"), default="csst_optical_2d")
    field = parser.add_mutually_exclusive_group()
    field.add_argument("--apply-field-distortion", action="store_true", default=True)
    field.add_argument("--no-field-distortion", dest="apply_field_distortion", action="store_false")
    for name, default in (
        ("cal-rot", 48),
        ("val-rot", 64),
        ("cal-static", 64),
        ("val-static", 64),
        ("mismatch", 16),
        ("reg", 12),
        ("crowd", 4),
        ("clump-map", 4),
    ):
        parser.add_argument(
            "--n-" + name,
            type=int,
            default=default,
            help={
                "mismatch": "Static clumpy disks per split",
                "reg": "Paired static and rotating disks per split",
                "crowd": "Validation rotators at Deep depth",
                "clump-map": "Validation rotators with H II clumps",
            }.get(name),
        )
    cuts = dict(z_min=0.02, z_max=0.45, min_re_arcsec=0.40, min_ha_flux=5e-16)
    for key, x in cuts.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=x)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args(argv)
    if min(args.n_mismatch, args.n_reg, args.n_crowd, args.n_clump_map) < 0:
        parser.error("negative cohort size")
    if min(args.n_cal_rot, args.n_val_rot, args.n_cal_static, args.n_val_static, args.workers) < 1:
        parser.error("positive calibration, validation and worker counts required")

    def expand(patterns):
        return sorted({str(Path(p).resolve()) for pattern in patterns for p in glob(pattern)})

    paths = expand(args.input_shards)
    if not paths:
        parser.error("no matching DESI shards")
    args.cosmos_paths = expand(args.cosmos_shards) if args.n_crowd else []
    disks, areas = load_parent(paths, seed=args.seed, **{k: getattr(args, k) for k in cuts})
    spec = sl.measure_nominal_distortion_residuals((1,))
    work = list(jobs(disks, args, spec))
    if args.workers == 1:
        rows = [r for job in work for r in trials(job)]
    else:
        os.environ["OMP_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for block in pool.map(trials, work) for r in block]
    report = report_results(rows, disks, areas, args, spec)
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"{PREFIX}_records.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                    for k, v in finite(r).items()
                }
            )
    clean = finite(report)
    (out / f"{PREFIX}_report.json").write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    if not args.skip_plot:
        plot(report, rows, out)
    return clean


def plot(report, rows, out):
    # Read-only home on batch hosts. Reuse the user's versioned font cache.
    cache = Path.home() / ".matplotlib"
    if "MPLCONFIGDIR" in os.environ or os.access(cache, os.W_OK):
        return _draw(report, rows, out)
    with tempfile.TemporaryDirectory() as tmp:
        for font in cache.glob("fontlist-v*.json"):
            shutil.copyfile(font, Path(tmp) / font.name)
        os.environ["MPLCONFIGDIR"] = tmp
        try:
            _draw(report, rows, out)
        finally:
            os.environ.pop("MPLCONFIGDIR", None)


def _draw(report, rows, out):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    blue, orange, ink = "#005E87", "#B64B18", "#192F42"

    def fmt(x):
        return f"{x:.1f}" if x is not None and np.isfinite(x) else "—"

    with mpl.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": ink,
            "text.color": ink,
            "axes.labelcolor": ink,
            "pdf.fonttype": 42,
        }
    ):
        fig = Figure(figsize=(14, 10))
        FigureCanvasAgg(fig)

        def panel(x, y, title, caption):
            fig.text(x, y, title, fontsize=14, fontweight="bold")
            fig.text(x, y - 0.027, caption, fontsize=10)

        def axes(x, y, w, h):
            ax = fig.add_axes((x, y, w, h))
            ax.grid(alpha=0.16)
            ax.set_axisbelow(True)
            return ax

        v = [r for r in rows if r["split"] == "validation" and r["ok"]]
        points = [r for r in v if r["cohort"] == "rotator" and r["arm"] == ARMS[0]]
        q = report["validation"]["ht_weighted"]["q_selected"]
        n_valid = len(points)
        n_all = report["validation"]["unweighted"]["all_opportunities"]["n_total"]
        panel(
            0.072,
            0.955,
            "A   Projected rotation  ·  " + report["config"]["survey_depth"].title(),
            f"APERCORR   /   valid {n_valid}/{n_all}   /   Q {q['n_selected_q']}   /   HT RMSE {fmt(q['rmse_q_km_s'])}, bias {fmt(q['sign_aligned_bias_mean_q_km_s'])} km/s",
        )
        ax = axes(0.074, 0.602, 0.366, 0.292)
        lim = max([210] + [1.1 * abs(r[k]) for r in points for k in ("v2re_km_s", "true_v2_km_s")])
        x = np.linspace(-lim, lim, 200)
        tol = np.maximum(0.2 * abs(x), 35.0)
        ax.fill_between(x, x - tol, x + tol, color="#E4EDF1", label="±20% or 35 km/s")
        ax.plot(x, x, color=ink, lw=0.8)
        for g, color, marker, label in [
            (None, "#88959E", ".", "Valid"),
            ("EXP_SER", blue, "o", "Q  EXP/SER"),
            ("REX", orange, "^", "Q  REX"),
        ]:
            group = [r for r in points if g is None or (r["group"] == g and r["selected_q"])]
            ax.scatter(
                [r["true_v2_km_s"] for r in group],
                [r["v2re_km_s"] for r in group],
                color=color,
                marker=marker,
                label=label,
                s=33,
            )
        ax.set(
            xlim=(-lim, lim),
            ylim=(-lim, lim),
            xlabel=r"True $V(2R_e)$  [km/s]",
            ylabel=r"Fitted $V(2R_e)$  [km/s]",
        )
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", columnspacing=0.7, handletextpad=0.4)

        ap = report["aperture"]
        a, b = [ap["arms"][arm]["yield_deg2"] for arm in ARMS]
        panel(
            0.562,
            0.955,
            "B   hp10   /   HT recovery by native Hα flux",
            f"Δ yield {b-a:+.1f} deg⁻²   ({a:.1f} → {b:.1f})   /   R3 uncalibrated W/D  41.0 / 92.4",
        )
        top = axes(0.567, 0.758, 0.401, 0.113)
        bot = axes(0.567, 0.602, 0.401, 0.115)
        for arm, color, name in zip(ARMS, (blue, orange), ("APERCORR", "Gas 1.25")):
            for g, style, label in [("EXP_SER", "o-", "EXP/SER"), ("REX", "^--", "REX")]:
                bins = [r for r in ap["bins"] if r["arm"] == arm and r["group"] == g]
                for axis, key in [(top, "efficiency"), (bot, "yield_deg2")]:
                    offset = (-0.12 if arm == ARMS[0] else 0.12) + (-0.055 if g == "EXP_SER" else 0.055)
                    axis.set_xlim(bins[0]["lo"], bins[-1]["hi"])
                    axis.plot(
                        [(r["lo"] + r["hi"]) / 2 + offset * (r["hi"] - r["lo"]) for r in bins],
                        [np.nan if r[key] is None else r[key] for r in bins],
                        style,
                        color=color,
                        markersize=5,
                        label=f"{name} {label}",
                        lw=1.25,
                    )
        top.set(ylim=(-0.05, 1.05), ylabel="Accurate Q / all")
        top.tick_params(labelbottom=False)
        top.legend(
            frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.01), loc="lower center", fontsize=8, borderaxespad=0
        )
        bot.set(
            xlabel=r"$\log_{10}\, F_{\rm H\alpha}$  [erg s$^{-1}$ cm$^{-2}$]", ylabel="Yield [deg⁻² / bin]"
        )
        bot.set_ylim(bottom=-0.035 * max(1, bot.get_ylim()[1]), top=max(1, bot.get_ylim()[1] * 1.07))

        reg = report["registration"]
        dist = reg["distortion"]
        panel(
            0.072,
            0.481,
            "C   Blind registration and Deep crowding",
            "FieldDistModel_v2.0   /   post-affine RMS (x, y) = "
            f"({1000*dist['post_affine_rms_dx_pix']:.3f}, {1000*dist['post_affine_rms_dy_pix']:.3f}) mpix",
        )
        ax = axes(0.074, 0.105, 0.185, 0.299)
        for j, (color, marker, label) in enumerate([(blue, "o", "x"), (orange, "^", "y")]):
            pairs = [
                (r["dv_sys_km_s"], r[f"residual_xy_{roll}_pix"][j])
                for r in v
                if r["cohort"].startswith("reg_")
                for roll in ROLLS
            ]
            ax.scatter(
                [p[0] for p in pairs], [p[1] for p in pairs], c=color, marker=marker, alpha=0.7, label=label
            )
        ax.axhline(0, color=ink, lw=0.6)
        ax.axvline(0, color=ink, lw=0.6)
        ax.set(xlabel=r"$\Delta v_{\rm sys}$  [km/s]", ylabel="Position residual [pix]")
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.0))
        crowd = report["crowding"]
        fig.text(0.283, 0.385, "16 ≤ AB ≤ 24   /   Deep", weight="bold")
        fig.text(0.283, 0.352, "Median contamination per roll")
        fig.text(0.283, 0.327, fmt(crowd["contamination_e_per_roll"]["median"]) + " electrons")
        for i, (method, label) in enumerate(zip(STRATEGIES, ("Unmitigated", "Joint deblend"))):
            c = crowd[method]
            y = 0.269 - 0.11 * i
            fig.text(0.283, y, label, color=(orange, blue)[i], weight="bold")
            fig.text(0.283, y - 0.029, f"RMSE  {fmt(c['rmse_km_s'])} km/s")
            fig.text(0.283, y - 0.057, f"Accurate  {c['n_accurate']} / {c['n']} targets")

        common = report["clumpy"]["common_q"]
        panel(
            0.562,
            0.481,
            "D   Clumpy disks   /   177-node emission map",
            f"Valid pairs {len(report['clumpy']['paired_valid'])}   /   common Q {common['n_common_q']} of {common['n_matched']}   /   "
            f"softening {report['calibration']['best_rule'].soft_var_fraction:.0%}",
        )
        by_method = [
            {r["id"]: r for r in v if r["cohort"] == "clump" and r["method"] == m}
            for m in ("smooth", "dense")
        ]
        for j, label in enumerate((r"$|\Delta V(2R_e)|$  [km/s]", r"Residual $z_{\rm soft}$")):
            ax = axes(0.568 + 0.231 * j, 0.105, 0.167, 0.299)
            matched = sorted(by_method[0].keys() & by_method[1].keys())
            for tid in matched:
                pair = [m[tid] for m in by_method]
                values = [abs(r["v2re_km_s"] - r["true_v2_km_s"]) if not j else r["z_soft"] for r in pair]
                ax.plot([0, 1], values, color="#8C9EAA", lw=0.95)
                ax.scatter([0, 1], values, c=[orange, blue], zorder=3)
            if not matched:
                ax.text(0.5, 0.5, "No valid pairs", ha="center", transform=ax.transAxes)
            ax.set(xlim=(-0.25, 1.25), ylabel=label)
            ax.set_xticks([0, 1], ["Smooth", "Dense"])
            if not j:
                ax.set_ylim(bottom=0, top=max(1.0, ax.get_ylim()[1]))
        fig.savefig(out / f"{PREFIX}_diagnostics.png", dpi=200)
        fig.savefig(out / f"{PREFIX}_diagnostics.pdf")


if __name__ == "__main__":
    main()
