"""WP-3A.2b. Audit DESI 1.5 arcsec fiber corrections against size and H-alpha LFs.

Fluxes are FastSpecFit narrow-line fluxes (1e-17 erg/s/cm2). LF densities
are shell counts per comoving Mpc^3 per dex, without a Vmax correction.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from astropy.io import fits

if __package__:
    from .prepare_desi_modern_catalog import sersic_fiber_enclosed_fraction
    from .validate_intrinsic_catalog import cosmology, lf_parameters, log_phi_per_dex
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from prepare_desi_modern_catalog import sersic_fiber_enclosed_fraction
        from validate_intrinsic_catalog import cosmology, lf_parameters, log_phi_per_dex
    finally:
        sys.path.pop(0)

SIZE = [0, 0.5, 1, 1.5, 2.5, 5]
CONTROL = [0.3, 0.8, 1.3, 2, 4]
PIXEL = 4 * np.pi * (180 / np.pi) ** 2 / (12 * 64 ** 2)
FAST = {
    "METADATA": "SPECTYPE ZWARN DELTACHI2 Z HEALPIX FLUX_R MW_TRANSMISSION_R FLUX_G MW_TRANSMISSION_G",
    "SPECPHOT": "LOGMSTAR SFR FLUX_SYNTH_PHOTMODEL_R FLUX_SYNTH_SPECMODEL_R",
    "FASTSPEC": "APERCORR APERCORR_G APERCORR_R HALPHA_FLUX HALPHA_FLUX_IVAR HBETA_FLUX HBETA_FLUX_IVAR NII_6584_FLUX OIII_5007_FLUX",
}
TRACTOR = {
    "TRACTORPHOT": "TYPE SHAPE_R SHAPE_E1 SHAPE_E2 SERSIC PSFSIZE_R APFLUX_R FLUX_R FIBERFLUX_R MW_TRANSMISSION_R FLUX_G MW_TRANSMISSION_G"
}
OPTIONAL = set(
    "HEALPIX FLUX_G MW_TRANSMISSION_G APERCORR_G APERCORR_R FLUX_SYNTH_PHOTMODEL_R FLUX_SYNTH_SPECMODEL_R".split()
)


def read(paths, schema):
    """Copy only requested FITS columns. Retain first occurrence across overlapping files."""
    chunks = []
    for path in paths:
        data = {}
        with fits.open(path, memmap=True) as hdus:
            for ext, cols in schema.items():
                tab = hdus[ext].data
                ids = np.array(tab["TARGETID"], dtype=np.int64)
                if "TARGETID" in data and not np.array_equal(ids, data["TARGETID"]):
                    raise ValueError(f"{path}: misaligned TARGETID in {ext}")
                data["TARGETID"] = ids
                for k in cols.split():
                    if k not in tab.names and (
                        k in OPTIONAL or (ext == "METADATA" and k in ("FLUX_R", "MW_TRANSMISSION_R"))
                    ):
                        data[k] = np.full(len(ids), np.nan)
                    elif k in ("SPECTYPE", "TYPE"):
                        data[k] = np.char.strip(np.asarray(tab[k], dtype=str))
                    else:
                        data[k] = np.array(tab[k], dtype=float)
        chunks.append(data)
    allcols = {k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]}
    _, idx = np.unique(allcols["TARGETID"], return_index=True)
    return {k: v[idx] for k, v in allcols.items()}, len(allcols["TARGETID"]) - len(idx)


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=(b > 0) & np.isfinite(b))


def log(x):
    return np.log10(x, out=np.full_like(x, np.nan, dtype=float), where=(x > 0) & np.isfinite(x))


def stats(x):
    x = x[np.isfinite(x)]
    lo, mid, hi = np.percentile(x, [16, 50, 84]) if x.size else (None,) * 3
    return dict(count=len(x), median=mid, p16=lo, p84=hi)


def bins(x, edges):
    for a, b in zip(edges, edges[1:]):
        yield [a, b], (x >= a) & (x < b)


def load(args):
    f, df = read(args.fastspec, FAST)
    t, dt = read(args.tractor, TRACTOR)
    if t["APFLUX_R"].shape != (len(t["TYPE"]), 8):
        raise ValueError("Expected eight APFLUX_R apertures")
    _, i, j = np.intersect1d(f["TARGETID"], t["TARGETID"], return_indices=True)
    quality = (f["SPECTYPE"] == "GALAXY") & (f["ZWARN"] == 0) & (f["DELTACHI2"] > 40)
    # Bright tracer population precedes aperture, redshift and emission-line cuts.
    r = ratio(f["FLUX_R"], f["MW_TRANSMISSION_R"])
    r[i] = np.where(np.isfinite(r[i]), r[i], ratio(t["FLUX_R"][j], t["MW_TRANSMISSION_R"][j]))
    pix = f["HEALPIX"]
    if args.area_deg2 is None and not np.isfinite(pix).all():
        raise ValueError("HEALPIX required unless --area-deg2 supplied")
    pixels, n = np.unique(pix[quality & (r > 10 ** 1.2) & np.isfinite(pix)], return_counts=True)
    good = n / PIXEL >= args.min_pixel_bright_density
    geom = good.sum() * PIXEL
    eff = n[good].sum() / args.nominal_bgs_bright_density
    area = dict(
        n_good_pixels=int(good.sum()),
        geom_area_deg2=geom,
        fiber_completeness=eff / geom if geom else None,
        eff_area_deg2=args.area_deg2 or eff,
        area_override=args.area_deg2 is not None,
        n_bright_good=int(n[good].sum()),
        good_pixels=pixels[good].tolist(),
    )
    meta = dict(
        n_fast=len(pix), n_tractor=len(t["TYPE"]), n_matched=len(i), duplicates_first_kept=[df, dt]
    )
    d = {k: v[i] for k, v in f.items()}
    for k, v in t.items():
        if k in ("FLUX_G", "MW_TRANSMISSION_G"):
            d[k] = np.where(np.isfinite(v[j]), v[j], d[k])
        else:
            d[k] = v[j]
    valid = np.logical_and.reduce(
        [np.isfinite(d[k]) & (d[k] > 0) for k in ("APERCORR", "FLUX_R", "FIBERFLUX_R")]
    )
    clean = valid & quality[i] & (d["Z"] >= 0.02) & (d["Z"] <= 0.45)
    meta["n_clean"] = int(clean.sum())
    d["lf_mask"] = np.ones(len(i), bool) if args.area_deg2 else np.isin(pix[i], pixels[good])
    d["broad"] = ratio(d["FLUX_R"], d["FIBERFLUX_R"])
    d["synth"] = ratio(d["FLUX_SYNTH_PHOTMODEL_R"], d["FLUX_SYNTH_SPECMODEL_R"])

    def summary(m):
        return dict(
            count=int(m.sum()),
            apercorr=stats(d["APERCORR"][m]),
            flux_over_fiberflux=stats(d["broad"][m]),
            ratio_over_apercorr=stats(d["broad"][m] / d["APERCORR"][m]),
            photmodel_over_specmodel=stats(d["synth"][m]),
        )

    types = {k: summary(clean & (d["TYPE"] == k)) for k in ("PSF", "REX", "EXP", "SER", "DEV")}
    types["matched_psf_before_spectral_cuts"] = summary(valid & (d["TYPE"] == "PSF"))
    return {k: v[clean] for k, v in d.items()}, meta, area, types


def corrections(d, etas):
    re = d["SHAPE_R"]
    typ = d["TYPE"]
    resolved = (typ != "PSF") & (re > 0) & np.isfinite(re)
    radius = np.where(resolved, re, 0.0)
    n = np.where(typ == "DEV", 4, np.where(typ == "SER", d["SERSIC"], 1.0))
    n = np.where(np.isfinite(n) & (n > 0), n, 1.0)
    e = np.hypot(d["SHAPE_E1"], d["SHAPE_E2"])
    e = np.where((typ != "REX") & (e < 1), e, 0.0)
    psf = d["PSFSIZE_R"]
    params = n, (1 - e) / (1 + e), np.where((psf > 0) & np.isfinite(psf), psf, 1.1)
    star = sersic_fiber_enclosed_fraction(radius, *params)
    base = d["APERCORR"]
    arms = dict(raw_fiber=np.ones_like(re), apercorr=base, flux_over_fiberflux=d["broad"])
    for band in "GR":
        x = d["APERCORR_" + band]
        arms["apercorr_" + band.lower()] = np.where((x > 0) & np.isfinite(x), x, base)
    for eta in sorted({1.15, 1.25, *etas} - {1.0}):
        gas = sersic_fiber_enclosed_fraction(radius * eta, *params)
        factor = np.clip(ratio(star, gas), 1.0, 2.5)
        arms["sersic_gas_" + str(round(100 * eta, 10)).removesuffix(".0")] = base * np.where(
            resolved, factor, 1.0
        )
    cog = []
    empirical = ratio(d["FLUX_R"], d["APFLUX_R"][:, 1])
    for limits, m in bins(re, SIZE):
        cog.append(
            dict(
                bin=limits,
                count=int(m.sum()),
                apercorr=stats(base[m]),
                flux_over_apflux=stats(empirical[m]),
                flux_over_fiberflux=stats(d["broad"][m]),
                analytic=stats(1 / star[m]),
            )
        )
    return arms, cog


def diagnostics(d, args):
    """Case B 2.86 and Calzetti k(4861), k(6563), with zero attenuation floor."""
    ha, hb = d["HALPHA_FLUX"], d["HBETA_FLUX"]

    def sn(line):
        return d[line + "_FLUX"] * np.sqrt(np.maximum(0, d[line + "_FLUX_IVAR"]))

    sa, sb = sn("HALPHA"), sn("HBETA")
    x = log(ratio(d["NII_6584_FLUX"], ha))
    y = log(ratio(d["OIII_5007_FLUX"], hb))
    bpt = (x < 0.05) & (y < 1.3 + 0.61 / np.where(x < 0.05, x - 0.05, -1))
    scale = (100 * args.fastspec_h / args.H0) ** 2
    sfr = d["SFR"] * scale
    mass = d["LOGMSTAR"] + np.log10(scale)
    sf = bpt & (sa >= 10) & (sb >= 5) & (sfr > 1e-3) & np.isfinite(sfr)
    control = sf & (mass >= 9.8) & (mass <= 10.4) & (d["Z"] >= 0.08) & (d["Z"] <= 0.25)
    dust = np.maximum(0, 2.5 * 3.326 / (4.598 - 3.326) * log(ratio(ha, hb) / 2.86))
    fallback = stats(dust[sf])["median"]
    dust = np.where((sb >= 3) & np.isfinite(dust), dust, np.nan if fallback is None else fallback)
    color = -2.5 * log(
        ratio(ratio(d["FLUX_G"], d["MW_TRANSMISSION_G"]), ratio(d["FLUX_R"], d["MW_TRANSMISSION_R"]))
    )
    cosmo = cosmology(args.H0, args.Om0)
    obs = log(4 * np.pi * cosmo.luminosity_distance(d["Z"]).to_value("cm") ** 2 * ha * 1e-17)
    return dict(
        sf=sf,
        control=control,
        color=color,
        observed=obs,
        intrinsic=obs + 0.4 * dust,
        log_sfr=log(sfr),
        detected=(sa >= 3) & np.isfinite(obs),
        non_agn=bpt,
        median_A_Ha=fallback,
    )


def slope(x, y):
    dx = x - x.mean(axis=-1, keepdims=True)
    den = (dx ** 2).sum(axis=-1)
    return np.divide(
        (dx * (y - y.mean(axis=-1, keepdims=True))).sum(axis=-1),
        den,
        out=np.full_like(den, np.nan),
        where=den > 1e-20,
    )


def bootstrap(x, y, groups):
    """Paired object resamples for OLS and compact-referenced median differences."""
    rng = np.random.default_rng(42)

    def samples(n):
        for start in range(0, 200, 20):
            yield rng.integers(n, size=(20, n))

    slopes = np.concatenate([slope(x[i], y[i]) for i in samples(len(x))]) if len(x) > 1 else np.array([])

    def scatter(v):
        v = v[np.isfinite(v)]
        return np.std(v, ddof=1) if len(v) > 1 else None

    meds = [
        np.concatenate([np.median(v[i], axis=1) for i in samples(len(v))])
        if len(v)
        else np.full(200, np.nan)
        for v in groups
    ]
    return scatter(slopes), [scatter(v - meds[0]) for v in meds]


def trends(d, a, arms):
    sf = a["sf"]
    re = d["SHAPE_R"]
    c = a["color"]
    cuts = (
        np.percentile(c[sf & np.isfinite(c)], [100 / 3, 200 / 3]) if np.any(sf & np.isfinite(c)) else []
    )
    values = {k: a["intrinsic"] - a["log_sfr"] + log(v) for k, v in arms.items()}

    def split(x, edges):
        return [
            dict(
                bin=b,
                count=int((sf & m).sum()),
                medians={k: stats(v[sf & m])["median"] for k, v in values.items()},
            )
            for b, m in bins(x, edges)
        ]

    full = dict(
        count=int(sf.sum()),
        shape_r=split(re, SIZE),
        sersic=split(d["SERSIC"], [0, 1.5, 2.5, 6]),
        color_cuts=cuts,
        color_terciles=split(
            np.searchsorted(cuts, c, side="right").astype(float) + np.where(np.isfinite(c), 0, np.nan),
            [0, 1, 2, 3],
        ),
    )
    ctrl = a["control"]
    masks = [ctrl & m for _, m in bins(re, CONTROL)]
    result = {}
    for k, v in values.items():
        groups = [v[m] for m in masks]
        med = [np.median(g) if len(g) else np.nan for g in groups]
        delta = np.array(med) - med[0]
        valid = ctrl & (re > 0) & np.isfinite(re) & np.isfinite(v)
        x, y = log(re[valid] / 0.75), v[valid]
        err, bars = bootstrap(x, y, groups)
        result[k] = dict(
            medians=med,
            delta_dex=delta,
            delta_sigma_dex=bars,
            Delta_large_vs_compact=delta[-1],
            slope=float(slope(x, y)) if len(x) > 1 else None,
            slope_sigma=err,
            n_slope=len(x),
        )
    pred = {}
    for k in ("sersic_gas_115", "sersic_gas_125"):
        residual = log(arms["apercorr"] / arms[k])
        curve = np.array([np.median(residual[m]) if m.any() else np.nan for m in masks])
        pred[k] = dict(predicted_apercorr_bias_dex=curve, relative_dex=curve - curve[0])
    return dict(
        full_sf=full,
        fixed_mass=dict(
            count=int(ctrl.sum()), edges=CONTROL, counts=[int(m.sum()) for m in masks], arms=result
        ),
        analytic_predictions=pred,
        bootstrap=dict(seed=42, resamples=200),
    )


def luminosity_functions(d, a, arms, area, args):
    cosmo = cosmology(args.H0, args.Om0)

    def measure(key, lo, hi, nonagn=False):
        gama = key.startswith("GAMA")
        start = 41.25 if gama else 40.75
        edges = start + 0.25 * np.arange(9)
        centers = edges[:-1] + 0.125
        params = lf_parameters(key, cosmo)
        ref = log_phi_per_dex(centers, **params)
        volume = (
            np.diff(cosmo.comoving_volume([lo, hi]).value)[0]
            * area["eff_area_deg2"]
            / (4 * np.pi * (180 / np.pi) ** 2)
        )
        lum = a["intrinsic" if gama else "observed"]
        mask = d["lf_mask"] & a["detected"] & (d["Z"] >= lo) & (d["Z"] < hi) & np.isfinite(lum)
        if nonagn:
            mask &= a["non_agn"]
        out = {}
        for k, v in arms.items():
            n = np.histogram(lum[mask] + log(v[mask]), edges)[0]
            phi = log(n / (volume * 0.25)) if volume > 0 else np.full(8, np.nan)
            diff = phi - ref
            use = (n >= 5) & (centers >= 41.6) & (centers <= 43) & np.isfinite(diff)
            out[k] = dict(
                counts=n,
                log_phi=phi,
                delta_dex=diff,
                n_bright_bins=int(use.sum()),
                median_delta_dex=np.median(diff[use]) if use.any() else None,
                rms_dex=np.sqrt(np.mean(diff[use] ** 2)) if use.any() else None,
            )
        return dict(
            redshift=[lo, hi],
            n_selected=int(mask.sum()),
            volume_mpc3=volume,
            edges=edges,
            reference_log_phi=ref,
            parameters=params,
            arms=out,
        )

    return dict(
        **area,
        median_A_Ha=a["median_A_Ha"],
        GAMA_0205=measure("GAMA_0205", 0.17, 0.24),
        GAMA_0295=measure("GAMA_0295", 0.24, 0.35),
        Hayashi_all=measure("Ha_z0246", 0.15, 0.35),
        Hayashi_bpt_non_agn=measure("Ha_z0246", 0.15, 0.35, True),
    )


def recommend(trend, lf):
    shifts = trend["fixed_mass"]["arms"]

    def metrics(k):
        return dict(
            arm=k,
            Delta_large_vs_compact=shifts[k]["Delta_large_vs_compact"],
            gama_offset_dex=lf["GAMA_0205"]["arms"][k]["median_delta_dex"],
        )

    eligible = [
        k
        for k in shifts
        if metrics(k)["gama_offset_dex"] is not None
        and abs(metrics(k)["gama_offset_dex"]) <= 0.15
        and np.isfinite(metrics(k)["Delta_large_vs_compact"])
    ]
    best = min(eligible, key=lambda k: abs(metrics(k)["Delta_large_vs_compact"]), default=None)
    return dict(
        eligible_arms=eligible,
        best_eligible=metrics(best) if best else None,
        CSST_1D_ELG=metrics("apercorr"),
        CSST_2D_kinematics=dict(
            baseline="apercorr",
            gas_size_ratios=[1.15, 1.25],
            sensitivity=[metrics("sersic_gas_115"), metrics("sersic_gas_125")],
        ),
    )


def clean_json(x):
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, np.ndarray)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("fastspec", "tractor"):
        parser.add_argument("--" + k, required=True, nargs="+")
    for k, v in [
        ("H0", 70.0),
        ("Om0", 0.3),
        ("fastspec-h", 1.0),
        ("nominal-bgs-bright-density", 864.0),
        ("min-pixel-bright-density", 500.0),
        ("area-deg2", None),
    ]:
        parser.add_argument("--" + k, type=float, default=v)
    parser.add_argument("--gas-size-ratios", nargs="+", type=float, default=[1.0, 1.15, 1.25])
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-fig")
    parser.add_argument("--save-pdf", action="store_true")
    args = parser.parse_args(argv)
    if any(
        not np.isfinite(v) or v <= 0
        for v in [args.H0, args.fastspec_h, args.nominal_bgs_bright_density, *args.gas_size_ratios]
        + ([] if args.area_deg2 is None else [args.area_deg2])
    ) or not (0 <= args.Om0 <= 1 and 0 <= args.min_pixel_bright_density < np.inf):
        parser.error("Invalid cosmology, area, density or gas size ratio")
    outputs = [Path(args.output_json)]
    if args.output_fig:
        outputs.append(Path(args.output_fig))
    if args.save_pdf:
        outputs.append(outputs[-1].with_suffix(".pdf"))
    resolved = {p.resolve() for p in outputs}
    if len(resolved) != len(outputs) or resolved.intersection(
        Path(p).resolve() for p in args.fastspec + args.tractor
    ):
        parser.error("Use separate paths for inputs, JSON, PNG and PDF")
    d, meta, area, types = load(args)
    arms, cog = corrections(d, args.gas_size_ratios)
    a = diagnostics(d, args)
    trend = trends(d, a, arms)
    lf = luminosity_functions(d, a, arms, area, args)
    methods = dict(
        fiber_radius_arcsec=0.75,
        apflux_index=1,
        nside=64,
        area_tracer="Quality galaxies before z and line cuts, METADATA r/MW transmission (Tractor fallback), r < 19.5",
        morphology="DEV n=4, SER fitted n, otherwise n=1. Circular REX or invalid ellipticity. Missing PSF FWHM 1.1 arcsec",
        gas_model="Nelson+2016 / MaNGA motivated size sensitivity, fixed n and q, differential multiplier clipped to [1,2.5]",
        attenuation="Case B 2.86, Calzetti RV=4.05, nonnegative A_Ha, SF median below Hb SNR 3",
        non_agn="Positive BPT lines below Kauffmann+2003, x < 0.05",
        lf="Gunawardhana+2013 Table 2 and Hayashi+2020 Ha_z0246. Shell densities per Mpc^3 per dex, no Vmax",
        bright_bins="centers 41.6 to 43.0 and count >= 5",
        control="9.8 <= logM <= 10.4, 0.08 <= z <= 0.25. OLS uses all positive radii",
        bootstrap="OLS resamples objects. Median differences resample within bins with shared compact reference",
    )
    report = dict(
        config=vars(args),
        methods=methods,
        sample=meta,
        psf_and_type_audit=types,
        apflux_cog_check=cog,
        extended_disk_trend_audit=trend,
        lf_closure_audit=lf,
        recommendation=recommend(trend, lf),
    )
    path = Path(args.output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(report), allow_nan=False, indent=2) + "\n")
    if args.output_fig or args.save_pdf:
        plot(report, args)


def plot(report, args):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    styles = {
        "raw_fiber": ("Fiber", "#646774", "o"),
        "apercorr": ("APERCORR", "#00649b", "s"),
        "apercorr_g": ("APERCORR g", "#8a5498", "v"),
        "sersic_gas_115": ("Gas 1.15", "#29a88c", "D"),
        "sersic_gas_125": ("Gas 1.25", "#006a51", "^"),
        "flux_over_fiberflux": ("Flux / fiber", "#c54913", "P"),
    }

    def style(k):
        label, color, marker = styles[k]
        return dict(color=color, marker=marker, ms=5, lw=1.6, label=label)

    def centers(edges):
        return (np.array(edges[1:]) + edges[:-1]) / 2

    def fmt(x):
        return "n/a" if x is None else f"{x:.2f}"

    with mpl.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 11,
            "axes.titlesize": 13,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
        }
    ):
        fig = Figure(figsize=(13.5, 10.5), dpi=300, constrained_layout=True)
        grid = fig.add_gridspec(2, 2)
        ax = fig.add_subplot(grid[0, 0])
        ax.set(title="(a)  Fiber aperture scaling", xlabel=r"$R_e$ (arcsec)", ylabel="Median multiplier")
        for key, label, col, marker in [
            ("apercorr", "APERCORR", "#00649b", "s"),
            ("flux_over_fiberflux", "Flux / fiber", "#c54913", "P"),
            ("flux_over_apflux", "Flux / aperture (0.75″)", "#8a5498", "D"),
            ("analytic", "Convolved Sérsic", "#006a51", "^"),
        ]:
            ax.plot(
                centers(SIZE),
                np.array([b[key]["median"] for b in report["apflux_cog_check"]], float),
                label=label,
                color=col,
                marker=marker,
            )
        ps = report["psf_and_type_audit"]["matched_psf_before_spectral_cuts"]
        exp = report["psf_and_type_audit"]["EXP"]
        if any(b["count"] for b in report["apflux_cog_check"]):
            ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}"))
        ax.margins(y=0.32)
        ax.legend(loc="upper left", ncol=2)
        ax.text(
            0.97,
            0.04,
            f'PSF (N = {ps["count"]})   APERCORR {fmt(ps["apercorr"]["median"])}   Flux / fiber {fmt(ps["flux_over_fiberflux"]["median"])}\nEXP   Flux / fiber relative to APERCORR: {fmt(exp["ratio_over_apercorr"]["median"])}×',
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
        )
        ax = fig.add_subplot(grid[0, 1])
        ax.set(
            title=r"(b)  Disk residuals, $9.8 \leq \log_{10}(M_*/M_\odot) \leq 10.4$",
            xlabel=r"$R_e$ (arcsec)",
            ylabel=r"$\Delta\log_{10}(L_{\rm H\alpha,int}/{\rm SFR})$ (dex)",
        )
        ax.secondary_xaxis("top", functions=(lambda x: x / 0.75, lambda x: x * 0.75)).set_xlabel(
            r"$R_e / r_{\rm fib}$"
        )
        ax.axhspan(-0.05, 0.05, color=".93")
        ax.axhline(0, color=".6", lw=0.8)
        for k in styles:
            rec = report["extended_disk_trend_audit"]["fixed_mass"]["arms"][k]
            ax.errorbar(
                centers(CONTROL),
                rec["delta_dex"],
                yerr=np.array(rec["delta_sigma_dex"], float),
                capsize=2,
                **style(k),
            )
        ax.margins(y=0.32)
        ax.legend(loc="lower left", ncol=3, columnspacing=0.9)
        lf = report["lf_closure_audit"]

        def panel(ax, key, title, annotate=False):
            entry = lf[key]
            x = centers(entry["edges"])
            fine = np.linspace(x[0] - 0.125, x[-1] + 0.125, 200)
            ref = log_phi_per_dex(fine, **entry["parameters"])
            ax.plot(
                fine,
                ref,
                color="black",
                lw=1.3,
                ls="--",
                label="GAMA 2013" if key.startswith("GAMA") else "Hayashi 2020",
            )
            if annotate:
                ax.fill_between(fine, ref - 0.15, ref + 0.15, color=".9")
            for k in ("raw_fiber", "apercorr", "sersic_gas_125", "flux_over_fiberflux"):
                rec = entry["arms"][k]
                kw = style(k)
                if annotate:
                    offset = rec["median_delta_dex"]
                    kw["label"] += "   " + ("—" if offset is None else f"{offset:+.2f}")
                ax.plot(x, rec["log_phi"], **kw)
            ax.set_title(title)
            ax.set_ylabel(r"$\log_{10}\Phi$ (Mpc$^{-3}$ dex$^{-1}$)")
            if annotate:
                ax.legend(loc="lower left", title="Median Δ (dex)", title_fontsize=10)

        ax = fig.add_subplot(grid[1, 0])
        panel(ax, "GAMA_0205", "(c)  GAMA  •  intrinsic,  0.17 ≤ z < 0.24", True)
        xlabel = r"$\log_{10} L_{\rm H\alpha}$ (erg s$^{-1}$)"
        ax.set_xlabel(xlabel)
        sub = grid[1, 1].subgridspec(2, 1)
        upper = fig.add_subplot(sub[0])
        lower = fig.add_subplot(sub[1])
        panel(upper, "GAMA_0295", "(d)  GAMA  •  intrinsic,  0.24 ≤ z < 0.35")
        panel(lower, "Hayashi_all", "Hayashi 2020  •  observed,  0.15 ≤ z < 0.35")
        lower.set_xlabel(xlabel)
        # Keep the observed range legible when the Schechter tail drops rapidly.
        observed = [
            v
            for k in ("raw_fiber", "apercorr", "sersic_gas_125", "flux_over_fiberflux")
            for v in lf["Hayashi_all"]["arms"][k]["log_phi"]
            if np.isfinite(v)
        ]
        if observed:
            lower.set_ylim(bottom=min(observed) - 0.6)
        upper.legend(loc="lower left", ncol=2, fontsize=8, columnspacing=0.8)
        for axis in fig.axes:
            axis.grid(axis="y", alpha=0.16)
            axis.set_axisbelow(True)
        path = Path(args.output_fig or args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.output_fig:
            fig.savefig(path, format="png", dpi=300)
        if args.save_pdf:
            fig.savefig(path.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
