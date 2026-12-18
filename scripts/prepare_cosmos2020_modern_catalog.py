#!/usr/bin/env python3
"""WP-3A.3 Route B. Convert COSMOS2020 Farmer photometry to compact CESS shards.

Both SED codes supply log10 mass and log10 SFR. LePhare dust is E(B-V)
and uses R_V=3.1 here. The continuum is an observed f_nu shape in microJy
on a rest wavelength axis. Only integrated line fluxes use d_L.
"""

import argparse
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
import time

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.integrate import cumulative_trapezoid

from cess.morphology.physical import sample_physical_morphology

BANDS = (
    "CFHT_u",
    "HSC_g",
    "HSC_r",
    "HSC_i",
    "HSC_z",
    "HSC_y",
    "UVISTA_Y",
    "UVISTA_J",
    "UVISTA_H",
    "UVISTA_Ks",
)
PIVOT = np.array([3823.0, 4816, 6234, 7741, 8912, 9780, 10214, 12535, 16453, 21540])
AV = np.array([0.0, 0.4, 0.9, 1.6, 2.8])
WAVES = np.array(
    [3726.03, 3728.81, 4861.33, 4958.91, 5006.84, 6548.05, 6562.81, 6583.45, 6716.44, 6730.82]
)
CCM = np.array([1.539, 1.539, 1.164, 1.140, 1.127, 0.820, 0.818, 0.815, 0.799, 0.797])


def magnitude(flux):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(flux) & (flux > 0), 23.9 - 2.5 * np.log10(flux), np.nan)


def continuum(args):
    """Return wavelength, AV-major basis, z nodes, and top-hat means (Z,A,B,T)."""
    wave = np.geomspace(800.0, 11000.0, 4001)
    # Only the fit needs the red extension for low-z J/H/Ks. Keep identical
    # samples on the stored interval and continue the Calzetti end branches.
    grid = np.r_[wave, np.geomspace(11000.0, 23000.0, 1201)[1:]]
    if args.templates:
        with fits.open(args.templates, memmap=True) as f:
            native = f["WAVE"].data.astype(float)
            flux = np.maximum(f["FLUX"].data.astype(float) - f["LINEFLUX"].data, 0.0)
        if (
            flux.shape != (len(native), 5)
            or not np.all(np.diff(native) > 0)
            or native[0] > grid[0]
            or native[-1] < grid[-1]
        ):
            raise ValueError("Expected five templates spanning 800-23000 Angstrom")
        shape = np.array([np.interp(grid, native, t) for t in flux.T]) * grid**2
    else:
        shape = (grid / 5500.0) ** np.arange(-2, 3)[:, None]
    norm = shape[:, np.searchsorted(grid, 5500.0)]
    if np.any(norm <= 0) or not np.isfinite(shape).all():
        raise ValueError("Invalid continuum shape or normalization")
    x = 1.0e4 / grid
    k = 1 + 2.659 / 4.05 * np.where(
        grid < 6300, -2.156 + x * (1.509 + x * (-0.198 + 0.011 * x)), -1.857 + 1.040 * x
    )
    basis = (shape / norm[:, None])[None, :, :] * 10 ** (-0.4 * AV[:, None, None] * k)
    basis = basis.reshape(25, -1).astype("f4")
    zgrid = np.linspace(args.z_min, args.z_max, 1001)
    center = PIVOT / (1 + zgrid[:, None])
    lo, hi = center * 0.94, center * 1.06
    if lo.min() < grid[0] or hi.max() > grid[-1]:
        raise ValueError("Redshift range exceeds fit wavelength coverage")
    integrals = cumulative_trapezoid(basis.astype(float), grid, initial=0)
    lut = np.array(
        [(np.interp(hi, grid, a) - np.interp(lo, grid, a)) / (hi - lo) for a in integrals]
    )
    return (
        wave,
        basis[:, : len(wave)],
        zgrid,
        lut.reshape(5, 5, len(zgrid), 10).transpose(2, 0, 3, 1),
    )


def nnls(design, flux, err):
    """Batched projected Gauss-Seidel on five weighted normal equations per row."""
    sigma = np.hypot(err, 0.05 * np.maximum(flux, 0))
    valid = np.isfinite(flux) & np.isfinite(sigma) & (err >= 0) & (sigma > 0)
    inv = np.divide(1.0, sigma, out=np.zeros_like(sigma), where=valid)
    a = design * inv[:, :, None]
    b = np.where(valid, flux, 0.0) * inv
    gram = a.transpose(0, 2, 1) @ a
    rhs = np.einsum("nbi,nb->ni", a, b)
    w = np.zeros_like(rhs)
    # Start with the best single-template fit to avoid slow drift between
    # nearly collinear templates. Alternate sweep direction.
    diag = gram.diagonal(axis1=1, axis2=2)
    single = np.divide(rhs, diag, out=np.zeros_like(rhs), where=diag > 0).clip(min=0)
    ix = np.arange(len(w)), (single * rhs).argmax(axis=1)
    w[ix] = single[ix]
    for step in range(120):
        for j in range(5) if step % 2 == 0 else reversed(range(5)):
            delta = rhs[:, j] - np.einsum("ni,ni->n", gram[:, j], w)
            w[:, j] += np.divide(delta, diag[:, j], out=np.zeros_like(delta), where=diag[:, j] > 0)
            np.maximum(w[:, j], 0, out=w[:, j])
    # HSC i is always positive by selection. Use r/z if i has no usable
    # uncertainty. A single usable band cannot constrain continuum colour.
    anchor = np.select([valid[:, j] & (flux[:, j] > 0) for j in (3, 2, 4)], [3, 2, 4], default=3)
    rows = np.arange(len(w))
    ref = design[rows, anchor]
    model = (w * ref).sum(axis=1)
    fallback = (valid.sum(axis=1) < 2) | (model <= 0)
    w[fallback] = 1.0
    model = (w * ref).sum(axis=1)
    if np.any(model <= 0):
        raise ValueError("No template support in normalization band")
    w *= (flux[rows, anchor] / model)[:, None]
    return w, fallback


def fit(z, av, flux, err, table):
    zg, lut = table

    def bracket(grid, value):
        j = np.clip(np.searchsorted(grid, value) - 1, 0, len(grid) - 2)
        return j, (value - grid[j]) / (grid[j + 1] - grid[j])

    iz, tz = bracket(zg, z)
    ia, ta = bracket(AV, av.clip(0, 2.8))

    def at(j):
        return lut[iz, j] * (1 - tz[:, None, None]) + lut[iz + 1, j] * tz[:, None, None]

    design = at(ia) * (1 - ta[:, None, None]) + at(ia + 1) * ta[:, None, None]
    w, fallback = nnls(design, flux, err)
    coeff = np.zeros((len(z), 5, 5), dtype="f4")
    rows = np.arange(len(z))
    coeff[rows, ia] = w * (1 - ta[:, None])
    coeff[rows, ia + 1] = w * ta[:, None]
    pred = np.einsum("nbt,nt->nb", design, coeff.sum(axis=1))
    return coeff.reshape(-1, 25), magnitude(pred[:, 1:6]) - magnitude(flux[:, 1:6]), fallback.sum()


def emission(cat, rng, cosmo, args):
    """Return ten attenuated integrated cgs fluxes per emitter and width in km/s."""
    mass, sfr, z = (cat[k] for k in ("log_mstar", "log_sfr", "z"))
    ha_noise, metal, n2, r3, r2, s2 = rng.standard_normal((len(z), 6)).T
    m0 = 10.11 + 0.56 * sfr.clip(-2.5, 2.5)
    oxygen = 8.779 - (0.31 / 2.1) * np.log10(1 + 10 ** (-2.1 * (mass - m0))) + 0.06 * metal
    cat["log_z_solar"] = oxygen.clip(7.6, 8.95) - 8.69
    x = cat["log_z_solar"].clip(-1, 0.20)
    n2 = -0.489 + 1.513 * x - 2.554 * x**2 - 5.293 * x**3 - 2.867 * x**4 + 0.10 * n2
    r3 = (
        -0.277
        - 3.549 * x
        - 3.593 * x**2
        - 0.981 * x**3
        + args.r3_z_evol * np.log10(1 + z)
        + 0.25 * r3
    )
    r2 = 0.418 - 0.961 * x - 3.505 * x**2 - 1.949 * x**3 + 0.18 * r2
    s2 = -0.442 - 0.360 * x - 6.271 * x**2 - 8.339 * x**3 - 3.559 * x**4 + 0.10 * s2
    emit = sfr >= -6
    ha = np.zeros_like(sfr)
    if emit.any():
        dl = cosmo.luminosity_distance(z[emit]).to_value("cm")
        ha[emit] = 10 ** (sfr[emit] + 41.30 + 0.08 * ha_noise[emit]) / (4 * np.pi * dl**2)
    hb = ha / 2.86
    nitrogen, o3, o2, sulfur = ha * 10**n2, hb * 10**r3, hb * 10**r2 / 2.35, ha * 10**s2 / 2.40
    lines = np.column_stack(
        [o2, 1.35 * o2, hb, o3 / 2.98, o3, nitrogen / 2.942, ha, nitrogen, 1.4 * sulfur, sulfur]
    )
    lines *= 10 ** (-0.4 * cat["Av"][:, None] * CCM)
    if not np.isfinite(lines).all():
        raise ValueError("Nonfinite model line flux")
    return lines, (40 + 45 * (mass - 9).clip(0, 2.5)).clip(35, 220)


def morphology(cat, col, rng, args):
    m, z, sfr = (cat[k] for k in ("log_mstar", "z", "log_sfr"))
    kind = np.where(sfr - m > -10.5, b"EXP", b"DEV").astype("S4")
    model = np.char.strip(col("SOLUTION_MODEL", "U32", ""))
    for key, val in [
        ("ExpGalaxy", "EXP"),
        ("DevGalaxy", "DEV"),
        ("FixedCompositeGalaxy", "SER"),
        ("SimpleGalaxy", "REX"),
    ]:
        kind[model == key] = val
    n = np.select([kind == b"DEV", kind == b"SER"], [4.0, 2.2], default=1.0)
    a, b = col("ACS_A_WORLD") * 3600, col("ACS_B_WORLD") * 3600
    used = (col("ACS_MU_CLASS") == 1) & (a > 0.06) & (a < 10) & (b > 0) & (b <= a)
    radius = np.empty_like(a)
    radius[used] = np.where(n[used] <= 2.5, 1.64, 1.20) * np.sqrt(
        np.maximum(a[used] ** 2 - 0.04**2, 0.02**2)
    )
    q = np.ones_like(a)
    resolved = used & (kind != b"REX")
    q[resolved] = (b[resolved] / a[resolved]).clip(0.15, 1)
    theta = np.deg2rad(col("ACS_THETA_WORLD"))
    for i in range(len(n)):
        if not used[i]:
            # SER tells the adapter to honor the sampled n and inclination.
            kind[i] = b"SER"
            n[i], re_pix, pa, q[i] = sample_physical_morphology(
                m[i], z[i], rng=rng, log_sfr=sfr[i], arcsecperpix=0.074, H0=args.H0, Om0=args.Om0
            )
            radius[i], theta[i] = re_pix * 0.074, np.deg2rad(pa)
        elif not np.isfinite(theta[i]):
            theta[i] = rng.uniform(0, np.pi)
    e = (1 - q) / (1 + q)
    cat.update(
        TYPE=kind,
        SERSIC=n,
        SHAPE_R=radius,
        SHAPE_E1=e * np.cos(2 * theta),
        SHAPE_E2=e * np.sin(2 * theta),
        ACS_MORPH_USED=used.astype("u1"),
    )


def convert(data, args, table, rngs, cosmo):
    names = {k.lower(): k for k in data.names}

    def get(key, dtype=float, default=None):
        if key.lower() not in names:
            if default is None:
                raise ValueError(f"Missing Farmer column {key}")
            return np.full(len(data), default, dtype=dtype)
        return np.array(data[names[key.lower()]], dtype=dtype)

    if args.sed_code == "eazy":
        z, m, sfr, av = map(get, ("ez_z_phot", "ez_mass", "ez_sfr", "ez_Av"))
    else:
        z, m, sfr = map(get, ("lp_zPDF", "lp_mass_med", "lp_SFR_med"))
        av = 3.1 * get("lp_dust")
    use = (
        (get("FLAG_COMBINED") == 0)
        & (get("lp_type") == 0)
        & (z >= args.z_min)
        & (z <= args.z_max)
        & (m >= 5)
        & (m <= 13)
        & np.isfinite(sfr)
        & np.isfinite(av)
        & (av >= 0)
        & (magnitude(get("HSC_i_FLUX")) < args.i_mag_limit)
    )
    if not use.any():
        return

    def col(key, dtype=float, default=np.nan):
        return get(key, dtype, default)[use]

    def first_col(candidates, dtype=float):
        for key in candidates:
            if key.lower() in names:
                return get(key, dtype, None)[use]
        raise ValueError(f"Missing Farmer column (tried {', '.join(candidates)})")

    ids = col("ID", np.int64, None)
    cat = dict(
        ID=ids,
        TARGETID=ids,
        RA=first_col(("ALPHA_J2000", "RA")),
        DEC=first_col(("DELTA_J2000", "DEC")),
        z=z[use],
        log_mstar=m[use],
        log_sfr=sfr[use],
        Av_stellar=av[use],
        Av=(av[use] / args.f_neb).clip(0, 5),
    )
    for key in ("lp_zPDF", "lp_mass_med", "lp_SFR_med"):
        cat[key] = col(key)
    flux, err = [
        np.column_stack([col(b + suffix) for b in BANDS]) for suffix in ("_FLUX", "_FLUXERR")
    ]
    for j, k in zip([0, 1, 2, 3, 4, 5, 9], ["U", "G", "R", "I", "Z", "Y", "KS"]):
        cat["MAG_" + k] = magnitude(flux[:, j])
    cat["Z_AB_GT_21"] = (cat["MAG_Z"] > 21) | ~np.isfinite(cat["MAG_Z"])
    morphology(cat, col, rngs[0], args)
    lines, sigma = emission(cat, rngs[1], cosmo, args)
    coeff, delta, fallback = fit(z[use], av[use], flux, err, table)
    return cat, coeff, lines, sigma, delta, fallback


def write_shard(path, blocks, wave, basis, args):
    with h5py.File(path, "x") as f:
        f.attrs.update(H0=args.H0, Om0=args.Om0)

        def save(key, values):
            f.create_dataset(key, data=values, compression="gzip", compression_opts=4, shuffle=True)

        for key in blocks[0][0]:
            save("catalog/" + key, np.concatenate([b[0][key] for b in blocks]))
        save("sed/continuum_basis", basis)
        save("sed/continuum_wavelength_rest_aa", wave)
        save("sed/continuum_coeffs", np.concatenate([b[1] for b in blocks]))
        f["sed"].attrs["Av_nodes"] = AV
        flux = np.concatenate([b[2] for b in blocks])
        sigma = np.concatenate([b[3] for b in blocks])
        row = np.flatnonzero(f["catalog/log_sfr"][:] >= -6)
        for key, v in dict(
            source_row=row.repeat(10),
            wave_rest_aa=np.tile(WAVES, len(row)),
            flux_cgs=flux[row].ravel(),
            sigma_kms=sigma[row].repeat(10),
        ).items():
            save("sed/emission_lines/" + key, v)
    return dict(file=path.name, rows=len(sigma), lines=len(row) * 10)


def run(args, stage):
    start = time.perf_counter()
    wave, basis, *table = continuum(args)
    cosmo = FlatLambdaCDM(args.H0, args.Om0)
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2)]
    with fits.open(args.input, memmap=True) as hdus:
        total = hdus[1].header["NAXIS2"]
    limit = min(total, args.max_rows or total)
    blocks, shards, residuals = [], [], []
    count = faint = distant = used = pending = fallback = 0

    def flush():
        path = stage / f"{args.prefix}_shard_{len(shards):04d}.hdf5"
        shards.append(write_shard(path, blocks, wave, basis, args))
        blocks.clear()

    for first in range(0, limit, args.chunk_rows):
        # Reopen so touched pages of a multi-GB FITS map leave the process.
        with fits.open(args.input, memmap=True) as hdus:
            result = convert(
                hdus[1].data[first : min(first + args.chunk_rows, limit)], args, table, rngs, cosmo
            )
        if result is None:
            continue
        cat, coeff, lines, sigma, delta, fb = result
        residuals.append(delta)
        fallback += int(fb)
        used += int(cat["ACS_MORPH_USED"].sum())
        faint += int(cat["Z_AB_GT_21"].sum())
        distant += int((cat["Z_AB_GT_21"] & (cat["z"] > 1)).sum())
        n = len(coeff)
        count += n
        pos = 0
        while pos < n:
            end = min(n, pos + args.shard_size - pending)
            s = slice(pos, end)
            blocks.append(({k: v[s] for k, v in cat.items()}, coeff[s], lines[s], sigma[s]))
            pending += end - pos
            pos = end
            if pending == args.shard_size:
                flush()
                pending = 0
    if pending:
        flush()
    for shard in shards:
        path = stage / shard["file"]
        shard["area_deg2"] = args.area_deg2 * shard["rows"] / count
        with h5py.File(path, "r+") as f:
            f.attrs["area_deg2"] = shard["area_deg2"]
        shard["size_bytes"] = path.stat().st_size
    closure = {}
    for b, d in zip("grizy", np.concatenate(residuals).T if residuals else [[]] * 5):
        d = np.asarray(d)[np.isfinite(d)]
        closure[b] = dict(
            n=len(d),
            median_abs_dmag=float(np.median(abs(d))) if len(d) else None,
            mad_dmag=float(np.median(abs(d - np.median(d)))) if len(d) else None,
        )
    return dict(
        parameters=vars(args),
        template_lineflux_subtracted=args.templates is not None,
        normalization="HSC i, r, z priority. Equal template mixture for insufficient support.",
        dust="LePhare Rv=3.1; Calzetti stellar nodes; Cardelli nebular A(Hb)/Av=1.164, A(Ha)/Av=0.818",
        input_rows=total,
        rows_read=limit,
        output_rows=count,
        z_ab_gt_21=faint,
        z_ab_gt_21_z_gt_1=distant,
        area_deg2=args.area_deg2,
        acs_fraction=used / count if count else None,
        acs_rows=used,
        fit_fallback_rows=fallback,
        min_sampling_R=float(np.min(wave[:-1] / np.diff(wave))),
        photometric_closure=closure,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1e6 if sys.platform == "darwin" else 1e3),
        wall_seconds=time.perf_counter() - start,
        shards=shards,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--prefix", default="cosmos2020_farmer")
    p.add_argument("--templates", type=Path)
    p.add_argument("--sed-code", choices=("eazy", "lephare"), default="eazy")
    for key, value in [
        ("i-mag-limit", 25.5),
        ("z-min", 0.01),
        ("z-max", 2.0),
        ("area-deg2", 1.27),
        ("f-neb", 0.44),
        ("r3-z-evol", 0.50),
        ("chunk-rows", 25000),
        ("shard-size", 50000),
        ("seed", 20261218),
        ("H0", 70.0),
        ("Om0", 0.3),
    ]:
        p.add_argument("--" + key, type=type(value), default=value)
    p.add_argument("--max-rows", type=int)
    a = p.parse_args(argv)
    if not (
        np.isfinite(
            [a.z_min, a.z_max, a.i_mag_limit, a.area_deg2, a.f_neb, a.H0, a.Om0, a.r3_z_evol]
        ).all()
        and 0 < a.z_min < a.z_max
        and min(a.chunk_rows, a.shard_size, a.area_deg2, a.f_neb, a.H0) > 0
        and (a.max_rows is None or a.max_rows > 0)
        and a.prefix
        and Path(a.prefix).name == a.prefix
    ):
        p.error("Invalid bounds, scale, row count or prefix")
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    name = a.prefix + "_manifest.json"
    if (out / name).exists() or any(x.name.startswith(a.prefix + "_shard_") for x in out.iterdir()):
        p.error("Choose an unused output prefix")
    with TemporaryDirectory(dir=out, prefix=".staging-") as tmp:
        stage = Path(tmp)
        report = run(a, stage)
        (stage / name).write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
        for item in report["shards"]:
            (stage / item["file"]).rename(out / item["file"])
        (stage / name).rename(out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
