#!/usr/bin/env python3
"""WP-3A.4a Route A. Build an empirical donor bank and stream seedcat2 into CESS.

M_z is the apparent z magnitude minus distance modulus (no K correction).
Continuum coefficients encode observed microJy on a rest-frame grid. The
stored magnitudes remain in their native system. Only matching uses Dey
colour terms. Each 0420 file owns its original rows in replace mode.
"""

import argparse
from collections import Counter
from glob import glob
import hashlib
import json
from pathlib import Path
import resource
import shlex
import sys
from tempfile import TemporaryDirectory
import time

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.special import ndtri

if __package__:
    from . import prepare_cosmos2020_modern_catalog as route_b
else:
    import prepare_cosmos2020_modern_catalog as route_b

ZIP = dict(compression="gzip", compression_opts=4, shuffle=True)
BANDS = ("G", "R", "Z", "W1", "W2")
PIVOTS = np.array([4770.0, 6231.0, 9134.0, 33680.0, 46000.0])
SEEDCAT2_TRACTOR_TYPE_MAP = {1: b"REX", 2: b"EXP", 3: b"DEV", 4: b"SER"}
PARAMS = (
    "RA",
    "DEC",
    "z_{MAL}",
    "TYPE",
    "SHAPE_R",
    "SHAPE_E1",
    "SHAPE_E2",
    "SERSIC",
    *(f"MAG_{b}{suffix}" for b in BANDS for suffix in ("", "_ERR")),
)
SCALES = np.array([0.06, 0.50, 0.18, 0.15])


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e6 if sys.platform == "darwin" else 1e3
    )


def expand(patterns, legacy=False):
    paths = set()
    for pattern in patterns:
        found = set()
        for name in glob(pattern, recursive=True):
            path = Path(name)
            if path.is_dir():
                for ext in ("hdf5", "h5"):
                    found.update(path.rglob(("seedcat2_*" if legacy else "*") + "." + ext))
            else:
                found.add(path)
        if legacy:
            found = {p for p in found if not p.stem.endswith("_modern")}
        if not found:
            raise FileNotFoundError(pattern)
        paths.update(p.resolve() for p in found)
    return sorted(paths)


def append(group, values):
    """Append aligned columns, including empty tables for all-quiescent shards."""
    for name, value in values.items():
        if name not in group:
            tail = value.shape[1:]
            group.create_dataset(
                name,
                shape=(0, *tail),
                maxshape=(None, *tail),
                chunks=(2048 if tail else 8192, *tail),
                dtype=value.dtype,
                **ZIP,
            )
        if len(value):
            ds = group[name]
            offset = len(ds)
            ds.resize(offset + len(value), axis=0)
            ds[offset:] = value


def halpha(h, n):
    """Observed integrated H-alpha in cgs, indexed by original local row."""
    lines = h["sed/emission_lines"]
    flux = np.zeros(n)
    for start in range(0, len(lines["source_row"]), 200000):
        sl = slice(start, start + 200000)
        ha = abs(lines["wave_rest_aa"][sl] - 6562.81) <= 1.0
        row = lines["source_row"][sl][ha]
        if np.any((row < 0) | (row >= n)):
            raise ValueError("H-alpha row outside DESI catalog")
        np.add.at(flux, row, lines["flux_cgs"][sl][ha])
    return flux


def donors(h, kind, cosmo, limit):
    c = h["catalog"]
    z, g, r, mz, mass, av = (
        c[k][:].astype(float) for k in ("z", "MAG_G", "MAG_R", "MAG_Z", "log_mstar", "Av")
    )
    use = np.isfinite([z, g, r, mz, mass]).all(axis=0)
    if kind == "desi":
        use &= (z > 0.005) & (z < 0.6)
        ha = halpha(h, len(z))[use]
        balmer = c["Av_balmer"][:][use]
        x = np.clip(mass[use] - 10, -2.5, 2)
        garn = np.clip(0.91 + 0.77 * x + 0.11 * x**2 - 0.09 * x**3, 0, 3) / 0.818
        neb = np.where((balmer > 0.05) & (balmer < 4.5), balmer, garn)
        star = np.where(np.isfinite(av[use]), av[use], 0.44 * neb).clip(0, 2.8)
        sfr = np.full(len(ha), -9.0)
        active = np.isfinite(ha) & (ha > 1.0e-18)
        dl = cosmo.luminosity_distance(z[use][active]).to_value("cm")
        sfr[active] = np.log10(ha[active] * 4 * np.pi * dl**2) + 0.4 * 0.818 * neb[active] - 41.30
    else:
        sfr = c["log_sfr"][:]
        use &= (z > 0.01) & (z < 2.0) & (mz < limit) & np.isfinite(sfr) & np.isfinite(av)
        sfr, neb, star = sfr[use], av[use], c["Av_stellar"][:][use]
    return dict(
        z=z[use],
        M_z=mz[use] - cosmo.distmod(z[use]).value,
        g_minus_r=g[use] - r[use],
        r_minus_z=r[use] - mz[use],
        MAG_R=r[use],
        MAG_Z=mz[use],
        log_mstar=mass[use],
        log_sfr=sfr,
        Av_neb=neb,
        Av_star=star,
    )


def build_prior(args, cosmo):
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        with h5py.File(stage, "w") as bank:
            bank.attrs.update(
                H0=args.H0,
                Om0=args.Om0,
                cosmos_mag_z_max=args.cosmos_mag_z_max,
                schema="CESS.WP3A.4a.v1",
                desi_sfr="observed Halpha, CCM, logL - 41.30",
            )
            for key in ("desi", "cosmos"):
                paths = expand(getattr(args, key + "_shards"))
                if out in paths:
                    raise ValueError("Prior output overlaps input")
                group = bank.create_group(key)
                group.attrs["shards"] = json.dumps([str(p) for p in paths])
                quiet = 0
                for path in paths:
                    with h5py.File(path, "r") as h:
                        data = donors(h, key, cosmo, args.cosmos_mag_z_max)
                    quiet += int((data["log_sfr"] <= -6).sum())
                    append(group, {k: v.astype("f4") for k, v in data.items()})
                n = len(group["z"])
                if not n:
                    raise ValueError(f"No usable {key} donors")
                summary[key] = dict(rows=n, quiescent=quiet, shards=len(paths))
                group.attrs.update(rows=n, quiescent=quiet)
            bank.attrs["summary"] = json.dumps(summary)
        stage.replace(out)
    return dict(output=str(out), output_bytes=out.stat().st_size, peak_rss_mb=peak_mb(), **summary)


def survey_of(path, override="auto"):
    if override != "auto":
        return override
    for survey in ("mzls", "decals"):
        if survey in path.stem.lower().split("_"):
            return survey
    raise ValueError(f"Cannot infer survey for {path}, specify --survey")


def identifier(raw):
    s = raw.decode().strip() if isinstance(raw, bytes) else str(raw).strip()
    if not s:
        raise ValueError("Empty seedcat2 ID")
    try:
        number = int(s)
        if -(2**63) <= number < 2**63:
            return number
    except ValueError:
        pass
    # Reserve negative IDs for hashed strings outside the native positive ID space.
    return -1 - (int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") >> 1)


def legacy_blocks(h, chunk, limit=None, ids_only=False):
    ids = h["ID"]
    n = min(len(ids), limit or len(ids))
    if not ids_only:
        names = [s.strip() for s in h["parameters_name"].asstr()[:]]
        cols = sorted(names.index(k) for k in PARAMS)
        if h["parameters"].shape != (len(ids), len(names)):
            raise ValueError("Misaligned seedcat2 parameters")
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        block = {"ID": np.fromiter(map(identifier, ids[sl]), "i8")}
        if not ids_only:
            selected = np.asarray(h["parameters"][sl, cols], float)
            for i, values in zip(cols, selected.T):
                block["z" if names[i] == "z_{MAL}" else names[i]] = values
        yield block


class Patch:
    """Sorted ID lookup. No extra rows are appended to an original shard."""

    def __init__(self, path, args):
        self.path = path
        self.data = {}
        with h5py.File(path) as h:
            n = len(h["ID"])
            if not n:
                raise ValueError("Empty patch")
            offset = 0
            for block in legacy_blocks(h, args.chunk_rows, ids_only=args.patch_mode == "exclude"):
                stop = offset + len(block["ID"])
                for key, column in block.items():
                    if key not in self.data:
                        self.data[key] = np.empty(n, column.dtype)
                    self.data[key][offset:stop] = column
                offset = stop
        self.order = np.argsort(self.data["ID"])
        self.ids = self.data["ID"][self.order]
        if np.any(self.ids[1:] == self.ids[:-1]):
            raise ValueError("Duplicate ID in patch")

    def apply(self, cat, mode, counts):
        pos = np.searchsorted(self.ids, cat["ID"]).clip(max=len(self.ids) - 1)
        match = self.ids[pos] == cat["ID"]
        n = int(match.sum())
        counts["n_matched_0702"] += n
        if mode == "exclude":
            counts["n_dropped_0702"] += n
            return {k: v[~match] for k, v in cat.items()}
        counts["n_patched_0702"] += n
        rows = self.order[pos[match]]
        for k, v in cat.items():
            if k != "ID":
                v[match] = self.data[k][rows]
        return cat


def clean(cat, patch, args, counts):
    counts["n_input"] += len(cat["ID"])
    counts["n_093275_before"] += int(np.isclose(cat["z"], 0.93275, rtol=0, atol=2e-4).sum())
    if patch:
        cat = patch.apply(cat, args.patch_mode, counts)
    counts["n_093275_after"] += int(np.isclose(cat["z"], 0.93275, rtol=0, atol=2e-4).sum())
    for band in BANDS:
        key = "MAG_" + band
        mag, err = cat[key], cat[key + "_ERR"]
        bad = ~np.isfinite(mag) | (mag < 5) | (mag > 35)
        mag[bad] = np.nan
        label = band.lower() if band in ("G", "R", "Z") else band
        counts["n_sanitized_mag_" + label] += int(bad.sum())
        bad_err = ~np.isfinite(err) | (err <= 0) | (err > 5)
        err[bad_err] = 0.05
        counts["n_sanitized_mag_err_" + label] += int(bad_err.sum())

    ra, dec, z = cat["RA"], cat["DEC"], cat["z"]
    r, e1, e2, s = (cat[k] for k in ("SHAPE_R", "SHAPE_E1", "SHAPE_E2", "SERSIC"))
    # Attribute each rejected row to the first failing gate.
    keep = np.ones(len(z), bool)
    for key, valid in [
        ("coordinates", (ra >= 0) & (ra <= 360) & (abs(dec) <= 90)),
        ("z", (z >= args.z_min) & (z <= args.z_max)),
        ("mag_z", np.isfinite(cat["MAG_Z"])),
        ("morphology", np.isfinite(r) & (r > 0) & (np.hypot(e1, e2) < 1) & np.isfinite(s)),
    ]:
        counts["n_dropped_" + key] += int((keep & ~valid).sum())
        keep &= valid
    cat = {k: v[keep] for k, v in cat.items()}
    codes = cat["TYPE"]
    cat["TYPE"] = np.full(len(codes), b"SER", dtype="S3")
    for code, name in SEEDCAT2_TRACTOR_TYPE_MAP.items():
        cat["TYPE"][codes == code] = name
    rex = codes == 1
    cat["SHAPE_E1"][rex] = cat["SHAPE_E2"][rex] = 0.0
    cat["SERSIC"] = np.clip(cat["SERSIC"], 0.5, 6.0)
    cat["SERSIC"][rex] = 1.0
    cat["TARGETID"] = cat["ID"]
    counts["n_output"] += len(codes)
    return cat


class DonorPool:
    def __init__(self, group):
        self.data = {
            k: group[k][:].astype(float)
            for k in ("z", "M_z", "g_minus_r", "r_minus_z", "log_mstar", "log_sfr", "Av_neb", "Av_star")
        }
        d = self.data
        features = np.column_stack([d[k] for k in ("z", "M_z", "g_minus_r", "r_minus_z")])
        if not len(features):
            raise ValueError("Empty prior donor table")
        self.tree = cKDTree(features / SCALES)
        # Medians are fixed by the donor bank, independent of target chunk/file boundaries.
        bins = np.floor(d["z"] / SCALES[0])
        self.centers = (np.unique(bins) + 0.5) * SCALES[0]
        self.medians = np.array([np.median(features[bins == b, 2:], axis=0) for b in np.unique(bins)])

    def sample(self, z, mz, gr, rz, uniform, neighbors):
        for i, color in enumerate((gr, rz)):
            missing = ~np.isfinite(color)
            color[missing] = np.interp(z[missing], self.centers, self.medians[:, i])
        query = np.column_stack((z, mz, gr, rz)) / SCALES
        k = min(neighbors, self.tree.n)
        _, index = self.tree.query(query, k=k)
        rows = index.reshape(len(z), k)[np.arange(len(z)), (uniform * k).astype(int)]
        return {
            key: self.data[key][rows] for key in ("M_z", "log_mstar", "log_sfr", "Av_neb", "Av_star")
        }


class Draws:
    """One independent uniform neighbour draw and six Gaussian deviates per ID."""

    def __init__(self, seed, ids):
        digest = b"".join(hashlib.blake2b(f"{seed}:{i}".encode(), digest_size=56).digest() for i in ids)
        # Midpoints of 2**52 intervals keep the inverse normal finite.
        u = ((np.frombuffer(digest, "<u8").reshape(-1, 7) >> 12) + 0.5) * 2.0**-52
        self.neighbor = u[:, 0]
        self.noise = ndtri(u[:, 1:])

    def standard_normal(self, shape):
        if shape != self.noise.shape:
            raise ValueError("Unexpected emission model draw count")
        return self.noise


def assign(cat, pools, survey, cosmo, draws, args):
    """Route by native r, then match and scale in the donor photometric system."""
    z, g, r, m = (cat[k] for k in ("z", "MAG_G", "MAG_R", "MAG_Z"))
    bright = (z < 0.45) & np.isfinite(r) & (r < 20.15)
    cat["PRIOR_SOURCE"] = (~bright).astype("u1")
    if survey == "mzls" and getattr(args, "mzls_color_term", False):
        gr, rz = np.nan_to_num(g - r), np.nan_to_num(r - m)
        g, r, m = g - 0.039 * gr, r + 0.034 * gr, m - 0.017 * rz
    absolute = m - cosmo.distmod(z).value
    for key in ("log_mstar", "log_sfr", "Av", "Av_stellar"):
        cat[key] = np.empty_like(z)
    for select, pool in zip((bright, ~bright), pools):
        if not select.any():
            continue
        donor = pool.sample(
            z[select],
            absolute[select],
            (g - r)[select],
            (r - m)[select],
            draws.neighbor[select],
            args.k_neighbors,
        )
        shift = np.clip(-0.4 * (absolute[select] - donor["M_z"]), -0.6, 0.6)
        cat["log_mstar"][select] = donor["log_mstar"] + shift
        sfr = donor["log_sfr"]
        cat["log_sfr"][select] = np.where(sfr <= -6, -9.0, sfr + shift)
        cat["Av"][select] = donor["Av_neb"]
        cat["Av_stellar"][select] = donor["Av_star"]
    cat["Av_balmer"] = cat["Av"]


class Continuum:
    """WP-3A.3 basis with a fit-only extension through the W2 top-hat red edge."""

    def __init__(self, args):
        self.wave = np.geomspace(800.0, 11000.0, 4001)
        grid = np.r_[self.wave, np.geomspace(11000.0, 49000.0, 2401)[1:]]
        if args.templates:
            with fits.open(args.templates, memmap=True) as h:
                native = h["WAVE"].data.astype(float)
                clean = np.maximum(h["FLUX"].data.astype(float) - h["LINEFLUX"].data, 0.0)
            if (
                clean.shape != (len(native), 5)
                or not np.all(np.diff(native) > 0)
                or native[0] > grid[0]
                or native[-1] < 46000.0
            ):
                raise ValueError("Expected five templates spanning 800-46000 Angstrom")
            grid = grid[grid <= native[-1]]
            shape = np.array([np.interp(grid, native, t) for t in clean.T]) * grid**2
        else:
            shape = (grid / 5500.0) ** np.arange(-2, 3)[:, None]
        norm = shape[:, np.searchsorted(grid, 5500.0)]
        if (norm <= 0).any() or not np.isfinite(shape).all():
            raise ValueError("Invalid continuum templates")
        x = 1.0e4 / grid
        k = 1 + 2.659 / 4.05 * np.where(
            grid < 6300, -2.156 + x * (1.509 + x * (-0.198 + 0.011 * x)), -1.857 + 1.040 * x
        )
        basis = (shape / norm[:, None])[None, :, :] * 10 ** (-0.4 * route_b.AV[:, None, None] * k)
        basis = basis.reshape(25, -1).astype("f4")
        self.basis = basis[:, : len(self.wave)]
        self.grid = grid
        self.extended = basis.astype(float).T.copy()
        self.integrals = cumulative_trapezoid(self.extended, grid, axis=0, initial=0)

    def integral(self, wave):
        """Integrate the piecewise-linear basis to each rest-frame band edge."""
        i = np.searchsorted(self.grid, wave, side="right").clip(1, len(self.grid) - 1)
        left = self.grid[i - 1]
        width = (wave - left)[:, None]
        fraction = width / (self.grid[i] - left)[:, None]
        mean = self.extended[i - 1] * (1 - 0.5 * fraction) + self.extended[i] * (0.5 * fraction)
        return self.integrals[i - 1] + width * mean

    def fit(self, cat):
        z = cat["z"]
        design = np.empty((len(z), len(PIVOTS), len(self.basis)))
        for j, pivot in enumerate(PIVOTS):
            center = pivot / (1 + z)
            lo, hi = 0.94 * center, np.minimum(1.06 * center, self.grid[-1])
            if (lo < self.grid[0]).any() or (lo >= hi).any():
                raise ValueError("Fit outside template support")
            design[:, j] = (self.integral(hi) - self.integral(lo)) / (hi - lo)[:, None]
        mag, err = (
            np.column_stack([cat["MAG_" + b + suffix] for b in BANDS]) for suffix in ("", "_ERR")
        )
        flux = 10 ** (0.4 * (23.9 - mag))
        sigma = flux * np.hypot(0.4 * np.log(10.0) * err, 0.05)
        valid = np.isfinite(flux)
        coeff = np.zeros((len(z), 25), "f4")
        for i, use in enumerate(valid):
            # Z is mandatory. All remaining bands constrain the non-negative mixture.
            a = design[i, use] / sigma[i, use, None]
            b = flux[i, use] / sigma[i, use]
            w = nnls(a, b, maxiter=500)[0]
            norm = w @ design[i, 2]
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"No z-band template support for ID {cat['ID'][i]}")
            coeff[i] = w * (flux[i, 2] / norm)
        pred = np.einsum("nbt,nt->nb", design[:, :3], coeff)
        return coeff, route_b.magnitude(pred) - mag[:, :3]


def write_block(h, cat, offset, survey, pools, continuum, cosmo, args):
    draws = Draws(args.seed, cat["ID"])
    assign(cat, pools, survey, cosmo, draws, args)
    coeff, residual = continuum.fit(cat)
    lines, sigma = route_b.emission(cat, draws, cosmo, args)
    rows = np.flatnonzero(cat["log_sfr"] > -6.0)
    append(h["catalog"], cat)
    append(h["sed"], {"continuum_coeffs": coeff})
    append(
        h["sed/emission_lines"],
        dict(
            source_row=np.repeat(rows + offset, 10),
            wave_rest_aa=np.tile(route_b.WAVES, len(rows)),
            flux_cgs=lines[rows].ravel(),
            sigma_kms=np.repeat(sigma[rows], 10),
        ),
    )
    return residual


def closure(residuals):
    result = {}
    for band, values in zip("grz", np.concatenate(residuals).T):
        x = values[np.isfinite(values)]
        result[band] = dict(
            n=len(x),
            median_abs_dmag=float(np.median(abs(x))) if len(x) else None,
            p90_abs_dmag=float(np.percentile(abs(x), 90)) if len(x) else None,
        )
    return result


def convert(path, survey, patch, pools, continuum, cosmo, args):
    start = time.perf_counter()
    out = args.output_dir / (path.stem + "_modern.hdf5")
    manifest = args.output_dir / (path.stem + "_manifest.json")
    counts = Counter(n_patched_0702=0, n_matched_0702=0, n_dropped_0702=0, n_desi=0)
    residuals = []
    meta = dict(
        survey=survey,
        seed=args.seed,
        H0=args.H0,
        Om0=args.Om0,
        prior_bank=str(args.prior_bank),
        input=str(path),
        patch_mode=args.patch_mode,
        patch_catalog=str(patch.path) if patch else "",
        templates=str(args.templates or "analytic"),
        k_neighbors=args.k_neighbors,
        r3_z_evol=args.r3_z_evol,
        z_min=args.z_min,
        z_max=args.z_max,
        min_sampling_R=float(np.min(continuum.wave[:-1] / np.diff(continuum.wave))),
    )
    if args.area_deg2 is not None:
        meta["area_deg2"] = args.area_deg2
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        stage = Path(tmp) / out.name
        with h5py.File(path, "r") as src, h5py.File(stage, "w") as h:
            h.attrs.update(meta)
            h.attrs.update(
                id_encoding="int64; nonnumeric: negative BLAKE2b-63",
                line_model="WP-3A.3 Curti FMR + CCM Rv=3.1",
                photometry="native AB; 5 percent flux floor",
            )
            h.create_group("catalog")
            sed = h.create_group("sed")
            sed.attrs.update(Av_nodes=route_b.AV, continuum_unit="observed microJy", pivot_aa=PIVOTS)
            sed.create_group("emission_lines")
            sed.create_dataset("continuum_basis", data=continuum.basis, **ZIP)
            sed.create_dataset("continuum_wavelength_rest_aa", data=continuum.wave, **ZIP)
            for raw in legacy_blocks(src, args.chunk_rows, args.max_rows):
                offset = counts["n_output"]
                cat = clean(raw, patch, args, counts)
                if not len(cat["ID"]) and residuals:
                    continue
                residuals.append(write_block(h, cat, offset, survey, pools, continuum, cosmo, args))
                counts["n_desi"] += int((cat["PRIOR_SOURCE"] == 0).sum())
            if not residuals:
                raise ValueError("Empty legacy input")
            h["catalog/PRIOR_SOURCE"].attrs.update(labels="0=DESI_DR1_Ha, 1=COSMOS2020")
        report = dict(
            **meta,
            **counts,
            output=str(out),
            chunk_rows=args.chunk_rows,
            max_rows=args.max_rows,
            n_093275_before_patch=counts["n_093275_before"],
            n_093275_after_patch=counts["n_093275_after"],
            prior_fraction_desi=counts["n_desi"] / counts["n_output"] if counts["n_output"] else None,
            photometric_closure=closure(residuals),
            input_bytes=path.stat().st_size,
            output_bytes=stage.stat().st_size,
            peak_rss_mb=peak_mb(),
            wall_seconds=time.perf_counter() - start,
        )
        report["compression_ratio"] = report["input_bytes"] / report["output_bytes"]
        audit = Path(tmp) / manifest.name
        audit.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.replace(out)
        audit.replace(manifest)
    return report


def emit_array(args):
    """Use one Torque task per base file. Accept zero- and one-based filenames."""
    options = ["--patch-mode", args.patch_mode]
    for name in (
        "seed",
        "H0",
        "Om0",
        "z_min",
        "z_max",
        "k_neighbors",
        "r3_z_evol",
        "area_deg2",
        "chunk_rows",
    ):
        value = getattr(args, name)
        if value is not None:
            options.extend(["--" + name.replace("_", "-"), str(value)])
    path = args.output_dir / "recalibrate_seedcat2_gravity_array.pbs"
    script = r"""#!/bin/bash
#PBS -N seedcat2_modern
#PBS -S /bin/bash
#PBS -q normal
#PBS -l nodes=1:ppn=1,mem=2gb,walltime=02:00:00
#PBS -t 1-2768%32
#PBS -j oe
# Submit from the CESS checkout with the cess environment active (qsub -V).
# Stage the bank and templates here or override PRIOR_BANK and TEMPLATES.
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=${SEEDCAT2_ROOT:-$PWD/CESS_input}
out=${OUTPUT_DIR:-$PWD/modern_seedcat2}
bank=${PRIOR_BANK:-@BANK@}
tpl=${TEMPLATES:-@TPL@}
task=${PBS_ARRAYID:?}
(( task >= 1 && task <= 2768 )) || exit 2
survey=MzLS
if (( task > 1384 )); then survey=DECaLS; fi
idx=$(( (task-1) % 1384 ))
collect() {
    files=()
    while IFS= read -r -d '' file; do files+=("$file"); done < <(find "$root" -type f -name "$1" ! -name '*_modern.hdf5' -print0)
}
collect "seedcat2_0420_0_${survey}*.hdf5"
if (( ${#files[@]} == 0 )); then idx=$((idx+1)); fi
collect "seedcat2_0420_${idx}_${survey}*.hdf5"
base=("${files[@]}")
collect "seedcat2_0702_0_${survey}*.hdf5"
patch=("${files[@]}")
if (( ${#base[@]} != 1 || ${#patch[@]} != 1 )); then
    echo "Expected one 0420 input and one 0702 patch for $survey $idx" >&2
    exit 2
fi
extra=()
if [[ -n "$tpl" ]]; then extra=(--templates "$tpl"); fi
"${PYTHON:-python}" scripts/recalibrate_seedcat2_to_modern.py recalibrate \
    --input "${base[0]}" --prior-bank "$bank" --output-dir "$out" \
    --patch-catalog "${patch[0]}" ${extra[@]+"${extra[@]}"} @OPTIONS@
"""
    script = script.replace("@BANK@", shlex.quote(args.prior_bank.name))
    script = script.replace("@TPL@", shlex.quote(args.templates.name if args.templates else ""))
    path.write_text(script.replace("@OPTIONS@", shlex.join(options)))


def recalibrate(args, cosmo):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.emit_gravity_array_pbs:
        emit_array(args)
    if not args.input:
        return
    paths = expand(args.input, legacy=True)
    patches = {}
    for p in args.patch_catalog or []:
        try:
            survey = survey_of(p)
        except ValueError:
            survey = survey_of(p, args.survey)
        if survey in patches:
            raise ValueError(f"Multiple patches for {survey}")
        patches[survey] = p.resolve()
    if patches and args.patch_mode == "replace" and all(p in patches.values() for p in paths):
        raise ValueError("Replace mode requires at least one base input")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Input stems would collide")
    protected = {args.prior_bank.resolve(), *paths, *patches.values()}
    if any((args.output_dir / (p.stem + "_modern.hdf5")).resolve() in protected for p in paths):
        raise ValueError("Output overlaps a source file")
    with h5py.File(args.prior_bank) as bank:
        if (bank.attrs["H0"], bank.attrs["Om0"]) != (args.H0, args.Om0):
            raise ValueError("Prior cosmology must match recalibration")
        pools = [DonorPool(bank[k]) for k in ("desi", "cosmos")]
    continuum = Continuum(args)
    loaded = {}
    for path in paths:
        survey = survey_of(path, args.survey)
        patch = None
        if patches:
            patch_path = patches.get(survey)
            if patch_path is None:
                raise ValueError(f"No matching patch for {survey}")
            if path == patch_path:
                if args.patch_mode == "replace":
                    continue
            else:
                if survey not in loaded:
                    loaded[survey] = Patch(patch_path, args)
                patch = loaded[survey]
        report = convert(path, survey, patch, pools, continuum, cosmo, args)
        print(json.dumps(report, allow_nan=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("build-prior")
    run = commands.add_parser("recalibrate")
    for sub in (build, run):
        sub.add_argument("--H0", type=float, default=70.0)
        sub.add_argument("--Om0", type=float, default=0.3)
    build.add_argument("--desi-shards", nargs="+", required=True)
    build.add_argument("--cosmos-shards", nargs="+", required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--cosmos-mag-z-max", type=float, default=22.5)
    run.add_argument("--input", nargs="+")
    run.add_argument("--prior-bank", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--templates", type=Path)
    run.add_argument("--patch-catalog", type=Path, nargs="+")
    run.add_argument("--patch-mode", choices=("replace", "exclude"), default="replace")
    run.add_argument("--survey", choices=("auto", "mzls", "decals"), default="auto")
    run.add_argument(
        "--mzls-color-term",
        action="store_true",
        help="Optionally apply legacy BASS/MzLS->DECaLS color term before kNN query (default off; seedcat2 MzLS aligns natively with GAMA).",
    )
    run.add_argument("--z-min", type=float, default=0.002)
    run.add_argument("--z-max", type=float, default=2.5)
    run.add_argument("--k-neighbors", type=int, default=20)
    run.add_argument("--r3-z-evol", type=float, default=0.50)
    run.add_argument("--area-deg2", type=float)
    run.add_argument("--seed", type=int, default=20261218)
    run.add_argument("--chunk-rows", type=int, default=25000)
    run.add_argument("--max-rows", type=int)
    run.add_argument(
        "--emit-gravity-array-pbs",
        action="store_true",
        help="Omit --input to export only. PBS always processes full files.",
    )
    args = p.parse_args(argv)
    if not all(np.isfinite(x) for x in vars(args).values() if isinstance(x, float)):
        p.error("Expected finite arguments")
    if args.H0 <= 0 or args.Om0 <= 0:
        p.error("H0 and Om0 must be positive")
    cosmo = FlatLambdaCDM(args.H0, args.Om0)
    if args.mode == "build-prior":
        print(json.dumps(build_prior(args, cosmo)))
    else:
        if not args.input and not args.emit_gravity_array_pbs:
            p.error("--input required unless exporting PBS")
        if (
            not 0 < args.z_min < args.z_max
            or args.chunk_rows < 1
            or args.k_neighbors < 1
            or (args.max_rows is not None and args.max_rows < 1)
            or (args.area_deg2 is not None and args.area_deg2 <= 0)
        ):
            p.error("Invalid redshift, chunk size, neighbor count, row cap or area")
        recalibrate(args, cosmo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
