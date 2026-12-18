#!/usr/bin/env python3
"""Stream DESI FastSpecFit + optional DR9 and lightcone FITS to CESS shards.

Run with --help for options. The lightcone supplies positions and redshifts;
only FastSpecFit matches have spectra. Tractor is a left join by default.
Memory scales with one input slice, one hash bucket and at most two shards.
No source-by-wavelength matrix is formed. Input FastSpecFit extensions must
be row-aligned (including repeated observations).
"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.special import gammainc, gammaincinv, i1e

C_AA_S = 2.99792458e18
LINES = dict(
    OII_3726=3726.03,
    OII_3729=3728.81,
    HBETA=4861.33,
    OIII_4959=4958.91,
    OIII_5007=5006.84,
    NII_6548=6548.05,
    HALPHA=6562.81,
    NII_6584=6583.45,
    SII_6716=6716.44,
    SII_6731=6730.82,
)
HALO = {"halo_id": "i8", "M_halo": "f8", "V_max": "f8", "V_circ": "f8"}
MORPH = "TYPE SHAPE_R SHAPE_E1 SHAPE_E2 SERSIC PSFSIZE_R".split()
APERTURES = "APERCORR APERCORR_G APERCORR_R APERCORR_Z".split()
PHOTO = [f"{field}_{band}" for field in ("FLUX", "MW_TRANSMISSION") for band in "GRZ"]
FAST = (
    "RA DEC Z ZWARN DELTACHI2 SPECTYPE LOGMSTAR SFR TAUV ZZSUN DN4000 HEALPIX".split()
    + APERTURES
    + PHOTO
    + [f"{line}_{k}" for line in LINES for k in ("FLUX", "SIGMA")]
)
TAU = np.array([0.0, 0.3, 0.8, 1.5, 3.0])
ANCHORS = np.array([4770.0, 6231.0, 9134.0])
PIVOTS = np.log([2700.0, 3550.0, 4620.0, 6000.0, 7700.0, 9700.0])


@lru_cache(None)
def _quadrature(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def sersic_fiber_enclosed_fraction(re_arcsec, sersic_n, q, psf_fwhm_arcsec, fiber_radius_arcsec=0.75):
    """Gaussian-blurred flux inside a centered circular fiber, broadcast over inputs.

    Re is the major-axis half-light radius, q=b/a. All lengths are arcsec.
    Integrate by parts: the radial Sérsic CDF averaged over intrinsic azimuth
    multiplies -dP(fiber|offset)/d(offset), the scaled Bessel kernel below.
    Integration ends nine Gaussian sigmas beyond the rim. Re=0 is a point.
    """
    arrays = np.broadcast_arrays(
        *[np.asarray(a, float) for a in (re_arcsec, sersic_n, q, psf_fwhm_arcsec, fiber_radius_arcsec)]
    )
    re, n, q, fwhm, radius = [x.ravel() for x in arrays]
    if not all(np.isfinite(a).all() for a in arrays) or np.any(
        (re < 0) | (n <= 0) | (q <= 0) | (q > 1) | (fwhm <= 0) | (radius <= 0)
    ):
        raise ValueError("Expected Re >= 0, n > 0, 0 < q <= 1 and positive PSF and fiber sizes")
    sigma = fwhm / np.sqrt(8 * np.log(2))
    edge = radius / sigma
    result = -np.expm1(-0.5 * edge ** 2)
    idx = np.flatnonzero(re > 0)
    x, w = _quadrature(40)
    theta, weight = _quadrature(16)
    for start in range(0, len(idx), 4096):
        i = idx[start : start + 4096]
        a = edge[i, None]
        lo = np.maximum(0, a - 9)
        width = a + 9 - lo
        r = lo + width * x
        kernel = w * width * a * i1e(r * a) * np.exp(-0.5 * (r - a) ** 2)
        b = gammaincinv(2 * n[i, None], 0.5)
        scale = r * sigma[i, None] / re[i, None]

        def integral(axis):
            enclosed = gammainc(2 * n[i, None], b * (scale / axis) ** (1 / n[i, None]))
            return (kernel * enclosed).sum(axis=1)

        if np.all(q[i] == 1):
            result[i] = integral(1.0)
        else:
            result[i] = sum(
                v * integral(np.hypot(np.cos(t), q[i, None] * np.sin(t)))
                for t, v in zip(theta * np.pi / 2, weight, strict=True)
            )
    return np.clip(result.reshape(arrays[0].shape), 0, 1)


def _aperture(f, t, args):
    mode = args.aperture_mode
    if mode == "none":
        return np.ones(len(f))
    key = "APERCORR" if mode == "sersic_gas_corr" else mode.upper()
    base = np.where(np.isfinite(f[key]) & (f[key] > 0), f[key], 1.0)
    if mode != "sersic_gas_corr":
        return base
    re = t["SHAPE_R"]
    valid = np.isfinite(re) & (re > 0) & (t["TYPE"] != b"PSF")
    re = np.where(valid, re, 0.0)
    n = np.where(t["TYPE"] == b"DEV", 4.0, np.where(t["TYPE"] == b"SER", t["SERSIC"], 1.0))
    n = np.where(np.isfinite(n) & (n > 0), np.clip(n, 0.2, 8), 1.0)
    e = np.hypot(t["SHAPE_E1"], t["SHAPE_E2"])
    e = np.where((e < 1) & (t["TYPE"] != b"REX"), e, 0.0)
    psf = t["PSFSIZE_R"]
    params = (n, (1 - e) / (1 + e), np.where(np.isfinite(psf) & (psf > 0), psf, 1.1))
    star = sersic_fiber_enclosed_fraction(re, *params)
    gas = sersic_fiber_enclosed_fraction(args.gas_size_ratio * re, *params)
    return base * np.clip(np.divide(star, gas, out=np.ones_like(star), where=gas > 0), 1.0, 2.0)


def _calzetti(wave):
    """Calzetti k(lambda)/4.05, extending the endpoint polynomials to 900–25000 Å."""
    x = 1.0e4 / wave
    return 1 + 2.659 / 4.05 * np.where(
        wave < 6300, -2.156 + x * (1.509 + x * (-0.198 + 0.011 * x)), -1.857 + 1.040 * x
    )


def _templates(args, report):
    lo, hi = 900.0, 25000.0
    if args.templates:
        with fits.open(args.templates, memmap=True) as h:
            native = np.array(h["WAVE"].data, float)
            flux = np.array(h["FLUX"].data, float)
            report["template_lineflux_subtracted"] = "LINEFLUX" in h
            if "LINEFLUX" in h:
                # v2.2.0 FLUX includes the nebular lines. The measured sparse
                # FASTSPEC lines replace these rather than adding a second copy.
                if h["LINEFLUX"].shape != flux.shape:
                    raise ValueError("LINEFLUX and FLUX must have the same shape")
                flux -= h["LINEFLUX"].data
        if (
            native.ndim != 1
            or flux.shape != (len(native), 5)
            or not np.all(np.diff(native) > 0)
            or not np.isfinite(flux).all()
            or (flux < 0).any()
        ):
            raise ValueError("Expected increasing WAVE and finite nonnegative FLUX (W,5)")
        inside = (native >= lo) & (native <= hi)
        if inside.sum() < 2:
            raise ValueError("Insufficient template coverage")
        native, flux = native[inside], flux[inside]
        if args.max_wave_knots == 0:
            return native, flux.T
        lo, hi = native[[0, -1]]
    # Sampling R = lambda / delta_lambda (independent of the native LSF).
    minimum = 1 + int(np.ceil(np.log(hi / lo) / np.log1p(1 / 1500.0)))
    count = max(minimum, min(args.max_wave_knots, len(native) if args.templates else minimum))
    wave = np.geomspace(lo, hi, count)
    if args.templates:
        return wave, np.array([np.interp(wave, native, col) for col in flux.T])
    # Piecewise-linear hats in log rest wavelength, flat extrapolation.
    return wave, np.array([np.interp(np.log(wave), PIVOTS, v) for v in np.eye(6)])


@lru_cache(None)
def _dust_table(high):
    """Linear interpolation with a precomputed spectral curvature correction.

    A two-knot chord alone overestimates exp(-tau*k), e.g. by 29% at V
    on [1.5,3]. Use a reflected grid for high tau, keeping K=25. Project
    the chord residual onto the same five attenuations at five Chebyshev
    abscissae in k, skewed toward the larger relative interpolation errors.
    Tabulate every 0.001 in tau so the per-object step stays linear.
    """
    grid = 3 - TAU[::-1] if high else TAU
    tau = np.linspace(0, 1.5, 1501) + (1.5 if high else 0)
    u = np.cos(np.pi * (np.arange(5) + 0.5) / 5)
    k = 0.04 + 2.21 * (1 + u + 0.4 * (tau[:, None] - grid.mean()) * (1 - u * u))
    matrix = np.exp(-k[:, :, None] * grid)
    chord = np.column_stack([np.interp(tau, grid, v) for v in np.eye(5)])
    residual = np.exp(-k * tau[:, None]) - (matrix @ chord[:, :, None])[:, :, 0]
    weights = chord + np.linalg.solve(matrix, residual[:, :, None])[:, :, 0]
    return grid, weights


def _dust_weights(tau, high):
    _, weights = _dust_table(high)
    x = np.clip((tau - (1.5 if high else 0)) * 1000, 0, 1500)
    i = np.minimum(x.astype(int), 1499)
    return weights[i] + (x - i)[:, None] * (weights[i + 1] - weights[i])


def _analytic_coeffs(z, phot):
    """Anchor six nonnegative log-linear hats to observed grz in µJy."""
    obs = PIVOTS + np.log1p(np.where(z > 0, z, 0.0))[:, None]
    a, b, c = np.log(ANCHORS)
    g, r, y = phot.T
    # Interpolate available bands, extending a single detection as flat fnu.
    g = np.where(g > 0, g, np.where(r > 0, r, y))
    y = np.where(y > 0, y, np.where(r > 0, r, g))
    r = np.where(r > 0, r, g + (y - g) * (b - a) / (c - a))
    knots = (
        g[:, None]
        + (r - g)[:, None] * np.clip((obs - a) / (b - a), 0, 1)
        + (y - r)[:, None] * np.clip((obs - b) / (c - b), 0, 1)
    )
    # Project onto the three pivot measurements. Keep the nonnegative
    # interpolation for extreme colours or degenerate high-redshift pivots.
    for start in range(0, len(z), 8192):
        sl = slice(start, start + 8192)
        rest = np.log(ANCHORS)[None, :] - (obs[sl, :1] - PIVOTS[0])
        design = np.stack([np.interp(rest, PIVOTS, v) for v in np.eye(6)], axis=2)
        target = np.stack((g[sl], r[sl], y[sl]), axis=1)
        delta = target - (design @ knots[sl, :, None])[:, :, 0]
        transpose = design.transpose(0, 2, 1)
        adjustment = np.linalg.solve(design @ transpose + 1.0e-10 * np.eye(3), delta[:, :, None])
        fit = knots[sl] + (transpose @ adjustment)[:, :, 0]
        knots[sl] = np.where((fit >= 0).all(axis=1, keepdims=True), fit, knots[sl])
    return knots


def _coeffs(f, z, phot, high, cosmo):
    if cosmo is None:
        return _analytic_coeffs(z, phot).astype("f4")
    tau = np.clip(np.where(np.isfinite(f["TAUV"]), f["TAUV"], 0.0), 0, 3)
    weights = _dust_weights(tau, high)
    valid = np.isfinite(z) & (z > 0) & np.isfinite(f["TAUV"]) & np.isfinite(f["COEFF"]).all(axis=1)
    scale = np.full(len(z), np.nan)
    dl = cosmo.luminosity_distance(z[valid]).value
    scale[valid] = 1e10 * (1e-5 / dl) ** 2 * (1 + z[valid])
    return (
        ((weights * scale[:, None])[:, :, None] * f["COEFF"][:, None, :])
        .reshape(len(z), 25)
        .astype("f4")
    )


def _schema(role, args):
    fields = {"TARGETID": "i8", "TSNR2_BGS": "f8"}
    names = {"primary": ["RA", "DEC", "Z"], "fastspec": FAST, "tractor": MORPH + PHOTO}[role]
    special = {"TYPE": "S4", "SPECTYPE": "S12", "HEALPIX": "i8"}
    fields.update((k, special.get(k, "f8")) for k in names)
    if role == "primary":
        fields.update(HALO)
    if role == "fastspec" and args.templates:
        fields["COEFF"] = ("f8", 5)
    return np.dtype(list(fields.items()))


def _empty(n, dtype):
    records = np.empty(n, dtype)
    for name in dtype.names:
        col = records[name]
        col.fill({"f": np.nan, "S": b"", "i": -1}[col.dtype.kind])
    return records


def _tables(hdus, role):
    names = {
        "primary": ("LIGHTCONE", "BGS"),
        "fastspec": ("METADATA", "SPECPHOT", "FASTSPEC"),
        "tractor": ("TRACTORPHOT", "TARGETPHOT"),
    }[role]
    tables = [h for h in hdus if isinstance(h, fits.BinTableHDU)]
    if len(tables) == 1:
        return tables
    chosen = [h for name in names for h in tables if h.name.upper() == name]
    if not chosen or (role != "fastspec" and len(chosen) != 1):
        raise ValueError(f"Ambiguous or missing {role} binary table")
    return chosen


def _read_slice(tables, dtype, start, stop):
    data = _empty(stop - start, dtype)
    seen = set()
    for table in tables:
        rows = table.data[start:stop]
        lookup = {name.upper(): name for name in table.columns.names}
        for key in dtype.names:
            name = lookup.get(key.upper())
            if name is None or (key in seen and key != "TARGETID"):
                continue
            values = rows[name]
            if values.shape != data[key].shape:
                raise ValueError(f"Invalid {key} shape in {table.name}")
            if data[key].dtype.kind == "i":
                if values.dtype.kind not in "iu" or (
                    values.dtype.kind == "u" and np.any(values > np.iinfo("i8").max)
                ):
                    raise ValueError(f"{key} must be an integer representable as int64")
            if key == "TARGETID" and key in seen and not np.array_equal(data[key], values):
                raise ValueError(f"Misaligned TARGETID in {table.name}")
            if data[key].dtype.kind == "S":
                values = np.char.upper(np.char.strip(values))
            data[key] = values
            seen.add(key)
    return data


def _partition(path, role, stage, args, halo):
    dtype = _schema(role, args)
    with fits.open(path, memmap=True, character_as_bytes=True) as hdus:
        tables = _tables(hdus, role)
        total = tables[0].header["NAXIS2"]
        columns = set()
        for table in tables:
            names = {n.upper() for n in table.columns.names}
            if table.header["NAXIS2"] != total or (len(tables) > 1 and "TARGETID" not in names):
                raise ValueError(f"Missing TARGETID or different table lengths in {path}")
            columns.update(names)
        required = {"TARGETID"}
        if role == "primary":
            halo.update(k for k in HALO if k.upper() in columns)
        if role == "primary" or (role == "fastspec" and not args.lightcone):
            required.update(["RA", "DEC", "Z"])
        if role == "fastspec":
            if args.templates:
                required.update(["COEFF", "TAUV"])
            if args.bgs_clean:
                required.update(["SPECTYPE", "ZWARN", "DELTACHI2"])
        if required - columns:
            raise ValueError(f"{path}: missing {sorted(required-columns)}")
    # Reopen for every slice: closing the mapping releases resident pages
    # even for one very wide 22M-row FITS on a host with abundant free RAM.
    for start in range(0, total, args.read_chunk_rows):
        with fits.open(path, memmap=True, character_as_bytes=True) as hdus:
            data = _read_slice(
                _tables(hdus, role), dtype, start, min(start + args.read_chunk_rows, total)
            )
        # Unsigned magnitude handles INT64_MIN without signed overflow.
        bucket = np.abs(data["TARGETID"]).astype("u8") % np.uint64(args.buckets)
        order = np.argsort(bucket, kind="stable")
        edges = np.searchsorted(bucket[order], np.arange(args.buckets + 1, dtype="u8"))
        for b in np.flatnonzero(np.diff(edges)):
            block = data[order[edges[b] : edges[b + 1]]]
            with h5py.File(stage / f"bucket_{b:02d}.h5", "a") as h:
                group = h.require_group(role)
                if "rows" not in group:
                    group.create_dataset(
                        "rows",
                        shape=(0,),
                        maxshape=(None,),
                        dtype=dtype,
                        chunks=(max(1, min(4096, len(block))),),
                        compression="lzf",
                    )
                ds = group["rows"]
                offset = len(ds)
                ds.resize(offset + len(block), axis=0)
                ds[offset:] = block
    return total


def _unique(data, role, args, stats):
    ids = data["TARGETID"]
    clean = np.ones(len(data), bool)
    valid = clean.copy()
    if role == "primary" or (role == "fastspec" and not args.lightcone):
        valid = np.isfinite(data["RA"]) & np.isfinite(data["DEC"]) & np.isfinite(data["Z"])
        if args.bgs_clean:
            clean &= valid & (data["Z"] > 0.005) & (data["Z"] < 0.65)
    if role == "tractor":
        valid &= data["TYPE"] != b""
    if role == "fastspec":
        if args.bgs_clean:
            clean &= (data["SPECTYPE"] == b"GALAXY") & (data["ZWARN"] == 0) & (data["DELTACHI2"] > 40)
        if args.templates:
            valid &= np.isfinite(data["COEFF"]).all(axis=1) & np.isfinite(data["TAUV"])
    score = data["TSNR2_BGS"]
    order = np.lexsort((-np.where(np.isfinite(score), score, -np.inf), ~valid, ~clean, ids))
    keep = order[np.r_[True, ids[order[1:]] != ids[order[:-1]]]] if len(order) else order
    duplicates = len(data) - len(keep)
    keep = keep[clean[keep]]
    stats[role] = dict(rows=len(data), duplicates=duplicates, selected=len(keep))
    return data[keep]


def _match(ids, table):
    idx = np.searchsorted(table["TARGETID"], ids)
    hit = idx < len(table)
    hit[hit] = table["TARGETID"][idx[hit]] == ids[hit]
    return idx, hit


def _join(path, args, stats):
    with h5py.File(path, "r") as h:

        def read(role):
            key = role + "/rows"
            data = h[key][:] if key in h else np.empty(0, _schema(role, args))
            return _unique(data, role, args, stats)

        f = read("fastspec")
        p = read("primary") if args.lightcone else f
        t = read("tractor")
    stats["primary_rows"] = len(p)
    if args.lightcone:
        fi, found = _match(p["TARGETID"], f)
        p, f = p[found], f[fi[found]]
    stats["fastspec_matched"] = len(f)
    ti, found = _match(p["TARGETID"], t)
    stats["tractor_matched"] = int(found.sum())
    if args.tractor and args.require_tractor:
        p, f, t = p[found], f[found], t[ti[found]]
    else:
        matched = _empty(len(p), t.dtype)
        matched[found] = t[ti[found]]
        t = matched
    stats["output_rows"] = len(p)
    return p, f, t


def _log(a):
    return np.log10(a, out=np.full(len(a), np.nan), where=np.isfinite(a) & (a > 0))


def _convert(p, f, t, halo, args, high, cosmo):
    z = p["Z"]
    shift = 2 * np.log10(100 * args.fastspec_h / args.H0)
    c = {k: p[k] for k in ("TARGETID", "RA", "DEC", *sorted(halo))}
    c.update(
        z=z,
        log_mstar=f["LOGMSTAR"] + shift,
        log_sfr=_log(f["SFR"]) + shift,
        Av=1.0857362047581294 * f["TAUV"],
        log_z_solar=f["ZZSUN"],
    )
    c.update({k: f[k] for k in [*APERTURES, "DN4000", "HEALPIX"]})
    c.update({k: t[k] for k in MORPH})
    c["Av_balmer"] = np.clip(
        (_log(f["HALPHA_FLUX"]) - _log(f["HBETA_FLUX"]) - np.log10(2.86))
        * (2.5 * 4.05 / (4.598 - 3.326)),
        0,
        5,
    )
    phot = []
    for band in "GRZ":
        flux = f["FLUX_" + band]
        trans = f["MW_TRANSMISSION_" + band]
        use = np.isfinite(flux) & (flux > 0)
        flux = np.where(use, flux, t["FLUX_" + band])
        trans = np.where(use, trans, t["MW_TRANSMISSION_" + band])
        flux = flux / np.where(np.isfinite(trans) & (trans > 0), trans, 1.0)
        c["MAG_" + band] = 22.5 - 2.5 * _log(flux)
        phot.append(np.where(np.isfinite(flux) & (flux > 0), 3.631 * flux, np.nan))
    factor = c["apercorr_applied_factor"] = _aperture(f, t, args)
    coeffs = _coeffs(f, z, np.column_stack(phot), high, cosmo)
    flux = np.column_stack([f[line + "_FLUX"] for line in LINES])
    row, col = np.nonzero(np.isfinite(flux) & (flux > 0))
    sigma = np.column_stack([f[line + "_SIGMA"] for line in LINES])[row, col]
    lines = dict(
        source_row=row.astype("i8"),
        wave_rest_aa=np.array(list(LINES.values()))[col],
        flux_cgs=flux[row, col] * 1.0e-17 * factor[row],
        sigma_kms=np.where(np.isfinite(sigma) & (sigma > 0), np.clip(sigma, 20, 600), 60.0),
    )
    return c, coeffs, lines


class _ShardBuffer:
    def __init__(self, stage, args, shards, wave, templates, high):
        self.stage, self.args, self.shards = stage, args, shards
        self.wave = wave
        self.blocks = []
        self.size = 0
        self.grid = None
        if args.templates:
            self.grid, _ = _dust_table(high)
            atten = np.exp(-self.grid[:, None] * _calzetti(wave))
            fnu = templates * wave ** 2 / (C_AA_S * 1.0e-29)
            templates = (atten[:, None, :] * fnu).reshape(25, len(wave))
        self.basis = templates.astype("f4")

    def append(self, block):
        _, coeffs, lines = block
        lines["source_row"] += self.size
        self.blocks.append(block)
        self.size += len(coeffs)
        if self.size == self.args.shard_size:
            self.flush()

    def flush(self):
        if not self.size:
            return
        name = f"{self.args.prefix}_shard_{len(self.shards):04d}.hdf5"
        with h5py.File(self.stage / (name + ".tmp"), "w") as h:
            cat = h.create_group("catalog")
            sed = h.create_group("sed")
            sed["continuum_wavelength_rest_aa"] = self.wave
            sed["continuum_basis"] = self.basis
            if self.grid is not None:
                sed.attrs["tau_grid"] = self.grid
            sed["continuum_coeffs"] = np.concatenate([block[1] for block in self.blocks])
            for group, index in [(cat, 0), (sed.create_group("emission_lines"), 2)]:
                for key in self.blocks[0][index]:
                    group[key] = np.concatenate([block[index][key] for block in self.blocks])
            h.attrs.update(
                H0=self.args.H0,
                Om0=self.args.Om0,
                fastspec_h=self.args.fastspec_h,
                aperture_mode=self.args.aperture_mode,
            )
        self.shards.append(
            dict(
                file=name,
                rows=self.size,
                lines=sum(len(b[2]["source_row"]) for b in self.blocks),
                tau_grid=None if self.grid is None else self.grid.tolist(),
            )
        )
        self.blocks.clear()
        self.size = 0


def _emit(stage, args, halo, report):
    wave, templates = _templates(args, report)
    report["continuum"] = dict(
        knots=len(wave),
        wave_rest_aa=wave[[0, -1]].tolist(),
        min_sampling_R=float(np.min(wave[:-1] / np.diff(wave))),
        model="Calzetti, curvature-corrected linear interpolation"
        if args.templates
        else "six log-linear hats, MW-corrected observed grz",
        tau_clipped_rows=0,
        native_distance_cosmology=dict(H0=100.0, Om0=0.3) if args.templates else None,
        pivot_wavelengths_observed_aa=None if args.templates else ANCHORS.tolist(),
    )
    cosmo = FlatLambdaCDM(H0=100, Om0=0.3) if args.templates else None
    buffers = [
        _ShardBuffer(stage, args, report["shards"], wave, templates, high)
        for high in ([False, True] if args.templates else [False])
    ]
    stats = report["buckets"]
    for b in range(args.buckets):
        path = stage / f"bucket_{b:02d}.h5"
        entry = {"bucket": b}
        stats.append(entry)
        if not path.exists():
            entry["output_rows"] = 0
            continue
        p, f, t = _join(path, args, entry)
        tau = f["TAUV"]
        if args.templates:
            report["continuum"]["tau_clipped_rows"] += int(((tau < 0) | (tau > 3)).sum())
        for high, buf in enumerate(buffers):
            idx = np.arange(len(p)) if not args.templates else np.flatnonzero((tau > 1.5) == high)
            start = 0
            while start < len(idx):
                take = idx[start : start + args.shard_size - buf.size]
                buf.append(_convert(p[take], f[take], t[take], halo, args, bool(high), cosmo))
                start += len(take)
        del p, f, t, tau
    for buf in buffers:
        buf.flush()
    report["duplicates"] = {
        role: sum(b.get(role, {}).get("duplicates", 0) for b in stats) for role in report["input_rows"]
    }
    for key in ("primary_rows", "fastspec_matched", "tractor_matched", "output_rows"):
        report[key] = sum(b.get(key, 0) for b in stats)
    for role, denom in [("fastspec", "primary_rows"), ("tractor", "fastspec_matched")]:
        n = report[denom]
        matched = report[role + "_matched"]
        report[role + "_unmatched"] = n - matched
        report[role + "_match_rate"] = matched / n if n else None


def _publish(stage, args, report):
    total = report["output_rows"]
    if sum(s["rows"] for s in report["shards"]) != total:
        raise RuntimeError("Output row accounting mismatch")
    for s in report["shards"]:
        tmp = stage / (s["file"] + ".tmp")
        if args.area_deg2 is not None:
            s["area_deg2"] = args.area_deg2 * s["rows"] / total
            with h5py.File(tmp, "r+") as h:
                h.attrs["area_deg2"] = s["area_deg2"]
        s["size_bytes"] = tmp.stat().st_size
        os.replace(tmp, args.output_dir / s["file"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fastspec", "tractor", "lightcone"):
        parser.add_argument("--" + key, nargs="+", type=Path, required=key == "fastspec", default=[])
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="desi_modern")
    parser.add_argument("--buckets", type=int, default=64)
    parser.add_argument("--read-chunk-rows", type=int, default=200000)
    parser.add_argument("--shard-size", type=int, default=200000)
    parser.add_argument(
        "--max-wave-knots",
        type=int,
        default=4000,
        help="Soft cap raised as necessary for sampling R>=1500, 0 keeps native SPS grid",
    )
    parser.add_argument(
        "--aperture-mode",
        choices=("none", "apercorr", "apercorr_g", "apercorr_r", "sersic_gas_corr"),
        default="apercorr",
    )
    parser.add_argument("--gas-size-ratio", type=float, default=1.20)
    parser.add_argument("--H0", type=float, default=70.0)
    parser.add_argument("--Om0", type=float, default=0.3)
    parser.add_argument("--fastspec-h", type=float, default=1.0)
    parser.add_argument("--bgs-clean", action="store_true")
    parser.add_argument("--require-tractor", action="store_true")
    parser.add_argument("--area-deg2", type=float)
    parser.add_argument("--keep-staging", action="store_true")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args(argv)
    positive = [args.H0, args.fastspec_h, args.gas_size_ratio]
    if args.area_deg2 is not None:
        positive.append(args.area_deg2)
    if (
        not np.isfinite([*positive, args.Om0]).all()
        or min(positive) <= 0
        or args.Om0 < 0
        or min(args.buckets, args.read_chunk_rows, args.shard_size) < 1
        or args.max_wave_knots < 0
    ):
        parser.error("Invalid cosmology, area, gas size, chunk, bucket or grid parameters")
    if not args.prefix or Path(args.prefix).name != args.prefix:
        parser.error("prefix must be a filename component")
    started = time.perf_counter()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest or out / (args.prefix + "_manifest.json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    sources = dict(primary=args.lightcone, fastspec=args.fastspec, tractor=args.tractor)
    inputs = {p.resolve() for paths in sources.values() for p in paths}
    if args.templates:
        inputs.add(args.templates.resolve())
    for path in inputs | {manifest.resolve()}:
        if path.parent == out.resolve() and path.name.startswith(args.prefix + "_shard_"):
            parser.error("Shard name overlaps input or manifest")
    if manifest.resolve() in inputs:
        parser.error("Manifest would overwrite an input")
    stage = Path(tempfile.mkdtemp(prefix=args.prefix + "_staging_", dir=out))
    report = dict(
        parameters=vars(args),
        input_rows={},
        buckets=[],
        shards=[],
        area_deg2=args.area_deg2,
        fastspec_shift_dex=float(2 * np.log10(100 * args.fastspec_h / args.H0)),
        staging_dir=str(stage) if args.keep_staging else None,
    )
    try:
        halo = set()
        for role, paths in sources.items():
            report["input_rows"][role] = sum(_partition(p, role, stage, args, halo) for p in paths)
        _emit(stage, args, halo, report)
        _publish(stage, args, report)
    finally:
        if not args.keep_staging:
            shutil.rmtree(stage)
    report["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024 ** 2 if sys.platform == "darwin" else 1024
    )
    report["wall_seconds"] = time.perf_counter() - started
    payload = json.dumps(report, indent=2, allow_nan=False, default=str)
    with tempfile.NamedTemporaryFile("w", dir=manifest.parent, delete=False) as tmp:
        tmp.write(payload + "\n")
    os.replace(tmp.name, manifest)
    print(f"{report['output_rows']} sources in {len(report['shards'])} shards. Manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
