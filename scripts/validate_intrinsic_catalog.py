#!/usr/bin/env python3
"""WP-3A.1 upstream galaxy catalog validation. All logarithms are base 10.

Provide column-map JSON as {canonical_name: source_name}. Mapped values
are in canonical units, except recognized linear Mstar, SFR, ez_mass,
ez_sfr and FastSpecFit *_FLUX columns. Generic fluxes must be cgs.
A row cap selects a prefix, never a random or completeness-weighted sample.
"""
import argparse
from dataclasses import dataclass, field, fields
from functools import lru_cache
import json
from pathlib import Path

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.integrate import trapezoid
from scipy.special import expit
from cess.constants import C_AA_S

FORMATS = ("auto", "seedcat2", "modern_hdf5", "fastspecfit", "cosmos2020", "generic_fits")
TYPES = {1: "REX", 2: "EXP", 3: "DEV", 4: "SER", 5: "PSF"}
HA = 6562.81
ATT = 0.4 * 3.326 / 4.05
IMF = {"kroupa": 41.27, "chabrier": 41.30, "salpeter": 41.10}
CITATIONS = {
    "SFR": "Kennicutt & Evans 2012, ARA&A 50, 531 (Kroupa). Other IMF zero points are WP-3A.1 conventions.",
    "dust": "Calzetti et al. 2000, ApJ 533, 682; R_V=4.05, k(Ha)=3.326",
    "MZR": "Curti et al. 2020, MNRAS 491, 944, Eq. 2 and Table 5",
    "ratios": "Curti et al. 2017, MNRAS 465, 1384; 2020, Table 2",
    "BPT": ["Kauffmann et al. 2003, MNRAS 346, 1055", "Kewley et al. 2001, ApJ 556, 121"],
    "Hayashi": "Hayashi et al. 2020, PASJ 72, 86, Table 6",
    "GAMA": "Gunawardhana et al. 2013, MNRAS 433, 2764, Table 2",
    "HiZELS": "Sobral et al. 2013, MNRAS 428, 1128, Tables 4-5; A_Ha=1 mag",
    "Comparat": "Comparat et al. 2016, MNRAS 461, 1076, Table 7",
    "EW": "Fumagalli et al. 2012, ApJ 757, L22; (1+z)^1.8; WP envelope 15-100 Angstrom",
    "sizes": "van der Wel et al. 2014, ApJ 788, 28, Table 2; CESS major-axis prescription",
}


@dataclass
class CatalogData:
    """Aligned source vectors. Flux in observed cgs, rest EW in Å, mass in
    solar masses, SFR in solar masses/yr, radii on the semi-major axis.
    """

    z: np.ndarray
    log_mstar: np.ndarray = None
    log_sfr: np.ndarray = None
    log_sfr_inst: np.ndarray = None
    log_sfr_100myr: np.ndarray = None
    av: np.ndarray = None
    log_z_solar: np.ndarray = None
    log_age_yr: np.ndarray = None
    log_tau_yr: np.ndarray = None
    mag_g: np.ndarray = None
    mag_r: np.ndarray = None
    mag_z: np.ndarray = None
    f_ha: np.ndarray = None
    f_ha_nii: np.ndarray = None
    f_nii6584: np.ndarray = None
    f_nii6548: np.ndarray = None
    f_hb: np.ndarray = None
    f_oiii5007: np.ndarray = None
    f_oiii4959: np.ndarray = None
    f_oiii_doublet: np.ndarray = None
    f_oii3727: np.ndarray = None
    f_oii3726: np.ndarray = None
    f_oii3729: np.ndarray = None
    f_sii6717: np.ndarray = None
    f_sii6731: np.ndarray = None
    f_sii_doublet: np.ndarray = None
    ew0_ha: np.ndarray = None
    ew0_ha_nii: np.ndarray = None
    log_nii_ha: np.ndarray = None
    log_oiii_hb: np.ndarray = None
    log_sii_ha: np.ndarray = None
    tractor_type: np.ndarray = None
    re_arcsec: np.ndarray = None
    re_pixel: np.ndarray = None
    sersic_n: np.ndarray = None
    shape_e1: np.ndarray = None
    shape_e2: np.ndarray = None
    morph_axis_ratio: np.ndarray = None
    kinematic_axis_ratio: np.ndarray = None
    kinematic_inclination_deg: np.ndarray = None
    spectral_r_median: float = np.nan
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.z)
        for name in COLUMNS:
            v = getattr(self, name)
            if name == "tractor_type":
                t = np.full(n, "", dtype="U3")
                if v is not None:
                    a = np.char.upper(np.char.strip(np.asarray(v).astype(str)))
                    for code, label in TYPES.items():
                        match = a == label
                        if code <= 4:
                            match |= (a == str(code)) | (a == f"{code}.0")
                        t[match] = label
                setattr(self, name, t)
                continue
            a = np.full(n, np.nan) if v is None else np.asarray(v, dtype=float)
            if a.shape != (n,):
                raise ValueError(f"Misaligned {name}: {a.shape} for {n} sources")
            setattr(self, name, np.where(np.isfinite(a), a, np.nan))


COLUMNS = tuple(f.name for f in fields(CatalogData) if f.type is np.ndarray)
MAL = "[0,1]_{MAL}"
ALIASES = {
    "z": ["redshift", "z_best", "z_{MAL}", "lp_zPDF", "ez_z_phot"],
    "log_mstar": ["logMstar", "log(M*)" + MAL, "lp_mass_med", "ez_mass", "Mstar"],
    "log_sfr": ["logSFR", "lp_SFR_med", "ez_sfr", "SFR"],
    "log_sfr_inst": ["log(SFH(0)/[M_{sun}/yr])" + MAL],
    "log_sfr_100myr": ["log(SFR_100Myr/[M_{sun}/yr])" + MAL],
    "log_age_yr": ["log(age/yr)" + MAL],
    "log_tau_yr": ["log(tau/yr)" + MAL],
    "av": ["A_V", "lp_Av", "Av_{2dal8}" + MAL],
    "log_z_solar": ["log(Z/Zsun)" + MAL, "logZ", "log_Z"],
    "re_arcsec": ["shape_r"],
    "tractor_type": ["type"],
    "sersic_n": ["sersic"],
    "morph_axis_ratio": ["axis_ratio", "baratio"],
    "ew0_ha": ["halpha_ew"],
    "ew0_ha_nii": ["halpha_nii_ew"],
    "f_ha": ["halpha_flux"],
    "f_ha_nii": ["halpha_nii_flux"],
    "f_hb": ["hbeta_flux"],
    "f_nii6584": ["nii_6584_flux", "nii_6583_flux"],
    "f_nii6548": ["nii_6548_flux"],
    "f_oiii5007": ["oiii_5007_flux"],
    "f_oiii4959": ["oiii_4959_flux"],
    "f_oii3726": ["oii_3726_flux"],
    "f_oii3729": ["oii_3729_flux"],
    "f_oii3727": ["oii_3727_flux"],
    "f_sii6717": ["sii_6716_flux", "sii_6717_flux"],
    "f_sii6731": ["sii_6731_flux"],
}


def log10(v):
    a = np.asarray(v, float)
    return np.log10(a, out=np.full_like(a, np.nan), where=a > 0)


def prefer(a, b):
    return np.where(np.isfinite(a), a, b)


def available(a):
    return np.isfinite(a).any()


def _wanted(mapping):
    names = (
        set(COLUMNS)
        | {"id", "targetid", "apercorr", "tauv", "log_sfr_10myr", "logsfr10myr"}
        | set(mapping.values())
    )
    for choices in ALIASES.values():
        names.update(choices)
    return {s.lower() for s in names}


def _table(table, limit, wanted):
    """Project scalar columns before reading large tables. Preserve ID precision."""
    if isinstance(table, h5py.Group):
        names = [k for k, v in table.items() if isinstance(v, h5py.Dataset) and v.ndim == 1]
        n = next((len(table[k]) for k in names if k.lower() in wanted), 0)
        data = {}
        for k in names:
            if k.lower() in wanted:
                if len(table[k]) != n:
                    raise ValueError(f"Misaligned column {k}")
                data[k.lower()] = table[k][:limit]
    else:
        if not table.dtype.names:
            raise ValueError("Expected a named table or group of scalar columns")
        names = [k for k in table.dtype.names if k.lower() in wanted]
        n = len(table)
        if isinstance(table, h5py.Dataset) and names:
            table = table.fields(names)[:limit]
        else:
            table = table[:limit]
        data = {k.lower(): table[k] for k in names}
    return n, data


def _matrix(ds, limit, names=None):
    if names is None:
        names = ds.attrs.get("columns", ds.attrs.get("name"))
    if names is None or len(names) != ds.shape[1]:
        raise ValueError(f"Missing or inconsistent column names for {ds.name}")
    a = ds[:limit]
    return len(ds), {k.strip().lower(): a[:, i] for i, k in enumerate(np.asarray(names).astype(str))}


def _merge(tables, limit, wanted):
    data = {}
    total = None
    for table in tables:
        n, cols = _table(table, limit, wanted)
        if not cols:
            continue
        if total is not None and total != n:
            raise ValueError("Different catalog table lengths")
        total = n
        for key in ("id", "targetid"):
            if key in data and key in cols and not np.array_equal(data[key], cols[key]):
                raise ValueError(f"Misaligned {key} across catalog tables")
        data.update(cols)
    if not data or not total:
        raise ValueError("Empty or unrecognized catalog. Supply --column-map.")
    return total, data


def _area(headers):
    for header in headers:
        for k in header:
            if k.lower() in ("area_deg2", "omega_deg2"):
                return float(header[k])
    return None


def _hdf_tables(h, groups, wanted):
    """Distinguish ancillary metadata from row-aligned DESI tables."""
    if "fastspec" in groups:
        return [groups[k] for k in ("metadata", "specphot", "fastspec") if k in groups]
    for key in ("catalog", "table"):
        if key in groups:
            return [groups[key]]
    if any(
        k in wanted - {"id", "targetid"} and isinstance(ds, h5py.Dataset) and ds.ndim == 1
        for k, ds in groups.items()
    ):
        return [h]
    candidates = []
    for group in groups.values():
        names = group.keys() if isinstance(group, h5py.Group) else group.dtype.names or ()
        if any(k.lower() in wanted - {"id", "targetid"} for k in names):
            candidates.append(group)
    if len(candidates) != 1:
        raise ValueError("Expected one identifiable HDF5 source table")
    return candidates


def _normalize(raw, fmt, n, mapping, apercorr):
    columns = {}
    used = {}
    for key in COLUMNS:
        names = [mapping[key]] if key in mapping else [key, *ALIASES.get(key, ())]
        if key == "log_sfr" and key not in mapping:
            names = ["log_sfr_10myr", "logSFR10Myr", *names]
        col = next((x.lower() for x in names if x.lower() in raw), None)
        if col is None:
            if key in mapping:
                raise ValueError(f"Missing mapped column {mapping[key]}")
            continue
        v = raw[col]
        if col in ("mstar", "sfr", "ez_mass", "ez_sfr"):
            v = log10(v)
        if fmt == "fastspecfit" and key.startswith("f_") and col.endswith("_flux"):
            v = np.asarray(v, float) * 1e-17
        columns[key] = v
        used[key] = col
    columns.setdefault("z", np.full(n, np.nan))
    d = CatalogData(**columns)
    d.metadata.update(format=fmt, columns=used, apercorr_applied=False, apercorr_rows=0)
    if fmt == "fastspecfit" and apercorr and "apercorr" in raw:
        corr = np.asarray(raw["apercorr"], float)
        ok = np.isfinite(corr) & (corr > 0)
        for k in columns:
            if k.startswith("f_"):
                getattr(d, k)[ok] *= corr[ok]
        d.metadata.update(apercorr_applied=bool(ok.any()), apercorr_rows=int(ok.sum()))
    return d


def _derive(d):
    """Prefer measured totals and MAL ratios. Do not treat missing lines as zero."""
    d.f_oii3727 = prefer(d.f_oii3727, d.f_oii3726 + d.f_oii3729)
    d.f_sii_doublet = prefer(d.f_sii_doublet, d.f_sii6717 + d.f_sii6731)
    d.f_oiii_doublet = prefer(d.f_oiii_doublet, d.f_oiii5007 + d.f_oiii4959)
    d.f_ha_nii = prefer(d.f_ha_nii, d.f_ha + d.f_nii6584 + prefer(d.f_nii6548, d.f_nii6584 / 3))
    # Use the same deblending convention for MAL and mapped ratio overrides.
    # No ratio means no estimate of pure Ha. Direct measurements win.
    fraction_ha = expit(-np.log(10) * d.log_nii_ha - np.log(4 / 3))
    inferred = ~np.isfinite(d.f_ha) & np.isfinite(d.f_ha_nii) & np.isfinite(fraction_ha)
    if inferred.any():
        d.metadata["ha_deblended_rows"] = int(inferred.sum())
        d.f_ha = prefer(d.f_ha, d.f_ha_nii * fraction_ha)
        nii = np.where(inferred, (d.f_ha_nii - d.f_ha) * 0.75, np.nan)
        d.f_nii6584 = prefer(d.f_nii6584, nii)
    d.ew0_ha = prefer(d.ew0_ha, d.ew0_ha_nii * fraction_ha)
    for key, num, den in [
        ("log_nii_ha", d.f_nii6584, d.f_ha),
        ("log_sii_ha", d.f_sii_doublet, d.f_ha),
        ("log_oiii_hb", d.f_oiii5007, d.f_hb),
    ]:
        setattr(d, key, prefer(getattr(d, key), log10(num) - log10(den)))
    e = np.hypot(d.shape_e1, d.shape_e2)
    d.morph_axis_ratio = prefer(d.morph_axis_ratio, np.where(e < 1, (1 - e) / (1 + e), np.nan))
    d.log_sfr = prefer(d.log_sfr, d.log_sfr_inst)


WINDOWS = {
    "f_ha_nii": ((6480, 6650), (6360, 6450), (6660, 6700)),
    "f_sii_doublet": ((6685, 6775), (6640, 6680), (6780, 6840)),
    "f_oiii_doublet": ((4920, 5055), (4760, 4820), (5065, 5140)),
    "f_hb": ((4815, 4910), (4720, 4800), (5065, 5140)),
    "f_oii3727": ((3675, 3780), (3580, 3660), (3795, 3870)),
}


def _resolution(w):
    if w.ndim != 1 or len(w) < 2 or not np.all(np.isfinite(w) & (w > 0)) or np.any(np.diff(w) <= 0):
        raise ValueError("Expected positive, strictly increasing rest wavelengths")
    v = w[(w >= 3000) & (w <= 9500)]
    return np.median(v[:-1] / np.diff(v)) if len(v) > 1 else np.nan


def _sed_quality(d, flux, basis=None):
    """Apply cess.io.input_quality's fnu contract to every wavelength in bounded blocks."""
    n = len(d.z)
    bad = np.zeros(n, dtype=bool)
    if basis is not None:
        basis = np.asarray(basis, float)
    width = flux.shape[1] if basis is None else basis.shape[1]
    block = max(1, 2**21 // width)
    for start in range(0, n, block):
        rows = slice(start, min(start + block, n))
        values = np.asarray(flux[rows], float)
        if basis is not None:
            # Coefficients may be negative. Only the reconstructed SED is constrained.
            with np.errstate(over="ignore", invalid="ignore"):
                values = values @ basis
        bad[rows] = ~((values >= 0) & (values <= 1e100)).all(axis=1)
    d.metadata.update(corrupted_sed_rows=int(bad.sum()),
                      corrupted_sed_indices=np.flatnonzero(bad)[:20].tolist())
    return bad


def _mask_lines(d, bad):
    # Mask components too, so subsequent calls to _derive cannot rebuild masked totals.
    for key in COLUMNS:
        if key.startswith(("f_", "ew0_")):
            getattr(d, key)[bad] = np.nan


def measure_lines(d, w, spec):
    """Integrate observed f_lambda in observed Å. Factor (1+z)^-2 out
    of each row and restore one power for dλ_obs. Work only on line slices.
    """
    d.spectral_r_median = _resolution(w)
    bad = _sed_quality(d, spec)
    _mask_lines(d, bad)
    stretch = np.where(d.z > -1, 1 + d.z, np.nan)
    for key, windows in WINDOWS.items():
        parts = []
        for lo, hi in windows:
            start, end = np.searchsorted(w, [lo - 1e-8, hi + 1e-8])
            x = w[start:end]
            if len(x) == 0:
                break
            samples = np.asarray(spec[: len(d.z), start:end], float)
            y = np.where(bad[:, None], np.nan, samples) * (1e-29 * C_AA_S / x ** 2)
            parts.append((x, y))
        if len(parts) < 3 or len(parts[0][0]) < 2:
            continue
        (x, y), (xb, b), (xr, r) = parts
        base = b.mean(axis=1)
        slope = (r.mean(axis=1) - base) / (xr.mean() - xb.mean())
        y -= base[:, None] + slope[:, None] * (x - xb.mean())
        flux = trapezoid(y, x=x, axis=1) / stretch
        setattr(d, key, flux)
        if key == "f_ha_nii":
            continuum = base + slope * (HA - xb.mean())
            d.ew0_ha_nii = flux * stretch / np.where(continuum > 0, continuum, np.nan)


def sfr10(inst, age, tau):
    """Log mean SFR over min(age,10 Myr) for declining sfh200.
    Evaluate log(expm1(x)/x) asymptotically for x>50.
    """
    result = inst.copy()
    good = np.isfinite(inst) & np.isfinite(age) & np.isfinite(tau) & (tau > -50) & (age > -50)
    x = 10.0 ** (np.minimum(age[good], 7.0) - tau[good])
    correction = np.zeros_like(x)
    mid = (x > 1e-10) & (x <= 50)
    correction[mid] = np.log10(np.expm1(x[mid]) / x[mid])
    large = x > 50
    correction[large] = x[large] / np.log(10) - np.log10(x[large])
    result[good] += correction
    return result


def _seed(d, h, raw):
    best = h["best_fit"]
    keys = [k for k in best if k.startswith("spec_")]
    if len(keys) != 1 or best[keys[0]].shape != (len(h["parameters"]), len(best["wavelength_rest"])):
        raise ValueError("Expected exactly one aligned best_fit/spec_* matrix")
    if best["z"].shape != (len(h["parameters"]),):
        raise ValueError("Misaligned best_fit/z")
    d.z = best["z"][: len(d.z)].astype(float)
    d.metadata["columns"]["z"] = "best_fit/z"
    measure_lines(d, best["wavelength_rest"][:].astype(float) * 1e4, best[keys[0]])

    def mal(line):
        v = raw.get(("log(" + line + ")" + MAL).lower(), np.full(len(d.z), np.nan))
        return np.where(np.isfinite(v) & (v > -50), v, np.nan)

    ha, nii, hb, o3, o3b, s1, s2, o2a, o2b = map(
        mal,
        (
            "H1_6562.81",
            "N2_6583.45",
            "H1_4861.33",
            "O3_5006.84",
            "O3_4958.91",
            "S2_6716.44",
            "S2_6730.82",
            "O2_3726.03",
            "O2_3728.81",
        ),
    )
    d.log_nii_ha = nii - ha
    d.log_oiii_hb = o3 - hb
    ln10 = np.log(10)
    with np.errstate(invalid="ignore"):
        d.log_sii_ha = np.logaddexp(s1 * ln10, s2 * ln10) / ln10 - ha
    d.f_oiii5007 = d.f_oiii_doublet * prefer(expit(ln10 * (o3 - o3b)), 0.75)
    for total, a, b, k1, k2 in [
        (d.f_sii_doublet, s1, s2, "f_sii6717", "f_sii6731"),
        (d.f_oii3727, o2a, o2b, "f_oii3726", "f_oii3729"),
    ]:
        first = total * expit(ln10 * (a - b))
        setattr(d, k1, first)
        setattr(d, k2, total - first)
    for key in (
        "log_sfr_inst",
        "log_sfr_100myr",
        "log_z_solar",
        "log_age_yr",
        "log_tau_yr",
        "log_mstar",
    ):
        a = getattr(d, key)
        a[a <= -50] = np.nan
    if "sfh200" in (keys[0] + Path(h.filename).name).lower():
        d.log_sfr = sfr10(d.log_sfr_inst, d.log_age_yr, d.log_tau_yr)
        d.metadata["sfr_window"] = "sfh200 mean over min(age,10 Myr), instantaneous fallback"
    d.metadata.update(
        spectrum=keys[0], ratios="MAL if valid, observed flux ratio otherwise", rest_windows_aa=WINDOWS
    )


LINES = {
    "f_oii3727": (3726.03, 3727.42, 3728.81),
    "f_hb": (4861.33, 4861.35),
    "f_oiii4959": (4958.91,),
    "f_oiii5007": (5006.84,),
    "f_nii6548": (6548.05,),
    "f_nii6584": (6583.45, 6584.0),
    "f_ha": (HA, 6562.82),
    "f_sii6717": (6716.44,),
    "f_sii6731": (6730.82,),
    "f_sii_doublet": (6723.60,),
}


def _modern(d, sed, total):
    n = len(d.z)
    if "emission_lines" in sed:
        t = sed["emission_lines"]
        rows, wave, flux = (np.asarray(t[k][:]) for k in ("source_row", "wave_rest_aa", "flux_cgs"))
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or np.any((rows < 0) | (rows >= total))
            or rows.shape != wave.shape
            or rows.shape != flux.shape
        ):
            raise ValueError("Invalid emission line source_row or column alignment")
        # Nearest center avoids double counting in overlapping ±4 Å windows.
        best = np.full(len(rows), np.inf)
        index = np.full(len(rows), -1)
        for i, centers in enumerate(LINES.values()):
            for center in centers:
                distance = np.abs(wave - center)
                take = distance < best
                best[take] = distance[take]
                index[take] = i
        for i, key in enumerate(LINES):
            take = (index == i) & (best <= 4) & (rows < n)
            r = rows[take].astype(int)
            values = np.bincount(r, weights=flux[take], minlength=n)
            setattr(d, key, np.where(np.bincount(r, minlength=n) > 0, values, getattr(d, key)))
    compact = "continuum_coeffs" in sed
    if not compact and "fnu_ujy" not in sed:
        d.metadata.update(corrupted_sed_rows=0, corrupted_sed_indices=[])
        return
    wk = (
        "continuum_wavelength_rest_aa"
        if compact
        else ("wavelength_rest_aa" if "wavelength_rest_aa" in sed else "wavelength_rest_um")
    )
    w = sed[wk][:].astype(float) * (1e4 if wk.endswith("_um") else 1.0)
    d.spectral_r_median = _resolution(w)
    flux = sed["continuum_coeffs" if compact else "fnu_ujy"]
    basis = sed["continuum_basis"] if compact else flux
    if len(flux) != total or basis.shape[1] != len(w) or (compact and len(basis) != flux.shape[1]):
        raise ValueError("Misaligned continuum dimensions")
    bad = _sed_quality(d, flux, basis if compact else None)
    _mask_lines(d, bad)
    _derive(d)
    if w[0] <= HA <= w[-1]:
        i = max(1, np.searchsorted(w, HA))
        f = (HA - w[i - 1]) / (w[i] - w[i - 1])
        if compact:
            pair = flux[:n][~bad].astype(float) @ basis[:, i - 1 : i + 1].astype(float)
        else:
            pair = basis[:n, i - 1 : i + 1][~bad]
        continuum = pair @ np.array([1 - f, f])
        denom = np.full(n, np.nan)
        denom[~bad] = continuum * 1e-29 * C_AA_S / HA ** 2
        factor = np.where(d.z > -1, 1 + d.z, np.nan) / np.where(denom > 0, denom, np.nan)
        d.ew0_ha = prefer(d.ew0_ha, d.f_ha * factor)
        d.ew0_ha_nii = prefer(d.ew0_ha_nii, d.f_ha_nii * factor)


def _product(d, path, ids, total):
    n = len(d.z)
    with h5py.File(path, "r") as h:
        key = next(
            (k for k in ("catalog/parameters_desi", "parameters_desi", "parameters") if k in h), None
        )
        if not key:
            raise ValueError("No CESS parameter table")
        ds = h[key]
        if isinstance(ds, h5py.Dataset) and ds.ndim == 2:
            count, p = _matrix(ds, n, h.get("parameters_name"))
        else:
            count, p = _table(
                ds,
                n,
                {
                    "re",
                    "baratio",
                    "kinematic_axis_ratio",
                    "kinematic_inclination_deg",
                    "id",
                    "targetid",
                },
            )
        if count != total:
            raise ValueError("CESS product row count mismatch")
        pid = next(
            (h[k][:n] for k in ("catalog/ID", "ID", "catalog/TARGETID") if k in h),
            p.get("id", p.get("targetid")),
        )
        checked = ids is not None and pid is not None
        if checked and not np.array_equal(np.asarray(ids).astype(str), np.asarray(pid).astype(str)):
            raise ValueError("CESS product ID mismatch")
        d.metadata.update(cess_product=str(path), product_alignment="ID" if checked else "row order")
        if "re" not in p:
            raise ValueError("Missing product Re")
        d.re_pixel = np.asarray(p["re"], float)
        for key in ("kinematic_axis_ratio", "kinematic_inclination_deg"):
            if key in p:
                setattr(d, key, np.asarray(p[key], float))
        if "baratio" in p:
            d.metadata["product_baratio"] = stats(p["baratio"])
            # The legacy product has projected morphology only. Its
            # baratio cannot establish an independent kinematic inclination.
            d.metadata["product_baratio_by_type"] = {
                kind: stats(p["baratio"][d.tractor_type == kind]) for kind in TYPES.values()
            }


def _fastspec_scale(d, H0):
    """Convert h^-2 quantities once, even when revalidating at another H0."""
    h = d.metadata["fastspec_h"]
    if not np.isfinite([h, H0]).all() or min(h, H0) <= 0:
        raise ValueError("Expected positive FastSpecFit h and H0")
    shift = 2.0 * np.log10(100.0 * h / H0)
    delta = shift - d.metadata.get("fastspec_shift_dex", 0.0)
    d.log_mstar += delta
    d.log_sfr += delta
    d.metadata.update(fastspec_shift_dex=float(shift), fastspec_target_H0=H0)


def _fastspec_dust(d, raw, source):
    if source not in ("sed", "balmer"):
        raise ValueError("Invalid dust source")
    if "av" not in d.metadata["columns"] and "tauv" in raw:
        d.av = 1.0857362047581294 * np.asarray(raw["tauv"], float)
        d.metadata["columns"]["av"] = "tauv"
    balmer = np.clip(
        (log10(d.f_ha) - log10(d.f_hb) - np.log10(2.86)) * (2.5 * 4.05 / (4.598 - 3.326)),
        0, 5,
    )
    take = np.ones(len(d.z), bool) if source == "balmer" else ~np.isfinite(d.av)
    d.av = np.where(take, balmer, d.av)
    d.metadata.update(dust_source=source, balmer_av_rows=int((take & np.isfinite(balmer)).sum()))


def load_catalog(
    path,
    format="auto",
    *,
    area_deg2=None,
    max_rows=None,
    column_map=None,
    apply_apercorr=False,
    cess_product=None,
    H0=None,
    fastspec_h=None,
    dust_source="sed",
):
    """Read catalogs. Bare FastSpecFit reads retain native h until validation."""
    if format not in FORMATS or (max_rows is not None and max_rows < 1):
        raise ValueError("Invalid format or row limit")
    mapping = column_map or {}
    if isinstance(mapping, (str, Path)):
        mapping = json.loads(Path(mapping).read_text())
    if (
        not isinstance(mapping, dict)
        or set(mapping) - set(COLUMNS)
        or not all(isinstance(x, str) for x in mapping.values())
    ):
        raise ValueError("Expected canonical column to input column JSON mapping")
    wanted = _wanted(mapping)
    fmt = format
    explicit_area = area_deg2 is not None
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as h:
            if fmt == "auto":
                if "best_fit/wavelength_rest" in h and "parameters" in h:
                    fmt = "seedcat2"
                elif "sed" in h:
                    fmt = "modern_hdf5"
            groups = {k.lower(): h[k] for k in h}
            if "fastspec" in groups and fmt == "auto":
                fmt = "fastspecfit"
            if fmt == "seedcat2" or (
                "parameters" in h
                and "catalog" not in h
                and isinstance(h["parameters"], h5py.Dataset)
                and h["parameters"].ndim == 2
            ):
                total, raw = _matrix(h["parameters"], max_rows, h.get("parameters_name"))
                tables = [h["parameters"]]
            else:
                tables = _hdf_tables(h, groups, wanted)
                total, raw = _merge(tables, max_rows, wanted)
            if area_deg2 is None:
                area_deg2 = _area(
                    [h.attrs, *[t.attrs for t in tables], groups.get("metadata", h).attrs]
                )
            n = min(max_rows or total, total)
            for id_name in ("ID", "TARGETID"):
                if id_name in h:
                    if len(h[id_name]) != total:
                        raise ValueError("Misaligned source identifiers")
                    raw[id_name.lower()] = h[id_name][:n]
            if fmt in ("seedcat2", "modern_hdf5"):
                d = _normalize(raw, fmt, n, mapping, False)
                if fmt == "seedcat2":
                    _seed(d, h, raw)
                else:
                    _modern(d, h["sed"], total)
    else:
        if fmt in ("seedcat2", "modern_hdf5"):
            raise ValueError(f"{fmt} requires HDF5")
        with fits.open(path, memmap=True) as hdus:
            tables = [t for t in hdus if isinstance(t, (fits.BinTableHDU, fits.TableHDU))]
            if not tables:
                raise ValueError("Missing FITS table")
            chosen = [
                t
                for name in ("METADATA", "SPECPHOT", "FASTSPEC")
                for t in tables
                if t.name.upper() == name
            ]
            if fmt == "auto" and any(t.name.upper() == "FASTSPEC" for t in chosen):
                fmt = "fastspecfit"
            total, raw = _merge([t.data for t in chosen or tables[:1]], max_rows, wanted)
            if area_deg2 is None:
                area_deg2 = _area([t.header for t in hdus])
    if fmt == "auto":
        if any(k.startswith(("lp_", "ez_")) for k in raw):
            fmt = "cosmos2020"
        elif "halpha_flux" in raw and any(
            k in raw for k in ("apercorr", "nii_6584_flux", "oiii_5007_flux", "logmstar")
        ):
            fmt = "fastspecfit"
        else:
            fmt = "generic_fits"
    if fmt not in ("seedcat2", "modern_hdf5"):
        d = _normalize(raw, fmt, min(max_rows or total, total), mapping, apply_apercorr)
    if area_deg2 is not None and not (0 < area_deg2 <= 41253):
        raise ValueError("Invalid area_deg2")
    d.metadata.update(
        path=str(path), area_deg2=area_deg2, total_rows=total, n=len(d.z), truncated=len(d.z) < total
    )
    d.metadata.update(
        area_source="CLI" if explicit_area else "metadata" if area_deg2 else "missing",
        apercorr_requested=apply_apercorr,
    )
    if len(d.z) < total and not explicit_area and area_deg2 is not None:
        d.metadata.update(
            parent_area_deg2=area_deg2, area_deg2=None, area_source="row prefix has no known area"
        )
    _derive(d)
    if fmt == "fastspecfit":
        d.metadata["fastspec_h"] = 1.0 if fastspec_h is None else fastspec_h
        if H0 is not None or fastspec_h is not None:
            _fastspec_scale(d, 70.0 if H0 is None else H0)
        _fastspec_dust(d, raw, dust_source)
    if cess_product:
        _product(d, cess_product, raw.get("id", raw.get("targetid")), total)
    return d


def _std(a):
    if not len(a):
        return np.nan
    scale = np.max(np.abs(a))
    return np.std(a / scale) * scale if scale else 0.0


def stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    q = np.percentile(a, [16, 25, 50, 75, 84, 95]) if len(a) else np.full(6, np.nan)
    return dict(n=len(a), median=q[2], p16=q[0], p84=q[4], p95=q[5], iqr=q[3] - q[1], scatter=_std(a))


def fraction(mask):
    return np.mean(mask) if len(mask) else np.nan


def bins(x, y, edges):
    return [dict(lo=lo, hi=hi, **stats(y[(x >= lo) & (x < hi)])) for lo, hi in zip(edges, edges[1:])]


def sf_mask(d):
    sf = np.ones(len(d.z), bool)
    for a, threshold in [(d.z, 0.005), (d.f_ha, 0), (d.log_sfr, -4), (d.ew0_ha, 3)]:
        if available(a):
            sf &= np.isfinite(a) & (a > threshold)
    return sf


def clipping(residuals):
    r = residuals[np.isfinite(residuals)]
    edge = fraction((r <= r.min() + 0.005) | (r >= r.max() - 0.005)) if len(r) else np.nan
    iqr = stats(r)["iqr"]
    return dict(
        n=len(r), boundary_fraction=edge, iqr=iqr, detected=len(r) >= 50 and (edge > 0.05 or iqr < 0.02)
    )


def gate1(d, log_ha, ref):
    """Kennicutt & Evans (2012, ARA&A 50, 531), Calzetti et al.
    (2000, ApJ 533, 682). Regress observed log L/SFR before correcting dust.
    """
    obs = log_ha - d.log_sfr
    balmer_only = d.metadata.get("dust_source") == "balmer"
    dust = ATT * d.av if available(d.av) or balmer_only else np.zeros(len(d.z))
    ratio = obs + dust
    sf = sf_mask(d) & np.isfinite(ratio) & np.isfinite(d.log_sfr)
    solar = sf & (np.abs(d.log_z_solar) <= 0.15)
    proxy = solar.sum() < 20
    if proxy:
        solar = sf & (d.log_mstar >= 9.8) & (d.log_mstar <= 10.6)
    r = ratio - ref
    all_sf = stats(r[sf])
    sun = stats(r[solar])
    hard = clipping(r[sf])
    slope = np.nan
    if sf.sum() > 1 and np.ptp(d.av[sf]) > 0:
        slope = np.polyfit(d.av[sf], obs[sf], 1)[0]
    failures = [
        key
        for key, bad in (
            ("solar_offset", abs(sun["median"]) > 0.15),
            ("all_offset", abs(all_sf["median"]) > 0.25),
            ("hard_clipping", hard["detected"]),
        )
        if bad
    ]
    strata = {
        key: bins(getattr(d, key)[sf], r[sf], edges)
        for key, edges in [
            ("log_z_solar", [-2.5, -1.5, -1, -0.5, 0, 0.5]),
            ("av", [0, 0.5, 1, 2, 3]),
            ("log_age_yr", [6, 7.5, 8.5, 9.5, 10.2]),
        ]
    }
    return dict(
        status="FAIL" if failures else "PASS" if sf.any() else "SKIPPED",
        failures=failures,
        stratum_type="mass_proxy" if proxy else "solar_metallicity",
        solar=sun,
        all_sf=all_sf,
        median_offset_solar_dex=sun["median"],
        median_offset_all_dex=all_sf["median"],
        median_offset_bc03_dex=all_sf["median"] + ref - 41.33,
        instantaneous=stats((log_ha + dust - d.log_sfr_inst - ref)[sf]),
        sfr_100myr=stats((log_ha + dust - d.log_sfr_100myr - ref)[sf]),
        sfr_windows={
            k: stats(getattr(d, k)[sf]) for k in ("log_sfr", "log_sfr_inst", "log_sfr_100myr")
        },
        dust="Calzetti" if available(d.av) else (
            "Balmer decrement unavailable" if balmer_only else "Av unavailable, observed only"
        ),
        observed_slope_dex_per_mag=slope,
        expected_slope=-ATT,
        hard_clipping=hard["detected"],
        clipping=hard,
        strata=strata,
    )


COEFF = {
    "N2": [-0.489, 1.513, -2.554, -5.293, -2.867],
    "R3": [-0.277, -3.549, -3.593, -0.981],
    "S2": [-0.442, -0.360, -6.271, -8.339, -3.559],
}


def curti_mzr(m):
    """Curti et al. (2020, MNRAS 491, 944), Eq. 2, Table 5."""
    t = -1.2 * (np.asarray(m) - 10.02) * np.log(10)
    return 8.793 - 0.28 / 1.2 * (np.maximum(t, 0) + np.log1p(np.exp(-np.abs(t)))) / np.log(10)


def curti(m, line="N2"):
    """Curti et al. (2017, MNRAS 465, 1384; 2020 Table 2)."""
    return np.polynomial.polynomial.polyval(curti_mzr(m) - 8.69, COEFF[line])


def bpt_line(x, curve):
    """Kauffmann et al. (2003, MNRAS 346, 1055) and Kewley et al.
    (2001, ApJ 556, 121). Right of each asymptote is outside its SF domain.
    """
    a, b, c = {"K03": (0.61, 0.05, 1.30), "K01": (0.61, 0.47, 1.19), "S2": (0.72, 0.32, 1.30)}[curve]
    return np.divide(a, x - b, where=x < b, out=np.full_like(x, -np.inf, dtype=float)) + c


def gate2(d):
    m, n, s, o = d.log_mstar, d.log_nii_ha, d.log_sii_ha, d.log_oiii_hb
    sf = sf_mask(d)
    ms = sf & (m >= 9.5) & (m <= 10.8)
    massive = sf & (m >= 9.5)
    dn = n - curti(m)
    ds = s - curti(m, "S2")
    a, b = stats(dn[ms]), stats(ds[ms])
    low = massive & np.isfinite(n)
    metal = massive & np.isfinite(d.log_z_solar)
    tail = fraction(n[low] < -1.5)
    valid = sf & np.isfinite(n) & np.isfinite(o)
    x, y = n[valid], o[valid]
    agn = y >= bpt_line(x, "K01")
    pure = (y < bpt_line(x, "K03")) & ~agn
    sv = sf & np.isfinite(s) & np.isfinite(o)
    bpt = dict(
        n=len(x),
        sf=fraction(pure),
        composite=fraction(~(pure | agn)),
        agn=fraction(agn),
        low_n2=fraction(x < -1.5),
        s2_n=sv.sum(),
        s2_agn=fraction(o[sv] >= bpt_line(s[sv], "S2")),
    )
    failures = [
        key
        for key, bad in (
            ("delta_N2", abs(a["median"]) > 0.25),
            ("low_N2", tail > 0.10),
            ("delta_S2", abs(b["median"]) > 0.30),
        )
        if bad
    ]
    edges = np.arange(8.5, 12, 0.5)
    return dict(
        status="FAIL" if failures else "PASS" if low.any() else "SKIPPED",
        failures=failures,
        median_delta_N2_ms=a["median"],
        iqr_delta_N2_ms=a["iqr"],
        median_delta_S2_ms=b["median"],
        delta_N2_ms=a,
        delta_S2_ms=b,
        median_nii_ha_ms=stats(10.0 ** n[ms])["median"],
        frac_extreme_low_n2_ms=tail,
        n_massive_n2=low.sum(),
        frac_extreme_low_z_ms=fraction(d.log_z_solar[metal] < -1.5),
        n_massive_z=metal.sum(),
        bpt=bpt,
        mass_bins={
            k: bins(m[sf], v[sf], edges)
            for k, v in [("N2", n), ("S2", s), ("R3", o), ("delta_N2", dn), ("delta_S2", ds)]
        },
    )


# z, log phi* (or log C), log L* in erg/s, alpha, optional Saunders sigma.
# Hayashi et al. (2020, PASJ 72, 86, Table 6), Gunawardhana et al.
# (2013, MNRAS 433, 2764, Table 2), Sobral et al. (2013, MNRAS 428, 1128).
LF = {
    "Ha_z0246": (0.246, -2.75, 41.27, -1.22),
    "Ha_z0404": (0.404, -2.65, 41.47, -1.00),
    "OIII_z0432": (0.432, -3.62, 42.04, -1.80),
    "OIII_z0633": (0.633, -3.02, 41.70, -1.34),
    "OIII_z0840": (0.840, -3.33, 42.15, -1.65),
    "OII_z0411": (0.411, -3.17, 41.58, -1.44),
    "OII_z0923": (0.923, -2.79, 41.66, -1.11),
    "OII_z1193": (1.193, -2.72, 41.84, -1.30),
    "OII_z1471": (1.471, -2.79, 42.08, -1.40),
    "GAMA_005": (0.05, -1.77, 40.0, -1.16, 0.84),
    "GAMA_0125": (0.125, -2.67, 41.55, -1.35, 0.47),
    "GAMA_0205": (0.205, -2.75, 41.53, -1.35, 0.55),
    "GAMA_0295": (0.295, -1.82, 40.47, -1.35, 0.81),
    "Sobral_040": (0.40, -3.12, 41.95 - 0.40, -1.75),
    "Sobral_084": (0.84, -2.47, 42.25 - 0.40, -1.56),
}
COMPARAT = {
    "OII": (41.10, 2.33, -2.40, -0.73, -1.46),
    "Hb": (40.88, 2.19, -3.34, 2.70, -1.51),
    "OIII": (41.42, 3.91, -3.41, -0.76, -1.83),
}
SLICES = {
    "Ha_z0246": ("Ha", 0.15, 0.35),
    "Ha_z0404": ("Ha", 0.35, 0.50),
    "GAMA_0205": ("Ha", 0.17, 0.24),
    "GAMA_0295": ("Ha", 0.24, 0.35),
    "OIII_z0432": ("OIII", 0.35, 0.53),
    "OIII_z0633": ("OIII", 0.55, 0.72),
    "OIII_z0840": ("OIII", 0.72, 0.92),
    "OII_z0411": ("OII", 0.25, 0.55),
    "OII_z0923": ("OII", 0.80, 1.05),
    "OII_z1193": ("OII", 1.05, 1.35),
}
BRIGHT = {"Ha": 41.5, "OIII": 41.8, "OII": 41.7}
THRESHOLDS = np.array([5e-16, 1e-15, 3e-15, 1e-14, 3e-14])
SR = (np.pi / 180) ** 2
SEGMENTS = {
    "Ha": [(0.02, 0.35, "Ha_z0246"), (0.35, 0.48, "Ha_z0404")],
    "OIII": [(0.35, 0.54, "OIII_z0432"), (0.54, 0.72, "OIII_z0633"), (0.72, 0.92, "OIII_z0840")],
}


@lru_cache(maxsize=12)
def cosmology(H0=70.0, Om0=0.3):
    return FlatLambdaCDM(H0=H0, Om0=Om0)


def lf_parameters(key, cosmo, z=None):
    """Convert flux and dN/dz/dΩ preserving LF parameters. Comparat et al.
    (2016, MNRAS 461, 1076, Table 7) evolves in its native cosmology.
    """
    if key in COMPARAT:
        l, bl, p, bp, alpha = COMPARAT[key]
        ls = l + bl * np.log10(1 + z)
        lp = p + bp * np.log10(1 + z)
        sigma = None
        native = cosmology(67.7, 0.307)
    else:
        z, lp, ls, alpha, *extra = LF[key]
        sigma = extra[0] if extra else None
        native = cosmology()
    dl = (cosmo.luminosity_distance(z) / native.luminosity_distance(z)).value
    dv = (native.differential_comoving_volume(z) / cosmo.differential_comoving_volume(z)).value
    return dict(log_phi=lp + np.log10(dv), log_ls=ls + 2 * np.log10(dl), alpha=alpha, sigma=sigma)


def log_phi_per_dex(log_l, log_phi, log_ls, alpha, sigma=None):
    """Schechter or Saunders density per dex, Mpc^-3 dex^-1."""
    t = np.asarray(log_l) - log_ls
    with np.errstate(over="ignore", under="ignore"):
        cutoff = (
            10.0 ** t
            if sigma is None
            else 0.5 * (np.logaddexp(0, t * np.log(10)) / np.log(10) / sigma) ** 2
        )
        return np.log10(np.log(10)) + log_phi + (alpha + 1) * t - cutoff / np.log(10)


def phi(log_l, **params):
    return 10.0 ** log_phi_per_dex(log_l, **params)


def log_area(cosmo, z):
    return np.log10(4 * np.pi) + 2 * log10(cosmo.luminosity_distance(z).to_value("cm"))


def empirical_density(line, cosmo):
    """Per deg² above each threshold. Piecewise constant Hayashi LF,
    extended to z=0.02 for Ha. Integrate dz dlogL by Gaussian quadrature.
    """
    u, weights = np.polynomial.legendre.leggauss(48)
    result = np.zeros_like(THRESHOLDS)
    for lo, hi, key in SEGMENTS[line]:
        z = (lo + hi) / 2 + (hi - lo) / 2 * u
        dv = cosmo.differential_comoving_volume(z).value * SR
        limits = log_area(cosmo, z)[:, None] + log10(THRESHOLDS)
        params = lf_parameters(key, cosmo)
        width = np.maximum(0, params["log_ls"] + 3 - limits) / 2
        grid = limits[:, :, None] + width[:, :, None] * (1 + u)
        integral = width * (phi(grid, **params) @ weights)
        result += (hi - lo) / 2 * ((weights * dv) @ integral)
    return result


def _lf_slice(z, lum, key, cosmo, area):
    line, lo, hi = SLICES[key]
    sample = lum[(z >= lo) & (z < hi) & np.isfinite(lum)]
    if not len(sample):
        return None
    edges = np.linspace(36., 47., 45)
    counts = np.histogram(sample, edges)[0]
    centers = edges[:-1] + 0.125
    volume = (
        np.diff(cosmo.comoving_volume([lo, hi]).value)[0] * SR * area / (4 * np.pi) if area else np.nan
    )
    density = counts / (0.25 * volume)
    supported = (centers >= BRIGHT[line]) & (counts >= 5)
    models = [key]
    if key == "Ha_z0404":
        models.append("Sobral_040")
    if line != "Ha":
        models.append(line)
    comparisons = {}
    for model in models:
        params = lf_parameters(model, cosmo, LF[key][0])
        expected = phi(centers, **params)
        use = supported & (expected >= 1e-6)
        fallback = not use.any()
        if fallback:
            use = supported & (expected > 0)
        offsets = (log10(density) - log_phi_per_dex(centers, **params))[use]
        comparisons[model] = dict(
            params=params, phi=expected, median_log_ratio=stats(offsets)["median"],
            n_bright_bins=int(use.sum()), used_tail_fallback=fallback and bool(use.any()),
        )
    return dict(
        line=line,
        z=[lo, hi],
        intrinsic=key.startswith("GAMA"),
        volume_mpc3=volume,
        log_l=centers,
        counts=counts,
        phi=density if area else None,
        out_of_range_counts=int(len(sample) - counts.sum()),
        relative_per_dex=counts / (0.25 * max(1, counts.sum())),
        n_bright_bins=comparisons[key]["n_bright_bins"],
        comparisons=comparisons,
    )


def gate3(d, dist, cosmo):
    """Direct slice LF without completeness corrections. Hayashi et al.
    (2020, PASJ 72, 86, Table 6), Gunawardhana et al. (2013, MNRAS 433,
    2764, Table 2), Sobral et al. (2013, MNRAS 428, 1128, Tables 4-5)
    and Comparat et al. (2016, MNRAS 461, 1076, Table 7). Non-detections
    contribute no counts. A measured zero cumulative count fails a positive target.
    """
    area = d.metadata.get("area_deg2")
    lines = {"Ha": d.f_ha, "OIII": d.f_oiii5007, "OII": d.f_oii3727}
    flux = {k: stats(v) for k, v in lines.items()}
    slices = {}
    failures = []
    has_ha = available(d.f_ha)
    for key, (line, lo, hi) in SLICES.items():
        lum = log10(lines[line]) + dist
        if key.startswith("GAMA"):
            lum += ATT * d.av
        entry = _lf_slice(d.z, lum, key, cosmo, area)
        if entry is None:
            continue
        slices[key] = entry
        if line == "Ha" or not has_ha:
            for model, comparison in entry["comparisons"].items():
                if abs(comparison["median_log_ratio"]) > (0.30 if line == "Ha" else 0.40):
                    failures.append(f"{key}/{model}")
    cumulative = {}
    for line, parts in SEGMENTS.items():
        lo, hi = parts[0][0], parts[-1][1]
        f = lines[line]
        values = f[(d.z >= lo) & (d.z <= hi) & np.isfinite(f)]
        if not len(values):
            continue
        counts = np.array([np.sum(values > t) for t in THRESHOLDS])
        expected = empirical_density(line, cosmo)
        density = counts / area if area else np.full_like(expected, np.nan)
        offsets = log10(density) - log10(expected)
        cumulative[line] = dict(
            z=[lo, hi],
            n=len(values),
            flux_thresholds=THRESHOLDS,
            counts=counts,
            catalog_deg2=density,
            empirical_deg2=expected,
            log_ratio=offsets,
            segments=parts,
        )
        if line == "Ha" and area and (counts[3] == 0 or abs(offsets[3]) > 0.30):
            failures.append("Ha_cumulative_1e-14")
    evaluated = "Ha" in cumulative or any(
        any(c["n_bright_bins"] for c in e["comparisons"].values())
        and (e["line"] == "Ha" or not has_ha) for e in slices.values()
    )
    status = (
        "FAIL"
        if failures
        else "SKIPPED"
        if not (slices or cumulative)
        else "WARN"
        if not area or not evaluated
        else "PASS"
    )
    return dict(
        status=status,
        failures=failures,
        area_deg2=area,
        flux_cgs=flux,
        slices=slices,
        bin_width_dex=0.25,
        bright_min=BRIGHT,
        log_l_bounds=[36., 47.],
        phi_lit_min_per_dex=1e-6,
        cumulative=cumulative,
        prediction="Piecewise Hayashi 2020; Ha z=0.246 LF extended down to z=0.02",
        normalization="direct" if area else "missing area, relative shapes only",
    )


def vdw14(m, z, late=True):
    """van der Wel et al. (2014, ApJ 788, 28, Table 2), CESS R_maj in kpc."""
    r, b, a = (6.9, -0.75, 0.22) if late else (4.3, -1.48, 0.75)
    return r * (1 + np.asarray(z, dtype=float)) ** b * 10.0 ** (a * (np.asarray(m) - np.log10(5e10)))


def _types(d):
    t = d.tractor_type
    free = np.isin(t, ["", "SER"])
    late = np.isin(t, ["EXP", "REX"]) | (free & (d.sersic_n > 0) & (d.sersic_n <= 2.5))
    early = (t == "DEV") | (free & (d.sersic_n > 2.5))
    return late, early


def floor_metrics(pix):
    p = pix[np.isfinite(pix) & (pix > 0)]
    floor = fraction(np.abs(p - 4) < 0.05)
    integer = fraction(np.abs(p - np.rint(p)) < 0.001)
    return dict(
        n=len(p),
        frac_at_4pix=floor,
        frac_below_4pix=fraction(p < 3.95),
        frac_integer_quantized=integer,
        failed=floor > 0.05 or integer > 0.20,
    )


def _inclination(d, kind):
    sel = d.tractor_type == kind
    morph = d.morph_axis_ratio[sel]
    q = d.kinematic_axis_ratio[sel]
    inc = d.kinematic_inclination_deg[sel]
    qm = np.isfinite(q)
    im = np.isfinite(inc)
    circular = np.isclose(morph, 1, rtol=0, atol=1e-6)
    face = fraction(q[qm] > 0.99)
    small = fraction(inc[im] < 5)
    # A constant, strongly inclined copy is distinguishable from a
    # distribution. An individual tilted disk alone is not evidence of copying.
    fixed = any(
        len(a) >= 2 and np.ptp(a) < 1e-6 and bad(a[0])
        for a, bad in [(q[qm & circular], lambda x: x < 0.5), (inc[im & circular], lambda x: x > 60)]
    )
    # Audit an explicit circular morphology paired with the original
    # (non-circular) Tractor ellipticity copied directly into kinematics.
    e = np.hypot(d.shape_e1[sel], d.shape_e2[sel])
    original_q = (1 - e) / (1 + e)
    copied = circular & qm & (e < 1) & (original_q < 0.5) & np.isclose(q, original_q, atol=1e-6, rtol=0)
    return dict(
        n=sel.sum(),
        n_copied_high_inclination=copied.sum(),
        n_morph=np.isfinite(morph).sum(),
        frac_round=fraction(circular[np.isfinite(morph)]),
        q_kin=stats(q),
        inclination_deg=stats(inc),
        frac_q_gt_099=face,
        frac_i_lt_5=small,
        fixed_high_inclination=fixed,
        leakage=face > (0.15 if kind == "REX" else 0.50) or small > 0.50 or fixed or copied.any(),
    )


def _ew(d):
    return (d.z >= 0.05) & (d.z <= 0.50) & (d.log_mstar >= 9) & (d.log_mstar <= 10.8) & (d.ew0_ha > 3)


def gate4(d, kpc, scale):
    """EW evolution context: Fumagalli et al. (2012, ApJ 757, L22).
    Test WP-3A.1's low-z envelope and the continuous size distribution.
    """
    sel = _ew(d)
    m = d.log_mstar
    failures = []
    ew = {}
    for name in ("ew0_ha", "ew0_ha_nii"):
        y = getattr(d, name)[sel]
        finite = y[np.isfinite(y)]
        ew[name] = dict(
            **stats(y),
            mass_bins=bins(m[sel], y, [9, 9.5, 10, 10.5, 10.800001]),
            **{f"frac_gt_{cut}": fraction(finite > cut) for cut in (200, 500, 1000)},
        )
    a = ew["ew0_ha"]
    if a["n"] and (not 15 <= a["median"] <= 100 or a["frac_gt_200"] > 0.25 or a["frac_gt_500"] > 0.08):
        failures.append("ew0_ha")
    sizes = {}
    for flag, name, lo, hi, scatter in zip(
        _types(d), ("late", "early"), (9, 10), (11, 11.5), (0.16, 0.12)
    ):
        use = flag & (m >= lo) & (m <= hi) & (d.z > 0) & (d.z <= 1.5)
        residual = log10(kpc[use]) - log10(vdw14(m[use], d.z[use], name == "late"))
        sizes[name] = dict(**stats(residual), reference_scatter_dex=scatter)
    if abs(sizes["late"]["median"]) > 0.25:
        failures.append("late_size")
    radii = {"intrinsic": floor_metrics(d.re_arcsec / scale), "product": floor_metrics(d.re_pixel)}
    for name, r in radii.items():
        if r["failed"]:
            failures.append(name + "_re_pix")
    incl = {kind: _inclination(d, kind) for kind in ("REX", "PSF")}
    for kind, i in incl.items():
        if i["leakage"]:
            failures.append(kind + "_inclination")
    resolution = d.spectral_r_median
    warn = resolution < 1000
    checked = (
        a["n"]
        or any(r["n"] for r in radii.values())
        or any(i["q_kin"]["n"] or i["inclination_deg"]["n"] for i in incl.values())
        or np.isfinite(resolution)
    )
    return dict(
        status="FAIL" if failures else "WARN" if warn else "PASS" if checked else "SKIPPED",
        failures=failures,
        **ew,
        sizes=sizes,
        radii=radii,
        product_source=d.metadata.get("cess_product", "catalog re_pixel"),
        type_counts={k: int(np.sum(d.tractor_type == k)) for k in TYPES.values()},
        inclination=incl,
        spectral_r_median=resolution,
        warnings=["CESS v1.1.0 recommends input sampling R >= 1000"] if warn else [],
    )


def _coordinates(d, cosmo):
    good = (d.z > 0) & np.isfinite(d.z)
    dist = np.full(len(d.z), np.nan)
    kpc = dist.copy()
    dist[good] = log_area(cosmo, d.z[good])
    kpc[good] = d.re_arcsec[good] * cosmo.kpc_proper_per_arcmin(d.z[good]).value / 60
    return dist, kpc


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_clean(x) for x in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def validate_catalog(d, *, H0=70.0, Om0=0.3, imf="chabrier", pixel_scale=0.074):
    """Run the four gates and return strict JSON-compatible diagnostics."""
    if not np.all(np.isfinite([pixel_scale, H0, Om0])) or pixel_scale <= 0 or H0 <= 0 or Om0 < 0:
        raise ValueError("Invalid pixel scale or cosmology")
    cosmo = cosmology(H0, Om0)
    if d.metadata.get("format") == "fastspecfit":
        _fastspec_scale(d, H0)
    dist, kpc = _coordinates(d, cosmo)
    _derive(d)
    gates = {
        "gate1": gate1(d, log10(d.f_ha) + dist, IMF[imf]),
        "gate2": gate2(d),
        "gate3": gate3(d, dist, cosmo),
        "gate4": gate4(d, kpc, pixel_scale),
    }
    statuses = [g["status"] for g in gates.values()]
    verdict = "FAIL" if "FAIL" in statuses else "PASS" if all(s == "PASS" for s in statuses) else "WARN"
    meta = dict(
        d.metadata,
        H0=H0,
        Om0=Om0,
        imf=imf,
        reference_dex=IMF[imf],
        pixel_scale=pixel_scale,
        citations=CITATIONS,
        method=dict(
            attenuation_dex_per_mag=ATT,
            imf_zero_points=IMF,
            bc03_chabrier=41.33,
            curti_mzr=dict(Z0=8.793, logM0=10.02, gamma=0.28, beta=1.2),
            curti_coefficients=COEFF,
            lf_native=dict(
                columns=["z", "log_phi", "log_Lstar_erg_s", "alpha", "optional_sigma"],
                H0=70.0,
                Om0=0.3,
                parameters=LF,
            ),
            comparat=dict(
                columns=["logL0", "beta_L", "logPhi0", "beta_Phi", "alpha"],
                H0=67.7,
                Om0=0.307,
                parameters=COMPARAT,
            ),
            clipping="N >= 50 and (fraction within 0.005 dex of either extreme > 0.05 or IQR < 0.02 dex)",
            sf="z > 0.005, Ha > 0, log SFR > -4, EW0 > 3 when available",
            bpt="SF selection before BPT, all masses. Overrides take precedence over flux ratios.",
            radius_type="EXP/REX late, DEV early, SER or unknown split at n=2.5, PSF excluded",
        ),
        units=dict(
            flux="erg s^-1 cm^-2",
            ew0="Angstrom",
            re_arcsec="semi-major arcsec",
            mass="Msun",
            sfr="Msun yr^-1",
        ),
        spectral_r_median=d.spectral_r_median,
        n=len(d.z),
    )
    return _clean(dict(overall=verdict, metadata=meta, gates=gates))


BLUE = "#155584"
RED = "#ae3e16"
GREEN = "#137559"
PURPLE = "#72458d"


def _mass_limits(mass):
    lo, hi = np.percentile(mass, [0.5, 99.5])
    lo, hi = max(8., lo - .2), min(12., hi + .2)
    return (lo, hi) if lo < hi else (8., 12.)


def _outside(ax, count):
    ax.text(.025, .03, f"{count} outside view", transform=ax.transAxes, fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=.85, pad=1))


def _density(ax, x, y, trend=True, log=False, mass_view=False):
    good = np.isfinite(x) & np.isfinite(y)
    if log:
        good &= y > 0
    if not good.any():
        return False
    x, y = x[good], y[good]
    # Zoom only across catastrophic gaps. Keep every sample in statistics
    # and trend estimates, and disclose the displayed count on the panel.
    ordinate = log10(y) if log else y
    lo, hi = np.percentile(ordinate, [0.5, 99.5])
    show = (ordinate >= lo - 3) & (ordinate <= hi + 3)
    if show.sum() < 5:
        show[:] = True
    if mass_view:
        left, right = _mass_limits(x)
        ax.set_xlim(left, right)
        show &= (x >= left) & (x <= right)
    if mass_view or not show.all():
        _outside(ax, (~show).sum())
    if not show.any():
        return True
    ax.hexbin(
        x[show],
        y[show],
        gridsize=43,
        cmap="Blues",
        bins="log",
        mincnt=1,
        yscale="log" if log else "linear",
        linewidths=0.12,
    )
    if trend:
        edges = np.linspace(x[show].min(), x[show].max(), 13)
        edges[-1] = np.nextafter(edges[-1], np.inf)
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            sel = (x >= lo) & (x < hi)
            if sel.sum() >= 5:
                q, mid, r = np.percentile(y[sel], [25, 50, 75])
                ax.errorbar(
                    np.median(x[sel]),
                    mid,
                    [[mid - q], [r - mid]],
                    fmt="o",
                    ms=4,
                    color=RED,
                    capsize=2,
                    zorder=5,
                )
    return True


def _plot_lf(ax, g):
    populated = g["slices"]
    if not populated:
        return False
    absolute = g["area_deg2"] is not None
    labels = {"Ha": r"H$\alpha$", "OIII": "[O III]", "OII": "[O II]"}
    # Compare one populated slice per family, preferring the requested redshifts.
    preferred = {
        "Ha": ("Ha_z0246", "Ha_z0404"),
        "GAMA": (),
        "OIII": ("OIII_z0633", "OIII_z0432"),
        "OII": ("OII_z0411", "OII_z0923"),
    }
    chosen = []
    for family, keys in preferred.items():
        candidates = [k for k, e in populated.items()
                      if k.startswith(family + "_") and sum(e["counts"])]
        if candidates:
            chosen.append(max(candidates, key=lambda k: (k in keys, sum(populated[k]["counts"]))))
    if not chosen:
        ax.text(.5, .5, "All luminosities outside 36–47 dex", transform=ax.transAxes, ha="center")
        return True
    outside = sum(populated[k]["out_of_range_counts"] for k in chosen)
    for key, color, marker in zip(chosen, [BLUE, RED, GREEN, PURPLE], ["o", "s", "^", "D"]):
        e = populated[key]
        x = np.array(e["log_l"])
        y = np.array(e["phi" if absolute else "relative_per_dex"])
        sel = y > 0
        lo, hi = e["z"]
        label = f"{labels[e['line']]} {lo:g}–{hi:g}"
        if e["intrinsic"]:
            label += " int."
        ax.plot(x[sel], np.log10(y[sel]), marker, ms=4, color=color, label=label)
        if absolute:
            for model, comp in e["comparisons"].items():
                tag = (
                    "C16"
                    if model in COMPARAT
                    else "S13"
                    if model.startswith("Sobral")
                    else "G13"
                    if model.startswith("GAMA")
                    else "H20"
                )
                grid = np.linspace(x[sel].min() - 0.125, x[sel].max() + 0.125, 150)
                curve = phi(grid, **comp["params"])
                show = curve >= y[sel].min() * 0.1
                ax.plot(
                    grid[show],
                    log10(curve[show]),
                    "--" if model != key else "-",
                    lw=1.5,
                    color=color,
                    label=tag,
                )
    ax.set(
        xlabel=r"$\log_{10} L$ [erg s$^{-1}$]",
        ylabel=r"$\log_{10}\Phi$ [Mpc$^{-3}$ dex$^{-1}$]"
        if absolute
        else r"$\log_{10}$ relative density [dex$^{-1}$]",
    )
    # Reserve space for the legend above the plotted measurements.
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + (top - bottom) * (0.33 if absolute else 0.12))
    if outside:
        ax.text(
            0.025, 0.03, f"{outside} line measurements outside view", transform=ax.transAxes, fontsize=8
        )
    ax.legend(fontsize=8, ncol=2, loc="upper right", framealpha=0.93)
    return True


def _plot_sizes(ax, d, kpc, scale):
    mass = np.linspace(9, 11.5, 100)
    plotted = np.zeros(len(d.z), dtype=bool)
    for sel, late, color, marker in zip(_types(d), (True, False), (BLUE, RED), ("o", "^")):
        take = sel & (kpc > 0) & np.isfinite(kpc) & np.isfinite(d.log_mstar) & (d.z <= 1.5)
        if take.any():
            ax.scatter(
                d.log_mstar[take], kpc[take], s=6, alpha=0.30, c=color, marker=marker, edgecolors="none"
            )
            ax.plot(
                mass,
                vdw14(mass, 0.35, late),
                "-" if late else "--",
                color=color,
                label="Late" if late else "Early",
            )
            plotted |= take
    shown = plotted.any()
    if shown:
        x, y = d.log_mstar[plotted], kpc[plotted]
        lo, hi = _mass_limits(x)
        _outside(ax, np.count_nonzero((x < lo) | (x > hi) | (y < .1) | (y > 80)))
        ax.set(xlim=(lo, hi), ylim=(.1, 80.), yscale="log", ylabel=r"$R_{\rm e,maj}$ [kpc]")
        ax.legend(loc="lower right", fontsize=8, title="vdW14, z=0.35", title_fontsize=8)
    sets = []
    for p, label in [(d.re_arcsec / scale, "Input"), (d.re_pixel, "Product")]:
        p = p[(p > 0) & np.isfinite(p)]
        if len(p):
            sets.append((p, label))
    if sets:
        if shown:
            from matplotlib.patches import Rectangle

            # Keep the tick labels and caption legible over dense scatter.
            ax.add_patch(Rectangle((.012, .675), .495, .315, transform=ax.transAxes,
                                   facecolor="white", edgecolor="none", zorder=4))
        inset = ax.inset_axes([0.115, 0.75, 0.37, 0.19]) if shown else ax
        end = max(8, max(np.percentile(p, 99) for p, _ in sets))
        for (p, label), color in zip(sets, [BLUE, RED]):
            inset.hist(p, bins=np.linspace(0, end, 42), histtype="step", color=color, label=label)
        inset.axvline(4, color="k", ls=":", lw=1.4)
        inset.set_title(f"4 pix = {4*scale:.3f}″", fontsize=8, pad=1)
        inset.set_xlabel(r"$R_e$ [pix], to p99", fontsize=7.5, labelpad=1.5)
        inset.set_ylabel("N", fontsize=8, labelpad=1)
        inset.tick_params(labelsize=7, pad=1.5)
        if len(sets) > 1:
            inset.legend(fontsize=6)
    return shown or bool(sets)


def plot_diagnostics(d, report, path, save_pdf=False):
    """Six-panel density, LF and morphology audit. Error bars span the IQR."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = report["metadata"]
    gates = report["gates"]
    dist, kpc = _coordinates(d, cosmology(meta["H0"], meta["Om0"]))
    m = d.log_mstar
    ms = np.linspace(8.5, 11.5, 120)
    sf = sf_mask(d)
    mx = r"$\log_{10}(M_\star/M_\odot)$"
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 11,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2), dpi=300, constrained_layout=True)
        a, b, c, l, e, f = axes.flat
        area = meta.get("area_deg2")
        name = Path(meta.get("path", "Catalog")).name
        fig.suptitle(
            f"{name}  |  {meta.get('format','input')}  |  N = {len(m):,}  |  "
            + (f"{area:g} deg²" if area else "area unknown")
            + f"  |  {report['overall']}",
            fontsize=13,
            wrap=True,
        )
        for ax, title, key in zip(
            axes.flat,
            [
                "(a)  Hα / SFR closure",
                "(b)  Mass and [N II] / Hα",
                "(c)  BPT diagram",
                "(d)  Luminosity functions",
                "(e)  Rest-frame Hα EW",
                "(f)  Major-axis size",
            ],
            ["gate1", "gate2", "gate2", "gate3", "gate4", "gate4"],
        ):
            ax.set_title(title, loc="left", pad=10, fontsize=12)
            ax.grid(alpha=0.16)
            ax.set_axisbelow(True)
            status = gates[key]["status"]
            color = {"PASS": GREEN, "WARN": "#975808", "FAIL": "#ae292c", "SKIPPED": "#56606a"}[status]
            ax.text(
                0.99,
                1.023,
                status,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                color="white",
                weight="bold",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="none"),
            )

        def missing(ax):
            ax.text(
                0.5,
                0.5,
                "Not available in catalog",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="#536373",
            )
            ax.set_xticks([])
            ax.set_yticks([])

        zaxis = available(d.log_z_solar)
        x = d.log_z_solar if zaxis else m
        use_av = available(d.av) or d.metadata.get("dust_source") == "balmer"
        ratio = log10(d.f_ha) + dist - d.log_sfr + (ATT * d.av if use_av else 0.0)
        if _density(a, x[sf], ratio[sf]):
            ref = meta["reference_dex"]
            a.axhspan(ref - 0.15, ref + 0.15, color=GREEN, alpha=0.13)
            a.axhline(ref, color=GREEN, ls="--", label=f"KE12 / {meta['imf']}")
            a.set(
                xlabel=r"$\log_{10}(Z/Z_\odot)$" if zaxis else mx,
                ylabel=r"$\log_{10}(L_{\rm H\alpha}/\mathrm{SFR})$ [erg s$^{-1}$ / ($M_\odot$ yr$^{-1}$)]",
            )
            a.legend(fontsize=9)
        else:
            missing(a)
        n2 = r"$\log_{10}([\mathrm{N\,II}]\,6584/\mathrm{H}\alpha)$"
        if _density(b, m[sf], d.log_nii_ha[sf], mass_view=True):
            model = curti(ms)
            b.fill_between(ms, model - 0.25, model + 0.25, color=GREEN, alpha=0.13)
            b.plot(ms, model, color=GREEN, label="Curti+20")
            b.set(xlabel=mx, ylabel=n2)
            b.legend(fontsize=9)
        else:
            missing(b)
        if _density(c, d.log_nii_ha[sf], d.log_oiii_hb[sf], False):
            for key, stop, color, ls, label in [
                ("K03", -0.15, GREEN, "--", "Kauffmann+03"),
                ("K01", 0.26, RED, "-.", "Kewley+01"),
            ]:
                xx = np.linspace(-2, stop, 120)
                c.plot(xx, bpt_line(xx, key), color=color, ls=ls, label=label)
            c.plot(curti(ms), curti(ms, "R3"), color=PURPLE, label="Curti+20")
            c.set(xlabel=n2, ylabel=r"$\log_{10}([\mathrm{O\,III}]\,5007/\mathrm{H}\beta)$")
            v = gates["gate2"]["bpt"]
            c.text(
                0.03,
                0.96,
                f"SF {v['sf']:.1%}   Comp {v['composite']:.1%}\nAGN {v['agn']:.1%}   Low N2 {v['low_n2']:.1%}",
                fontsize=9,
                va="top",
                transform=c.transAxes,
                bbox=dict(fc="white", ec="none", alpha=0.85),
            )
            c.legend(fontsize=8, loc="lower left")
        else:
            missing(c)
        if not _plot_lf(l, gates["gate3"]):
            missing(l)
        use = _ew(d)
        if _density(e, m[use], d.ew0_ha[use], log=True):
            e.axhspan(20, 80, color=GREEN, alpha=0.15, label="20–80 Å")
            for cut, ls in [(200, "--"), (500, ":")]:
                e.axhline(cut, color=RED, ls=ls, label=f"{cut} Å")
            e.set(xlabel=mx, ylabel=r"$\mathrm{EW}_0(\mathrm{H}\alpha)$ [Å]")
            e.legend(fontsize=8, ncol=3, loc="upper center")
            e.margins(y=0.16)
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

            e.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=14))
            e.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
            e.yaxis.set_minor_formatter(NullFormatter())
        else:
            missing(e)
        f.set_xlabel(mx)
        if not _plot_sizes(f, d, kpc, meta["pixel_scale"]):
            missing(f)
        try:
            fig.savefig(path, format="png")
            if save_pdf:
                fig.savefig(Path(path).with_suffix(".pdf"))
        finally:
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--format", choices=FORMATS, default="auto")
    parser.add_argument("--area-deg2", type=float, help="Effective sky area for the selected rows")
    parser.add_argument("--cess-product", type=Path)
    parser.add_argument("--column-map", type=Path)
    parser.add_argument("--imf", choices=IMF, default="chabrier")
    parser.add_argument("--H0", type=float, default=70.0)
    parser.add_argument("--fastspec-h", type=float, help="FastSpecFit native h (default 1.0)")
    parser.add_argument("--dust-source", choices=("sed", "balmer"), default="sed")
    parser.add_argument("--Om0", type=float, default=0.3)
    parser.add_argument("--pixel-scale", type=float, default=0.074, help="arcsec per pixel")
    parser.add_argument("--apply-apercorr", action="store_true")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-fig", type=Path, help="Six-panel PNG")
    parser.add_argument("--save-pdf", action="store_true")
    parser.add_argument("--no-fail-exit", action="store_true")
    args = parser.parse_args(argv)
    stem = args.input.with_name(args.input.stem + "_validation")
    out = args.output_json or Path(str(stem) + ".json")
    fig = args.output_fig or (Path(str(stem) + ".png") if args.save_pdf else None)
    outputs = [out] + ([fig] if fig else []) + ([fig.with_suffix(".pdf")] if args.save_pdf else [])
    protected = {p.resolve() for p in [args.input, args.column_map, args.cess_product] if p}
    targets = {p.resolve() for p in outputs}
    if (
        len(targets) != len(outputs)
        or protected & targets
        or any(
            dest.exists() and source.exists() and dest.samefile(source)
            for dest in targets
            for source in protected
        )
    ):
        parser.error("Output paths must be distinct from inputs and each other")
    try:
        d = load_catalog(
            args.input,
            args.format,
            area_deg2=args.area_deg2,
            max_rows=args.max_rows,
            column_map=args.column_map,
            apply_apercorr=args.apply_apercorr,
            cess_product=args.cess_product,
            H0=args.H0,
            fastspec_h=args.fastspec_h,
            dust_source=args.dust_source,
        )
        report = validate_catalog(
            d, H0=args.H0, Om0=args.Om0, imf=args.imf, pixel_scale=args.pixel_scale
        )
        payload = json.dumps(report, allow_nan=False, indent=2)
        for p in outputs:
            p.parent.mkdir(exist_ok=True, parents=True)
        if fig:
            plot_diagnostics(d, report, fig, args.save_pdf)
        out.write_text(payload + "\n", encoding="utf-8")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(report["overall"], out)
    return 2 if report["overall"] == "FAIL" and not args.no_fail_exit else 0


if __name__ == "__main__":
    raise SystemExit(main())
