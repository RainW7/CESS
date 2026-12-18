"""Synthetic DESI aperture, growth curve and luminosity density checks."""
import json
from pathlib import Path
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table
from PIL import Image


def run(tmp_path, monkeypatch, lum=None, area=1):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_desi_fiber_aperture as audit

    monkeypatch.chdir(tmp_path)
    if lum is None:
        re = np.r_[np.zeros(5), np.linspace(0.3, 3.5, 200)]
        lum = np.full(len(re), 41.5)
    else:
        re = np.full(len(lum), 1.2)
    n = len(re)
    ids = np.arange(n) + 2 ** 54
    one = np.ones(n)
    star = audit.sersic_fiber_enclosed_fraction(re, 1, 1, 1.1)
    gas = audit.sersic_fiber_enclosed_fraction(1.25 * re, 1, 1, 1.1)
    point = audit.sersic_fiber_enclosed_fraction(0, 1, 1, 1.1)
    corr = point / star
    distance = FlatLambdaCDM(70, 0.3).luminosity_distance(0.2).to_value("cm")
    ha = 10 ** lum / (4 * np.pi * distance ** 2 * 1e-17) * gas / point
    meta = Table(
        dict(
            TARGETID=ids,
            SPECTYPE=["GALAXY"] * n,
            ZWARN=one * 0,
            DELTACHI2=100 * one,
            Z=0.2 * one,
            HEALPIX=one,
        )
    )
    spec = Table(
        dict(
            TARGETID=ids,
            LOGMSTAR=9.7 * one,
            SFR=one,
            FLUX_SYNTH_PHOTMODEL_R=corr,
            FLUX_SYNTH_SPECMODEL_R=one,
        )
    )
    fast = Table(
        dict(
            TARGETID=ids,
            APERCORR=corr,
            HALPHA_FLUX=ha,
            HBETA_FLUX=ha / 2.86,
            HALPHA_FLUX_IVAR=1e4 * one,
            HBETA_FLUX_IVAR=1e4 * one,
            NII_6584_FLUX=ha * 0.1,
            OIII_5007_FLUX=ha * 0.2,
        )
    )
    tractor = Table(
        dict(
            TARGETID=ids,
            TYPE=np.where(re == 0, "PSF", "EXP"),
            SHAPE_R=re,
            SHAPE_E1=one * 0,
            SHAPE_E2=one * 0,
            SERSIC=one,
            PSFSIZE_R=one * 1.1,
            FLUX_R=30 * one,
            FIBERFLUX_R=20 / corr,
            MW_TRANSMISSION_R=one,
            FLUX_G=np.linspace(10, 20, n),
            MW_TRANSMISSION_G=one,
            APFLUX_R=30 * star[:, None] * np.array([0.5, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]),
        )
    )
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU(meta, name="METADATA"),
            fits.BinTableHDU(spec, name="SPECPHOT"),
            fits.BinTableHDU(fast, name="FASTSPEC"),
        ]
    ).writeto("fast.fits")
    fits.BinTableHDU(tractor[::-1], name="TRACTORPHOT").writeto("tractor.fits")
    args = [
        "--fastspec",
        "fast.fits",
        "--tractor",
        "tractor.fits",
        "--output-json",
        "audit.json",
        "--area-deg2",
        str(area),
    ]
    if re[0] == 0:
        args += ["--output-fig", "audit.png", "--save-pdf"]
    audit.main(args)
    result = json.loads(Path("audit.json").read_text())
    json.dumps(result, allow_nan=False)
    return result


def test_audit_synthetic_fits_end_to_end(tmp_path, monkeypatch):
    report = run(tmp_path, monkeypatch)
    psf = report["psf_and_type_audit"]["PSF"]
    assert psf["count"] == 5
    assert psf["apercorr"]["median"] == 1
    assert psf["ratio_over_apercorr"]["median"] == 1.5
    arms = report["extended_disk_trend_audit"]["fixed_mass"]["arms"]
    shift = {k: v["Delta_large_vs_compact"] for k, v in arms.items()}
    assert shift["raw_fiber"] < -0.5 < shift["apercorr"] < -0.04
    assert shift["apercorr"] == shift["apercorr_g"]
    assert abs(shift["sersic_gas_125"]) < 1e-10
    assert arms["raw_fiber"]["slope_sigma"] > 0
    assert abs(arms["sersic_gas_125"]["slope"]) < 1e-10
    with Image.open("audit.png") as im:
        assert im.size == (4050, 3150)
        im.verify()
    assert Path("audit.pdf").read_bytes().startswith(b"%PDF")


def test_apflux_cog_and_lf_closure(tmp_path, monkeypatch):
    area = 2
    cosmo = FlatLambdaCDM(70, 0.3)
    volume = np.diff(cosmo.comoving_volume([0.17, 0.24]).value)[0] * area * np.pi / 129600
    centers = np.arange(41.375, 43.25, 0.25)
    t = 10 ** (centers - 41.53)
    phi = np.log(10) * 10 ** -2.75 * t ** (-0.35) * np.exp(-0.5 * (np.log10(1 + t) / 0.55) ** 2)
    counts = np.rint(phi * volume * 0.25).astype(int)
    # The injected gas disk is 1.25 times the stellar size.
    report = run(tmp_path, monkeypatch, np.repeat(centers, counts), area)
    cog = report["apflux_cog_check"][2]
    assert cog["count"] == counts.sum()
    assert cog["flux_over_apflux"]["median"] == pytest.approx(cog["analytic"]["median"])
    lf = report["lf_closure_audit"]["GAMA_0205"]
    assert lf["volume_mpc3"] == pytest.approx(volume)
    np.testing.assert_allclose(lf["reference_log_phi"], np.log10(phi))
    arm = lf["arms"]["sersic_gas_125"]
    assert arm["counts"] == counts.tolist()
    assert abs(arm["median_delta_dex"]) < 0.02
    assert arm["rms_dex"] < 0.04
