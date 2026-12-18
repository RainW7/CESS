"""Route B compact SED, line physics and integration checks."""

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM
from types import SimpleNamespace
from astropy.table import Table

from cess.config.loader import load_config
from cess.io.catalog_adapter import ModernCatalogAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_cosmos2020_modern_catalog as prep
import validate_intrinsic_catalog as validator


def farmer(path, n=48):
    j = np.arange(n)
    ones = np.ones(n)
    z = np.linspace(0.08, 1.55, n)
    av = np.resize([0.0, 0.4, 0.9], n)
    cat = dict(
        ID=2**54 + j,
        RA=150 + 0.001 * j,
        DEC=2 * ones,
        FLAG_COMBINED=j == n - 1,
        lp_type=j == n - 2,
        ez_z_phot=z,
        ez_mass=9.0 + j / n,
        ez_sfr=0.3 + 1.6 * j / n,
        ez_Av=av,
        lp_zPDF=z + 0.01,
        lp_mass_med=9.5 * ones,
        lp_SFR_med=0.6 * ones,
        lp_dust=0.1 * ones,
        SOLUTION_MODEL=np.resize(
            [
                "ExpGalaxy",
                "DevGalaxy",
                "SimpleGalaxy",
                "FixedCompositeGalaxy",
                "PointSource",
                "SimpleGalaxy",
            ],
            n,
        ),
        ACS_MU_CLASS=(j % 6 != 5).astype(int),
        ACS_A_WORLD=ones * 0.13 / 3600,
        ACS_B_WORLD=ones * 0.065 / 3600,
        ACS_THETA_WORLD=ones * 45,
    )
    for band, pivot in zip(prep.BANDS, prep.PIVOT):
        x = 10000 * (1 + z) / pivot
        k = 1 + 2.659 / 4.05 * np.where(
            x > 10000 / 6300, -2.156 + x * (1.509 + x * (-0.198 + 0.011 * x)), -1.857 + 1.040 * x
        )
        cat[band + "_FLUX"] = (6 + 2 * np.cos(j)) * 10 ** (-0.4 * av * k)
        cat[band + "_FLUXERR"] = ones * 0.02
        cat[band + "_MAGERR"] = np.full(n, np.nan)
        cat[band + "_MAG"] = ones * 99
    cat["HSC_z_FLUX"][0] = -1
    cat["ez_sfr"][1] = -7.0
    cat["HSC_i_FLUX"][-3] = 0.01
    cat["ez_mass"][-4] = 14.0
    Table(cat).write(path)
    return str(path)


def test_compact(tmp_path):
    source = farmer(tmp_path / "mock.fits")
    out = tmp_path / "shards"
    args = ["--input", source, "--output-dir", str(out)]
    assert prep.main(args + ["--chunk-rows", "9", "--shard-size", "31"]) == 0
    report = json.loads(next(out.glob("*.json")).read_text())
    assert report["output_rows"] == 44
    assert [s["rows"] for s in report["shards"]] == [31, 13]
    assert all(s["median_abs_dmag"] < 0.12 for s in report["photometric_closure"].values())
    assert not list(out.glob(".staging*"))
    path = sorted(out.glob("*.hdf5"))[0]
    with h5py.File(path) as f:
        cat = f["catalog"]
        assert cat["ID"].dtype == cat["TARGETID"].dtype == np.dtype("i8")
        np.testing.assert_array_equal(cat["ID"][:], 2**54 + np.arange(31))
        assert cat["MAG_I"][0] == pytest.approx(23.9 - 2.5 * np.log10(8))
        assert cat["Z_AB_GT_21"][0]
        basis = f["sed/continuum_basis"]
        wave = f["sed/continuum_wavelength_rest_aa"][:]
        assert basis.shape == (25, len(wave)) and basis.dtype == np.dtype("f4")
        assert (wave[0], wave[-1]) == (800, 11000) and np.min(wave[:-1] / np.diff(wave)) >= 1500
        coeff = f["sed/continuum_coeffs"][:]
        assert np.all(coeff >= 0) and (np.count_nonzero(coeff, axis=1) <= 10).all()
        data = ModernCatalogAdapter(f).read(slice(None), load_config(preset="csst_1d_v11"))
        assert len(data.lines) == 30 and not data.invalid_lines
        # The quiescent row has no line knots; check observed normalization
        # independently from the lookup-table diagnostics.
        observed, fnu = data.photometry(1)
        np.testing.assert_allclose(observed, wave * (1 + cat["z"][1]))
        np.testing.assert_allclose(
            fnu, coeff[1].astype(float) @ basis[:] * 1.0e-29, rtol=1.0e-10, atol=0.0
        )
        band = np.linspace(0.94, 0.94 + 0.12, 101) * 7741.0
        measured = np.trapezoid(np.interp(band, observed, fnu) * 1.0e29, band) / np.ptp(band)
        assert 23.9 - 2.5 * np.log10(measured) == pytest.approx(cat["MAG_I"][1], abs=0.001)
        lines = f["sed/emission_lines"]
        np.testing.assert_allclose(lines["wave_rest_aa"][:].reshape(-1, 10)[0], prep.WAVES)
        rows = lines["source_row"][:].reshape(-1, 10)[:, 0]
        assert 1 not in rows
        flux = lines["flux_cgs"][:].reshape(-1, 10)
        balmer = 2.5 * np.log10(flux[:, 6] / flux[:, 2] / 2.86) / (1.164 - 0.818)
        np.testing.assert_allclose(balmer, cat["Av"][:][rows], atol=1.0e-12)
        np.testing.assert_allclose(flux[:, 1] / flux[:, 0], 1.35)
        np.testing.assert_allclose(
            cat["SHAPE_R"][:2], np.sqrt(0.13**2 - 0.04**2) * np.array([1.64, 1.20])
        )
        assert cat["SHAPE_E2"][0] == pytest.approx(1 / 3)
        assert cat["TYPE"][2] == b"REX" and cat["SHAPE_E2"][2] == 0
        fallback = cat["ACS_MORPH_USED"][:] == 0
        assert fallback.sum() == 5 and (cat["TYPE"][:][fallback] == b"SER").all()
        assert np.all(cat["SHAPE_R"][:] > 0) and np.any(cat["SHAPE_R"][:] < 4 * 0.074)
        assert np.ptp(cat["SERSIC"][:][fallback]) > 0
        rng = np.random.default_rng(np.random.SeedSequence(20261218).spawn(2)[0])
        n, r, pa, q = prep.sample_physical_morphology(
            cat["log_mstar"][5],
            cat["z"][5],
            rng=rng,
            log_sfr=cat["log_sfr"][5],
            arcsecperpix=0.074,
            H0=70,
            Om0=0.3,
        )
        assert cat["SHAPE_R"][5] == pytest.approx(r * 0.074)
        assert cat["SERSIC"][5] == pytest.approx(n)
        assert cat["SHAPE_E1"][5] == pytest.approx((1 - q) / (1 + q) * np.cos(np.deg2rad(2 * pa)))
        for dust in ("sed", "balmer"):
            d = validator.load_catalog(path, dust_source=dust)
            np.testing.assert_allclose(d.av, cat["Av"][:])
            np.testing.assert_allclose(d.f_ha[rows], flux[:, 6])
    assert validator.main([str(path), "--no-fail-exit"]) == 0
    assert json.loads(next(out.glob("*validation.json")).read_text())["overall"] in (
        "PASS",
        "WARN",
        "FAIL",
    )
    prep.main(args + ["--prefix", "other"])
    with h5py.File(out / "other_shard_0000.hdf5") as g, h5py.File(path) as f:
        for key in ("catalog/SHAPE_R", "sed/emission_lines/flux_cgs", "sed/continuum_coeffs"):
            np.testing.assert_allclose(g[key][: len(f[key])], f[key][:])


def test_lephare_templates_and_failure(tmp_path):
    source = farmer(tmp_path / "tiny.fits")
    args = [
        "--input",
        source,
        "--output-dir",
        str(tmp_path),
        "--templates",
        str(tmp_path / "t.fits"),
        "--sed-code",
        "lephare",
        "--max-rows",
        "6",
    ]
    with pytest.raises(FileNotFoundError):
        prep.main(args)
    assert not list(tmp_path.glob(".staging*"))
    wave = np.linspace(750, 24000, 5000)
    base = (5500 / wave[:, None]) ** np.arange(1, 6)
    peak = np.zeros_like(base)
    peak[500] = 1000
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(wave, name="WAVE"),
            fits.ImageHDU(base + peak, name="FLUX"),
            fits.ImageHDU(peak, name="LINEFLUX"),
        ]
    ).writeto(tmp_path / "t.fits")
    prep.main(args)
    with h5py.File(next(tmp_path.glob("*.hdf5"))) as h:
        np.testing.assert_allclose(h["catalog/Av_stellar"][:], 0.31)
        np.testing.assert_allclose(h["catalog/z"][:], h["catalog/lp_zPDF"][:])
        np.testing.assert_allclose(h["sed/continuum_basis"][1], 1.0, atol=0.0001)


def test_line_physics_without_scatter():
    cosmo = FlatLambdaCDM(70, 0.3)
    cat = dict(
        z=np.array([0.8]), log_mstar=np.array([10.11]), log_sfr=np.array([0.0]), Av=np.array([1.5])
    )
    noise = SimpleNamespace(standard_normal=np.zeros)
    lines, width = prep.emission(cat, noise, cosmo, SimpleNamespace(r3_z_evol=0.5))
    factors = np.array([1.539, 1.539, 1.164, 1.14, 1.127, 0.82, 0.818, 0.815, 0.799, 0.797])
    dl = cosmo.luminosity_distance(0.8).to_value("cm")
    luminosity = lines[0] * 4 * np.pi * dl**2 * 10 ** (0.6 * factors)
    x = 8.779 - 0.31 / 2.1 * np.log10(2) - 8.69
    assert cat["log_z_solar"][0] == pytest.approx(x)
    assert width[0] == pytest.approx(40 + 45 * 1.11)
    assert luminosity[6] == pytest.approx(10**41.30)
    assert luminosity[6] / luminosity[2] == pytest.approx(2.86)
    assert luminosity[4] / luminosity[3] == pytest.approx(2.98)
    assert luminosity[7] / luminosity[5] == pytest.approx(2.942)
    assert luminosity[8] / luminosity[9] == pytest.approx(1.4)
    for ratio, coeff in [
        (luminosity[7] / luminosity[6], [-2.867, -5.293, -2.554, 1.513, -0.489]),
        (luminosity[4] / luminosity[2] / np.sqrt(1.8), [-0.981, -3.593, -3.549, -0.277]),
        (sum(luminosity[:2]) / luminosity[2], [-1.949, -3.505, -0.961, 0.418]),
        (sum(luminosity[8:]) / luminosity[6], [-3.559, -8.339, -6.271, -0.360, -0.442]),
    ]:
        assert np.log10(ratio) == pytest.approx(np.polyval(coeff, x))
