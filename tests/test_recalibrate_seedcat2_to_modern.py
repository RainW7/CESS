"""Route A bank physics, legacy projection, deterministic draws and live CESS checks."""

import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits

from cess.config.loader import load_config
from cess.io.catalog_adapter import ModernCatalogAdapter
from cess.pipeline.standard import simulate_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import recalibrate_seedcat2_to_modern as route
import validate_intrinsic_catalog as validator

COSMO = FlatLambdaCDM(70, 0.3)
BASE = 2**54
BANDS = ("G", "R", "Z", "W1", "W2")


@pytest.fixture
def bank(tmp_path):
    for kind in ("desi", "cosmos"):
        path = tmp_path / kind / "shard.hdf5"
        path.parent.mkdir()
        with h5py.File(path, "w") as f:
            c = f.create_group("catalog")
            c["z"] = [0.1, 0.25, 0.005, 0.6] if kind == "desi" else [0.7, 1.1, 2.0, 0.8]
            for band in "GRZ":
                c["MAG_" + band] = [19.0, 19.5, 19.0, 22.5]
            c["log_mstar"] = [10.0, 10.0, 11.0, 9.0]
            c["log_sfr"] = [8.0, 9.0, 8.0, 9.0] if kind == "desi" else [0.3, -7.0, 0.0, 0.8]
            c["Av"] = [0.25, np.nan, 1.0, 1.0] if kind == "desi" else [0.75, 0.5, 0.3, 0.4]
            if kind == "desi":
                c["Av_balmer"] = [1.25, 4.5, 0.3, 1.0]
                g = f.create_group("sed/emission_lines")
                g["wave_rest_aa"] = [6562.81, 6583.45, 6563.1]
                g["source_row"] = [1, 0, 0]
                g["flux_cgs"] = [1.0e-18, 1.0e-12, 3.0e-15]
            else:
                c["Av_stellar"] = [0.3, 0.2, 0.1, 0.4]
    output = tmp_path / "bank.hdf5"
    assert (
        route.main(
            [
                "build-prior",
                "--output",
                str(output),
                "--desi-shards",
                str(tmp_path / "desi"),
                "--cosmos-shards",
                str(tmp_path / "cosmos" / "*.hdf5"),
            ]
        )
        == 0
    )
    return output


def test_bank(bank):
    with h5py.File(bank) as f:
        d = f["desi"]
        expected = np.log10(3.0e-15 * 4 * np.pi * COSMO.luminosity_distance(0.1).to_value("cm") ** 2)
        np.testing.assert_allclose(
            d["log_sfr"], [expected + 0.4 * 0.818 * 1.25 - 41.30, -9.0], atol=1e-6
        )
        np.testing.assert_allclose(d["Av_neb"], [1.25, 0.91 / 0.818])
        np.testing.assert_allclose(d["Av_star"], [0.25, 0.44 * 0.91 / 0.818])
        np.testing.assert_allclose(d["M_z"], [19.0, 19.5] - COSMO.distmod([0.1, 0.25]).value)
        np.testing.assert_allclose(f["cosmos/log_sfr"], [0.3, -7.0])
        np.testing.assert_allclose(f["cosmos/Av_star"], [0.3, 0.2])
        assert f.attrs["H0"] == 70 and f.attrs["Om0"] == 0.3
        assert d["log_sfr"].shuffle and d["log_sfr"].compression_opts == 4


def legacy(path, rows, patch=False):
    rows = np.asarray(rows)
    n = len(rows)
    z = np.resize([0.1, 0.25, 0.7, 0.93275, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3], 12)
    z[4:6] = [1.96e-5, 2.501]
    mag = np.array([19.0, 19.5, 19.0, 20.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0])
    # A non-flat f_nu power law, independent of the model's band lookup table.
    values = dict(
        RA=np.full(12, 150.0),
        DEC=np.full(12, 2.0),
        TYPE=np.resize([1, 2, 3, 4], 12),
        SERSIC=np.full(12, 8.0),
        SHAPE_R=np.full(12, 0.6),
        SHAPE_E1=np.full(12, 0.2),
        SHAPE_E2=np.full(12, -0.1),
    )
    values["z_{MAL}"] = z
    for band, pivot in zip(BANDS, [4770, 6231, 9134, 33680, 46000]):
        values["MAG_" + band] = mag - 2.5 * np.log10(pivot / 9134.0)
        values["MAG_" + band + "_ERR"] = np.full(12, 0.02)
    values["RA"][6] = 361.0
    values["DEC"][7] = np.nan
    values["SHAPE_E1"][8] = 1.0
    values["MAG_Z"][9] = -999.0
    values["MAG_G"][10] = -999.0
    values["MAG_R"][11] = np.inf
    values["MAG_W1"][11] = -999.0
    values["MAG_W2"][11] = 36.0
    values["MAG_G_ERR"][0] = 0.0
    values["MAG_Z_ERR"][11] = np.nan
    values["TYPE"][10] = 17
    values["RA"][3] = -1
    if patch:
        values["RA"][3] = 152.0
        values["DEC"][3] = 3.0
        values["SHAPE_R"][3] = 0.9
        z[3] = 0.7
        for band in BANDS:
            values["MAG_" + band][3] -= 0.1
    values["d/Mpc"] = np.zeros(12)
    names = list(reversed(values))
    with h5py.File(path, "w") as f:
        f["parameters_name"] = np.array(names, dtype="S")
        f["parameters"] = np.column_stack([values[k][rows] for k in names])
        f["ID"] = np.array([f"  {BASE+int(i)}  " for i in rows], dtype="S")
        f["best_fit/spec_model"] = np.tile([1.0e308, -1.0e308], (n, 1))
    return path


def run(bank, source, out, *extra):
    args = ["recalibrate", "--prior-bank", str(bank), "--input", str(source), "--output-dir", str(out)]
    with np.errstate(over="raise", invalid="raise"):
        assert route.main(args + list(map(str, extra))) == 0
    return out / (source.stem + "_modern.hdf5")


def report(path):
    return json.loads(path.with_name(path.name.replace("_modern.hdf5", "_manifest.json")).read_text())


def test_replace_clean_determinism_and_lines(tmp_path, bank):
    src = legacy(tmp_path / "seedcat2_0420_1_MzLS.hdf5", range(12))
    patch = legacy(tmp_path / "seedcat2_0702_0_MzLS.hdf5", [3], True)
    opts = ["--patch-catalog", patch, "--area-deg2", "1.5", "--k-neighbors", "1"]
    out = run(bank, src, tmp_path / "a", *opts, "--chunk-rows", 3)
    other = run(bank, src, tmp_path / "b", *opts, "--chunk-rows", 11)
    r = report(out)
    assert (r["n_input"], r["n_output"], r["n_patched_0702"]) == (12, 6, 1)
    assert (r["n_093275_before"], r["n_093275_after"]) == (1, 0)
    assert [r["n_dropped_" + k] for k in ("z", "coordinates", "morphology", "mag_z")] == [2, 2, 1, 1]
    assert all(r["n_sanitized_mag_" + k] == 1 for k in ("g", "r", "z", "W1", "W2"))
    assert r["min_sampling_R"] >= 1525 and r["output_bytes"] == out.stat().st_size
    assert all(a["median_abs_dmag"] < 0.08 for a in r["photometric_closure"].values())
    with h5py.File(out) as f, h5py.File(other) as second:

        def same(key, ds):
            if isinstance(ds, h5py.Dataset):
                np.testing.assert_array_equal(ds[:], second[key][:])
                assert ds.shuffle and ds.compression_opts == 4

        f.visititems(same)
        c = f["catalog"]
        assert f.attrs["area_deg2"] == 1.5
        assert c["ID"].dtype == c["TARGETID"].dtype == np.dtype("i8")
        np.testing.assert_array_equal(c["ID"], BASE + np.array([0, 1, 2, 3, 10, 11]))
        assert c["TYPE"][:5].tolist() == [b"REX", b"EXP", b"DEV", b"SER", b"SER"]
        assert c["SHAPE_E1"][0] == c["SHAPE_E2"][0] == 0 and c["SERSIC"][0] == 1
        assert c["SERSIC"][2] == 6
        assert (c["RA"][3], c["DEC"][3], c["z"][3], c["SHAPE_R"][3]) == (152.0, 3.0, 0.7, 0.9)
        assert c["MAG_Z"][3] == pytest.approx(19.9)
        assert np.isnan(c["MAG_G"][4]) and np.isnan(c["MAG_W1"][5])
        assert c["MAG_G_ERR"][0] == c["MAG_Z_ERR"][5] == 0.05
        assert c["PRIOR_SOURCE"][:].tolist() == [0, 0, 1, 1, 0, 1]
        assert c["log_sfr"][1] == -9
        np.testing.assert_array_equal(c["Av"][:], c["Av_balmer"][:])
        lines = f["sed/emission_lines"]
        rows = np.flatnonzero(c["log_sfr"][:] > -6)
        np.testing.assert_array_equal(lines["source_row"], np.repeat(rows, 10))
        np.testing.assert_array_equal(lines["wave_rest_aa"], np.tile(route.route_b.WAVES, len(rows)))
        flux = lines["flux_cgs"][:].reshape(-1, 10)
        av = 2.5 * np.log10(flux[:, 6] / flux[:, 2] / 2.86) / (1.164 - 0.818)
        np.testing.assert_allclose(av, c["Av"][:][rows], atol=1e-12)
        assert f["sed/continuum_basis"].shape == (25, 4001)
        wave = f["sed/continuum_wavelength_rest_aa"][:]
        spectrum = f["sed/continuum_coeffs"][:].astype(float) @ f["sed/continuum_basis"][:]
        for b, pivot in zip("GRZ", [4770, 6231, 9134]):
            for row in range(4):
                w = np.linspace(0.94, 1.06, 101) * pivot / (1 + c["z"][row])
                fnu = np.trapezoid(np.interp(w, wave, spectrum[row]), w) / np.ptp(w)
                assert 23.9 - 2.5 * np.log10(fnu) == pytest.approx(c["MAG_" + b][row], abs=0.08)


def test_exclude_survey_and_export(tmp_path, bank):
    srcdir = tmp_path / "inputs"
    srcdir.mkdir()
    sources = [legacy(srcdir / f"seedcat2_0420_0_{s}.hdf5", [0, 1, 2, 3]) for s in ("MzLS", "DECaLS")]
    patches = [legacy(srcdir / f"seedcat2_0702_0_{s}.hdf5", [3], True) for s in ("MzLS", "DECaLS")]
    out = tmp_path / "out"
    run(
        bank,
        srcdir,
        out,
        "--patch-catalog",
        *reversed(patches),
        "--patch-mode",
        "exclude",
        "--emit-gravity-array-pbs",
    )
    for src, patch in zip(sources, patches):
        path = out / (src.stem + "_modern.hdf5")
        assert report(path)["n_dropped_0702"] == 1 and report(path)["patch_catalog"] == str(patch)
        with h5py.File(path) as h, h5py.File(out / (patch.stem + "_modern.hdf5")) as p:
            assert h["catalog/ID"][:].tolist() + p["catalog/ID"][:].tolist() == list(
                range(BASE, BASE + 4)
            )
    pbs = out / "recalibrate_seedcat2_gravity_array.pbs"
    subprocess.run(["bash", "-n", pbs], check=True)
    assert "#PBS -t 1-2768" in pbs.read_text()
    for task, src in zip(("1", "1385"), sources):
        env = dict(
            os.environ,
            PBS_O_WORKDIR=str(ROOT),
            PBS_ARRAYID=task,
            SEEDCAT2_ROOT=str(srcdir),
            PRIOR_BANK=str(bank),
            OUTPUT_DIR=str(tmp_path / "pbs"),
            PYTHON=sys.executable,
        )
        subprocess.run(["bash", pbs], check=True, env=env)
        assert report(tmp_path / "pbs" / (src.stem + "_modern.hdf5"))["n_dropped_0702"] == 1


def test_live_cess_and_validator(bank, tmp_path):
    src = legacy(tmp_path / "seedcat2_0420_0_DECaLS.hdf5", [0, 1, 2, 10, 11])
    out = run(bank, src, tmp_path / "shards", "--k-neighbors", 1)
    config = load_config(preset="csst_1d_v11")
    with h5py.File(out) as f:
        adapter = ModernCatalogAdapter(f)
        data = adapter.read(slice(None), config)
        assert not data.invalid_lines and len(data.lines) > 0
        assert np.isfinite(data.flux).all()
    with pytest.warns(RuntimeWarning, match="Template LSF is broader"):
        product = simulate_file(
            out.parent, out.name, output_dir=tmp_path / "sim", config=config, seed=42
        )
    with h5py.File(product) as f:
        assert len(f["catalog/data_mask"]) == 5
        assert np.all(f["catalog/data_mask"][:] != 2)
    assert validator.main([str(out), "--format", "modern_hdf5", "--no-fail-exit"]) == 0
    d = validator.load_catalog(out, dust_source="sed")
    with h5py.File(out) as h:
        np.testing.assert_allclose(d.av, h["catalog/Av"][:])


def test_line_free_basis_and_split(tmp_path, bank):
    wave = np.geomspace(750.0, 55000.0, 8001)
    template = (5500.0 / wave[:, None]) ** np.arange(1, 6)
    lines = np.zeros_like(template)
    lines[2500:2510] = 500.0
    tpl = tmp_path / "synthetic.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(wave, name="WAVE"),
            fits.ImageHDU(template + lines, name="FLUX"),
            fits.ImageHDU(lines, name="LINEFLUX"),
        ]
    ).writeto(tpl)
    src = legacy(tmp_path / "seedcat2_0420_0_DECaLS.hdf5", [0, 1, 2, 10, 11])
    other = legacy(tmp_path / "seedcat2_0420_1_DECaLS.hdf5", [11, 0, 2])
    a = run(bank, src, tmp_path / "a", "--templates", tpl, "--chunk-rows", "2")
    b = run(bank, other, tmp_path / "b", "--templates", tpl)

    class Options:
        templates = tpl
        z_min, z_max = 0.002, 2.5

    wave_b, basis_b, *_ = route.route_b.continuum(Options)
    with h5py.File(a) as f, h5py.File(b) as g:
        np.testing.assert_array_equal(f["sed/continuum_basis"], basis_b)
        np.testing.assert_array_equal(f["sed/continuum_wavelength_rest_aa"], wave_b)
        for key in (
            "catalog/log_mstar",
            "catalog/log_sfr",
            "catalog/log_z_solar",
            "sed/continuum_coeffs",
        ):
            np.testing.assert_array_equal(f[key][:][[4, 0, 2]], g[key][:])
        la, lb = f["sed/emission_lines"], g["sed/emission_lines"]
        for j, i in enumerate([4, 0, 2]):
            np.testing.assert_array_equal(
                la["flux_cgs"][:][la["source_row"][:] == i], lb["flux_cgs"][:][lb["source_row"][:] == j]
            )


def test_matching_color_only_and_sfr_scaling(tmp_path, bank):
    src = legacy(tmp_path / "seedcat2_0420_0_MzLS.hdf5", [0])
    with h5py.File(src, "r+") as h:
        names = h["parameters_name"].asstr()[:].tolist()
        for name, m in zip(("MAG_G", "MAG_R", "MAG_Z"), (20.0, 19.5, 19.0)):
            h["parameters"][0, names.index(name)] = m
    with h5py.File(bank, "r+") as h:
        d = h["desi"]
        d["z"][:] = 0.1
        d["M_z"][:] = 19.0 - COSMO.distmod(0.1).value
        d["g_minus_r"][:] = [0.5, 0.5 - (0.039 + 0.034) * 0.5]
        d["r_minus_z"][:] = [0.5, 0.5 + (0.034 + 0.017) * 0.5]
        d["log_sfr"][:] = [0.1, 0.5]
        d["log_mstar"][:] = [9.0, 10.0]
    for survey in ("mzls", "decals"):
        extra = ("--mzls-color-term",) if survey == "mzls" else ()
        out = run(bank, src, tmp_path / survey, "--survey", survey, "--k-neighbors", "1", *extra)
        with h5py.File(out) as f:
            c = f["catalog"]
            assert [c["MAG_" + b][0] for b in "GRZ"] == [20.0, 19.5, 19.0]
            delta = 0.4 * 0.017 * 0.5 if survey == "mzls" else 0.0
            assert c["log_mstar"][0] == pytest.approx((10 if survey == "mzls" else 9) + delta, abs=1e-6)
            assert c["log_sfr"][0] == pytest.approx(
                (0.5 if survey == "mzls" else 0.1) + delta, abs=1e-6
            )


def test_empty_and_atomic_failure(tmp_path, bank):
    src = legacy(tmp_path / "seedcat2_0420_0_MzLS.hdf5", [4, 5])
    out = run(bank, src, tmp_path / "empty", "--chunk-rows", "1")
    assert report(out)["n_output"] == 0
    with h5py.File(out) as f:
        assert f["sed/continuum_coeffs"].shape == (0, 25)
        assert f["sed/emission_lines/flux_cgs"].shape == (0,)
    with h5py.File(src, "r+") as h:
        del h["parameters"]
    before = out.read_bytes()
    with pytest.raises(KeyError):
        run(bank, src, out.parent)
    assert out.read_bytes() == before
    assert len(list(out.parent.iterdir())) == 2
