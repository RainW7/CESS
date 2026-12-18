"""WP-3A.2a synthetic projection, radiometry and CESS integration checks."""
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table

from cess.config.loader import load_config
from cess.io.catalog_adapter import ModernCatalogAdapter
from cess.pipeline.standard import simulate_file


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = _script("prepare_desi_modern_catalog")
validator = _script("validate_intrinsic_catalog")
BASE = 2 ** 54
WAVES = np.array(
    [3726.03, 3728.81, 4861.33, 4958.91, 5006.84, 6548.05, 6562.81, 6583.45, 6716.44, 6730.82]
)
AGE = np.arange(1.0, 6.0)


def _fits(path, **tables):
    fits.HDUList(
        [fits.PrimaryHDU(), *[fits.BinTableHDU(Table(data), name=k) for k, data in tables.items()]]
    ).writeto(path)
    return path


def _fast(path, idx, merged=False):
    idx = np.asarray(idx)
    ids = BASE + idx
    ones = np.ones(len(idx))
    meta = dict(
        TARGETID=ids,
        RA=10.0 + idx,
        DEC=ones,
        Z=0.1 + idx * 0.001,
        SPECTYPE=np.repeat("GALAXY", len(idx)),
        ZWARN=ones * 0,
        DELTACHI2=ones * 50,
        TSNR2_BGS=ones * 10,
        HEALPIX=idx,
        FLUX_G=20 * ones,
        FLUX_R=30 * ones,
        FLUX_Z=40 * ones,
    )
    phot = dict(
        TARGETID=ids,
        LOGMSTAR=10 + idx * 0.01,
        SFR=ones * 2,
        TAUV=idx / 10,
        COEFF=np.tile(AGE / 10, (len(idx), 1)).astype("f4"),
        DN4000=ones * 1.4,
        ZZSUN=-0.2 * ones,
    )
    lines = dict(
        TARGETID=ids,
        APERCORR=2 * ones,
        APERCORR_G=ones * 1.5,
        APERCORR_R=ones * 1.9,
        APERCORR_Z=ones * 3,
    )
    for j, line in enumerate(prep.LINES):
        lines[line + "_FLUX"] = ones * (j + 1) + idx
        lines[line + "_SIGMA"] = ones * [0, np.nan, 10, 1000, 70, 80, 90, 100, 110, 120][j]
    if len(idx) > 10:
        meta["TSNR2_BGS"][0] = 0
        phot["LOGMSTAR"][0] = -88
    if merged:
        return _fits(path, MERGED={**meta, **phot, **lines})
    return _fits(path, METADATA=meta, SPECPHOT=phot, FASTSPEC=lines)


def _tractor(path, idx):
    ids = BASE + np.asarray(idx)
    ones = np.ones(len(idx))
    return _fits(
        path,
        TRACTORPHOT=dict(
            TARGETID=ids,
            TYPE=np.repeat("EXP ", len(idx)),
            SERSIC=ones,
            SHAPE_R=0.3 + 0.03 * np.array(idx),
            SHAPE_E1=ones * 0.2,
            SHAPE_E2=ones * 0.0,
            PSFSIZE_R=ones * 1.1,
        ),
    )


def _templates(path):
    wave = np.geomspace(900, 25000, 5200)
    continuum = 1e-10 * (wave[:, None] / 5000) * AGE
    line = np.zeros_like(continuum)
    line[np.abs(wave - 6563) < 10] = 1e-7
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(continuum + line, name="FLUX"),
            fits.ImageHDU(line, name="LINEFLUX"),
            fits.ImageHDU(wave, name="WAVE"),
        ]
    ).writeto(path)
    return path


def _run(out, fast, *args):
    assert prep.main(["--output-dir", str(out), "--fastspec", str(fast), *map(str, args)]) == 0
    return json.loads((out / "desi_modern_manifest.json").read_text())


def test_streaming_64bucket_join_and_modern_adapter_roundtrip(tmp_path):
    fast = _fast(tmp_path / "fast.fits", [7, *np.random.default_rng(17).permutation(31)])
    tractor = _tractor(tmp_path / "tractor.fits", [99, 7, *range(29, -1, -1)])
    out = tmp_path / "out"
    report = _run(
        out,
        fast,
        "--tractor",
        tractor,
        "--templates",
        _templates(tmp_path / "basis.fits"),
        "--buckets",
        8,
        "--read-chunk-rows",
        7,
        "--shard-size",
        12,
        "--area-deg2",
        17,
        "--bgs-clean",
    )
    assert report["duplicates"] == dict(primary=0, fastspec=1, tractor=1)
    assert report["tractor_matched"] == 30 and report["output_rows"] == 31
    assert len(report["buckets"]) == 8 and len(report["shards"]) >= 3
    assert report["peak_rss_mb"] > 0 and report["wall_seconds"] > 0
    assert not list(out.glob("*staging*")) and not list(out.glob("*.tmp"))
    config = load_config(preset="csst_1d_v11")
    seen = []
    area = 0
    for shard in report["shards"]:
        path = out / shard["file"]
        assert path.stat().st_size == shard["size_bytes"]
        with h5py.File(path) as h:
            area += h.attrs["area_deg2"]
            adapter = ModernCatalogAdapter(h)
            n, width, _ = adapter.dimensions()
            assert 0 < n == shard["rows"] <= 12
            assert h["sed/continuum_basis"].shape == (25, width)
            assert h["sed/continuum_coeffs"].dtype == np.dtype("float32")
            data = adapter.read(slice(None), config)
            k = adapter.ids - BASE
            seen.extend(k)
            c = h["catalog"]
            assert c["TYPE"].dtype == np.dtype("S4")
            assert np.all(c["TYPE"][:] == np.where(k < 30, b"EXP", b""))
            np.testing.assert_allclose(c["SHAPE_R"][:], np.where(k < 30, 0.3 + 0.03 * k, np.nan))
            np.testing.assert_allclose(c["log_mstar"][:], 10 + 0.01 * k + 2 * np.log10(100 / 70))
            np.testing.assert_allclose(c["log_sfr"][:], np.log10(2 * (100 / 70) ** 2))
            np.testing.assert_allclose(c["Av"][:], k * 0.10857362047581294)
            z = 0.1 + k * 0.001
            np.testing.assert_allclose(data.redshift, z)
            w = data.wave
            assert np.min(w[:-1] / np.diff(w)) >= 1500
            u = w / 1.0e4
            dust = 1 + 2.659 / 4.05 * np.where(
                u < 0.63, -2.156 + 1.509 / u - 0.198 / u ** 2 + 0.011 / u ** 3, -1.857 + 1.04 / u
            )
            dl = FlatLambdaCDM(H0=100, Om0=0.3).luminosity_distance(z).value
            flam = (
                5.5e-10
                * (w / 5000)
                * np.exp(-k[:, None] / 10 * dust)
                * (1e10 * (1e-5 / dl) ** 2 / (1 + z))[:, None]
            )
            truth = flam * (w * (1 + z[:, None])) ** 2 / (2.99792458e18 * 1e-29)
            np.testing.assert_allclose(data.flux, truth, rtol=0.01, atol=0)
            lines = h["sed/emission_lines"]
            np.testing.assert_array_equal(lines["source_row"], np.repeat(np.arange(n), 10))
            np.testing.assert_array_equal(lines["wave_rest_aa"], np.tile(WAVES, n))
            np.testing.assert_allclose(
                lines["flux_cgs"][:].reshape(n, 10),
                (k[:, None] + np.arange(1, 11)) * 2e-17,
                rtol=1e-14,
                atol=0,
            )
            np.testing.assert_array_equal(
                lines["sigma_kms"], np.tile([60, 60, 20, 600, 70, 80, 90, 100, 110, 120], n)
            )
            assert len(data.lines) == n and not data.invalid_lines
    assert sorted(seen) == list(range(31))
    assert area == pytest.approx(17.0)
    shard = min(report["shards"], key=lambda s: s["rows"])
    # The stock preset explicitly assumes upstream BayeSED smoothing (R=300).
    with pytest.warns(
        RuntimeWarning, match=r"Template LSF is broader than requested G[UV] LSF"
    ) as caught:
        product = simulate_file(out, shard["file"], output_dir=tmp_path / "sim", config=config, seed=42)
    assert len(caught) == 2
    assert all(
        any(f"requested {band} LSF" in str(item.message) for item in caught) for band in ["GU", "GV"]
    )
    with h5py.File(product) as h:
        assert np.all(h["catalog/data_mask"][:] != 2)
    # The synthetic continuum has no upstream broadening.
    config["template_lsf"] = {"mode": "delta"}
    product = simulate_file(out, shard["file"], output_dir=tmp_path / "delta", config=config, seed=42)
    with h5py.File(product) as h:
        assert len(h["catalog/data_mask"]) == shard["rows"]
        assert np.all(h["catalog/data_mask"][:] != 2)


def test_lightcone_stage3b_three_way_join(tmp_path):
    fast = _fast(tmp_path / "merged.fits", [3, 4, 6, 2], True)
    tractor = _tractor(tmp_path / "t.fits", [6, 2, 5])
    k = np.array([6, 5, 3, 2, 6])
    cone = _fits(
        tmp_path / "lc.fits",
        BGS=dict(
            TARGETID=BASE + k,
            RA=100.0 + k,
            DEC=-k,
            Z=0.2 + 0.01 * k,
            halo_id=2 * BASE + k,
            M_halo=k * 1.0e12,
            V_max=k * 10,
            V_circ=k * 5,
        ),
    )
    for flag in [False, True]:
        out = tmp_path / str(flag)
        report = _run(
            out,
            fast,
            "--lightcone",
            cone,
            "--tractor",
            tractor,
            "--read-chunk-rows",
            2,
            "--keep-staging",
            *(["--require-tractor"] if flag else []),
        )
        assert report["duplicates"]["primary"] == 1
        assert len(report["buckets"]) == 64 and report["fastspec_unmatched"] == 1
        assert report["tractor_match_rate"] == pytest.approx(2 / 3)
        assert list(Path(report["staging_dir"]).glob("bucket_*.h5"))
        with h5py.File(out / report["shards"][0]["file"]) as h:
            c = h["catalog"]
            j = c["TARGETID"][:] - BASE
            assert sorted(j) == ([2, 6] if flag else [2, 3, 6])
            for name, v in dict(
                halo_id=2 * BASE + j,
                M_halo=j * 1.0e12,
                V_max=j * 10,
                V_circ=j * 5,
                RA=100.0 + j,
                DEC=-j,
                z=0.2 + 0.01 * j,
            ).items():
                np.testing.assert_array_equal(c[name], v)
            assert h["sed/continuum_basis"].shape[0] == 6
            assert np.isfinite(ModernCatalogAdapter(h).read(slice(None), {}).flux).all()


def test_sersic_gas_corr_aperture_mode(tmp_path):
    fraction = prep.sersic_fiber_enclosed_fraction
    re = np.array([0.0, 1.0e-7, 0.15, 0.5, 1.0, 2.0, 4.0])
    f = fraction(re, 1.0, 0.6, 1.1)
    assert np.all(np.diff(f[1:]) < 0)
    np.testing.assert_allclose(f[:2], 1 - np.exp(-4 * np.log(2) * (0.75 / 1.1) ** 2), rtol=1.0e-7)
    assert np.all(np.diff(f[1:] / fraction(1.25 * re[1:], 1.0, 0.6, 1.1)) > 0)
    # n=0.5 is Gaussian. Convolution adds the two variances.
    np.testing.assert_allclose(
        fraction(re, 0.5, 1.0, 1.1),
        1 - np.exp(-np.log(2) * 0.75 ** 2 / (re ** 2 + (0.55) ** 2)),
        rtol=1e-7,
    )
    fast = _fast(tmp_path / "fast.fits", [1, 2, 3])
    tractor = _tractor(tmp_path / "t.fits", [1, 2, 3])
    report = _run(
        tmp_path,
        fast,
        "--tractor",
        tractor,
        "--aperture-mode",
        "sersic_gas_corr",
        "--gas-size-ratio",
        1.25,
    )
    with h5py.File(tmp_path / report["shards"][0]["file"]) as h:
        c = h["catalog"]
        re = c["SHAPE_R"][:]
        np.testing.assert_allclose(
            c["apercorr_applied_factor"],
            2 * fraction(re, 1, 2 / 3, 1.1) / fraction(1.25 * re, 1, 2 / 3, 1.1),
        )


def test_validate_intrinsic_catalog_fastspecfit_v4_tauv_and_balmer(tmp_path):
    path = _fast(tmp_path / "fast.fits", [1, 2, 3])
    with fits.open(path, mode="update") as h:
        h["FASTSPEC"].data["HALPHA_FLUX"] = [4.0, 5.0, 100.0]
        h["FASTSPEC"].data["HBETA_FLUX"] = [1.0, 0.0, 1.0]
    d = validator.load_catalog(path, H0=70)
    np.testing.assert_allclose(d.av, 1.0857362047581294 * np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(d.log_mstar, np.array([10.01, 10.02, 10.03]) + 2 * np.log10(100 / 70))
    np.testing.assert_allclose(d.log_sfr, np.log10(2) + 2 * np.log10(100 / 70))
    expected = [2.5 * np.log10(4 / 2.86) / (4.598 - 3.326) * 4.05, np.nan, 5.0]
    d = validator.load_catalog(path, dust_source="balmer", fastspec_h=0.7)
    np.testing.assert_allclose(d.av, expected)
    np.testing.assert_allclose(d.log_sfr, np.log10(2))
    output = tmp_path / "report.json"
    assert (
        validator.main(
            [
                str(path),
                "--output-json",
                str(output),
                "--fastspec-h",
                "1.0",
                "--H0",
                "80",
                "--dust-source",
                "balmer",
                "--no-fail-exit",
            ]
        )
        == 0
    )
    meta = json.loads(output.read_text())["metadata"]
    assert meta["fastspec_h"] == 1 and meta["fastspec_shift_dex"] == pytest.approx(
        2 * np.log10(100 / 80)
    )
    assert meta["dust_source"] == "balmer" and meta["balmer_av_rows"] == 2


def test_projection_alignment_and_cleanup(tmp_path):
    path = _fast(tmp_path / "bad.fits", [0, 1, 2])
    with fits.open(path, mode="update") as h:
        h["SPECPHOT"].data["TARGETID"][-1] += 1
    with pytest.raises(ValueError, match="Misaligned TARGETID"):
        _run(tmp_path, path, "--read-chunk-rows", 2)
    assert not list(tmp_path.glob("*staging*"))
    assert not list(tmp_path.glob("*shard*"))


def test_signed_ids_clean_selection_and_sparse_lines(tmp_path):
    path = _fast(tmp_path / "one.fits", [0, 1, 2, 3, 4, 5, 6, 7, 8], True)
    with fits.open(path, mode="update") as h:
        t = h[1].data
        t["TARGETID"][:3] = [-(2 ** 63), -17, 17]
        t["SPECTYPE"][3] = "STAR"
        t["ZWARN"][4] = 1
        t["DELTACHI2"][5] = 40
        t["Z"][6:8] = [0.005, 0.65]
        t["DEC"][8] = np.nan
        t["HALPHA_FLUX"][:3] = [0, np.nan, -1]
    report = _run(
        tmp_path, path, "--bgs-clean", "--buckets", 7, "--keep-staging", "--aperture-mode", "apercorr_g"
    )
    assert report["output_rows"] == 3 and report["shards"][0]["lines"] == 27
    for target in [-(2 ** 63), -17, 17]:
        with h5py.File(Path(report["staging_dir"]) / f"bucket_{abs(target)%7:02d}.h5") as h:
            assert target in h["fastspec/rows"]["TARGETID"]
    with h5py.File(tmp_path / report["shards"][0]["file"]) as h:
        np.testing.assert_allclose(h["catalog/apercorr_applied_factor"], 1.5)
        assert 6562.81 not in h["sed/emission_lines/wave_rest_aa"][:]
        data = ModernCatalogAdapter(h).read(slice(None), {})
        for i, z in enumerate(data.redshift):
            np.testing.assert_allclose(
                np.interp(prep.ANCHORS / (1 + z), data.wave, data.flux[i]),
                3.631 * np.array([20.0, 30.0, 40.0]),
                rtol=0.001,
            )


def test_balmer_default_fallback_and_explicit_av(tmp_path):
    path = _fits(
        tmp_path / "fallback.fits",
        FASTSPEC=dict(
            Z=[0.1, 0.2],
            LOGMSTAR=[10.0, 10.0],
            SFR=[1.0, 1.0],
            HALPHA_FLUX=[4.0, 4.0],
            HBETA_FLUX=[1.0, 0.0],
        ),
    )
    d = validator.load_catalog(path, H0=70)
    np.testing.assert_allclose(d.av, [2.5 * np.log10(4 / 2.86) / 1.272 * 4.05, np.nan])
    for H0 in [70.0, 70.0, 80.0]:
        validator.validate_catalog(d, H0=H0)
        np.testing.assert_allclose(d.log_sfr, 2 * np.log10(100 / H0))
    path = _fits(
        tmp_path / "explicit.fits",
        FASTSPEC=dict(Z=[0.1], AV=[1.2], TAUV=[0.5], HALPHA_FLUX=[4.0], HBETA_FLUX=[1.0]),
    )
    np.testing.assert_allclose(validator.load_catalog(path).av, 1.2)


def test_native_grid_multiple_inputs_and_no_aperture(tmp_path):
    first = _fast(tmp_path / "first.fits", [1, 3])
    second = _fast(tmp_path / "second.fits", [2, 3], True)
    basis = _templates(tmp_path / "basis.fits")
    with fits.open(basis, mode="update") as h:
        wave = h["WAVE"].data.copy()
        h["FLUX"].data[:] -= h["LINEFLUX"].data
        del h["LINEFLUX"]
    report = _run(
        tmp_path,
        first,
        second,
        "--templates",
        basis,
        "--max-wave-knots",
        0,
        "--aperture-mode",
        "none",
        "--shard-size",
        3,
        "--area-deg2",
        1.5,
    )
    assert report["duplicates"]["fastspec"] == 1
    assert not report["template_lineflux_subtracted"]
    assert len(report["shards"]) == 1
    with h5py.File(tmp_path / report["shards"][0]["file"]) as h:
        np.testing.assert_array_equal(h["sed/continuum_wavelength_rest_aa"], wave)
        np.testing.assert_array_equal(h["catalog/apercorr_applied_factor"][:], np.ones(3))
        assert h.attrs["area_deg2"] == 1.5
        assert h["sed/emission_lines/flux_cgs"][0] == 2e-17


def test_dust_interpolation_over_full_range():
    k = prep._calzetti(np.geomspace(900.0, 25000.0, 501))
    for high in [False, True]:
        tau = np.linspace(0, 1.5, 3001) + 1.5 * high
        grid, _ = prep._dust_table(high)
        basis = np.exp(-grid[:, None] * k).astype("f4")
        weights = prep._dust_weights(tau, high).astype("f4")
        approx = weights.astype(float) @ basis.astype(float)
        assert np.max(abs(approx / np.exp(-tau[:, None] * k) - 1)) < 0.01


def test_balmer_mode_requires_positive_pair(tmp_path):
    path = _fits(
        tmp_path / "missing.fits",
        FASTSPEC=dict(
            Z=[0.1], LOGMSTAR=[10.0], SFR=[1.0], AV=[1.2], HALPHA_FLUX=[4.0], HBETA_FLUX=[0.0]
        ),
    )
    d = validator.load_catalog(path, dust_source="balmer")
    assert np.isnan(d.av[0])
    assert validator.gate1(d, np.array([41.3]), 41.3)["status"] == "SKIPPED"
