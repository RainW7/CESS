"""Sampling and live CESS 1.1.0 smoke tests for Route B."""

import json
import subprocess
import h5py
import numpy as np
import pytest
from test_prepare_cosmos2020_modern_catalog import farmer, prep
import run_cosmos2020_csst_forecast as fc


@pytest.mark.parametrize("target", [1, 7, 73, 4000])
def test_strata(target):
    rng = np.random.default_rng(111)
    z = rng.uniform(0.01, 2, 501)
    mag = rng.normal(23, 2, len(z))
    rows, w = fc.stratified_sample(z, mag, target, 17)
    assert len(np.unique(rows)) == len(rows) == min(target, len(z))
    assert np.all(w >= 1) and w.sum() == pytest.approx(len(z), rel=1e-14)
    assert np.array_equal(rows, fc.stratified_sample(z, mag, target, 17)[0])


@pytest.mark.parametrize("target", [1, 12, 120, 4000])
def test_flux_strata(target):
    rng = np.random.default_rng(222)
    z = rng.uniform(0.01, 2, 501)
    max_f = 10.0 ** rng.uniform(-18.0, -14.8, len(z))
    rows, w = fc.flux_stratified_sample(z, max_f, target, 19)
    assert len(np.unique(rows)) == len(rows) == min(target, len(z))
    assert np.all(w >= 1) and w.sum() == pytest.approx(len(z), rel=1e-13)
    assert np.array_equal(rows, fc.flux_stratified_sample(z, max_f, target, 19)[0])
    if target == 120:
        # All top-tier bright sources (>= 5e-16) get exact census w == 1
        top = max_f >= 5.0e-16
        if top.sum() <= 60:
            assert np.all(np.isin(np.flatnonzero(top), rows))
            assert np.allclose(w[np.isin(rows, np.flatnonzero(top))], 1.0)


def test_live(tmp_path):
    inputs, out = tmp_path / "shards", tmp_path / "out"
    prep.main(
        [
            "--input",
            farmer(tmp_path / "farmer.fits"),
            "--output-dir",
            str(inputs),
            "--shard-size",
            "22",
        ]
    )
    assert (
        fc.main(
            [
                "--shards",
                str(inputs),
                "--output-dir",
                str(out),
                "--target-n",
                "24",
                "--workers",
                "2",
                "--chunk-size",
                "12",
                "--emit-gravity-pbs",
            ]
        )
        == 0
    )
    assert len(list(out.rglob("*.hdf5"))) == 2 and not list(out.rglob("CSST_grism*"))
    assert not list(out.glob(".*"))
    report = json.loads(next(out.glob("*report.json")).read_text())
    assert report["parent_rows"] == 44 and report["sample_rows"] == 24
    assert next(out.glob("*.png")).stat().st_size > 10000
    assert next(out.glob("*.pdf")).read_bytes().startswith(b"%PDF")
    script = next(out.glob("*.pbs"))
    subprocess.run(["bash", "-n", script], check=True)
    assert "--mode full --keep-spectra" in script.read_text()
    snr = []
    counts = []
    for survey in ("wide", "deep"):
        s = report["surveys"][survey]
        assert s["config"]["expnum"] == (4 if survey == "wide" else 16)
        assert s["weight_sum"] == pytest.approx(44)
        counts.append(s["any_line"]["total"]["n"])
        with h5py.File(next(out.glob("*" + survey + "_summary.hdf5"))) as h:
            assert h["weight"][:].sum() == pytest.approx(44)
            assert h["ID"].compression_opts == 4
            assert h["photometry/observed_mag"].shape == (24, 7)
            assert h["zero_order/snr"].shape == (24, 3)
            assert np.isfinite(h["photometry/snr"][:]).any()
            assert np.count_nonzero(h["data_mask"][:] == 1) >= 23
            assert h["intrinsic_flux_OII3727"][:].max() > 0
            snr.append(np.nanmedian(h["forced/OII_3727/snr"][:]))
            for key in fc.SCIENCE:
                line = s["lines"][key]
                hit = (
                    (h[f"forced/{key}/snr"][:] >= 5)
                    & (h[f"blind/{key}/best_snr"][:] >= 5)
                    & h[f"forced/{key}/valid"][:]
                ).any(axis=1)
                assert line["total"]["error_deg2"] == pytest.approx(
                    np.linalg.norm(h["weight"][:][hit]) / 1.27
                )
                assert sum(line["dndz"]["n"]) == line["total"]["n"]
                assert "F_50" in line
                assert "Hayashi" in line["luminosity_function"]
    assert snr[1] > snr[0] and counts[1] >= counts[0] > 0


def test_full_archive_and_missing_bins(tmp_path):
    inputs, out = tmp_path / "inputs", tmp_path / "out"
    prep.main(
        [
            "--input",
            farmer(tmp_path / "input.fits", 12),
            "--output-dir",
            str(inputs),
            "--max-rows",
            "4",
        ]
    )
    fc.main(
        [
            "--shards",
            str(inputs / "*.hdf5"),
            "--output-dir",
            str(out),
            "--mode",
            "full",
            "--surveys",
            "wide",
            "--workers",
            "1",
            "--keep-spectra",
        ]
    )
    raw = list(out.rglob("CSST_grism*.hdf5"))
    assert len(raw) == 1
    with h5py.File(raw[0]) as product, h5py.File(next(out.glob("*summary.hdf5"))) as summary:
        np.testing.assert_array_equal(summary["weight"][:], np.ones(4))
        np.testing.assert_array_equal(summary["ID"][:], product["catalog/ID"][:])
        assert summary["data_mask"][0] == 2 and summary["Z_AB_GT_21"][0]
        for j, band in enumerate(fc.GRISMS):
            np.testing.assert_allclose(
                summary["zero_order/snr"][:, j], product[f"zero_order/{band}/snr"][:]
            )
            forced = product[f"lines/{band}/forced_lines"][:]
            for line, (name, _, _) in fc.LINES.items():
                rows = forced[forced["line_name"] == name]
                np.testing.assert_allclose(
                    summary[f"forced/{line}/flux"][:][rows["source_row"], j], rows["flux"]
                )
    report = json.loads(next(out.glob("*report.json")).read_text())
    assert report["surveys"]["wide"]["lines"]["Ha"]["eligible"]["n"] == 3
    assert not list(out.glob(".*"))


def test_completeness():
    curve = fc.ratio(
        np.array([-16.0, -15.0]),
        np.array([3.0, 7.0]),
        np.ones(2, bool),
        np.array([False, True]),
        np.array([-16.5, -15.5, -14.5, -13.5]),
    )
    assert fc.flux_limit(curve) == pytest.approx(10**-15.5, abs=1.0e-28)
    assert np.isnan(curve["value"][-1])
    curve["value"][:2] = 0
    assert fc.flux_limit(curve) is None
