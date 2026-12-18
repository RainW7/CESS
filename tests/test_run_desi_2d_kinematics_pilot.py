"""WP-3A.4b integration with the real GI renderers and estimators."""
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

from cess.io.catalog_adapter import ModernCatalogAdapter
import cess.slitless2d as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_desi_2d_kinematics_pilot as pilot

sys.path.pop(0)


def shard(path, n=12, start=2 ** 55, area=1.0, compact=False):
    i = np.arange(n)
    with h5py.File(path, "w") as h:
        h.attrs.update(area_deg2=area, H0=70.0, Om0=0.3, aperture_mode="apercorr")
        c = h.create_group("catalog")
        c["TARGETID"] = start + i
        c["TYPE"] = np.resize([b"EXP", b"SER", b"REX"], n)
        for k, x in dict(
            z=0.2,
            RA=34.0,
            DEC=-7.0,
            log_mstar=10.0,
            MAG_R=20.0,
            MAG_Z=19.0,
            SHAPE_R=0.40 if compact else 0.4 + 0.15 * (i % 7),
            SHAPE_E1=0.25,
            SHAPE_E2=0.0,
            SERSIC=1.0,
            PSFSIZE_R=1.25,
            APERCORR=2.0,
            apercorr_applied_factor=2.0,
        ).items():
            c[k] = np.broadcast_to(x, (n,))
        s = h.create_group("sed")
        wave = np.linspace(1000.0, 12500.0, 201)
        s["continuum_wavelength_rest_aa"] = wave
        s["continuum_basis"] = np.array([np.ones_like(wave), wave / 5000.0], dtype="f4")
        s["continuum_coeffs"] = np.column_stack([8.0 + i / 100.0, 2.0 + i / 90.0]).astype("f4")
        g = s.create_group("emission_lines")
        g["source_row"] = np.repeat(i, 5)
        g["wave_rest_aa"] = np.tile(pilot.REST, n)
        ha = 1.0e-14 + 0 * i if compact else (1.0 + i % 9) * 5.0e-16
        g["flux_cgs"] = np.outer(
            ha, [0.0, 1.0, 0.28, 0.0, 0.0] if compact else [0.1, 1.0, 0.28, 0.2, 0.15]
        ).ravel()
        g["sigma_kms"] = np.full(n * 5, 35.0)
    return path


def test_loader_selection_ratios_and_continuum(tmp_path):
    p = shard(tmp_path / "one.h5", 14)
    with h5py.File(p, "r+") as h:
        c = h["catalog"]
        c["z"][:2] = [0.02, 0.45]
        c["TYPE"][3] = b"DEV"
        c["SERSIC"][4] = 2.51
        c["SHAPE_R"][5] = 0.399
        c["MAG_R"][6] = np.inf
        c["MAG_Z"][7] = np.nan
        c["log_mstar"][8] = np.nan
        c["z"][9:11] = [0.019, 0.451]
        g = h["sed/emission_lines"]
        g["flux_cgs"][11 * 5 + 1] = 4.99e-16
        g["flux_cgs"][12 * 5 + 2 : 12 * 5 + 5] = [-1.0, np.nan, 0.0]
        c["APERCORR"][13] = 0.0
        adapter = ModernCatalogAdapter(h).read(slice(0, 3), {})
    disks, areas = pilot.load_parent([p])
    assert list(areas.values()) == [1.0]
    assert [d["row"] for d in disks] == [0, 1, 2, 12, 13]
    d = disks[0]
    assert d["id"] == 2 ** 55
    spec = pilot.continuum_spectrum(d)
    np.testing.assert_allclose(spec.wave_A, adapter.wave * 1.02)
    np.testing.assert_allclose(spec.fnu_ujy, adapter.flux[0], rtol=1e-13)
    assert spec.fnu_ujy[0] == pytest.approx(8.4)
    assert d["nii_to_ha"] == pytest.approx(0.38)
    assert d["sii_to_ha"] == pytest.approx(0.35)
    assert d["sii_doublet_ratio"] == pytest.approx(4 / 3)
    waves, f, names = pilot.line_specs(d)
    np.testing.assert_allclose(waves, np.array(pilot.REST) * 1.02)
    np.testing.assert_allclose(f, [0.1, 1.0, 0.28, 0.2, 0.15])
    assert names[1] == "Halpha"
    assert pilot.line_specs(disks[-2])[1][2:] == (0.0, 0.0, 0.0)
    assert disks[-1]["scale"] is None
    star_frac = pilot.sersic_fiber_enclosed_fraction(0.4, 1.0, 0.6, 1.25)
    gas_frac = pilot.sersic_fiber_enclosed_fraction(0.5, 1.0, 0.6, 1.25)
    assert d["scale"] == pytest.approx(np.clip(star_frac / gas_frac, 1.0, 2.5))


def test_rex_isotropic_and_ht_disjoint(tmp_path):
    paths = [shard(tmp_path / f"test{k}.h5", 600, start=2 ** 55 + 600 * k, area=k + 1.0) for k in range(2)]
    disks, areas = pilot.load_parent(paths)
    assert sum(areas.values()) == 3.0
    rex = [d for d in disks if d["kind"] == "REX"]
    assert len(rex) == 400
    assert all(d["inclination_decoupled"] and d["morph_axis_ratio"] == 1 and d["v2"] != 0 for d in rex)
    cosine = np.cos(np.deg2rad([d["kinematic_inclination_deg"] for d in rex]))
    assert np.all((cosine >= 0) & (cosine < 1))
    assert np.mean(cosine) == pytest.approx(0.5, abs=0.05)
    assert np.mean(cosine ** 2) == pytest.approx(1 / 3, abs=0.05)
    for sizes in ((1, 2), (12, 17), (90, 130), (600, 600)):
        cal, val = pilot.sample_parent(disks, *sizes, seed=22)
        assert set(d["id"] for d in cal).isdisjoint(d["id"] for d in val)
        for draw, n in zip((cal, val), sizes):
            assert len({d["id"] for d in draw}) == n
            assert sum(d["weight"] for d in draw) == pytest.approx(len(disks))
        assert [d["id"] for d in val] == [d["id"] for d in pilot.sample_parent(disks, *sizes, seed=22)[1]]
    with pytest.raises(ValueError, match="unique"):
        pilot.sample_parent(disks, 601, 600, seed=1)


def test_official_distortion():
    spec = sl.measure_nominal_distortion_residuals((1,))
    assert "FieldDistModel_v2.0" in spec.source
    assert 0 < np.hypot(spec.post_affine_rms_dx_pix, spec.post_affine_rms_dy_pix) < 1e-3
    draw = sl.nominal_distortion_perturbation(chip_id=1, spec=spec, rng=sl.deterministic_rng(123))
    assert np.isfinite(draw["j_residual"]).all()
    assert np.hypot(draw["dx_pix"], draw["dy_pix"]) < 1e-3


def test_mini(tmp_path):
    path = shard(tmp_path / "mini.hdf5", 6, compact=True)
    donors = tmp_path / "donors.h5"
    with h5py.File(donors, "w") as h:
        for k, x in dict(
            MAG_I=[21.0, 23.0, 24.0], z=0.3, SHAPE_R=0.24, SERSIC=1.0, SHAPE_E1=0.1, SHAPE_E2=0.0
        ).items():
            h["catalog/" + k] = np.broadcast_to(x, (3,))
    counts = "cal-rot val-rot cal-static val-static mismatch reg crowd clump-map".split()
    pilot.main(
        [
            "--input-shards",
            str(path),
            "--output-dir",
            str(tmp_path),
            "--workers",
            "1",
            "--cosmos-shards",
            str(donors),
            "--psf-mode",
            "gaussian",
            "--no-field-distortion",
            *[s for k in counts for s in ("--n-" + k, "1")],
        ]
    )
    prefix = tmp_path / pilot.PREFIX
    report = json.loads(Path(str(prefix) + "_report.json").read_text(), parse_constant=pytest.fail)
    with Path(str(prefix) + "_records.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    assert not [r.get("error") for r in rows if r["status"] == "failed"]
    assert report["survey"]["per_roll_s"] == 300 and report["survey"]["total_s"] == 600
    assert report["crowding"]["total_s"] == 4000
    assert report["sampling"]["disjoint"]
    cal = report["calibration"]
    assert len(cal["cohort_diagnostics"]) == 5
    assert all(x["n_total"] == 1 for x in cal["cohort_diagnostics"].values())
    assert np.isfinite(cal["best_rule"]["max_discordance"])
    assert cal["best_metrics"]["static_fpr"] <= 0.02
    assert cal["best_metrics"]["mismatch_accept_rate"] <= 0.05
    for summary in report["validation"].values():
        assert set(summary) == {"all_opportunities", "valid_fits", "q_selected", "static_controls"}
        assert summary["all_opportunities"]["n_total"] == summary["static_controls"]["n_static_total"] == 1
    assert report["registration"]["population"]["unweighted"]["static_controls"]["n_static_total"] == 1
    assert all(r["selected_q"] == "" for r in rows if r["split"] == "calibration")
    assert all(len(json.loads(r["z_soft_by_fs"])) == 3 for r in rows if r["method"] == "smooth")
    paired = [r for r in rows if r["split"] == "validation" and r["cohort"] == "rotator"]
    assert len(paired) == 2 and paired[0]["id"] == paired[1]["id"]
    assert float(paired[0]["flux_scale"]) == 1 and float(paired[1]["flux_scale"]) != 1
    assert all(a["weight_sum"] == 6 for a in report["aperture"]["arms"].values())
    assert report["clumpy"]["common_q"]["n_matched"] == 1
    assert next(r["n_basis_atoms"] for r in rows if r["method"] == "dense") == "178"
    for name in pilot.STRATEGIES:
        assert report["crowding"][name]["n"] == 1
        r = next(r for r in rows if r["method"] == name)
        assert int(r["n_catalog"]) > 0 and int(r["n_contaminants"]) > 0
    assert Path(str(prefix) + "_diagnostics.png").read_bytes().startswith(b"\x89PNG")
    assert Path(str(prefix) + "_diagnostics.pdf").read_bytes().startswith(b"%PDF")
    assert sum(p.stat().st_size for p in tmp_path.glob(pilot.PREFIX + "*")) < 5_000_000


def test_failures_stay_in_weighted_denominators():
    rows = [
        dict(true_v2_km_s=80.0, v2re_km_s=85.0, ok=True, selected_q=True, weight=2.0),
        dict(true_v2_km_s=-100.0, status="failed", ok=False, selected_q=False, weight=8.0),
        dict(true_v2_km_s=0.0, status="failed", ok=False, selected_q=False, weight=1.0),
        dict(true_v2_km_s=0.0, v2re_km_s=120.0, ok=True, selected_q=True, weight=3.0),
    ]
    summaries = pilot.population(rows)
    assert summaries["unweighted"]["all_opportunities"]["yield_all"] == 0.5
    w = summaries["ht_weighted"]
    assert w["all_opportunities"]["yield_all"] == 0.2
    assert w["q_selected"]["accuracy_given_q"] == 1
    assert w["static_controls"]["fpr_all"] == 0.75
    assert w["static_controls"]["fpr_valid"] == 1
    lo, hi = w["all_opportunities"]["yield_all_ci95"]
    assert 0 < lo < 0.2 < hi < 1
    assert json.dumps(pilot.finite([np.nan, np.inf, -np.inf]), allow_nan=False) == "[null, null, null]"


def test_unequal_cohort_draws_and_paired_injection(tmp_path):
    from argparse import Namespace

    path = shard(tmp_path / "many.hdf5", 64)
    disks, _ = pilot.load_parent([path])
    args = Namespace(
        n_cal_rot=5,
        n_val_rot=11,
        n_cal_static=10,
        n_val_static=7,
        n_mismatch=4,
        n_reg=3,
        n_crowd=2,
        n_clump_map=2,
        seed=42,
        psf_mode="csst_optical_2d",
        apply_field_distortion=True,
        survey_depth="deep",
    )
    jobs = list(pilot.jobs(disks, args, None))
    for split in ("calibration", "validation"):
        for cohort in ("rotator", "static"):
            assert sum(w[cohort] for _, s, w, *_ in jobs if s == split and cohort in w) == pytest.approx(
                len(disks)
            )
    assert all(
        "rotator" in w and s == "validation" for _, s, w, *_ in jobs if "crowding" in w or "clump" in w
    )
    d = disks[0]
    views = pilot.templates(d, args)
    r0, r1 = [v["renderer"] for v in views]
    assert r0.total_time_s == r1.total_time_s == 2000
    assert r1.base_morphology.pa_deg - r0.base_morphology.pa_deg == 90
    np.testing.assert_allclose(r0.line_rel_flux, [0.1, 1.0, 0.28, 0.2, 0.15])
    native, _ = pilot.inject(d, views, args, "rotator", 1.0, None)
    gas, _ = pilot.inject(d, views, args, "rotator", d["scale"], None)
    for a, b in zip(native, gas):
        assert np.sum(a["continuum_template"]) > 0
        np.testing.assert_array_equal(a["continuum_template"], b["continuum_template"])
        assert np.any(a["observed_minus_bkg"] != b["observed_minus_bkg"])
