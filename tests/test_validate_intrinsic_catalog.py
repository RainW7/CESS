"""Regression tests for the read-only WP-3A.1 validation CLI."""
import importlib.util
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.integrate import quad

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_intrinsic_catalog.py"
spec = importlib.util.spec_from_file_location("validate_intrinsic_catalog", SCRIPT)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
C = 2.99792458e18


def flux(log_l, z):
    return 10.0 ** log_l / (4 * np.pi * COSMO.luminosity_distance(z).to_value("cm") ** 2)


def table(h, key, columns, compound):
    if compound:
        h[key] = np.rec.fromarrays(list(columns.values()), names=list(columns))
    else:
        g = h.create_group(key)
        for k, a in columns.items():
            g[k] = a


def calibrated(path, *, leak=False, clip=False):
    """One deg² sample with integer counts in 0.25 dex bins.
    High-z counts lie between Hayashi and observed Sobral fits. The first
    seven objects supply the separate low-z cumulative bright tail.
    """
    rng = np.random.default_rng(521)
    n = 1500
    z = np.r_[
        rng.uniform(0.035, 0.055, 7),
        rng.uniform(0.17, 0.24, 200),
        rng.uniform(0.24, 0.35, 550),
        rng.uniform(0.35, 0.48, 743),
    ]
    obs = rng.uniform(40.6, 41.47, n)
    obs[:7] = 41.2
    obs[7:28] = rng.uniform(41.52, 41.72, 21)
    obs[757:856] = np.repeat([41.625, 41.875, 42.125], [72, 24, 3]) + rng.uniform(-0.11, 0.11, 99)
    intrinsic = obs + rng.uniform(0.02, 0.65, n)
    for i, counts in [(7, [45, 29, 17, 8, 3]), (207, [202, 103, 48, 20, 8])]:
        # Quantile matching enforces nonnegative attenuation without
        # truncating the individual L/SFR residuals.
        end = 207 if i == 7 else 757
        centers = np.repeat([41.625, 41.875, 42.125, 42.375, 42.625], counts)
        ranked = i + np.argsort(-obs[i:end])
        intrinsic[ranked[: len(centers)]] = np.sort(centers + rng.uniform(-0.10, 0.10, len(centers)))[
            ::-1
        ]
        other = ranked[len(centers) :]
        intrinsic[other] = rng.uniform(obs[other], 41.49)
    av = (intrinsic - obs) * 4.05 / (0.4 * 3.326)
    residual = rng.normal(0, 0.10, n)
    if clip:
        residual = np.clip(residual, -0.10, 0.10)
    sfr = intrinsic - 41.30 - residual
    mass = rng.uniform(9.5, 10.8, n)
    metal = 8.793 - 0.28 / 1.2 * np.log10(1 + 10 ** (-1.2 * (mass - 10.02))) - 8.69
    n2 = -0.489 + 1.513 * metal - 2.554 * metal ** 2 - 5.293 * metal ** 3 - 2.867 * metal ** 4
    r3 = -0.277 - 3.549 * metal - 3.593 * metal ** 2 - 0.981 * metal ** 3
    s2 = -0.442 - 0.360 * metal - 6.271 * metal ** 2 - 8.339 * metal ** 3 - 3.559 * metal ** 4
    ha = flux(obs, z)
    nii = ha * 10 ** (n2 + rng.normal(0, 0.08, n))
    hb = ha / 3.4
    o3 = hb * 10 ** (r3 + rng.normal(0, 0.1, n))
    sii = ha * 10 ** (s2 + rng.normal(0, 0.07, n))
    wave = np.array(
        [6562.81, 6583.45, 6548.05, 4861.33, 5006.84, 4958.91, 6716.44, 6730.82, 3726.03, 3728.81]
    )
    lines = np.array([ha, nii, nii / 3, hb, o3, o3 / 3, sii * 0.55, sii * 0.45, ha * 0.22, ha * 0.25])
    ew = rng.uniform(35, 55, n)
    fnu = ha / ew * (1 + z) * 6562.81 ** 2 / (1e-29 * C)
    radius = 6.9 * (1 + z) ** (-0.75) * (10 ** mass / 5e10) ** 0.22 * 10 ** rng.normal(0, 0.16, n)
    rex = np.arange(n) % 4 == 0
    q = rng.uniform(0.20, 1, n)
    if leak:
        q[rex] = 1
    with h5py.File(path, "w") as h:
        h.attrs["area_deg2"] = 1.0
        table(
            h,
            "catalog",
            dict(
                redshift=z,
                logMstar=mass,
                logSFR=sfr,
                logZ=metal,
                A_V=av,
                TYPE=np.where(rex, b"REX", b"EXP"),
                SHAPE_E1=np.where(rex, 0.0, 0.2),
                SHAPE_E2=np.zeros(n),
                SHAPE_R=radius * 60 / COSMO.kpc_proper_per_arcmin(z).value,
                kinematic_axis_ratio=q,
            ),
            True,
        )
        w = np.geomspace(3000, 9500, 1800)
        h["sed/continuum_basis"] = np.ones((1, len(w)))
        h["sed/continuum_coeffs"] = fnu[:, None]
        h["sed/continuum_wavelength_rest_aa"] = w
        table(
            h,
            "sed/emission_lines",
            dict(
                source_row=np.tile(np.arange(n), len(wave)),
                wave_rest_aa=np.repeat(wave, n),
                flux_cgs=lines.ravel(),
                sigma_kms=np.full(lines.size, 60.0),
            ),
            False,
        )
    return ha, ew


def run(path, *options, code=0):
    out = path.with_suffix(".json")
    assert v.main([str(path), "--output-json", str(out), *map(str, options)]) == code
    return json.loads(out.read_text(), parse_constant=lambda x: pytest.fail(f"nonfinite JSON: {x}"))


@pytest.fixture(scope="module")
def mpl_cache(tmp_path_factory):
    """Reuse the user's font index in a writable pytest scratch directory."""
    if "MPLCONFIGDIR" in os.environ:
        yield
        return
    scratch = tmp_path_factory.mktemp("mpl")
    for index in (Path.home() / ".matplotlib").glob("fontlist-*.json"):
        shutil.copyfile(index, scratch / index.name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MPLCONFIGDIR", str(scratch))
        yield


def test_calibrated_modern_hdf5_passes_all_gates(tmp_path, mpl_cache, monkeypatch):
    from matplotlib.figure import Figure

    # Inspect the same figure as the saved PNG, without a second render.
    save = Figure.savefig
    def check_figure(figure, *args, **kwargs):
        assert figure.get_constrained_layout()
        assert len(figure.axes) == 6
        for i, ax in enumerate(figure.axes):
            spec = ax.get_subplotspec()
            assert spec.get_geometry() == (2, 3, i, i)
            assert ax.get_title(loc="left").startswith(f"({chr(97 + i)})")
            assert any(t.get_text() == "PASS" for t in ax.texts)
            assert ax.get_xlabel() and ax.get_ylabel()
        assert figure.axes[4].get_yscale() == "log"
        assert len(figure.axes[5].child_axes) == 1
        for ax in (figure.axes[1], figure.axes[5]):
            lo, hi = ax.get_xlim()
            assert 8 <= lo < hi <= 12
            assert any("outside view" in t.get_text() for t in ax.texts)
        assert figure.axes[5].get_ylim() == pytest.approx((.1, 80.))
        labels = figure.axes[3].get_legend_handles_labels()[1]
        assert sum(label.startswith("H$") for label in labels) == 2
        assert any(label.endswith("int.") for label in labels)
        assert all(any(label.startswith(line) for label in labels) for line in ("[O II]", "[O III]"))
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_figure)
    path = tmp_path / "calibrated.h5"
    ha, ew = calibrated(path)
    fig = tmp_path / "checks.png"
    result = run(path, "--output-fig", fig)
    assert result["overall"] == "PASS"
    g = result["gates"]
    assert [x["status"] for x in g.values()] == ["PASS"] * 4
    assert g["gate1"]["stratum_type"] == "solar_metallicity"
    assert g["gate1"]["observed_slope_dex_per_mag"] == pytest.approx(-0.328, abs=0.018)
    assert g["gate2"]["bpt"]["n"] == 1500
    assert g["gate2"]["bpt"]["sf"] > 0.7
    assert g["gate3"]["cumulative"]["Ha"]["counts"][3] == 7
    assert g["gate3"]["cumulative"]["Ha"]["empirical_deg2"][3] == pytest.approx(7.24404, rel=1e-5)
    for key in ("Ha_z0246", "Ha_z0404", "GAMA_0205", "GAMA_0295"):
        assert g["gate3"]["slices"][key]["n_bright_bins"] >= 1
    with h5py.File(path) as h:
        selected = h["catalog"]["redshift"] >= 0.05
    assert g["gate4"]["ew0_ha"]["median"] == pytest.approx(np.median(ew[selected]))
    assert g["gate4"]["inclination"]["REX"]["frac_round"] == 1
    assert g["gate4"]["spectral_r_median"] > 1000
    assert fig.stat().st_size > 50000
    from PIL import Image

    with Image.open(fig) as im:
        assert im.size == (4950, 3060)
    d = v.load_catalog(path, max_rows=8)
    np.testing.assert_allclose(d.f_oii3727, 0.47 * ha[:8], atol=0)
    np.testing.assert_allclose(d.ew0_ha, ew[:8])


def seedcat(path):
    n = 120
    z = np.linspace(0.18, 0.31, n)
    w = np.arange(3500.0, 6900.0, 2.0)
    av = np.linspace(0.1, 1, n)
    logl = 41.30 + 0.81 - 0.4 * 3.326 / 4.05 * av
    ha = flux(logl, z)
    blend = ha * (1 + 0.02 * 4 / 3)
    flam = ha[:, None] / (400 * (1 + z[:, None])) * (1 + 0.0001 * (w - 6562.81))
    for center, line in [
        (6562, blend),
        (4860, ha / 3),
        (5006, ha * 0.3),
        (4958, ha * 0.1),
        (3726, ha * 0.2),
        (6724, ha * 0.15),
    ]:
        flam[:, w == center] += line[:, None] / (2 * (1 + z[:, None]))
    fnu = flam * (w * (1 + z[:, None])) ** 2 / (1e-29 * C)
    params = {
        "log(SFH(0)/[M_{sun}/yr])": 0.0,
        "log(SFR_100Myr/[M_{sun}/yr])": 0.02,
        "log(age/yr)": 9.0,
        "log(tau/yr)": 9.0,
        "log(Z/Zsun)": 0.0,
        "Av_{2dal8}": av,
        "log(M*)": 10.0,
    }
    for name, value in [
        ("H1_6562.81", 1.0),
        ("H1_4861.33", 1 / 3),
        ("N2_6583.45", 0.02),
        ("O3_5006.84", 0.30),
        ("O3_4958.91", 0.10),
        ("S2_6716.44", 0.08),
        ("S2_6730.82", 0.07),
        ("O2_3726.03", 0.12),
        ("O2_3728.81", 0.08),
    ]:
        params[f"log({name})"] = np.log10(value) + 38
    p = {key + "[0,1]_{MAL}": v for key, v in params.items()}
    p.update(TYPE=np.tile([1, 2, 3, 4], n // 4), SHAPE_R=0.296, logZ=-8.0)
    with h5py.File(path, "w") as h:
        h.attrs["OMEGA_DEG2"] = 0.02
        h["best_fit/z"] = z
        h["best_fit/wavelength_rest"] = w / 1e4
        h["best_fit/spec_sfh200"] = fnu
        h["parameters_name"] = np.array(list(p), dtype="S")
        h["parameters"] = np.column_stack([np.broadcast_to(a, n) for a in p.values()])
    return ha


def test_uncalibrated_bayesed_like_fails_all_gates(tmp_path):
    path = tmp_path / "seed.h5"
    ha = seedcat(path)
    result = run(path, code=2)
    assert result["overall"] == "FAIL"
    g = result["gates"]
    assert [x["status"] for x in g.values()] == ["FAIL"] * 4
    assert g["gate1"]["instantaneous"]["median"] == pytest.approx(0.81)
    assert g["gate1"]["median_offset_all_dex"] == pytest.approx(0.81 - np.log10(np.expm1(0.01) / 0.01))
    assert g["gate2"]["median_nii_ha_ms"] == pytest.approx(0.02)
    assert g["gate2"]["frac_extreme_low_n2_ms"] == 1
    assert "Ha_z0246/Ha_z0246" in g["gate3"]["failures"]
    assert g["gate4"]["radii"]["intrinsic"]["frac_at_4pix"] == 1
    assert g["gate4"]["ew0_ha"]["median"] == pytest.approx(400)
    d = v.load_catalog(path)
    np.testing.assert_array_equal(d.tractor_type[:4], ["REX", "EXP", "DEV", "SER"])
    for key, ratio in [
        ("f_ha", 1),
        ("f_hb", 1 / 3),
        ("f_oii3727", 0.2),
        ("f_sii_doublet", 0.15),
        ("f_oiii5007", 0.3),
    ]:
        np.testing.assert_allclose(getattr(d, key) / ha, ratio)
    np.testing.assert_allclose(d.log_z_solar, 0)
    assert run(path, "--no-fail-exit")["overall"] == "FAIL"


def test_anti_hard_clipping_detector(tmp_path):
    p = tmp_path / "clip.h5"
    calibrated(p, clip=True)
    a = run(p, code=2)["gates"]["gate1"]
    assert a["failures"] == ["hard_clipping"]
    assert a["clipping"]["boundary_fraction"] > 0.25
    assert v.clipping(np.ones(50))["detected"]
    assert not v.clipping(np.ones(49))["detected"]


def test_blend_ratio_override_and_direct_measurement_precedence(tmp_path):
    path = tmp_path / "blend.h5"
    with h5py.File(path, "w") as h:
        h["z"] = [0.21] * 3
        h["F_HA_NII"] = np.full(3, 1.4e-16)
        h["EW0_HA_NII"] = [56.] * 3
        h["log_nii_ha"] = [np.log10(.3), np.log10(.3), np.nan]
        h["F_HA"] = [np.nan, 9e-17, np.nan]
        h["EW0_HA"] = [np.nan, 36., np.nan]
    d = v.load_catalog(path)
    np.testing.assert_allclose(d.f_ha / 1e-16, [1., .9, np.nan])
    np.testing.assert_allclose(d.ew0_ha, [40., 36., np.nan])
    assert d.f_nii6584[0] / 1e-16 == pytest.approx(.3)
    assert d.metadata["ha_deblended_rows"] == 1


def test_s2_failure_not_erased_by_missing_n2():
    d = v.CatalogData(z=[.2], log_mstar=[10.], log_sii_ha=[-1.5])
    g = v.validate_catalog(d)["gates"]["gate2"]
    assert g["status"] == "FAIL"
    assert g["failures"] == ["delta_S2"]
    assert g["delta_N2_ms"]["n"] == 0
    assert g["delta_S2_ms"]["n"] == 1


def test_rex_inclination_leakage_detected(tmp_path):
    p = tmp_path / "rex.h5"
    calibrated(p, leak=True)
    a = run(p, code=2)["gates"]["gate4"]
    assert a["failures"] == ["REX_inclination"]
    assert a["inclination"]["REX"]["frac_q_gt_099"] == 1


def hdu(name, cols):
    return fits.BinTableHDU(np.rec.fromarrays(list(cols.values()), names=list(cols)), name=name)


@pytest.mark.parametrize("kind", ["multi", "merged", "hdf5"])
def test_fastspecfit_fits_and_apercorr(tmp_path, kind):
    path = tmp_path / ("desi.h5" if kind == "hdf5" else "desi.fits")
    meta = dict(
        TARGETID=[40, 41, 42], Z=[0.2, 0.3, 0.4], TYPE=["DEV", "EXP", "REX"], SHAPE_R=[1.0, 2.0, 3.0]
    )
    phot = dict(LOGMSTAR=[10.0, 10.0, 11.0], SFR=[10.0, 0.0, 1.0], APERCORR=[2.0, -1.0, np.nan])
    lines = dict(
        HALPHA_FLUX=[10.0, 20.0, 30.0],
        NII_6584_FLUX=[3.0, 6.0, 9.0],
        NII_6548_FLUX=[1.0, 2.0, 3.0],
        OII_3726_FLUX=[2.0] * 3,
        OII_3729_FLUX=[4.0] * 3,
        HALPHA_EW=[25.0, 42.0, 40.0],
    )
    if kind == "hdf5":
        meta["TYPE"] = np.array(meta["TYPE"], dtype="S")
        with h5py.File(path, "w") as h:
            table(h, "METADATA", meta, False)
            table(h, "SPECPHOT", phot, True)
            table(h, "FASTSPEC", lines, True)
    else:
        tables = (
            [hdu("MERGED", {**meta, **phot, **lines})]
            if kind == "merged"
            else [hdu("METADATA", meta), hdu("FASTSPEC", lines), hdu("SPECPHOT", phot)]
        )
        fits.HDUList([fits.PrimaryHDU(), *tables]).writeto(path)
    raw = v.load_catalog(path, max_rows=2)
    assert raw.metadata["format"] == "fastspecfit"
    np.testing.assert_allclose(raw.f_ha / 1e-17, [10, 20])
    assert np.isnan(raw.log_sfr[1])
    assert raw.log_sfr[0] == 1.0
    corrected = v.load_catalog(path, apply_apercorr=True)
    np.testing.assert_allclose(corrected.f_ha / 1e-17, [20, 20, 30])
    np.testing.assert_allclose(corrected.f_ha_nii / 1e-17, [28, 28, 42])
    np.testing.assert_allclose(corrected.f_oii3727 / 1e-17, [12, 6, 6])
    np.testing.assert_allclose(corrected.ew0_ha, [25, 42, 40])
    assert corrected.metadata["apercorr_rows"] == 1
    assert run(path, "--apply-apercorr", "--no-fail-exit")["metadata"]["apercorr_applied"]


def test_cosmos2020_fits_loader(tmp_path):
    path = tmp_path / "cosmos.fits"
    t = hdu(
        "COSMOS",
        dict(
            lp_zPDF=[0.31],
            lp_mass_med=[9.8],
            lp_SFR_med=[-0.43],
            lp_Av=[0.64],
            SHAPE_R=[0.61],
            SERSIC=[2.1],
            HALPHA_FLUX=[1.2e-16],
            HALPHA_EW=[55.0],
        ),
    )
    t.header["HIERARCH OMEGA_DEG2"] = 1.6
    t.writeto(path)
    d = v.load_catalog(path)
    assert d.metadata["format"] == "cosmos2020"
    assert d.metadata["area_deg2"] == 1.6
    np.testing.assert_allclose(
        [
            d.z[0],
            d.log_mstar[0],
            d.log_sfr[0],
            d.av[0],
            d.re_arcsec[0],
            d.sersic_n[0],
            d.f_ha[0],
            d.ew0_ha[0],
        ],
        [0.31, 9.8, -0.43, 0.64, 0.61, 2.1, 1.2e-16, 55],
        atol=0,
    )


def test_literature_benchmarks_exact():
    # Gunawardhana+13 Table 2 low-z Saunders fit, Eq. 3 BG03 IMF,
    # L in erg/s. Published parameters rounded to 2 decimal places.
    params = v.lf_parameters("GAMA_005", COSMO)
    rho = quad(lambda x: 10 ** x * v.phi(x, **params) / 3.43e41, 22.0, 52.0, epsabs=1e-12)[0]
    assert np.log10(rho) == pytest.approx(-2.068, abs=0.015)
    assert 10 ** v.curti(10.0) == pytest.approx(0.357964423)
    assert v.curti_mzr(10.0) == pytest.approx(8.793 - 0.28 / 1.2 * np.log10(1 + 10 ** 0.024))
    c = FlatLambdaCDM(H0=65.0, Om0=0.4)
    for key, z, native, ls, lp in [
        ("Ha_z0246", 0.246, COSMO, 41.27, -2.75),
        (
            "OIII",
            0.84,
            FlatLambdaCDM(H0=67.7, Om0=0.307),
            41.42 + 3.91 * np.log10(1.84),
            -3.41 - 0.76 * np.log10(1.84),
        ),
    ]:
        a = v.lf_parameters(key, c, z)
        assert a["log_ls"] == pytest.approx(
            ls + 2 * np.log10((c.luminosity_distance(z) / native.luminosity_distance(z)).value)
        )
        assert a["log_phi"] == pytest.approx(
            lp
            + np.log10(
                (native.differential_comoving_volume(z) / c.differential_comoving_volume(z)).value
            )
        )
    assert v.lf_parameters("Sobral_040", COSMO)["log_ls"] == pytest.approx(41.55)


def test_direct_sed_compound_lines_and_missing_area(tmp_path):
    p = tmp_path / "direct.h5"
    with h5py.File(p, "w") as h:
        table(h, "catalog", dict(z_best=[0.2, 0.3], Mstar=[1e10, 1e11], SFR=[10.0, 100.0]), False)
        h["sed/fnu_ujy"] = np.full((2, 4), 2.0)
        h["sed/wavelength_rest_um"] = [0.30, 0.65, 0.66, 0.90]
        table(
            h,
            "sed/emission_lines",
            dict(
                source_row=[1, 0, 0, 0, 0, 0],
                wave_rest_aa=[6563.0, 6562.0, 3727.42, 6723.6, 6600.0, 6564.0],
                flux_cgs=np.array([10, 4, 2, 3, 20, 2]) * 1e-17,
            ),
            True,
        )
    d = v.load_catalog(p)
    np.testing.assert_allclose(d.f_ha / 1e-17, [6, 10])
    np.testing.assert_allclose(d.log_sfr, [1, 2])
    np.testing.assert_allclose(d.log_mstar, [10, 11])
    assert d.f_oii3727[0] / 1e-17 == 2
    assert d.f_sii_doublet[0] / 1e-17 == pytest.approx(3)
    assert np.isnan(d.f_oii3727[1])
    assert d.ew0_ha[0] == pytest.approx(6e-17 * 1.2 * 6562.81 ** 2 / (2e-29 * C))
    g = v.validate_catalog(d)["gates"]
    assert g["gate3"]["status"] == "WARN"
    assert g["gate3"]["slices"]["Ha_z0246"]["phi"] is None
    assert sum(g["gate3"]["slices"]["Ha_z0246"]["relative_per_dex"]) == 4
    assert g["gate4"]["warnings"]
    with h5py.File(p, "a") as h:
        h["sed/emission_lines"][0] = (2, 6563.0, 1e-17)
    with pytest.raises(ValueError, match="source_row"):
        v.load_catalog(p, max_rows=1)


def test_product_alignment_floor_and_column_map(tmp_path):
    p = tmp_path / "input.h5"
    mapping = tmp_path / "aliases.json"
    mapping.write_text(json.dumps({"re_arcsec": "major"}))
    with h5py.File(p, "w") as h:
        h["ID"] = [3, 5, 7]
        h["major"] = [0.51, 0.63, 0.97]
        h["type"] = [b"REX"] * 3
    product = tmp_path / "product.h5"
    with h5py.File(product, "w") as h:
        h["catalog/ID"] = [3, 5, 7]
        h["catalog/parameters_desi"] = np.column_stack(([4.0, 4.0, 4.0], [0.3, 0.5, 0.7]))
        h["catalog/parameters_desi"].attrs["columns"] = ["Re", "baratio"]
    r = run(p, "--column-map", mapping, "--cess-product", product, code=2)
    assert r["gates"]["gate4"]["failures"] == ["product_re_pix"]
    assert r["metadata"]["product_alignment"] == "ID"
    with h5py.File(product, "a") as h:
        h["catalog/ID"][0] = 7
    with pytest.raises(ValueError, match="ID mismatch"):
        v.load_catalog(p, column_map=mapping, cess_product=product)


def test_partial_catalog_and_pdf(tmp_path, mpl_cache):
    p = tmp_path / "partial.h5"
    with h5py.File(p, "w") as h:
        h["z"] = [0.1, 0.5, np.nan]
        h["log_sfr"] = [np.inf, np.nan, -np.inf]
    png = tmp_path / "partial.png"
    assert v.main([str(p), "--output-fig", str(png), "--save-pdf"]) == 0
    result = json.loads((tmp_path / "partial_validation.json").read_text())
    assert result["overall"] == "WARN"
    assert all(g["status"] == "SKIPPED" for g in result["gates"].values())
    assert png.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    assert png.stat().st_size > 0
    with pytest.raises(SystemExit):
        v.main([str(p), "--output-json", str(p)])
    assert h5py.is_hdf5(p)


def test_sfr10_stability_and_age_cap():
    tau = np.array([20.0, 7.0, np.nan, 3.0, 6.0])
    age = np.array([9.0, 9.0, 9.0, 9.0, 6.0])
    out = v.sfr10(np.zeros(5), age, tau)
    np.testing.assert_allclose(
        out, [0, np.log10(np.expm1(1)), 0, 1e4 / np.log(10) - 4, np.log10(np.expm1(1))]
    )


@pytest.mark.parametrize("line", ["OIII", "OII"])
def test_oxygen_only_lf(line):
    d = v.CatalogData(z=np.full(10, 0.41), metadata={"area_deg2": 0.001})
    setattr(d, "f_oiii5007" if line == "OIII" else "f_oii3727", flux(42.0, d.z))
    gate = v.validate_catalog(d)["gates"]["gate3"]
    assert gate["status"] == "FAIL"
    assert any(k.endswith("/" + line) for k in gate["failures"])


def test_missing_mal_lines_sf_fallback_and_area(tmp_path):
    p = tmp_path / "seed.h5"
    seedcat(p)
    with h5py.File(p, "a") as h:
        names = h["parameters_name"][:].astype(str).tolist()
        for name in ("log(N2_6583.45)", "log(O3_4958.91)", "log(tau/yr)"):
            h["parameters"][0, names.index(name + "[0,1]_{MAL}")] = -99
    d = v.load_catalog(p, max_rows=10)
    assert np.isnan(d.f_ha[0]) and np.isfinite(d.f_ha_nii[0])
    assert d.f_oiii5007[0] / d.f_oiii_doublet[0] == pytest.approx(0.75)
    assert d.log_sfr[0] == d.log_sfr_inst[0]
    assert d.metadata["area_deg2"] is None
    assert d.metadata["parent_area_deg2"] == 0.02
    assert v.load_catalog(p, max_rows=10, area_deg2=0.001).metadata["area_deg2"] == 0.001


def test_fastspecfit_rejects_misaligned_targetid(tmp_path):
    path = tmp_path / "bad.fits"
    tables = [
        hdu("METADATA", dict(TARGETID=[11, 12], Z=[0.1, 0.2])),
        hdu("FASTSPEC", dict(TARGETID=[12, 11], HALPHA_FLUX=[10.0, 20.0])),
    ]
    fits.HDUList([fits.PrimaryHDU(), *tables]).writeto(path)
    with pytest.raises(ValueError, match="Misaligned targetid"):
        v.load_catalog(path)


def test_bpt_asymptotes_and_massive_denominators():
    d = v.CatalogData(
        z=[0.25] * 4,
        log_mstar=[10, 10, 11.1, 9],
        log_nii_ha=[-0.5, -0.5, -2.0, 0.47],
        log_oiii_hb=[-1.0, 0.3, 1.0, -1.0],
        log_sii_ha=[-0.5] * 4,
    )
    g = v.gate2(d)
    assert g["n_massive_n2"] == 3
    assert g["frac_extreme_low_n2_ms"] == pytest.approx(1 / 3)
    assert g["delta_N2_ms"]["n"] == 2
    assert g["bpt"]["sf"] == 0.25
    assert g["bpt"]["composite"] == 0.25
    assert g["bpt"]["agn"] == 0.5
    assert g["bpt"]["low_n2"] == 0.25


def test_morphology_diagnostics_separate_floor_and_copy():
    d = v.CatalogData(
        z=[0.25] * 4,
        tractor_type=["REX", "REX", "PSF", "PSF"],
        morph_axis_ratio=[1.0] * 4,
        kinematic_axis_ratio=[1 / 3, 0.67, 0.8, 0.85],
        kinematic_inclination_deg=[70, 42, 3, 2],
        shape_e1=[0.5, 0.0, 0.0, 0.0],
        shape_e2=[0.0] * 4,
    )
    g = v.validate_catalog(d)["gates"]["gate4"]
    assert g["inclination"]["REX"]["n_copied_high_inclination"] == 1
    assert g["inclination"]["PSF"]["leakage"]
    metrics = v.floor_metrics(np.array([0.0, -99.0, np.nan, 3.2, 5.0, 7.0]))
    assert metrics["n"] == 3
    assert metrics["frac_at_4pix"] == 0
    assert metrics["frac_integer_quantized"] == pytest.approx(2 / 3)
    assert metrics["failed"]


def test_mass_proxy_and_imf_selection():
    z = np.full(30, 0.2)
    sample = v.CatalogData(
        z=z,
        log_mstar=np.full(30, 10.0),
        log_sfr=np.zeros(30),
        f_ha=flux(np.linspace(41.05, 41.15, 30), z),
        av=np.zeros(30),
    )
    gate = v.validate_catalog(sample, imf="salpeter")["gates"]["gate1"]
    assert gate["stratum_type"] == "mass_proxy"
    assert gate["median_offset_solar_dex"] == pytest.approx(0, abs=1e-10)
    assert v.validate_catalog(sample, imf="chabrier")["gates"]["gate1"]["failures"] == ["solar_offset"]


def test_generic_group_early_late_and_resolution(tmp_path):
    p = tmp_path / "bgs.h5"
    z = np.array([0.31, 0.31, 0.31])
    # Two masses equal to the pivot. DEV wins over a conflicting Sérsic n.
    fid = np.array([6.9 / 1.31 ** 0.75, 4.3 / 1.31 ** 1.48, 3.0])
    with h5py.File(p, "w") as h:
        h.create_group("metadata").attrs["area_deg2"] = 2.1
        table(
            h,
            "BGS",
            dict(
                TYPE=[b"EXP", b"DEV", b"PSF"],
                z=z,
                log_mstar=np.full(3, np.log10(5e10)),
                sersic_n=np.ones(3),
                re_arcsec=fid * 60 / COSMO.kpc_proper_per_arcmin(z).value,
            ),
            False,
        )
    d = v.load_catalog(p)
    assert d.metadata["area_deg2"] == 2.1
    d.spectral_r_median = 999.0
    gate = v.validate_catalog(d)["gates"]["gate4"]
    assert gate["status"] == "WARN"
    for sample in gate["sizes"].values():
        assert sample["n"] == 1 and abs(sample["median"]) < 1e-10
    d.re_arcsec[0] *= 2
    assert "late_size" in v.validate_catalog(d)["gates"]["gate4"]["failures"]


def test_corrupted_seedcat_sed_excluded_before_stats(tmp_path):
    path = tmp_path / "overflow.h5"
    seedcat(path)
    with h5py.File(path, "a") as h:
        sed = h["best_fit/spec_sfh200"]
        sed[1, :] = 1e306
        sed[7, :] = -1e307
    d = v.load_catalog(path)
    report = v.validate_catalog(d)
    assert report["metadata"]["corrupted_sed_rows"] == 2
    assert report["metadata"]["corrupted_sed_indices"] == [1, 7]
    for key in v.COLUMNS:
        if key.startswith(("f_", "ew0_")):
            assert np.isnan(getattr(d, key)[[1, 7]]).all()
    assert np.isfinite(d.log_mstar[[1, 7]]).all()
    gates = report["gates"]
    for summary in (gates["gate3"]["flux_cgs"]["Ha"], gates["gate4"]["ew0_ha"]):
        assert summary["n"] == len(d.z) - 2
        assert np.isfinite(summary["scatter"]) and summary["scatter"] < 1e5
    assert gates["gate3"]["slices"]
    for entry in gates["gate3"]["slices"].values():
        assert 36 <= min(entry["log_l"]) < max(entry["log_l"]) <= 47
        assert entry["out_of_range_counts"] == 0


@pytest.mark.parametrize("compact", [True, False])
def test_modern_quality_checks_entire_reconstructed_sed(tmp_path, compact):
    path = tmp_path / "modern.h5"
    values = np.ones((25, 4))
    values[:22, 0] = np.resize([np.inf, np.nan, -1., 1e101], 22)
    values[22:, 0] = [0., 1e100, 1.]
    with h5py.File(path, "w") as h:
        h["catalog/z"] = np.full(25, .25)
        h["catalog/f_ha"] = np.full(25, 1e-16)
        h["catalog/f_sii6717"] = h["catalog/f_ha"]
        h["catalog/f_sii6731"] = h["catalog/f_ha"]
        w = [3000., 6550., 6570., 9500.]
        if compact:
            h["sed/continuum_wavelength_rest_aa"] = w
            h["sed/continuum_coeffs"] = -values
            h["sed/continuum_basis"] = -np.eye(4)
        else:
            h["sed/wavelength_rest_aa"] = w
            h["sed/fnu_ujy"] = values
    d = v.load_catalog(path)
    assert d.metadata["corrupted_sed_rows"] == 22
    assert d.metadata["corrupted_sed_indices"] == list(range(20))
    for a in (d.f_ha, d.ew0_ha, d.f_sii_doublet):
        np.testing.assert_array_equal(np.isfinite(a), np.arange(25) >= 22)


def test_lf_knee_and_positive_tail_fallback():
    def slice_for(values):
        lum = np.repeat(values, 6)
        return v._lf_slice(np.full_like(lum, .2), lum, "Ha_z0246", COSMO, 1.)

    entry = slice_for([35., 36., 41.625, 43.125, 43.625, 47., 310.])
    assert entry["out_of_range_counts"] == 12
    assert entry["counts"].sum() == 30
    assert entry["n_bright_bins"] == 1
    model = entry["comparisons"]["Ha_z0246"]
    assert not model["used_tail_fallback"]
    expected = np.log10(6 / (.25 * entry["volume_mpc3"]) / v.phi(41.625, **model["params"]))
    assert model["median_log_ratio"] == pytest.approx(expected)
    tail = slice_for([43.625, 46.])["comparisons"]["Ha_z0246"]
    assert tail["used_tail_fallback"] and tail["n_bright_bins"] == 1
    assert tail["median_log_ratio"] > 10
