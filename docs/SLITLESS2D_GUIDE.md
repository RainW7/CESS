# CESS v1.0.0 — 2D Slitless Spectroscopy & Kinematics Guide (`cess.slitless2d`)

[English](SLITLESS2D_GUIDE.md) | [简体中文](SLITLESS2D_GUIDE_zh-CN.md)

`cess.slitless2d` is CESS's 2D forward-modeling, disk-kinematics recovery, full-CCD simulation, and 2D-to-1D optimal extraction engine for CSST slitless spectroscopy. It is packaged alongside the 1D emulator inside `cess` and shares the same Python 3.12 dependencies (`numpy`, `scipy`, `astropy`, `h5py`).

---

## 1. Instrument Presets, Optics & Field Distortion

`get_csst_preset` constructs a self-consistent CSST spectroscopic instrument configuration for **GU**, **GV**, or **GI**:

```python
from cess.slitless2d import get_csst_preset

inst = get_csst_preset(
    band="GI",
    preset="csst_msc_v3",          # 'csst_msc_v3' (default) or 'cess_v09' (1D parity)
    chip_id=1,                     # Optional: any valid spectroscopic chip for the band
    n_exposures=4,                 # 4x150s Wide (600s) or 16x150s Deep (2400s)
    exposure_time_s=150.0,
    psf_mode="csst_optical_2d",    # 2D non-Gaussian optical PSF
    apply_field_distortion=True,   # Official FieldDistModel_v2.0 focal-plane distortion
)
```

### Supported Presets & PSF Modes
- **Presets**:
  - `csst_msc_v3` *(default)*: Uses official `csst-sims/csst_msc_sim` (`release_v3.0`) per-grating configs, efficiencies across orders `0, +1, +2, -1, -2`, `9216 × 9232` CCD, `split_x = 3685`, read noise `4.5 e-/exp`, dark current `0.02 e-/s/pix`, and integrated Hubble sky background.
  - `cess_v09`: Pairs CESS 1D 0th/1st-order throughputs and `updated_bkg.fits` sky with v3.0 trace polynomials for exact 2D-vs-1D parity benchmarking.
- **PSF Models (`psf_mode`)**:
  - `csst_optical_2d`: Chromatic 2D annular-pupil diffraction PSF with field-dependent Zernike aberrations (defocus, astigmatism, coma, trefoil, spherical) anchored to the band REE80 (`0.17"` GU, `0.19"` GV/GI).
  - `csst_spec_optical_2d`: Same optical pupil model anchored to the `0.30"` grism technical specification.
  - `cess_ree80` / `csst_spec_ree80`: Fast analytic 2D Gaussian PSF matching CESS REE80 or `0.30"`.
  - `fits_2d`: Loads any external 2D FITS PSF stamp or wavelength cube via `psf_fits_path`.
  - `sls_pca`: Interpolates official NAOC `SLS_PSF_PCA_fp/` grating PCA libraries via `psf_pca_dir`.

---

## 2. Multi-Order 2D Image Synthesis

### From Parametric Galaxy Inputs

`simulate_parametric_galaxy` renders orders `(0, 1, 2, 3)` (and optionally `-1, -2`) for a Sérsic continuum + rotating emission-line complex (`Halpha`, `Halpha_NII`, `OIII_Hbeta`, or `OII`):

```python
from cess.slitless2d import simulate_parametric_galaxy
from cess.slitless2d.observation import write_observation

scene, order_images, prov, inst = simulate_parametric_galaxy(
    band="GI",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    ab_mag=18.5,
    redshift=0.20,
    re_arcsec=0.60,
    sersic_n=1.0,
    pa_deg=90.0,
    inclination_deg=60.0,
    vmax_km_s=200.0,
    rt_over_re=0.60,
    line_complex="Halpha_NII",
    rest_ew_A=80.0,
)
write_observation("gi_galaxy.fits", scene, order_images, prov)
```

### From CESS 1D Products or Raw BayeSED Catalogs

```python
from cess.slitless2d import simulate_from_cess_1d, Rotation

scene, order_images, prov, inst = simulate_from_cess_1d(
    product_path="/path/to/CSST_grism_product.hdf5",
    row=100,
    input_path="/path/to/raw_bayesed.hdf5",  # Optional: reads pristine unconvolved SED
    band="GI",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    inject_line_complex="Halpha_NII",
    inject_line_flux_erg_cm2_s=3e-15,
    inject_rotation=Rotation(vmax_km_s=200.0, rt_pixel=5.0, inclination_deg=60.0),
)
```

> **Tip**: Whenever raw unconvolved BayeSED HDF5 files are available, pass `input_path=...` so 2D modeling uses the full rest-frame `0.01–10 μm` spectrum without upstream 1D LSF broadening (especially important for **GU 0th-order**, whose passband extends to 11000 Å).

---

## 3. 2D Disk Rotation-Curve Recovery

Slitless spectroscopy encodes a disk's line-of-sight velocity field $v_{\rm los}(R, \phi)$ directly into 2D morphological shear/tilt of the dispersed emission line along the dispersion axis. `cess.slitless2d` implements two complementary inference methods:

1. **Continuous 2D Forward Modeling (`fit_kinematics_2d`, `fit_multiroll_kinematics_2d`)**:
   - Models the exact projected Sérsic emission-line complex (`FastMultiLineRenderer`) convolved with the 2D PSF and focal-plane Jacobian.
   - Uses unbiased two-stage IRLS variance weighting, analytically profiles linear line/continuum/background amplitudes, and compares the rotating model against an exact nested non-rotating null ($\Delta\chi^2_{\rm rot}$) with Gauss-Newton covariance uncertainties on $V_{\rm proj}$, $R_t$, and $V(2 R_e)$.
   - Supports **multi-roll / opposite-dispersion joint fitting** (`GI2 + GI1`, 180° opposite dispersion) and **multi-band joint fitting** (`GV [O III]` + `GI Hα`, `independent_visit_amplitudes=True`), plus free `[N II]/Hα` fitting (`fit_nii_ratio=True`).
2. **Model-Independent Position-Velocity Centroid Extraction (`extract_pv_curve`)**:
   - Subtracts local continuum (explicit template or sidebands) and fits a Gaussian + linear baseline to each cross-dispersion row to measure the empirical PV curve and velocity gradient.

```python
from cess.slitless2d import (
    FastMultiLineRenderer, Sersic, fit_kinematics_2d, fit_multiroll_kinematics_2d,
)

renderer = FastMultiLineRenderer(
    base_morphology=Sersic(re_pixel=8.1, n=1.0, axis_ratio=0.5, pa_deg=90.0),
    line_wavelengths_A=(6548.05 * 1.2, 6562.80 * 1.2, 6583.45 * 1.2),
    line_relative_fluxes=(0.35 / 3.96, 1.0, 0.35 * 2.96 / 3.96),
    reference_flux_erg_cm2_s=3e-15,
    order=order1,
    source_xy=(6450.0, 4616.0),
    shape_yx=cutout.shape,
    origin_xy=origin_xy,
    area_cm2=inst.area_cm2,
    total_time_s=inst.total_exposure_s,
    field_distortion=inst.field_distortion,
)

fit = fit_kinematics_2d(
    observed_minus_bkg=cutout,
    background_e=inst.total_background_e,
    read_noise_e=inst.total_read_noise_e,
    renderer=renderer,
    continuum_template=cont_template,
    nuisance_mode="realistic",     # frees vproj, Rt, v_sys, sigma_v, gas Re & PA
    fit_nii_ratio=True,            # optionally free global [N II]/Halpha ratio
)
print(f"V(2Re) = {fit['v2re_km_s']:.1f} +/- {fit['v2re_err_km_s']:.1f} km/s, dchi2 = {fit['delta_chi2_rot']:.1f}")
```

### Crowding Deblending & Astrophysical Systematics
- **Crowded-field deblending (`crowding.py`)**: `extract_target_cutout_and_contaminants`, `fit_crowded_kinematics_2d`, and `fit_crowded_multiroll_kinematics_2d` support 5 strategies (`unmitigated`, `contam_mask`, `fixed_subtract`, `joint_deblend`, `joint_deblend_plus_mask`) with optional dispersion-axis color-slope basis (`include_slope_basis=True`) and `robust_sigma_clip=3.5`.
- **Morphology & metallicity systematics (`morphology.py`)**: `ClumpyDiskSpec` & `render_clumpy_emission_line` (clumpy H II disks), `BulgeDiskSpec` & `render_bulge_disk_continuum` / `build_bulge_disk_fit_templates` (bulge+disk continuum and stellar Balmer absorption), and `RadialNIIGradientSpec` & `render_radial_nii_halpha` (radial metallicity gradients).
- **Key astrophysical takeaway**: Opposite-dispersion dual-grating observations (`GI2 + GI1`) separate static morphology (even parity) from Doppler velocity (odd parity) to all multipole orders, suppressing false rotation from clumpy H II regions and tilted metallicity gradients that defeat single-grating and 90° orthogonal rolls.

---

## 4. Full-CCD & 12-Chip Pointing Simulation + 2D→1D Extraction

### Parallel Single-CCD & 12-Chip Simulation (`ccd_field.py`)

```python
from cess.slitless2d import (
    PointingSpec, CSSTDetectorEffects,
    build_dense_pointing_catalog_from_cess, render_ccd_field, write_ccd_field_fits,
)

pointing = PointingSpec(ra_deg=150.0, dec_deg=2.0, roll_deg=0.0)
galaxies, meta_rows, wcs = build_dense_pointing_catalog_from_cess(
    "/path/to/CSST_grism_product.hdf5",
    pointing=pointing,
    n_sources=300,
    band="GI",
)

result = render_ccd_field(
    galaxies,
    band="GI",
    preset="csst_msc_v3",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    detector_effects=CSSTDetectorEffects(),  # 16-ch readout, saturation, CR, bad pix/cols, DQ
    n_workers=4,
    wcs=wcs,
    meta_rows=meta_rows,
)
write_ccd_field_fits("csst_gi1_full_ccd.fits", result, overwrite=True)
```

For full 12-spectroscopic-chip focal-plane projection (`GU`×4, `GV`×4, `GI`×4), use `FocalPlanePointingSpec`, `project_sky_to_12chips`, and `simulate_12chip_pointing`.

### 2D→1D Optimal Extraction & 0th/1st-Order SNR (`extraction.py`)

- `extract_1d_spectrum(..., method="optimal")` performs Horne (1986) inverse-variance optimal column extraction with automatic `DQ` masking, aperture renormalization, contamination subtraction, and exact $f_\nu$ (`uJy`) calibration across both linear and curved traces.
- `measure_0th_order_snr(..., method="aperture" | "optimal")` computes integrated 0th-order circular/elliptical/Kron or 2D matched-filter photometry, AB magnitude, and S/N.
- `compare_2d_extraction_to_cess1d(...)` directly benchmarks 2D extraction against a CESS 1D HDF5 product row, reporting both 1st-order flux/SNR closure (with WCE decorrelation) and 0th-order Kron/optimal gains.

---

## 5. HPC / Gravity Batch Runs on Raw BayeSED Catalogs

Use `scripts/gravity/slitless2d_bayesed_batch.py` (or submit via `scripts/gravity/slitless2d_bayesed.pbs`) to process large raw BayeSED directories in `stamps` or `pointing` mode with `--resume` support:

```bash
python scripts/gravity/slitless2d_bayesed_batch.py \
  --bayesed-input /path/to/CSST_mock_spec_phot_sedlib \
  --cess-product /path/to/cess_1d_products \
  --mode pointing --bands GU GV GI --subarray 1024 2048 \
  --detector-effects --workers 4 \
  --output-dir /path/to/slitless2d_out
```

For full quantitative benchmarks, figures, and scientific conclusions across all sub-modules, see the [Archived 2D Technical Reports (v2–v7)](slitless2d_reports/README.md).

---

## 6. Upstream Instrument Calibration & Acknowledgments

The default `csst_msc_v3` instrument preset (24 aXe grating configurations, 120 multi-order throughput FITS tables, 12-chip `chip_definition.json`, `FieldDistModel_v2.0` / `FieldDistModelGlobal_mainFP_v1.0` optical distortion models, and `sky_emiss_hubble_50_50_A.dat`) is adapted from the official **CSST Main Survey Camera Simulator (`csst-sims/csst_msc_sim`, `release_v3.0`, commit `e1da914c`)** developed by the **CSST Simulation Team (NAOC / CSST Science Data System)**.

We gratefully acknowledge the CSST Simulation Team for providing these models. When publishing results generated with `cess.slitless2d`, please cite both CESS and the CSST slitless simulation reference paper (Zhang et al., [arXiv:2511.06917](https://arxiv.org/abs/2511.06917)). See [`src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md`](../src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md) and [RESOURCE_NOTICE.md](../RESOURCE_NOTICE.md) for the complete provenance record.
