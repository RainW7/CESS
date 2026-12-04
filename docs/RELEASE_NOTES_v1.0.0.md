# CESS v1.0.0 Release Notes

[English](RELEASE_NOTES_v1.0.0.md) | [简体中文](RELEASE_NOTES_v1.0.0_zh-CN.md)

**CESS v1.0.0** marks the first complete release uniting CSST **1D large-sample slitless spectral emulation** (`cess`) and **2D multi-order forward modeling, galaxy kinematics recovery, full-CCD simulation, and 2D-to-1D optimal extraction** (`cess.slitless2d`).

---

## Highlights of v1.0.0

### 1. Full 2D Multi-Order CSST Slitless Modeling (`cess.slitless2d`)
- **Official CSST MSC v3.0 calibration bundle**: Includes all 12 spectroscopic CCDs (24 left/right grating configs), 120 per-grating throughput curves (`0, +1, +2, -1, -2`), official Hubble sky background, chip definitions, and `FieldDistModel_v2.0` high-order focal-plane distortion models.
- **High-accuracy numerical & optical core**: Exact Gauss-Jacobi radial quadrature for arbitrary Sérsic $n \in [0.5, 8]$, PSF-adaptive azimuthal rings, 2× separable FFT continuum convolution, non-Gaussian 2D optical PSF (`CSSTOpticalPSF`, `FITS2DPSFOptics`, and `CSSTSLSPSFInterp`), and three input paths (parametric galaxies, CESS 1D products, and raw unconvolved BayeSED catalogs).

### 2. Extended Disk Kinematics & Systematics Pipeline
- Continuous source-plane forward modeling (`fit_kinematics_2d`, `fit_multiroll_kinematics_2d`) with two-stage IRLS, Gauss-Newton covariance uncertainties, opposite-dispersion dual-grating (`GI2 + GI1`) and multi-band (`GV + GI`) joint fitting, and free `[N II]/Hα` measurement.
- Dedicated modules for PSF wavefront tolerance, 5-tier crowded-field joint deblending, clumpy H II disks, bulge+disk Balmer absorption, radial metallicity gradients, and CSST Wide/Deep survey yield & Tully-Fisher forecasts.

### 3. Parallel Full-CCD / 12-Chip Simulation & 2D→1D Optimal Extraction
- Memory-safe parallel rendering of full `9232 × 9216` CCDs and 12-chip sky pointings with `split_x = 3685` dual-grating seam partitioning, off-detector inflow, and realistic 16-channel/saturation/CR/bad-pixel detector effects (`DQ` bitmask).
- 2D→1D Boxcar and Horne (1986) optimal extraction, 0th-order circular/Kron/2D matched-filter photometry, direct 2D-vs-1D SNR benchmarking, and Gravity PBS batch runners (`scripts/gravity/slitless2d_bayesed_batch.py` & `.pbs`).

### 4. Reorganized User Documentation & Technical Report Archive
- Rewritten bilingual `README`, `QUICKSTART`, `USER_GUIDE`, `SCIENCE_MODELS`, and `SLITLESS2D_GUIDE` focused on clear astrophysical explanations and practical workflows.
- Full series of 2D development and scientific validation reports (v2–v7, 20 figures) archived under `docs/slitless2d_reports/`.

---

## Upgrade Notes from v0.9.0
- All existing 1D CLI commands (`cess simulate`, `cess el-detect`, `cess merge`, `cess-viewer`), HDF5 schema 3.0 outputs, and packaged 1D resources remain fully compatible.
- On HPC clusters running `scripts/gravity/preflight.sh` or `catalogue_array.py`, update `CESS_EXPECTED_VERSION=1.0.0`.
