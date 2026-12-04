# CESS Changelog

[English](CHANGELOG.md) | [简体中文](CHANGELOG_zh-CN.md)

## v1.0.0 (2026-12-04)

Major milestone integrating full **2D CSST slitless spectroscopy forward modeling, galaxy kinematics recovery, full-CCD/12-chip simulation, and 2D-to-1D optimal extraction** (`cess.slitless2d`) alongside the established 1D large-sample emulator (`cess`).

### New 2D Slitless Engine (`cess.slitless2d`)
- **Official CSST MSC v3.0 calibration assets**: Packaged 24 grating configs (12 spectroscopic CCDs), 120 per-grating order throughputs (`0, +1, +2, -1, -2`), official Hubble sky background, chip definitions, and `FieldDistModel_v2.0` focal-plane distortion tables under `src/cess/slitless2d/data/csst_msc_sim_v3/`.
- **High-accuracy numerical & optical rendering**: Exact Gauss-Jacobi radial quadrature for arbitrary Sérsic $n \in [0.5, 8]$, PSF-adaptive azimuthal rings, 2× oversampled separable FFT static continuum rendering, non-Gaussian 2D optical PSF (`CSSTOpticalPSF`, `FITS2DPSFOptics`, and `CSSTSLSPSFInterp` ready for NAOC `SLS_PSF_PCA_fp`), and high-order field distortion with smooth rim tangent extension.
- **Multi-order synthesis from 3 input sources**: Supports parametric galaxies, standalone CESS 1D HDF5 products, and raw unconvolved BayeSED HDF5 spectra across diffraction orders `0, +1, +2, +3, -1, -2`.
- **2D disk rotation-curve recovery & systematics**: Continuous source-plane forward modeling (`fit_kinematics_2d`, `fit_multiroll_kinematics_2d` with unbiased two-stage IRLS, Gauss-Newton covariance, `GV+GI` independent amplitudes, and free `[N II]/Hα` fitting), model-independent PV centroid extraction, PSF wavefront tolerance diagnostics, 5-tier crowded-field joint contamination deblending, clumpy H II disk / bulge+disk Balmer absorption / radial `[N II]/Hα` gradient modeling, and CSST Wide/Deep survey yield & Tully-Fisher forecast tools.
- **Full-CCD & 12-chip simulation + 2D→1D extraction**: Memory-safe parallel `9232 × 9216` single-CCD and 12-chip sky-pointing simulator with `split_x = 3685` dual-grating seam partitioning, off-detector inflow, and realistic detector effects (16-channel readout, saturation/blooming, cosmic rays, bad pixels/columns, 5-bit `DQ` mask); 2D→1D Boxcar & Horne optimal extraction, 0th-order circular/Kron/2D matched-filter photometry, and direct 2D-vs-1D SNR benchmarking.
- **HPC / Gravity BayeSED 2D batch runner**: Added `scripts/gravity/slitless2d_bayesed_batch.py` and `scripts/gravity/slitless2d_bayesed.pbs` (verified on Gravity with real unconvolved BayeSED spectra and paired CESS 1D products).

### Documentation & Packaging
- Reorganized all user-facing bilingual documentation (`README`, `QUICKSTART`, `USER_GUIDE`, `SCIENCE_MODELS`, `SLITLESS2D_GUIDE`, `RELEASE_NOTES_v1.0.0`) around clear astrophysical explanations and practical workflows.
- Archived the full series of 2D technical reports (v2–v7) and figures under `docs/slitless2d_reports/`.
- Kept 100% compatibility with existing CESS 1D workflows, HDF5 schema 3.0 products, and the `src/cess/data/` resource bundle.

---

## v0.9.0

- Structured Python 3.12 package (`src/cess`) with CLI commands `cess simulate`, `cess el-detect`, `cess merge`, and bilingual desktop HDF5 viewer `cess-viewer`.
- Adopted CSST GU/GV/GI bandpass limits (2550–4100 / 4000–6400 / 6200–10000 Å) and central resolving powers (287 / 232 / 207) from arXiv:2511.06917v2, with Gaussian $R = 300$ BayeSED template LSF handling.
- Added chunked multiprocessing, manifest-based resume, structured HDF5 schema 3.0, wavelength-calibration error covariance propagation (`paired-wce`), 7-band + 0th-order synthetic photometry, emission-line detection/measurement, positive MGE strip morphology, and Gravity PBS catalogue-array runners.
