# CESS Changelog

[English](CHANGELOG.md) | [简体中文](CHANGELOG_zh-CN.md)

## v1.1.0 (2026-12-18)

Scientific calibration, modeling, and performance release across both the **1D fast emulator (`cess`)** and **2D slitless kinematics engine (`cess.slitless2d`)**, preserving 100% backward compatibility with `v1.0.0` defaults (`legacy_v10`).

### 1D Fast Emulator Upgrades (`--preset csst_1d_v11`)
- **Official `csst_msc_sim v3.0` 1D calibration preset (`csst_1d_v11`)**: Constant-dispersion grids (`GU/GV/GI = 4.145 / 5.823 / 9.216 Å/pix`), Chip-1 v3.0 throughputs, official `sky_emiss_hubble_50_50_A.dat` sky (`V = 22.31 AB`), `read_noise = 4.5 e-/exp`, and 5-order diffuse sky (`0, +1, +2, -1, -2`, matching 2D `csst_msc_v3` to `< 0.0003%`).
- **Continuous vectorized MGE morphology & 1D Horne optimal extraction**: Replaced legacy 4D `widthlib/heightlib` lookup tables with a 42.5 KB continuous Sérsic MGE table (`0.5 <= n <= 8.0`, `src/cess/morphology/fast_mge.py`); added adaptive strips, 1D Horne (1986) inverse-variance extraction (`+22.4%` S/N gain, `0.27%–2.5%` 1D↔2D closure), read-noise-inclusive sky variance, and padded edge convolution (`100%` valid science pixels).
- **Photometry, matched-filter emission lines & physical priors**: Exact Hoyt-CDF elliptical Kron broadband (`NUV..y`, `+2.27–2.35 mag` depth recovery) and 4-exposure 0th-order photometry (`7.8–10.4×` S/N recovery); weighted-continuum matched-filter emission-line detection across `GU/GV/GI` + 10 forced atomic lines (`src/cess/lines/matched_filter.py`); continuous van der Wel+2014 `R_maj(M*, z)` & `n`-coupled 3D `b/a` morphology with Tractor passthrough (`src/cess/morphology/physical.py`); flux-conserving `wavelength_shift` WCE; `per_band` masks; optional J2000 `ecliptic_zodiacal` sky; CODATA 2018 constants; single-pass fused convolution (`1.95×` faster, `-52.1%` HDF5 size); and pluggable `ModernCatalogAdapter` (`src/cess/io/catalog_adapter.py`).

### 2D Slitless & Kinematics Upgrades (`cess.slitless2d`)
- **Low-index Sérsic (`0.2 <= n <= 8.0`), Tractor ingestion & `REX`/`PSF` inclination decoupling**: Core-resolved low-`n` radial quadrature; `parse_tractor_morphology` with no artificial PSF size floor and mandatory `REX`/`PSF` inclination decoupling (`catalog_link.py`, `forecast.py`, `presets.py`).
- **Generalized spectral complexes & `(Re_star, Re_gas, Rt_phys)` decoupling**: Added `Halpha_NII_SII` (`[S II] λλ6716,6731`), named-line indexing, free bounded `fit_nii_ratio`/`fit_sii_ratio`, widened continuous `R_t/R_e` in `[0.15, 3.0]`, explicit `v2re_star_km_s`/`v2re_gas_km_s`, and Balmer-absorption continua.
- **Production blind `(Δx_j, Δy_j, v_sys)` recentering (`recentering.py`, `kinematics.py`)**: Exact `hypot(1, slope)` & curved dispersion velocity vector, Keys cubic sub-pixel shift, `±1,800 km/s` signed coarse-to-fine `v_sys` search + damped joint Gauss–Newton recentering, Schur-complement nuisance covariance propagation, and dual profile-grid + continuous nonlinear backends.
- **Jointly calibrated `Q(D, W, Z_soft)`, standardized statistics & dense shared emission map (`diagnostics.py`, `emission_map.py`)**: Enforced finite discordance `D` and sign-definite interior intervals (`lo * hi > 0`), persisted optimizer failure/early-stop flags, 4-cohort `calibrate_selection_rule`, `detect_multimodal_profile`, separated-denominator `summarize_kinematics_population` + sign-aligned speed bias + `compare_methods_common_q`, float-normalized SHA-256 `deterministic_rng`, and 177-node `dense` / 203-node `hybrid_multiscale` multi-start Tikhonov-NNLS shared emission-map solver (`fit_shared_emission_map`).
- **Multi-epoch `GV + GI` auto-fallback, deep `AB <= 24` crowding & `FieldDistModel_v2.0` nominal residuals (`multiband.py`, `crowding.py`, `distortion.py`)**: Edge-first exposure selection, exact additive-`χ²` multi-band fitting with single-band auto-fallback and `Hα/[O III]` mismatch checks, independent `calibrate_multiband_fpr`, deep `AB <= 24` emission-line galaxy + `1/sin|b|` star crowding fields, and measured `FieldDistModel_v2.0.pickle` nominal residuals cleanly separated from tolerance stress tests.

---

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
