# CESS Track 3 Stage 3A Technical Execution Plan (WP-3A.1 – WP-3A.3)

- **Branch**: `feat/track3-catalog-calibration` (branched from `main` = `7b3e702`, `CESS v1.1.0`)
- **Date**: 2026-12-18
- **Environment**: `/Users/rain/CESS/.envs/cess/bin/python` (`CESS 1.1.0`)
- **Scope**: Upstream physical calibration gate (`WP-3A.1`, completed with baseline report), streaming DESI `FastSpecFit` + DR9 Tractor preprocessing and `1.5"` fiber aperture audit (`WP-3A.2`), and COSMOS2020 Route B deep + faint-wide ELG pipeline (`WP-3A.3`).

---

## 1. WP-3A.1 Completion Status & Baseline Reference

- **Deliverables**:
  - Gating CLI & library: [scripts/validate_intrinsic_catalog.py](file:///Users/rain/CESS/scripts/validate_intrinsic_catalog.py)
  - Unit test suite: [tests/test_validate_intrinsic_catalog.py](file:///Users/rain/CESS/tests/test_validate_intrinsic_catalog.py) (`27 passed in 2.88 s`, zero warnings)
  - Baseline failure report on `seedcat2_0420_1058_MzLS` (`N = 23,492`, `3.0668 deg²`, companion legacy CESS product):
    - JSON: [seedcat2_mzls1058_baseline_report.json](file:///Users/rain/CESS/results/track3_stage3a/wp3a1_seedcat2_mzls1058_baseline/seedcat2_mzls1058_baseline_report.json)
    - Figure: [seedcat2_mzls1058_baseline_diagnostics.png](file:///Users/rain/CESS/results/track3_stage3a/wp3a1_seedcat2_mzls1058_baseline/seedcat2_mzls1058_baseline_diagnostics.png) (plus vector PDF)
- **Exit-code CI contract**: returns `0` (`PASS`), `2` (`FAIL`), `1` (I/O error). Every new upstream catalog produced in WP-3A.2, WP-3A.3, WP-3A.4, and Stage 3B MUST pass all four gates (`EXIT_CODE = 0`) before entering CESS 1D (`csst_1d_v11`) or 2D (`slitless2d`) production simulations.

---

## 2. WP-3A.2: Streaming `TARGETID -> FastSpecFit + Tractor` Pipeline & DESI `1.5"` Fiber Aperture Audit

### 2.1 Scientific & Engineering Objectives
1. **Gravity-ready streaming FITS converter (`scripts/prepare_desi_modern_catalog.py`)**: Convert massive single-file or multi-file FITS catalogs (validated now on public **DESI DR1 `FastSpecFit` `iron` + DR9 Tractor**, and deployed directly in early January 2027 on Gravity for the `22M`-source, `~15,300 deg²`, `r < 20.175`, `0 < z <= 0.6` DESI DR3 BGS lightcone FITS) into sharded, compact `ModernCatalogAdapter` HDF5 files while keeping peak worker RSS `<= 8–16 GB` (strict ceiling `<= 24 GB`).
2. **Quantitative `1.5"` fiber aperture bias audit (`scripts/audit_desi_fiber_aperture.py`)**: Audit systematic biases of DESI's `1.5"` diameter (`r_fib = 0.75"`) fiber aperture correction (`APERCORR`, `APERCORR_G/R/Z`, Tractor `FLUX / FIBERFLUX`, and PSF-convolved Sérsic fraction) on extended low-redshift disks (`R_e >= 0.5"`), establishing a calibrated total `Hα` flux correction closed against **GAMA (Gunawardhana+2013)**, **Hayashi+2020**, and **MaNGA** IFU radial growth curves.

### 2.2 Public Data Sources & Known Data-Model Caveats
- **DESI DR1 `FastSpecFit` VAC (`specprod = iron`)**:
  - Public base URL: `https://data.desi.lbl.gov/public/dr1/vac/dr1/fastspecfit/iron/`
  - Primary BGS catalog: `fastspec-iron-main-bright.fits` (or HEALPix shards `fastspec-main-bright-*.fits.gz`, ~3–5M BGS galaxies)
  - FITS HDUs: `HDU01 (METADATA)` (`TARGETID, RA, DEC, Z, PHOTSYS, FLUX_G/R/Z, FIBERFLUX_G/R/Z, MW_TRANSMISSION_G/R/Z, TYPE, SHAPE_R, SHAPE_E1, SHAPE_E2, SERSIC`), `HDU02 (SPECPHOT)` (`APERCORR, APERCORR_G/R/Z`), `HDU03 (FASTSPEC)` (`LOGMSTAR, SFR, AV, HALPHA_FLUX/IVAR/EW/SIGMA, NII_6584_FLUX, NII_6548_FLUX, HBETA_FLUX, OIII_5007_FLUX, OIII_4959_FLUX, OII_3726_FLUX, OII_3729_FLUX, SII_6716_FLUX, SII_6731_FLUX`, fluxes in `10^-17 erg s^-1 cm^-2`).
  - **Known Iron VAC caveat (must handle defensively)**: Verify `MW_TRANSMISSION_{G,R,Z}` consistency on `FIBERFLUX_{G,R,Z}` vs `FLUX_{G,R,Z}` before computing custom broadband ratios, and validate `TARGETID` row alignment across HDUs (already enforced in `validate_intrinsic_catalog.py`).

### 2.3 Bounded-Memory Streaming Architecture (`22M` Sources -> `~110` HDF5 Shards)
1. **Chunked FITS reader**: Read input FITS via `astropy.io.fits.open(..., memmap=True)` (or `fitsio.FITS` if installed on Gravity) in slices of `N_chunk = 200,000` rows, extracting only the declared column whitelist (~40 columns -> `< 150 MB` RAM/chunk).
2. **Hash-partitioned external join on `TARGETID` (and `halo_id`)**:
   - Partition `FastSpecFit` and DR9 Tractor (and in Stage 3B, the 22M-row BGS lightcone and N-body halo catalog) into `K = 64` buckets by `TARGETID % 64` in compressed Arrow/Parquet or HDF5 staging files.
   - Each join bucket holds `<= 350k` rows (`< 250 MB` RAM), guaranteeing peak RSS `<= 4–8 GB` on a single worker with exact 1-to-1 `TARGETID` uniqueness checks and join-provenance counters (`n_matched`, `n_unmatched`, `n_duplicate_targetid`).
3. **Compact `ModernCatalogAdapter` HDF5 emission (per `200k`-source shard)**:
   - `/catalog`: structured table (`TARGETID, RA, DEC, z, log_mstar, log_sfr, Av, MAG_G, MAG_R, MAG_Z, TYPE, SHAPE_R, SHAPE_E1, SHAPE_E2, SERSIC, APERCORR, APERCORR_G, APERCORR_R, APERCORR_Z`, plus Stage 3B `halo_id, M_halo, V_max, V_circ`).
   - `/sed/continuum_wavelength_rest_aa`: shared rest grid (`1000–16000 Å`, `R >= 1500`, `~6,000` knots, `48 KB`).
   - `/sed/continuum_basis`: `(K, W)` `float32` SPS/FastSpecFit continuum basis (`K = 16–32`, `< 1.5 MB`).
   - `/sed/continuum_coeffs`: `(N_shard, K)` `float32` continuum amplitudes (`~16–25 MB`/shard), flux-anchored to DR9 `g, r, z` (`W1, W2` where available).
   - `/sed/emission_lines`: sparse compound table (`source_row, wave_rest_aa, flux_cgs, sigma_kms`) storing the 10–12 primary optical lines per source (`~55 MB`/shard; total `~12–15 GB` for all 22M sources across 110 shards, directly consumable by `scripts/gravity/catalogue_array.py` and `cess simulate --preset csst_1d_v11`).
4. **Memory & Determinism Verification**:
   - Benchmark peak RSS via `/usr/bin/time -l` (macOS) / `resource.getrusage` on a `500k`-row DESI DR1 pilot and extrapolate linear chunk ceiling (`target < 12 GB` RSS, zero growth across chunks).
   - Verify round-trip compatibility with `ModernCatalogAdapter` and `cess simulate --preset csst_1d_v11 --chunk-size 1000`.

### 2.4 DESI `1.5"` Fiber Aperture Audit Protocol (`scripts/audit_desi_fiber_aperture.py`)
1. **Pilot sample**: `100k–300k` DESI DR1 BGS galaxies (`0.02 <= z <= 0.45`, `r < 19.5` Bright + `19.5 <= r < 20.175` Faint, `HALPHA_SNR >= 5`, Tractor `TYPE in {EXP, SER, REX}`, clean photometry flags).
2. **Five aperture-scaling arms**:
   - **Arm 0**: Raw fiber flux (no aperture correction)
   - **Arm 1**: FastSpecFit default median `APERCORR`
   - **Arm 2**: Blue-band `APERCORR_G` (closer spatial match to star-forming disk light)
   - **Arm 3**: Red-band `APERCORR_R` / `APERCORR_Z` (bulge-weighted baseline)
   - **Arm 4**: Analytic PSF-convolved elliptical Tractor Sérsic correction `1 / f_fib(SHAPE_R, n, q, seeing_fwhm)` evaluated for `R_e,gas / R_e,star ∈ {1.00, 1.15, 1.25}` plus empirical `(g - r, M*, R_e / r_fib)` color-gradient correction (Brinchmann+2004 / MaNGA Belfiore+2018 prescription).
3. **Diagnostic tests & acceptance gates**:
   - Stratified residual trend of `log(L_Hα,corr / SFR_SED)` and `EW_0(Hα)` vs `SHAPE_R / 0.75"` across bins of `SHAPE_R` (`<0.5"`, `0.5–1.0"`, `1.0–2.0"`, `>=2.0"`), `SERSIC n`, `g - r`, and `log M*`.
   - Direct `validate_intrinsic_catalog.py` closure of each arm against **GAMA (Gunawardhana+2013)** (`z < 0.35`, dust-corrected) and **Hayashi+2020** (`z = 0.25, 0.40`, observed).
   - **Acceptance criterion**: Recommended aperture model achieves `EXIT_CODE = 0` in `validate_intrinsic_catalog.py`, closes within `±0.15 dex` of GAMA/Hayashi+2020 LFs, and reduces `|d(Δlog F_Hα) / d(R_e / r_fib)| < 0.05 dex` for extended disks (`R_e >= 0.5"`).

---

## 3. WP-3A.3: Route B — COSMOS2020 Deep Field (`400 deg²`) & Wide Faint High-EW Tail (`z_AB > 21, z > 1.0`)

### 3.1 Scientific Motivation
WP-3A.1 baseline diagnostics on `seedcat2_0420_1058_MzLS` quantitatively confirm that the `z_AB < 21` DESI LS parent catalog becomes strongly incomplete above `z ~ 0.8` (`OII_z0923` falls `-0.56 dex` and `OII_z1193` falls `-0.39 dex` below Hayashi+2020 despite the uncalibrated `+0.8 dex` nebular excess). Per the 2026-12-18 project decision, **Route B (COSMOS2020 Farmer)** serves two critical CSST science regimes simultaneously:
1. **CSST Deep Field (`400 deg²`, `16 × 250 s`)**: Complete emission-line survey forecast (`Hα`, `[O III]`, `[O II]`, `Hβ`) down to `i ~ 25–26 AB` across `0.05 < z < 1.7`.
2. **CSST Wide Field (`17,500 deg²`, `4 × 150 s`) faint tail (`z_AB > 21 mag`, `z > 1.0`)**: Captures faint-continuum, high-EW star-forming galaxies missed by DESI LS (`z_AB < 21`) whose emission lines still exceed CSST Wide `S/N >= 5` thresholds.

### 3.2 Data Ingestion & Morphology Cross-Match (`scripts/prepare_cosmos2020_modern_catalog.py`)
1. **Primary photometric & physical catalog**:
   - Source: `COSMOS2020_FARMER_R1_v2.2_p3.fits.gz` (Weaver et al. 2022, ApJS 258, 11; IRSA `https://irsa.ipac.caltech.edu/data/COSMOS/tables/cosmos2020/`).
   - Quality mask: `FLAG_COMBINED == 0` (clean UltraVISTA + HSC overlap, exact effective area **`Ω = 1.27 deg²`**), `lp_type == 0` (galaxies; stars excluded, X-ray AGN flagged separately), `HSC_i_MAG < 26.0` (or `UVISTA_Ks_MAG < 25.5`), yielding `~200k–300k` galaxies with `photo-z` precision `σ_NMAD ~ 0.01(1+z)` at `i < 24`.
   - Retain both **LePhare** (`lp_zPDF, lp_mass_med, lp_SFR_med, lp_Av, lp_zPDF_l68/u68`) and **EAZY** (`ez_z_phot, ez_mass, ez_sfr, ez_Av`) columns to propagate SED-code systematics into final Route B error bars.
2. **Morphology integration (Zero `4 pix` Pile-Up)**:
   - Cross-match (`<= 0.5"` radius) against the public **HST/ACS `F814W` COSMOS Morphology Catalog** (Zurich / Scarlata+2007 / Leauthaud+2007 / Griffith+2012 on IRSA) to attach empirical `(R_e, n, b/a, PA)` for `i <= 24.0` galaxies (`~70–85%` coverage).
   - For faint/unmatched sources, generate continuous physical morphologies via CESS v1.1.0 `sample_physical_morphology(log_mstar, z, log_sfr=..., rng=...)` (van der Wel+2014 `R_maj(M*, z)`, `n`-coupled 3D `b/a`, deterministic seed), tagging `morph_source ∈ {ACS_F814W, vdW14_physical}`.

### 3.3 Calibrated Intrinsic Spectral & Emission-Line Synthesis (Zero Hard Clipping)
1. **High-resolution continuum basis (`R >= 1500`)**: Fit a compact `K = 16–32` BC03/FSPS stellar continuum basis (`900–25000 Å` rest) directly to COSMOS2020 `30+`-band fluxes (`NUV, u*, HSC grizy, UltraVISTA YJHKs, IRAC ch1/ch2`) at `z = lp_zPDF` (preserving observed colors to `< 0.03 mag` RMS and ensuring `R >= 1500` for CESS v1.1.0).
2. **Empirically calibrated emission-line model (anchored to `zCOSMOS`, `VUDS`, `FMOS-COSMOS`, `MOSDEF`)**:
   - **`Hα` intrinsic luminosity**: Kennicutt & Evans (2012) Chabrier zero point `log10(L_Hα,int / SFR) = 41.30` + realistic `0.15 dex` intrinsic log-normal scatter (strictly NO per-source hard clipping!), attenuated with mass-dependent nebular extinction `A_Hα(M*, A_V)` calibrated on FMOS-COSMOS (`Kashino+2013`) & Garn & Best (2010).
   - **`Hβ`**: Case B `Hα / Hβ = 2.86` with differential Calzetti/Cardelli nebular dust attenuation.
   - **`[N II] λλ6548,6583` & `[S II] λλ6716,6731`**: Curti+2020 local MZR + redshift evolution (`Zahid+2014` / `Sanders+2021` MOSDEF) mapped through Curti+2020 `N2` and `S2` calibrations with `0.13 dex` scatter.
   - **`[O III] λλ4959,5007` & `[O II] λλ3726,3729`**: Jointly mapped along the evolving redshift-dependent BPT & `O32` locus (`Kewley+2013`, `Kashino+2019` FMOS-COSMOS, `Sanders+2021` MOSDEF), cross-checked directly against `Hayashi+2020` (`z = 0.4–1.5`), `Comparat+2016` (`z = 0.4–1.6`), and `Khostovan+2015` (`z = 0.84–2.23`) observed luminosity functions.
   - **High-z `Lyα` (`z > 1.5`, GU optional)**: Empirical `EW_0(Lyα)` escape-fraction distribution (`Cassata+2015` VUDS) stored cleanly in `sed/emission_lines` and flagged separately in analysis.
3. **Export**: Write directly to a `ModernCatalogAdapter` HDF5 (`~400–600 MB` total for `~250k` galaxies, easily runnable locally on Apple M1 Pro or on Gravity).

### 3.4 Mandatory Validation Gate & Dual-Depth CESS v1.1.0 Simulation Plan
1. **WP-3A.1 Gate Acceptance (Blocking Prerequisite)**:
   - Execute `scripts/validate_intrinsic_catalog.py cosmos2020_farmer_modern.hdf5 --format modern_hdf5 --area-deg2 1.27 --imf chabrier --H0 70.0 --Om0 0.3`.
   - Require `EXIT_CODE = 0` (`PASS` on all 4 gates: solar-Z `|Δ(L_Hα/SFR)| <= 0.15 dex`, Curti+2020 BPT/MZR closure, `Hα / [O III] / [O II]` LF bright-end closure across `z = 0.15–1.5` within `±0.25 dex`, normal `EW_0(Hα)` & continuous `R_e–M*` with zero `4 pix` pile-up).
2. **Dual-Survey `CESS v1.1.0` (`--preset csst_1d_v11`) Runs**:
   - **Wide (`4 × 150 s`)**: Quantify `GU/GV/GI` matched-filter detection & 10-line forced measurement completeness `C(F_line, EW_0, R_e, z)` and exact surface density split between `z_AB <= 21` (overlap with Route A) and **`z_AB > 21, z > 1.0`** (faint high-EW tail).
   - **Deep (`16 × 250 s`, `400 deg²`)**: Quantify full deep-field `dN/dz/deg²`, limiting line flux (`50%` completeness), and deconvolved `Hα / [O III] / [O II]` luminosity functions.
   - **Error Budget**: Fold in `1.27 deg²` cosmic variance (`~8–15%` per `Δz = 0.2` bin, Driver & Robotham 2010 / Moster+2011) and LePhare vs EAZY SED-prior systematics.

---

## 4. Recommended Implementation Sequence (Next Sessions)

| Order | Work Package | Primary Scripts & Tests | Target Acceptance Gate |
| :---: | :--- | :--- | :--- |
| 1 | **WP-3A.1** (Done) | `scripts/validate_intrinsic_catalog.py`, `tests/test_validate_intrinsic_catalog.py` | 27/27 pytest pass; `seedcat2_0420_1058_MzLS` baseline failure report archived |
| 2 | **WP-3A.2a** | `scripts/prepare_desi_modern_catalog.py` + unit/RSS benchmark tests | Streaming `FITS -> ModernCatalogAdapter HDF5`, RSS `< 12 GB` on 500k pilot, 100% `ModernCatalogAdapter` round-trip |
| 3 | **WP-3A.2b** | `scripts/audit_desi_fiber_aperture.py` on DESI DR1 BGS pilot | Calibrated aperture correction passing `validate_intrinsic_catalog.py` (`EXIT_CODE = 0`) & flat `R_e/r_fib` residual |
| 4 | **WP-3A.3** | `scripts/prepare_cosmos2020_modern_catalog.py` + dual Wide/Deep `CESS v1.1.0` run | COSMOS2020 `ModernCatalogAdapter` passes WP-3A.1 (`EXIT_CODE = 0`); delivers `z_AB > 21, z > 1.0` Wide & Deep ELG forecasts |
| 5 | **WP-3A.4** | Route A empirical recalibration of `seedcat2` (`z < 21`) + 2D DESI LS real-sky pilot | Both pass WP-3A.1 (`EXIT_CODE = 0`) and run end-to-end on `CESS v1.1.0` 1D & 2D engines |
