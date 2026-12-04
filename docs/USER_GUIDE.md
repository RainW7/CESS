# CESS v1.0.0 User Guide

[English](USER_GUIDE.md) | [简体中文](USER_GUIDE_zh-CN.md)

This guide covers end-to-end usage of **CESS v1.0.0** for both **1D large-sample CSST slitless spectroscopy (`cess`)** and **2D multi-order modeling, galaxy kinematics, full-CCD simulation, and 2D→1D extraction (`cess.slitless2d`)**. For physical equations and modeling conventions, see [SCIENCE_MODELS.md](SCIENCE_MODELS.md).

---

## 1. Choosing Between the 1D and 2D Engines

| Research Task | Recommended Engine | Entry Point |
| :--- | :--- | :--- |
| Large-sample S/N forecasts, redshift completeness, emission-line luminosity functions ($10^4\text{–}10^7$ galaxies) | **1D Emulator (`cess`)** | `cess simulate` |
| Multi-order (`0, +1, +2, +3, -1, -2`) 2D spectral stamps, PSF/distortion studies, disk rotation-curve recovery, crowding deblending | **2D Engine (`cess.slitless2d`)** | `python -m cess.slitless2d` or Python API |
| Full `9232 × 9216` CCD / 12-chip sky-pointing scenes with detector effects & 2D→1D optimal extraction | **2D Engine (`cess.slitless2d`)** | `render_ccd_field`, `simulate_12chip_pointing`, `slitless2d_bayesed_batch.py` |

---

## 2. Installation & Environment Setup

CESS requires **Python 3.12**. Create a dedicated environment and install from the repository root:

```bash
conda create -n cess python=3.12 pip -y
conda activate cess
cd /path/to/CESS
python -m pip install '.[tools,plot]'
cess --version   # 1.0.0
```

Optional extras:
- `.[viewer]` — enables the desktop HDF5 browser (`cess-viewer`, requires Tk).
- `.[render]` — optional GalSim helper for MGE morphology checks.

For Linux HPC clusters (e.g., glibc 2.17) or offline wheel installations, follow [INSTALL.md](INSTALL.md).

---

## 3. Input Catalog Format (BayeSED HDF5)

Both the 1D emulator and the 2D raw-SED bridge read standard BayeSED HDF5 catalogs containing:
- `/ID` — 1D source identifiers (`N,`).
- `/best_fit/wavelength_rest` — shared rest-frame wavelength grid in microns (`W,`, strictly increasing).
- `/best_fit/z` — galaxy redshifts (`N,`).
- `/best_fit/spec_*` — observed-normalized flux density $f_\nu$ in $\mu\text{Jy}$ (`N, W`).
- `/parameters` & `/parameters_name` — catalog columns including magnitudes (`MAG_G`, `MAG_R`, `MAG_Z`), coordinates (`RA`, `DEC`), stellar mass, and morphology.

Invalid rows (e.g., non-finite flux or out-of-range redshift) are preserved in original row order in the output HDF5 with `data_mask = 2` and descriptive bitmask flags (`input_quality_flags`), so row indices always map 1-to-1 back to the input catalog.

---

## 4. Running 1D Slitless Simulations (`cess`)

### Basic Single-File & Directory Runs

```bash
# Generate a 4-galaxy toy file to test your installation
python examples/make_toy_input.py toy.hdf5 --sources 4

# Preview a run without writing science products
cess simulate -i toy.hdf5 -o results_1d --all-effects --dry-run

# Run full 1D simulation (morphology + WCE + 7-band/0th photometry + emission lines)
cess simulate -i toy.hdf5 -o results_1d --all-effects --seed 1214

# Process a directory of HDF5 catalogs across 4 parallel file workers
cess simulate -i /path/to/catalog_dir -o /path/to/output_dir --all-effects -j 4
```

### Science Switches & Modes
The four optional science switches default to **off** for minimal fast runs and can be toggled individually or together with `--all-effects`:
- `--morphology` — applies galaxy morphological self-broadening along the dispersion axis.
- `--wavelength-error` — applies random sub-pixel wavelength-calibration shifts and propagates `covariance_lag1`.
- `--photometry` — computes CSST 7-band (`NUV u g r i z y`) and zeroth-order passband-integrated photometry.
- `--emission-lines` — detects emission-line peaks and measures window fluxes and S/N.

Additional modes:
- `--mode paired-wce` — outputs paired branches without and with wavelength-calibration error sharing the same noise realization.
- `--source-start START --source-stop STOP` — processes a specific zero-based row slice `[START, STOP)`.
- `--config /path/to/custom_parameters.json` — overrides default CSST instrument or exposure settings.

### Chunking, Merging & Resuming Large Catalogs

```bash
# Split one large catalog into 1000-row chunks and run 4 workers
cess simulate -i big.hdf5 -o chunks --all-effects --chunk-size 1000 -j 4

# Merge chunks into one self-contained HDF5 in original row order
cess merge -i chunks -o merged/big_complete.hdf5 --input-source big.hdf5

# Save a manifest to safely resume interrupted batch runs
cess simulate -i /path/to/catalog_dir -o /path/to/out --all-effects --manifest /path/to/out/run.json
cess simulate -i /path/to/catalog_dir -o /path/to/out --all-effects --manifest /path/to/out/run.json --resume
```

Existing output files are never silently overwritten. To re-run emission-line detection on already simulated 1D spectra, use `cess el-detect -i product.hdf5 -o el_out`. See [COMMANDS.md](COMMANDS.md) for a complete CLI reference.

---

## 5. Reading 1D Products & Desktop Viewer

1D outputs use structured **HDF5 schema 3.0** (full field definitions in [OUTPUT_LAYOUT.md](OUTPUT_LAYOUT.md)):
- `/catalog/` — `ID`, `input_row_indices`, `data_mask`, `parameters_desi`, `parameters_grism`.
- `/spectra/{GU,GV,GI}/` — `wave`, `wave_edges`, `flux_ujy_model`, `flux_ujy`, `ferr`, `snr`, `covariance_lag1`, `spec_mask`, `snr_mask`.
- `/photometry/` & `/zero_order/{GU,GV,GI}/` — 7-band and 0th-order model/observed fluxes, magnitudes, errors, and S/N.
- `/emission_lines/{GU,GV,GI}/` — detected candidates, reference peaks, and window flux measurements.

```python
from cess.io.products import open_product

with open_product("results_1d/CSST_grism_toy_4.hdf5") as prod:
    wave = prod.spectra["GI"]["wave"][:]
    fnu  = prod.spectra["GI"]["flux_ujy"][0]
    ferr = prod.spectra["GI"]["ferr"][0]
```

To explore HDF5 catalogs and spectra interactively (with filtering, scatter plots, and CSV/figure export):

```bash
cess-viewer results_1d/CSST_grism_toy_4.hdf5
```

See [VIEWER.md](VIEWER.md) for desktop viewer shortcuts and plotting expressions.

---

## 6. 2D Slitless Modeling, Kinematics & Full-CCD Simulation (`cess.slitless2d`)

`cess.slitless2d` extends CESS to full 2D detector images using official `csst_msc_sim v3.0` focal-plane configs, per-grating throughputs, non-Gaussian 2D optical PSFs, and `FieldDistModel_v2.0` distortion across all 12 spectroscopic CCDs:

- **Single-galaxy multi-order 2D synthesis**: `simulate_parametric_galaxy` and `simulate_from_cess_1d` (or CLI `python -m cess.slitless2d multiorder`) render orders `0, +1, +2, +3, -1, -2`.
- **Disk rotation-curve recovery**: `FastMultiLineRenderer`, `fit_kinematics_2d`, `fit_multiroll_kinematics_2d`, and `extract_pv_curve` measure 2D rotation curves with support for opposite-dispersion `GI2+GI1`, multi-band `GV+GI`, free `[N II]/Hα`, crowded-field joint deblending (`crowding.py`), and astrophysical morphology systematics (`morphology.py`).
- **Full-CCD / 12-chip simulation & 2D→1D extraction**: `render_ccd_field` (parallel multi-worker rendering with `CSSTDetectorEffects`), `simulate_12chip_pointing`, `extract_1d_spectrum` (Boxcar & Horne optimal), `measure_0th_order_snr`, and `compare_2d_extraction_to_cess1d`.

See the dedicated [2D Slitless Spectroscopy Guide](SLITLESS2D_GUIDE.md) for runnable Python examples and the [2D Technical Reports Archive (v2–v7)](slitless2d_reports/README.md) for quantitative science forecasts.

---

## 7. HPC / PBS Cluster Workflows

CESS includes ready-to-use PBS/Torque batch scripts under `scripts/gravity/`:
- **Large-scale 1D catalog arrays**: `scripts/gravity/catalogue_array.py` and `scripts/gravity/cess.pbs` (see [scripts/gravity/ARRAY.md](../scripts/gravity/ARRAY.md) and [scripts/gravity/README.md](../scripts/gravity/README.md)).
- **2D raw BayeSED batch runs (`stamps` & `pointing`)**: `scripts/gravity/slitless2d_bayesed_batch.py` and `scripts/gravity/slitless2d_bayesed.pbs`.

All cluster scripts pin native BLAS/OpenMP thread counts to 1 per worker to avoid CPU oversubscription and support `--dry-run` preflight and `--resume` recovery.
