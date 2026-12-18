# CESS v1.1.0

**CSST Emulator for Slitless Spectroscopy**

English | [简体中文](README_zh-CN.md)

**CESS (CSST Emulator for Slitless Spectroscopy)** is an open-source Python simulation and scientific analysis package for the slitless spectrograph aboard the **Chinese Survey Space Telescope (CSST)**. Covering the three CSST grism bands (**GU**, **GV**, and **GI**; 2550–10000 Å), CESS unites two complementary modeling capabilities in a single package:

1. **Fast 1D Slitless Spectral Emulator (`cess`)** — Rapidly converts large galaxy SED catalogs (e.g., millions of BayeSED mock galaxies) into realistic 1D CSST GU/GV/GI spectra with morphology self-broadening, wavelength-calibration errors, seven-band + zeroth-order photometry, emission-line measurements, and an interactive desktop HDF5 viewer.
2. **2D Multi-Order & Kinematics Forward-Modeling Engine (`cess.slitless2d`)** — Synthesizes realistic 2D multi-order (`0, +1, +2, +3, -1, -2`) CSST slitless spectral images anchored to official `csst_msc_sim` (`release_v3.0`) focal-plane configurations, non-Gaussian 2D optical PSFs, and high-order field distortion; supports 2D rotating-disk kinematics recovery, crowded-field deblending, astrophysical morphology systematics, parallel full-CCD (`9232 × 9216`) and 12-chip sky-pointing simulations with detector effects, and 2D-to-1D Boxcar/Horne optimal extraction with 0th/1st-order SNR evaluation.

---

## Quick Start

### Installation (Python 3.12)

```bash
conda create -n cess python=3.12 pip -y
conda activate cess
git clone https://github.com/RainW7/CESS.git
cd CESS
python -m pip install '.[tools,plot]'
cess --version   # 1.1.0
```

See [docs/INSTALL.md](docs/INSTALL.md) for offline wheels, headless HPC/Linux installation, and optional extras (`viewer`, `render`).

### 1D Large-Sample Simulation (CLI)

```bash
# Generate a 4-galaxy toy input and run full 1D simulation (use --preset csst_1d_v11 for v1.1.0 physics)
python examples/make_toy_input.py toy.hdf5 --sources 4
cess simulate -i toy.hdf5 -o results --preset csst_1d_v11 --all-effects --seed 1214

# Inspect outputs in the interactive desktop HDF5 viewer (optional)
cess-viewer results/CSST_grism_toy_4.hdf5
```

### 2D Multi-Order Simulation & Kinematics (Python / CLI)

```bash
# One-command multi-order (0, +1, +2, +3) 2D FITS synthesis
python -m cess.slitless2d multiorder \
  --band GI --orders 0,1,2,3 --ab-mag 18.5 --redshift 0.20 \
  --re-arcsec 0.60 --pa-deg 90 --vmax 200 --output gi_disk_2d.fits
```

```python
from cess.slitless2d import simulate_parametric_galaxy

scene, order_images, prov, inst = simulate_parametric_galaxy(
    band="GI",
    preset="csst_msc_v3",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    ab_mag=18.5,
    redshift=0.20,
    re_arcsec=0.60,
    pa_deg=90.0,
    vmax_km_s=200.0,
    line_complex="Halpha_NII",
    rest_ew_A=80.0,
)
```

---

## CSST Slitless Instrument Baseline

| Band | Wavelength Range (Å) | Central Wavelength (Å) | Central Resolving Power $R$ | Nominal Dispersion (Å/pix) | Spatial REE80 | Spectroscopic CCDs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GU** | 2550 – 4100 | 3370 | 287 | ~4.15 | 0.17" | 4 chips (IDs 3, 4, 27, 28) |
| **GV** | 4000 – 6400 | 5250 | 232 | ~5.95 | 0.19" | 4 chips (IDs 2, 5, 26, 29) |
| **GI** | 6200 – 10000 | 8100 | 207 | ~9.25 | 0.19" | 4 chips (IDs 1, 10, 21, 30) |

- **Telescope & Detector**: 2.0 m primary mirror, `9216 × 9232` pixels per CCD, pixel scale `0.074"/pixel`, dual-grating inward dispersion split at `split_x = 3685` (left half dispersing `+x`, right half dispersing `-x`).
- **Standard Wide Survey Exposure**: `4 × 150 s = 600 s` (Deep Survey: `16 × 150 s = 2400 s`).

---

## Key Capabilities

| Module | Scientific Capabilities |
| :--- | :--- |
| **1D Catalog Emulator (`cess`)** | BayeSED HDF5 & `ModernCatalogAdapter` ingestion, official `csst_msc_sim v3.0`-aligned `csst_1d_v11` preset (plus `legacy_v10` compatibility), exact photon-rate throughput folding, continuous vectorized Sérsic MGE morphology & 1D Horne (1986) optimal extraction, flux-conserving `wavelength_shift` WCE & `paired-wce` mode, Hoyt-CDF elliptical Kron 7-band (`NUV u g r i z y`) and 0th-order photometry, `GU/GV/GI` matched-filter emission-line detection & 10 forced atomic lines, chunked multiprocessing & resumable batch runs |
| **Desktop Viewer (`cess-viewer`)** | Bilingual (EN/ZH) read-only HDF5 browser with per-source 1D spectrum visualization, catalog scatter/histogram plotting, expression filtering, and CSV/figure export |
| **2D Multi-Order Engine (`cess.slitless2d`)** | Parametric, CESS 1D, and raw BayeSED inputs; orders `0, +1, +2, +3, -1, -2`; Gauss-Jacobi & low-index quadrature for arbitrary Sérsic `0.2 <= n <= 8.0`; DR9 Tractor morphology ingestion with mandatory `REX`/`PSF` inclination decoupling; adaptive rings & 2× separable FFT continuum convolution; non-Gaussian 2D optical PSF (`CSSTOpticalPSF`, `FITS2DPSFOptics`, and `CSSTSLSPSFInterp` for NAOC PCA libraries); official `FieldDistModel_v2.0` high-order focal-plane distortion & measured nominal residual calibration |
| **2D Kinematics & Systematics** | Continuous source-plane forward modeling (`fit_kinematics_2d`, `fit_multiroll_kinematics_2d`) with `[S II] λλ6716,6731`, `(Re_star, Re_gas, Rt_phys)` decoupling, blind `(Δx_j, Δy_j, v_sys)` recentering (`±1,800 km/s`) & Schur-complement covariance; 177-node dense / multi-scale shared emission map (`fit_shared_emission_map`); 4-cohort calibrated `Q(D, W, Z_soft)` selection, multimodal diagnostics & standardized statistics; multi-epoch `GV+GI` joint fitting with single-band auto-fallback; deep `AB <= 24` emission-line galaxy & Galactic-latitude star crowding fields; model-independent PV extraction & CSST Wide/Deep Tully-Fisher forecasts |
| **Full-CCD / 12-Chip & Extraction** | Memory-safe parallel `9232 × 9216` single-CCD and 12-chip sky-pointing simulation with split-seam partitioning, off-detector inflow, and realistic detector effects (16-channel readout, saturation/blooming, cosmic rays, bad pixels/columns, 5-bit `DQ` mask); 2D→1D Boxcar & Horne optimal extraction; 0th-order circular/Kron/2D matched-filter photometry & direct 2D-vs-1D SNR benchmarking |

---

## Repository Structure

```text
CESS/
├── src/cess/
│   ├── cli/            # 1D command-line tools (simulate, el-detect, merge, plot)
│   ├── config/         # Instrument & survey configuration loading
│   ├── spectra/        # Spectral units, integration & LSF convolution
│   ├── instrument/     # Sky background, detector noise & wavelength errors
│   ├── morphology/     # Sérsic libraries & Multi-Gaussian Expansion (MGE)
│   ├── photometry/     # 7-band & zeroth-order synthetic photometry
│   ├── lines/          # Emission-line detection & flux measurement
│   ├── pipeline/       # Standard, paired-WCE & batch pipelines
│   ├── io/             # Structured HDF5 (schema 3.0) reader/writer & manifests
│   ├── viewer/         # Bilingual desktop HDF5 viewer
│   ├── data/           # Packaged 1D throughput, sky & morphology resources
│   └── slitless2d/     # 2D multi-order engine, kinematics, crowding, full-CCD & extraction
│       └── data/csst_msc_sim_v3/  # Official CSST MSC v3.0 configs, throughputs & distortion
├── examples/           # Runnable 1D and 2D starter scripts
├── scripts/gravity/    # HPC / PBS batch scripts for 1D catalogs and 2D BayeSED runs
├── docs/               # User guides, scientific models & archived 2D reports (v2–v7)
└── tests/              # Automated verification suite
```

---

## Documentation

- **Getting Started**: [Installation](docs/INSTALL.md) · [Quick Start](docs/QUICKSTART.md) · [User Guide](docs/USER_GUIDE.md) · [Bash Command Manual](docs/COMMANDS.md)
- **2D Slitless Modeling**: [2D Slitless Spectroscopy Guide](docs/SLITLESS2D_GUIDE.md) · [2D Technical Reports Archive (v2–v7)](docs/slitless2d_reports/README.md)
- **Physics & Data Formats**: [Scientific Models & Assumptions](docs/SCIENCE_MODELS.md) · [CSST Instrument Reference](docs/INSTRUMENT_MODEL_251106917.md) · [MGE Morphology Guide](docs/MGE_MODELS.md) · [HDF5 Output Layout](docs/OUTPUT_LAYOUT.md) · [Desktop Viewer](docs/VIEWER.md)
- **HPC / Cluster Workflows**: [Gravity PBS Guide](scripts/gravity/README.md) · [Large-Scale Catalogue Arrays](scripts/gravity/ARRAY.md)
- **Release & Licensing**: [Release Notes v1.1.0](docs/RELEASE_NOTES_v1.1.0.md) · [Release Notes v1.0.0](docs/RELEASE_NOTES_v1.0.0.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE) · [Resource Notice](RESOURCE_NOTICE.md)

---

## Citation, Attribution & Acknowledgments

- **License**: CESS source code and documentation are released under the [MIT License](LICENSE).
- **CSST Official Simulation Resources (`csst-sims/csst_msc_sim`)**: The 2D spectroscopic calibration files bundled under [`src/cess/slitless2d/data/csst_msc_sim_v3/`](src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md) — including the 24 aXe grating configs (`CSST_{GU,GV,GI}{1..8}.conf`), 120 multi-order throughput FITS tables, 12-chip `chip_definition.json`, `FieldDistModel_v2.0` / `FieldDistModelGlobal_mainFP_v1.0` optical distortion models, and `sky_emiss_hubble_50_50_A.dat` — are adapted from **`csst-sims/csst_msc_sim`** (`release_v3.0`, commit `e1da914c`, `https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim`), developed by the **CSST Simulation Team (NAOC / CSST Science Data System)**.
- **Reference Paper**: The packaged 1D GU/GV/GI band boundaries and central resolving powers adopt Table 1 of Zhang et al., *Mock Observations for the CSST Mission: Main Surveys – the Slitless Spectroscopy Simulation* ([arXiv:2511.06917](https://arxiv.org/abs/2511.06917)).
- **Acknowledgments**: We gratefully acknowledge the **CSST Simulation Team** (`csst-sim` / `csst_msc_sim`), the earlier CSST 1D slitless simulator (`sls_1d_spec_master`), and the **BayeSED** synthetic galaxy SED catalogue framework. Full resource provenance and license details are documented in [RESOURCE_NOTICE.md](RESOURCE_NOTICE.md).
