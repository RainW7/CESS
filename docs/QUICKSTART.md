# CESS v1.0.0 Quick Start

[English](QUICKSTART.md) | [简体中文](QUICKSTART_zh-CN.md)

This guide gets you running both the **1D large-sample emulator** (`cess`) and the **2D multi-order & kinematics engine** (`cess.slitless2d`) in five minutes. For complete parameter explanations and workflows, see the [User Guide](USER_GUIDE.md) and [2D Slitless Guide](SLITLESS2D_GUIDE.md).

---

## 1. Install CESS (Python 3.12)

```bash
conda create -n cess python=3.12 pip -y
conda activate cess
cd /path/to/CESS
python -m pip install '.[tools,plot]'
cess --version   # 1.0.0
```

For headless Linux/HPC clusters (e.g. glibc 2.17) or optional extras (`viewer`, `render`), see [INSTALL.md](INSTALL.md).

---

## 2. 1D Slitless Simulation (Catalog Workflow)

### Try the Built-in Toy Sample

```bash
mkdir -p cess_quickstart && cd cess_quickstart
python /path/to/CESS/examples/make_toy_input.py toy.hdf5 --sources 4
cess simulate -i toy.hdf5 -o results_1d --all-effects --seed 1214
```

This creates `results_1d/CSST_grism_toy_4.hdf5` with 1D GU/GV/GI spectra, 7-band + 0th-order photometry, and emission-line measurements.

### Process Real BayeSED Catalogs

```bash
# Single file (preview first with --dry-run, then run)
cess simulate -i /path/to/input.hdf5 -o /path/to/output --all-effects --dry-run
cess simulate -i /path/to/input.hdf5 -o /path/to/output --all-effects

# Whole directory with 2 parallel workers (1 output HDF5 per input file)
cess simulate -i /path/to/catalog_dir -o /path/to/batch_out --all-effects -j 2

# Large single file: split into chunks, then merge back into one self-contained HDF5
cess simulate -i /path/to/big.hdf5 -o /path/to/chunks --all-effects --chunk-size 1000 -j 4
cess merge -i /path/to/chunks -o /path/to/merged/big_complete.hdf5 --input-source /path/to/big.hdf5
```

Common switches:
- `--all-effects`: enables `--morphology`, `--wavelength-error`, `--photometry`, and `--emission-lines` (all four default to off so minimal runs stay fast).
- `--mode paired-wce`: outputs paired branches without and with wavelength-calibration error sharing the same noise realization.
- `--source-start 0 --source-stop 50`: simulate only rows `0..49`.
- `--manifest /path/to/run.json --resume`: resume an interrupted batch run safely.

### Inspect 1D Results

```python
from cess.io.products import open_product

with open_product("results_1d/CSST_grism_toy_4.hdf5") as prod:
    gi = prod.spectra["GI"]
    wave = gi["wave"][:]        # Observed wavelength [Angstrom]
    flux = gi["flux_ujy"][0]    # Simulated noisy f_nu [uJy]
    snr  = gi["snr"][0]         # Per-pixel S/N
```

Or launch the desktop browser:

```bash
cess-viewer results_1d/CSST_grism_toy_4.hdf5
```

---

## 3. 2D Multi-Order Simulation & Disk Kinematics

### One-Command 2D FITS Generation (CLI)

```bash
python -m cess.slitless2d multiorder \
  --band GI --preset csst_msc_v3 --orders 0,1,2,3 \
  --ab-mag 18.5 --redshift 0.20 --re-arcsec 0.60 \
  --pa-deg 90 --vmax 200 --line-complex Halpha_NII --rest-ew 80 \
  --output gi_disk_2d.fits
```

### Multi-Order 2D Synthesis & 2D→1D Optimal Extraction (Python)

```python
from cess.slitless2d import (
    simulate_parametric_galaxy,
    extract_1d_spectrum,
    measure_0th_order_snr,
)

# 1. Simulate orders 0, +1, +2, +3 with CSST MSC v3.0 2D optical PSF & field distortion
scene, order_images, prov, inst = simulate_parametric_galaxy(
    band="GI",
    preset="csst_msc_v3",
    orders=(0, 1, 2, 3),
    psf_mode="csst_optical_2d",
    apply_field_distortion=True,
    ab_mag=18.5,
    redshift=0.20,
    re_arcsec=0.50,
    pa_deg=90.0,
    vmax_km_s=200.0,
    line_complex="Halpha_NII",
    rest_ew_A=80.0,
)

# 2. Extract 1st-order 1D spectrum using Horne optimal weighting
source_xy = (6450.0, 4616.0)
orders = {o.order: o for o in inst.make_order_factory(orders=(0, 1), side="right")(source_xy)}
sci_minus_bkg = scene.observed_electrons - scene.background_electrons

spec_1d = extract_1d_spectrum(
    sci_minus_bkg,
    scene.variance_electrons2,
    order=orders[1],
    source_xy=source_xy,
    origin_xy=scene.origin_xy,
    area_cm2=inst.area_cm2,
    total_time_s=inst.total_exposure_s,
    method="optimal",
    spatial_profile_2d=order_images[1],
)
print(f"1st-order median optimal S/N: {spec_1d['median_snr']:.2f}")

# 3. Measure 0th-order matched-filter optimal photometry
phot_0 = measure_0th_order_snr(
    sci_minus_bkg,
    scene.variance_electrons2,
    order0=orders[0],
    source_xy=source_xy,
    origin_xy=scene.origin_xy,
    area_cm2=inst.area_cm2,
    total_time_s=inst.total_exposure_s,
    method="optimal",
    template_2d=order_images[0],
)
print(f"0th-order optimal S/N: {phot_0['snr']:.2f}, AB mag: {phot_0['observed_mag']:.2f}")
```

For rotating-disk kinematics fitting (`fit_kinematics_2d`, `fit_multiroll_kinematics_2d`), crowded-field deblending, and full-CCD / 12-chip pointing simulations, continue to the [2D Slitless Guide](SLITLESS2D_GUIDE.md).
