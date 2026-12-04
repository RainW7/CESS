# CESS v1.0.0 — Scientific Models & Physical Conventions

[English](SCIENCE_MODELS.md) | [简体中文](SCIENCE_MODELS_zh-CN.md)

This document describes the astrophysical and instrumental models implemented across both the **1D fast spectral emulator (`cess`)** and the **2D multi-order & kinematics engine (`cess.slitless2d`)**.

---

## 1. Input Spectra, Redshift & Photon Integration

### BayeSED Input Convention
BayeSED galaxy catalogs supply a shared rest-frame wavelength grid $\lambda_{\rm rest}$ in microns ($\mu\text{m}$), individual galaxy redshifts $z$, and observed-normalized flux densities $f_\nu$ in microJanskys ($\mu\text{Jy}$, where $1\,\mu\text{Jy} = 10^{-29}\,\text{erg}\,\text{s}^{-1}\,\text{cm}^{-2}\,\text{Hz}^{-1}$). Observed wavelengths are obtained by:

$$\lambda_{\rm obs} = 10^4\,\lambda_{\rm rest}\,(1 + z)\;[\text{\AA}]$$

Because the input $f_\nu$ already carries the cosmological luminosity-distance dimming and $(1+z)$ bandwidth factor, CESS shifts the wavelength axis without rescaling flux density.

### Exact Photon-Rate Folding
For a total system photon-to-electron throughput $T(\lambda)$ (mirrors + grism diffraction efficiency + detector QE) and telescope collecting area $A = \pi (100\,\text{cm})^2$ (CSST 2.0 m primary mirror), the expected photoelectron arrival rate in a wavelength interval $[\lambda_a, \lambda_b]$ is:

$$\dot{N}_e = \frac{A}{h}\int_{\lambda_a}^{\lambda_b} \frac{f_\nu(\lambda)\,T(\lambda)}{\lambda}\,d\lambda$$

Both the 1D and 2D engines perform Gauss-Legendre integration directly on the merged native SED and throughput knots rather than sampling $T(\lambda)$ at bin centers alone, preserving narrow emission lines and sharp bandpass edges.

---

## 2. CSST Grism Bandpasses & Spectral Resolution

### 1D Emulator Reference Model
The packaged 1D reference configuration adopts the CSST **GU**, **GV**, and **GI** outer boundaries (`2550–4100`, `4000–6400`, `6200–10000` Å) and central resolving powers (`R = 287, 232, 207` at `3370, 5250, 8100` Å; Zhang et al., arXiv:2511.06917v2). Each band derives a constant Gaussian FWHM ($\Delta\lambda = \lambda_c / R_c \approx 11.74, 22.63, 39.13$ Å) sampled at 4 pixels per resolution element (`529, 425, 389` bins).

Input spectral templates may already carry finite upstream smoothing (`template_lsf`):
- `resolving_power` (default `R = 300` for the packaged BayeSED library): applies only the quadrature-difference broadening needed to reach the CSST target resolution; where the input template is already broader than the target (e.g., GU above ~3523 Å for $R = 300$), the `preserve` policy retains the native width without artificial deconvolution.
- `delta` / `fwhm_rest` / `unknown`: explicit options for unbroadened synthetic models or custom template libraries.

### 2D Grating Dispersion & Dual-Grating Focal Plane (`cess.slitless2d`)
In 2D, each CSST spectroscopic CCD (`9216 × 9232` pixels, `0.074"/pixel`) sits behind a paired dual-grating assembly split at **`split_x = 3685`**:
- Left half (`x < 3685`, even grating such as `GI2`): +1st order disperses toward **`+x`**.
- Right half (`x >= 3685`, odd grating such as `GI1`): +1st order disperses toward **`-x`**.
- Extended galaxies straddling `split_x` physically partition their source-plane light between the left and right gratings before dispersion.

Field-dependent trace geometry $y(x)$ and dispersion $\lambda(p)$ across orders `0, +1, +2, -1, -2` are loaded directly from the official `csst-sims/csst_msc_sim` (`release_v3.0`) aXe configuration files (`CSST_{GU,GV,GI}{1..8}.conf`) and per-grating throughput tables. Higher order `+3` is synthesized via the grating dispersion scaling $\mathrm{d}\lambda/\mathrm{d}p_m = (\mathrm{d}\lambda/\mathrm{d}p_1)/m$.

---

## 3. Galaxy Morphology, 2D Optical PSF & Field Distortion

### Morphology Self-Broadening in 1D
Because slitless spectroscopy has no entrance slit, an extended galaxy's spatial brightness profile along the dispersion axis convolves directly with its spectrum (morphological self-broadening). CESS 1D supports:
- **Sérsic lookup libraries**: empirical size/index/axis-ratio/PA broadening kernels;
- **Multi-Gaussian Expansion (`mge_strip`)**: self-consistent positive Gaussian-mixture decomposition computing both the cross-dispersion aperture fraction and dispersion-axis broadening kernel simultaneously.

### Exact Source-Plane 2D Rendering (`cess.slitless2d`)
In 2D, galaxy light profiles follow an arbitrary elliptical Sérsic distribution ($0.5 \le n \le 8$, semi-major half-light radius $R_e$, axis ratio $q$, position angle $\text{PA}$):
- **Radial & azimuthal quadrature**: Exact Gauss-Jacobi quadrature in the Sérsic radial variable $t = b_n (R/R_e)^{1/n}$ (machine-precision enclosed-mass closure for all $n \in [0.5, 8]$), paired with PSF-adaptive azimuthal rings for large disks.
- **Static continuum acceleration**: For non-rotating continua, `render_static_separable_fft` performs exact 2× oversampled separable FFT convolution of the subcell-integrated Sérsic cusp stamp with the dispersed chromatic point-source trace.
- **2D Optical PSF**: `CSSTOpticalPSF` evaluates Fraunhofer diffraction through CSST's 2.0 m obscured annular pupil with spider vanes, pointing jitter (`0.015"`), and field-dependent Zernike aberrations (defocus, astigmatism, coma, trefoil, spherical) anchored to the band REE80; `FITS2DPSFOptics` and `CSSTSLSPSFInterp` drop in arbitrary FITS PSF cubes or NAOC `SLS_PSF_PCA_fp/` PCA libraries.
- **High-Order Focal-Plane Distortion**: `CSSTFieldDistortion` applies the official `FieldDistModel_v2.0` global + per-chip residual spline maps across all 12 spectroscopic CCDs (with smooth $C^1$ tangent extrapolation at outer chip rims) to warp sky coordinates and local galaxy morphology Jacobians.

---

## 4. Noise Model, Wavelength Errors & Detector Effects

### Photon, Background & Read Noise
In both 1D and 2D, expected electrons combine source signal, sky background, and dark current (`0.02 e-/s/pix`). Observations draw Poisson photon counts plus Gaussian readout noise (`4.5 e-/exp` in v3.0; `5.0 e-/exp` in 1D parity preset), summed across $N_{\rm exp}$ exposures (`4 × 150 s = 600 s` Wide; `16 × 150 s = 2400 s` Deep). Background-subtracted noisy fluxes retain physical negative fluctuations at low S/N.

### 1D Wavelength-Calibration Error (WCE) & Covariance
Linear sub-pixel resampling by a fractional pixel shift $f \in [0, 1)$ reduces the diagonal per-pixel variance by $(1 - f)^2 + f^2$ (up to a factor of 2 at $f = 0.5$) while introducing positive lag-1 covariance $f(1 - f)\sigma^2$ between neighboring pixels. CESS 1D stores `covariance_lag1` explicitly and propagates it into integrated emission-line uncertainties; `compare_2d_extraction_to_cess1d` accounts for this exact factor when comparing 2D native-pixel S/N against resampled 1D S/N.

### 2D Realistic CCD Detector Effects (`CSSTDetectorEffects`)
Full-chip simulations optionally model 16-channel (`2 × 8`) amplifier gain/bias/read-noise scatter, full-well saturation (`90,000 e-/exp`) with optional column blooming, cosmic-ray tracks with coadd rejection, hot/dead pixels and bad columns, and a 5-bit `DQ` mask (`SATURATED`, `COSMIC_RAY`, `BAD_PIXEL`, `BAD_COLUMN`, `SPLIT_SEAM`).

---

## 5. Rotating-Disk Kinematics, Crowding & Morphology Systematics

For rotating emission-line galaxies, each source-plane element $(R, \phi)$ experiences a non-relativistic Doppler shift prior to dispersion and PSF convolution:

$$\lambda(R, \phi) = \lambda_{\rm sys}\left(1 + \frac{V(R)\sin i \cos\phi + v_{\rm sys}}{c}\right)$$

where $V(R)$ supports `arctan` ($(2/\pi)V_{\max}\arctan(R/R_t)$), `tanh`, `exponential`, and `isothermal` rotation laws, plus intrinsic Gaussian velocity dispersion $\sigma_v$.

- **Parity Cancellation Theorem**: Under a single grating or 90° orthogonal roll pair, asymmetric clumpy H II regions or tilted radial `[N II]/Hα` metallicity gradients mimic rotational dispersion-axis shear (causing false-positive rotation rates of 33%–100%). Combining **180° opposite-dispersion exposures (`GI2 + GI1`)** cleanly separates static morphology (even parity under dispersion reversal) from Doppler velocity (odd parity), cancelling morphological bias across all multipole orders.
- **Crowded-Field Joint Deblending**: Simultaneous bounded linear profiling of neighbor templates (optionally augmented with dispersion-axis color-slope terms) plus fixed-mask outlier clipping recovers unbiased rotation curves even under heavy spectral overlap.

---

## 6. 2D-to-1D Optimal Extraction & Zeroth-Order Photometry

- **Horne (1986) Optimal Extraction**: Weighting each cross-dispersion column by $P(y)/V(y)$ (with automatic `DQ` masking and profile-fraction renormalization) improves 1st-order S/N by **1.15–1.22×** over unweighted Boxcar extraction (up to 1.37× for extended disks) while suppressing residual cosmic rays and neighbor wings.
- **Zeroth-Order Photometry**: Measuring integrated 0th-order flux with realistic `2.5 Re` Kron apertures or 2D matched-filter optimal photometry improves S/N by **3–10×** (2.0–2.5 mag deeper) compared to oversized fixed apertures.

---

## 7. Key Modeling Assumptions to Keep in Mind

| Domain | Current Assumption / Scope |
| :--- | :--- |
| **Sky background** | Fixed representative CSST sky template (`sky_emiss_hubble_50_50_A.dat` in v3.0; `updated_bkg.fits` in 1D); does not model epoch-dependent zodiacal light or stray light. |
| **Optical PSF** | Default `CSSTOpticalPSF` is a physical annular-pupil Zernike proxy anchored to band REE80; supply `psf_pca_dir` (`SLS_PSF_PCA_fp/`) when official NAOC ray-traced PCA libraries are available. |
| **Order +3 efficiency** | Official v3.0 configs cover `0, +1, +2, -1, -2`; order `+3` uses exact grating-equation geometry with efficiency scaled from order `+2` (`third_order_scale=0.25` by default). |
| **Morphology inputs** | Parametric Sérsic, bulge+disk, and clumpy-disk models (plus MGE in 1D); direct ingestion of arbitrary observed 2D galaxy stamps or 3D IFU velocity cubes is planned for future releases. |
| **1D vs 2D role** | Use the **1D engine** for fast million-galaxy statistical forecasts (no inter-source overlap); use the **2D engine** when crowding, morphological shear, rotation curves, detector defects, or optimal extraction matter. |
