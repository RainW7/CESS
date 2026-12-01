# CESS+ experimental detector scene: input and output contract

This is an engineering building block, not a calibrated CSST detector model.
It does not yet select sources from HDF5, generate WCS or detector footprints,
convert a catalogue spectrum into detector electrons, or simulate a full CSST
survey. No Gravity paths or running/completed jobs are inferred here.

## Compose a single exposure

`cess.slitless2d.scene.Stamp` holds a 2-D noiseless, pixel-integrated array in
expected electrons for the entire exposure and the global `(x, y)` integer
centre of array pixel `[0, 0]`. The image layout is `[y, x]`. `compose_scene`
accepts an iterable of stamps, a positive `(ny, nx)` canvas shape, and the
global integer centre of the canvas `[0, 0]`. Stamps must use a common pixel
grid, exposure and detector; it does not resample, register, or re-normalize.
Include sources outside the canvas if their dispersed stamps can reach it.

The function adds noiseless source expectations, clips at detector edges,
adds a caller-provided scalar or 2-D sky-plus-dark expectation in electrons
once, then samples Poisson counts and one independent Gaussian read-noise draw
per pixel. The caller supplies a `numpy.random.Generator` and an effective
read-noise RMS in electrons. Returned variance is source + background + read
noise squared; measurements contain the background and may be negative. There
is no bias, saturation, cosmic ray, bad-pixel, correlated-noise or detector
nonlinearity model. Stamps may represent different spectral orders only if
each component is noiseless and has compatible calibrated response and units;
this interface does not prevent response or order double counting.

The returned per-stamp input and captured sums quantify clipping of supplied
stamps only. Any truncation prior to stamp generation needs its own accounting.
`write_scene_fits` creates a new file exclusively: primary image is observed
electrons, named extensions EXPECTED, SOURCE and BACKGROUND are expected
electrons, VARIANCE is electron squared, and PROVENANCE contains JSON. Caller
must provide positive exposure seconds and nonempty source, instrument
scenario and RNG provenance; these are recorded assertions, not verified
calibration. Record a seed and software versions when reproducibility is
needed. The writer refuses to overwrite an existing file. A failed write may
leave a partial new file and must be inspected before retrying.

For example, run the following Python from `/Users/rain/CESS` with the CESS
source directory on `PYTHONPATH`. All parameters below are invented for a
small engineering example; the file is created in the current directory and
the command will fail if that name already exists.

```python
import numpy as np
from cess.slitless2d import (Spectrum, Response, IntrinsicGaussian,
                             GaussianOptics, LinearGeometry, render_gaussian)
from cess.slitless2d.scene import Stamp, compose_scene, write_scene_fits

sed = Spectrum([7900., 8100.], [1., 1.], {'source': 'synthetic'})
response = Response([7900., 8100.], [0.3, 0.3], {'status': 'toy'})
image, budget = render_gaussian(
    sed, response, IntrinsicGaussian(1., 1.), GaussianOptics(0.8, 0.8),
    LinearGeometry(8000., 20., dx_range=(-100., 100.)),
    source_xy=(10., 10.), shape=(21, 21), origin_xy=(0, 0),
    area_cm2=1000., total_time_s=100.)
scene = compose_scene([Stamp(image, tuple(budget['origin_xy']))], (25, 25),
                      background_electrons=2., read_noise_electrons=1.,
                      rng=np.random.default_rng(42))
write_scene_fits('toy_scene.fits', scene, metadata={
    'exposure_seconds': 100., 'source_provenance': 'synthetic single source',
    'instrument_scenario': 'invented Gaussian and linear dispersion',
    'rng_provenance': 'numpy default_rng seed 42', 'render_budget': budget,
})
```

Use `/Users/rain/CESS/.envs/cess/bin/python` with
`PYTHONPATH=/Users/rain/CESS/src` for this source-tree example when that
development environment is available; this is not the installed production
package. Record NumPy and CESS source versions for reproducible work.

The repository also contains `examples/slitless2d_scene.py`, a two-source
example including a source whose center lies outside the destination. From
`/Users/rain/CESS`, pass a new output path:

```sh
env PYTHONPATH=/Users/rain/CESS/src /Users/rain/miniconda3/envs/cess/bin/python -B \
  examples/slitless2d_scene.py /absolute/path/to/new_scene.fits
```

## Local data observations and remaining inputs

Read-only inspection on 2026-10-30 found the local MzLS input
`/Users/rain/emulator/CESS_input/seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10.hdf5`:
23,492 `ID` values, `parameters` `(23492, 794)` with `parameters_name`,
`best_fit/wavelength_rest` `(2079,)` in μm, `best_fit/z` `(23492,)`, and a
`best_fit/spec_*` `(23492, 2079)` with unit μJy. Named parameters include RA,
DEC, TYPE, SERSIC, SHAPE_R, SHAPE_E1 and SHAPE_E2. Their presence does not
establish suitable morphology, orientation conventions or PSF calibration.
CESS input quality documentation identifies observed-normalized fν; its
rest-frame wavelength and redshift convention must be respected. Never
blindly read fixed parameter column numbers.

The experimental `cess.slitless2d.bayesed.load_bayesed_spectrum` now reads
one original-file source by zero-based `source_row` and/or exact `source_id`.
The ID-only route rejects duplicates; a row plus ID must match. It requires a
unique `best_fit/spec_*` or an exact explicit `sed_dataset` path, validates
source-axis shape, named required parameters and existing broad CESS input
quality checks, and rejects invalid sources without modifying the input. It
turns shared rest μm into observed Å using `1e4 * (1 + best_fit/z)` and retains
the observed-normalized μJy fν without an additional redshift/flux factor.
When unit attributes are absent it records the CESS input convention as an
assumption; conflicts are rejected. Template LSF remains unknown. Native
knots are returned without interpolation or additional smoothing. The
provenance in the resulting `Spectrum` records source ID/row, exact datasets,
file stat, and hashes of the selected ID, SED, redshift and parameter rows plus
shared wavelength and parameter names. This is not a whole-file hash or proof
that unselected rows are unchanged. The quality check does not run the 1D
instrument band-support flag 256 and does not certify scientific validity.

A read-only test on that local file selected row 0 and ID `12091566`, with
quality flags 0 and selected-content SHA-256
`eb27b44bf2d84d6bf025340fd853c04353f8bda67e4bfab61b395a1fb4e7acd3`.
Its observed wavelength endpoints were approximately 135.78–135332.64 Å.
Using a toy response, Gaussian shape and linear geometry, the renderer captured
41.775 expected electrons for an invented 100 s exposure; this is an interface
check, not a CSST prediction. Exact file stat and component hashes are returned
by the adapter so future runs can compare identity.

The local corresponding output
`/Users/rain/emulator/CESS_output_all/CSST_grism_seedcat2_0420_1058_MzLS_0csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8_10_23492.hdf5`
has structured layout schema 3.0, with a `native_layout_adapter` conversion
from schema 2.5 recorded in provenance, and 23,492 output IDs that match the
input IDs using `catalog/input_row_indices`. `catalog/data_mask` has 23,488
rows equal to 1 and four equal to 2; the four rows have quality flag 64
(`invalid_input_sed`). Preserve all raw inputs, original IDs and row order;
do not simulate rows flagged invalid. These observations concern this pair
only and do not verify Gravity's current output, its completion, or identity.
The output's one-dimensional spectral arrays and zero-order photometry are
not detector images or two-dimensional centroid calibrations.

A real CCD workflow still needs a verified pointing and sky-to-detector WCS,
CCD boundaries and distortion, source footprints including off-detector
contaminants, source morphology/spectra with explicit redshift and units,
order-specific traces, PSFs and response composition, and exposure/noise
configuration. Provenance must connect every resulting stamp to the input
file, row and ID and any missing or excluded sources. The colour-dependent
response and PSF remain instrument scenarios until independently verified.
