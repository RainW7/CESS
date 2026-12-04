# Experimental single-source 2D slitless models

This research module is independent of the existing CESS 1D simulation. It is a
conditional numerical model, **not a calibrated CSST observation or performance
prediction**. It does not read Gravity outputs or infer sky positions, morphology,
PSF, trace, sensitivity, line width, or kinematics from a catalogue. Source inputs
must be supplied explicitly and their physical validity independently checked.

## Interface

`cess.slitless2d` exports `Spectrum`, `Response`, `LinearGeometry`,
`IntrinsicGaussian`, `GaussianOptics`, `render_gaussian`,
`render_rotating_line`, `legacy_linear_geometry`, and `write_fits`. Both renderers
return `(image, budget)`: `image[y, x]` is the expected electron count in each
pixel over the declared total exposure, without detector noise or background.
`source_xy` and `origin_xy` are detector `(x, y)` coordinates; integer positions
are pixel centers, and `origin_xy` is the integer center of `image[0, 0]`.
Collecting area is cm²; exposure is seconds; wavelengths are observed-frame Å.
Inputs are finite and nonnegative. The detector field, response and trace bounds
can lose flux; loss is recorded, never renormalized to the image.

`render_gaussian` models a static, achromatic, axis-aligned intrinsic Gaussian
source multiplied by an observed `fnu` spectrum in µJy. A supplied response
is a dimensionless photon-to-electron efficiency in [0,1]. The spectrum must
cover the entire response grid. An affine trace is frozen at the source center;
a separate wavelength-dependent Gaussian PSF and a single exact rectangular
pixel integral are applied. The intrinsic Gaussian and PSF are analytically
convolved, valid for this restricted static model. It adds no spectral LSF.

`render_rotating_line` models one synthetic emission line from an exponential
disk: its integrated photon flux is photons/s/cm², disk scale and turnover
radius are disk-plane pixels, velocities are km/s, and PA is degrees CCW from
+x. For each source-plane point it computes the local nonrelativistic Doppler
shift and Gaussian velocity width before trace mapping, optical convolution and
pixel integration. It uses finite polar and wavelength quadrature, and retains
finite disk, response, beam and detector losses. `coverage_policy="error"`
rejects excessive analytical line tails outside the support; `"loss"` records
loss and a quadrature discrepancy rather than silently renormalizing. The
assumed curve, inclination projection, PSF, frozen trace and wavelength limits
are model choices, not calibrated instrument values. Test numerical convergence
for the specific parameters, particularly near response or beam boundaries.
Neither renderer models source-dependent SEDs across an extended source, a
spatially varying trace/PSF, physical line blends, a real detector, or noise.
The line model does not use a BayeSED spectrum or its unknown line-spread
function; it does not establish velocity recoverability.

`write_fits(path, image, budget)` stores `EXPECTED` with `BUNIT=electron`, X0/Y0
pixel centers, and embedded UTF-8 JSON in the `PROVENANCE` byte-image extension.
The dictionary contains source/response arrays, explicitly supplied provenance,
geometry, optical and source model, numerical settings and budget. Unbounded
geometry limits are encoded as strings `-inf`/`+inf`. Existing files are not
overwritten unless explicitly requested. Provide meaningful `provenance` when
using external arrays; an input array alone does not establish its scientific
origin. Default `LinearGeometry` and `GaussianOptics` are synthetic.
`legacy_linear_geometry` requires an explicit detector-to-config origin offset;
legacy coefficients and any response used with them have unverified calibration,
coordinate validity and composition. No active instrument resources are silently
selected.

## Runnable example

Create an empty directory and from `/Users/rain/CESS` run:

```sh
env PYTHONPATH=/Users/rain/CESS/src /Users/rain/miniconda3/envs/cess/bin/python \
    /Users/rain/CESS/examples/slitless2d_single_source.py /absolute/path/to/empty-directory
```

This writes `static.fits` and `rotating_line.fits` using synthetic inputs. They
are separate cases, not a continuum+line joint image. The examples and copied
numerical routines derive from `docs/cess_plus_p1_20261025/optical_reference.py`
and `docs/cess_plus_p4_20261025/line_generator.py`, with input/geometry utilities
from P0. The original P1/P4 reports describe prior engineering checks; the tests
shipped with this module must be run in the current environment before use.
