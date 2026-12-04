"""Monochromatic, finite-stamp PSFs for the CESS slitless detector coordinate system.

Arrays are indexed [y, x]. Integer detector coordinates are pixel centers.
Optical samples carry flux per subcell. An ePSF already contains its specified
pixel response and is sampled at detector centers. All radii refer to the flux
inside the returned stamp. `sigma` supplies a conservative width bound.
Use `kernel_2d` for the spatial distribution and `effective_sigma_pix` for RMS.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import cached_property, lru_cache
import json
import math
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.io import fits
from scipy import fft, ndimage
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

CSST_V3_ROOT = Path(__file__).resolve().parent / "data" / "csst_msc_sim_v3"
# CESS band reference wavelength (Angstrom), REE80 (arcsec) and nominal band limits (Angstrom).
BAND_PSF_REFERENCE = {
    "GU": (3370., .17, (2550., 4100.)),
    "GV": (5250., .19, (4000., 6400.)),
    "GI": (8100., .19, (6200., 10000.)),
}

# Official chip -> (band, left grating, right grating) from MSC v3 chip_utils.py.
CHIP_CONF_PAIR = {
    1: ('GI', 'CSST_GI2.conf', 'CSST_GI1.conf'),
    2: ('GV', 'CSST_GV4.conf', 'CSST_GV3.conf'),
    3: ('GU', 'CSST_GU2.conf', 'CSST_GU1.conf'),
    4: ('GU', 'CSST_GU4.conf', 'CSST_GU3.conf'),
    5: ('GV', 'CSST_GV2.conf', 'CSST_GV1.conf'),
    10: ('GI', 'CSST_GI4.conf', 'CSST_GI3.conf'),
    21: ('GI', 'CSST_GI6.conf', 'CSST_GI5.conf'),
    26: ('GV', 'CSST_GV8.conf', 'CSST_GV7.conf'),
    27: ('GU', 'CSST_GU6.conf', 'CSST_GU5.conf'),
    28: ('GU', 'CSST_GU8.conf', 'CSST_GU7.conf'),
    29: ('GV', 'CSST_GV6.conf', 'CSST_GV5.conf'),
    30: ('GI', 'CSST_GI8.conf', 'CSST_GI7.conf'),
}

__all__ = [
    "PSFKernel2D", "Kernel2DOptics", "FITS2DPSFOptics", "CSSTOpticalPSF",
    "CSSTSLSPSFInterp", "measure_psf_metrics", "psf_wavefront_mismatch_metrics",
]

_ARCSEC_PER_RAD = 180.0 * 3600 / np.pi
_UPSTREAM = "csst-sims/csst_msc_sim@e1da914c"
_GEOMETRY = _UPSTREAM + "/observation_sim/instruments/data/ccd/chip_definition.json"
_CONTAM_SIGMA = {-1: 0.28032344707964174, 2: 0.39900182912061344, -2: 1.1988309797685412}


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _integer(value, name, minimum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _xy(xy):
    x, y = xy
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("coordinates must be finite")
    return float(x), float(y)


def _flux(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("expected a finite, nonempty 2D PSF")
    total = float(image.sum())
    if not math.isfinite(total) or total <= 0 or image.min() < 0:
        raise ValueError("PSF needs nonnegative samples and positive finite flux")
    return image, total


def _center(image, total):
    ny, nx = image.shape
    return (float(image.sum(axis=0) @ np.arange(nx) / total),
            float(image.sum(axis=1) @ np.arange(ny) / total))


def _moments(image, total):
    cx, cy = _center(image, total)
    dx, dy = np.arange(image.shape[1]) - cx, np.arange(image.shape[0]) - cy
    xx = float(image.sum(axis=0) @ (dx * dx) / total)
    yy = float(image.sum(axis=1) @ (dy * dy) / total)
    xy = float(dy @ image @ dx / total)
    return (cx, cy), xx, yy, xy


def _disk_primitive(x, y, radius):
    """Oriented area of the disk inside the rectangle from (0,0) to (x,y)."""
    a = np.minimum(abs(x), radius)
    b = np.minimum(abs(y), radius)
    t = np.minimum(a, np.sqrt(np.maximum(0, radius**2 - b*b)))

    def integral(v):
        return 0.5 * (v * np.sqrt(np.maximum(0, radius**2 - v*v))
                      + radius**2 * np.arcsin(v / radius))

    return np.sign(x) * np.sign(y) * (b*t + integral(a) - integral(t))


def _enclosed_flux(image, cx, cy, radius):
    """Exact circle/square overlaps for piecewise-constant subcell brightness."""
    if radius <= 0:
        return 0.0
    # Only pixels in the aperture's bounding box can contribute.
    x0, x1 = max(0, math.ceil(cx-radius-.5)), min(image.shape[1], math.floor(cx+radius+.5)+1)
    y0, y1 = max(0, math.ceil(cy-radius-.5)), min(image.shape[0], math.floor(cy+radius+.5)+1)
    cut = image[y0:y1, x0:x1]
    y, x = np.ogrid[y0:y1, x0:x1]
    ax, ay = abs(x-cx), abs(y-cy)
    inside = (ax+.5)**2 + (ay+.5)**2 <= radius**2
    touches = np.maximum(0, ax-.5)**2 + np.maximum(0, ay-.5)**2 < radius**2
    iy, ix = np.nonzero(touches & ~inside)
    left, bottom = ix+x0-cx-.5, iy+y0-cy-.5
    area = (_disk_primitive(left+1, bottom+1, radius) - _disk_primitive(left, bottom+1, radius)
            - _disk_primitive(left+1, bottom, radius) + _disk_primitive(left, bottom, radius))
    return float(cut[inside].sum() + cut[iy, ix] @ np.clip(area, 0, 1))


def _half_max_diameter(image):
    """Equivalent circular diameter of the linearly interpolated half-peak area."""
    p = np.pad(image, 1)
    corners = (p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1])
    middle = sum(corners) * 0.25
    threshold = image.max() * 0.5
    area = 0.0
    # A center and its four corners define four equal-area linear triangles.
    for i in range(4):
        lo, mid, hi = np.sort([corners[i], corners[(i+1) % 4], middle], axis=0)
        lower = (lo < threshold) & (threshold < mid)
        upper = (lo < threshold) & (mid <= threshold) & (threshold < hi)
        lower_fraction = (threshold-lo[lower])**2 / ((mid[lower]-lo[lower])*(hi[lower]-lo[lower]))
        upper_fraction = (hi[upper]-threshold)**2 / ((hi[upper]-lo[upper])*(hi[upper]-mid[upper]))
        area += 0.25 * (np.count_nonzero(lo >= threshold) + lower.sum()
                        - lower_fraction.sum() + upper_fraction.sum())
    return 2 * math.sqrt(area / np.pi)


def measure_psf_metrics(image: np.ndarray, pixel_scale_arcsec: float) -> dict:
    """Measure a finite PSF. Supply arcsec per *array sample*, including oversampling.

    Centroids are zero-based (x,y) array indices. Moments use sample centers,
    e1=(Qxx-Qyy)/trace and e2=2Qxy/trace. FWHM is the circularized diameter of
    the half-maximum isophote. EE inverts the exact circular aperture integral
    about the flux centroid, with uniform brightness inside each input pixel.
    """
    image, total = _flux(image)
    scale = _positive(pixel_scale_arcsec, "sample scale")
    (cx, cy), xx, yy, xy = _moments(image, total)
    trace = xx + yy
    e1, e2 = ((xx-yy)/trace, 2*xy/trace) if trace else (0.0, 0.0)
    limit = math.hypot(max(cx+.5, image.shape[1]-.5-cx), max(cy+.5, image.shape[0]-.5-cy))

    def radius(fraction):
        return scale * brentq(lambda r: _enclosed_flux(image, cx, cy, r) - fraction*total,
                              0, limit, xtol=1e-10)

    sx, sy = math.sqrt(xx), math.sqrt(yy)
    return dict(flux_sum=total, centroid_xy_pix=(cx, cy), sigma_x_pix=sx, sigma_y_pix=sy,
                sigma_x_arcsec=scale*sx, sigma_y_arcsec=scale*sy, e1=e1, e2=e2,
                ellipticity=math.hypot(e1, e2), fwhm_arcsec=scale*_half_max_diameter(image),
                ree50_arcsec=radius(0.5), ree80_arcsec=radius(0.8))


@dataclass(frozen=True, eq=False)
class PSFKernel2D:
    """Unit-flux odd stamp with its coordinate origin at the geometric center."""
    image: np.ndarray
    oversamp: int
    pixel_scale_arcsec: float = 0.074
    includes_pixel_response: bool = False
    wavelength_A: float = 8000.0
    provenance: dict = field(default_factory=dict)
    _optical_cells: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        data, total = _flux(self.image)
        if any(n % 2 == 0 for n in data.shape):
            raise ValueError("PSFKernel2D requires odd dimensions")
        _integer(self.oversamp, "oversamp", 1)
        _positive(self.pixel_scale_arcsec, "detector pixel scale")
        _positive(self.wavelength_A, "wavelength_A")
        # The buffer is immutable even when this kernel is shared by an LRU cache.
        image = np.frombuffer((data / total).tobytes(), dtype=np.float64).reshape(data.shape)
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "provenance", dict(self.provenance))

    def effective_sigma_pix(self) -> tuple[float, float]:
        """Central second-moment widths along detector x and y in native pixels."""
        _, xx, yy, _ = _moments(self.image, self.image.sum())
        return math.sqrt(xx)/self.oversamp, math.sqrt(yy)/self.oversamp

    def with_pixel_response(self) -> PSFKernel2D:
        """Integrate a unit-width square pixel once, retaining the full support."""
        if self.includes_pixel_response:
            return self
        return self._pixel_integrated_kernel

    @cached_property
    def _pixel_integrated_kernel(self) -> PSFKernel2D:
        n = self.oversamp
        radius = n // 2
        weights = np.ones(2*radius + 1) / n
        if n % 2 == 0:
            weights[[0, -1]] *= .5  # end subcells each overlap exactly half their area
        image = np.pad(self.image, radius)
        for axis in (0, 1):
            image = ndimage.convolve1d(image, weights, axis=axis, mode="constant")
        effective = replace(self, image=image, includes_pixel_response=True,
                            provenance={**self.provenance, "includes_pixel_response": True,
                                        "pixel_response_box_arcsec": self.pixel_scale_arcsec})
        # Retain immutable subcells to evaluate the same box at arbitrary pixel phases.
        object.__setattr__(effective, "_optical_cells", self.image)
        return effective

    def resample_to_detector(self, shift_xy=(0.0, 0.0)) -> np.ndarray:
        """Sample the ePSF once per detector pixel, shifted by (+x,+y) native pixels.

        Optical cell/pixel overlaps are exact at arbitrary shifts. For an input
        ePSF, interpolate its sampled response linearly. The origin stays at the
        central output pixel and the output contains the entire shifted stamp.
        """
        dx, dy = _xy(shift_xy)
        shift = np.array((dy, dx))
        n = self.oversamp
        cells = self._optical_cells if self.includes_pixel_response else self.image
        if cells is not None:
            shape = np.array(cells.shape)
            half = np.ceil(shape/(2*n) + abs(shift) + .5).astype(int) - 1
            edges = [np.clip((np.arange(-h, h+2)-.5-d)*n + size/2, 0, size)
                     for h, d, size in zip(half, shift, shape)]
            summed = np.pad(cells.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
            integral = ndimage.map_coordinates(summed, np.meshgrid(*edges, indexing="ij"),
                                               order=1, prefilter=False, mode="nearest")
            samples = np.maximum(0, np.diff(np.diff(integral, axis=0), axis=1))
        else:
            center = (np.array(self.image.shape) - 1) / 2
            half = np.ceil((center + 1) / n + abs(shift)).astype(int) - 1
            samples = ndimage.affine_transform(
                self.image, np.eye(2)*n, offset=center-(half+shift)*n,
                output_shape=tuple(2*half+1), order=1, mode="grid-constant", prefilter=False,
            )
        _, total = _flux(samples)
        return samples / total


def psf_wavefront_mismatch_metrics(truth_kernel: PSFKernel2D, model_kernel: PSFKernel2D) -> dict:
    """Compare unit-flux PSFs on a common chief-ray-centered oversampled grid.

    Positive deltas mean model minus truth. The odd residual is reflected about
    detector x=0 on this grid, preserving real shifts relative to the chief ray.
    """
    if (truth_kernel.oversamp != model_kernel.oversamp
            or truth_kernel.pixel_scale_arcsec != model_kernel.pixel_scale_arcsec):
        raise ValueError("PSFs need matching oversampling and detector pixel scales")
    scale = truth_kernel.pixel_scale_arcsec / truth_kernel.oversamp
    shape = np.maximum(truth_kernel.image.shape, model_kernel.image.shape)

    def aligned(kernel):
        widths = (shape - kernel.image.shape) // 2
        return np.pad(kernel.image / kernel.image.sum(), [(w, w) for w in widths])

    truth, model = aligned(truth_kernel), aligned(model_kernel)
    diff = model - truth
    norm = np.linalg.norm(truth)
    tm, mm = measure_psf_metrics(truth, scale), measure_psf_metrics(model, scale)
    de1, de2 = mm["e1"] - tm["e1"], mm["e2"] - tm["e2"]
    return dict(l2_rel=float(np.linalg.norm(diff) / norm), l1_diff=float(np.abs(diff).sum()),
                peak_abs_diff_rel=float(np.abs(diff).max() / truth.max()),
                truth_metrics=tm, model_metrics=mm,
                delta_centroid_xy_arcsec=tuple((b - a) * scale for a, b in
                                               zip(tm["centroid_xy_pix"], mm["centroid_xy_pix"])),
                delta_ree80_arcsec=mm["ree80_arcsec"] - tm["ree80_arcsec"],
                delta_e1=de1, delta_e2=de2, delta_e_amp=math.hypot(de1, de2),
                odd_parity_x_l2_rel=float(np.linalg.norm(0.5 * (diff - diff[:, ::-1])) / norm))


class Kernel2DOptics(ABC):
    """Kernel interface. Width-only callers receive a conservative stamp bound."""
    is_non_gaussian = True
    _support_half_pix: float

    def sigma(self, wave):
        """Bounding sigmas in native pixels for scalar or array wavelengths.

        CESS Sampling accepts tail cutoffs >= 4 sigma. This bound encloses every
        field position and supported order, including one pixel of response margin.
        """
        wave = np.asarray(wave, dtype=float)
        if not np.isfinite(wave).all() or np.any(wave <= 0):
            raise ValueError("wavelengths must be finite and positive")
        width = (self._support_half_pix + 1) / 4
        if wave.ndim == 0:
            return width, width
        return np.full(wave.shape, width), np.full(wave.shape, width)

    @abstractmethod
    def kernel_2d(self, wavelength_A, *, source_xy=None, order=1, oversamp=2) -> PSFKernel2D:
        """Return a monochromatic oversampled PSF at local detector (x,y)."""

    @abstractmethod
    def provenance(self) -> dict:
        """Return the sampling and physical assumptions of this model."""


def _resample(image, native_scale, sample_scale, half, *, recenter, effective=False):
    """Conservative cubic resampling of cell fluxes, including partial edge cells.

    Interpolate the summed-area table at the four corners of each output cell.
    Differencing telescopes exactly over adjacent cells, including for downsampling.
    For an ePSF, interpolate the point samples directly to avoid integrating
    a second pixel response. Its retained fraction uses center quadrature.
    """
    image, total = _flux(image)
    image = image / total
    origin = (np.array(_center(image, 1)) if recenter
              else (np.array(image.shape[::-1])-1)/2)
    ratio = sample_scale/native_scale
    pad = 8
    if effective:
        coeffs = ndimage.spline_filter(np.pad(image, pad))
    else:
        edges = (np.arange(-half, half+2)-.5) * ratio
        summed = np.pad(image.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        coeffs = ndimage.spline_filter(np.pad(summed, pad, mode="edge"), mode="nearest")

    def evaluate(center):
        if effective:
            stamp = ndimage.affine_transform(
                coeffs, np.eye(2)*ratio, offset=center[::-1]+pad-half*ratio,
                output_shape=(2*half+1, 2*half+1), order=3, mode="constant", prefilter=False,
            ) * ratio**2
        else:
            x = np.clip(center[0]+.5+edges, 0, image.shape[1]) + pad
            y = np.clip(center[1]+.5+edges, 0, image.shape[0]) + pad
            integral = ndimage.map_coordinates(coeffs, np.meshgrid(y, x, indexing="ij"),
                                               order=3, mode="nearest", prefilter=False)
            stamp = np.diff(np.diff(integral, axis=0), axis=1)
        retained = float(stamp.sum())
        np.maximum(stamp, 0, out=stamp)
        _, flux = _flux(stamp)
        offset = (np.array(_center(stamp, flux)) - half) * ratio
        return stamp, retained, offset

    stamp, retained, offset = evaluate(origin)
    if recenter and np.max(abs(offset)) > 1e-7 * ratio:
        # A finite crop can move the centroid, particularly for a wide ePSF.
        solution = root(lambda xy: evaluate(xy)[2], origin, tol=1e-10)
        stamp, retained, offset = evaluate(solution.x)
        if np.max(abs(offset)) > 1e-5 * ratio:
            raise ValueError("centroid could not be aligned inside the requested PSF stamp")
    return stamp, retained


def _fits_scale(header):
    for key in ("GS_SCALE", "PIXSCALE"):
        if key in header:
            return _positive(header[key], key), key
    if "CD1_1" in header or "CD2_1" in header:
        # Length of one image-x step, including a rotated celestial CD matrix.
        a = u.Unit(header.get("CUNIT1", "deg")).to(u.arcsec, header.get("CD1_1", 0))
        b = u.Unit(header.get("CUNIT2", "deg")).to(u.arcsec, header.get("CD2_1", 0))
        return _positive(math.hypot(a, b), "CD pixel scale"), "CD"
    if "CDELT1" in header:
        scale = u.Unit(header.get("CUNIT1", "deg")).to(u.arcsec, abs(header["CDELT1"]))
        return _positive(scale, "CDELT1"), "CDELT1"
    raise ValueError("missing FITS pixel scale; supply psf_pixel_scale_arcsec")


def _cube_waves(hdus, header, nplane, supplied):
    if np.ndim(supplied) != 0:
        return np.asarray(supplied, dtype=float), "explicit Angstrom vector"
    if nplane == 1:
        return np.array([_positive(supplied, "wavelength_A")]), "reference wavelength"
    names = ("WAVELENGTH", "WAVE", "WAVELENGTH_A", "WAVE_A", "WAVELENGTHS")
    for hdu in hdus:
        if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
            for column in hdu.columns:
                if column.name.upper() in names:
                    vec = hdu.data[column.name].ravel()
                    return u.Unit(column.unit or "Angstrom").to(u.AA, vec), column.name
        elif hdu.name.upper() in names and hdu.data is not None and hdu.data.ndim == 1:
            return u.Unit(hdu.header.get("BUNIT", "Angstrom")).to(u.AA, hdu.data), hdu.name
    if "CRVAL3" in header and ("CD3_3" in header or "CDELT3" in header):
        ctype = header.get("CTYPE3", "").upper().strip()
        if ctype not in ("", "LINEAR", "WAVE", "AWAV", "WAVELENGTH"):
            raise ValueError(f"expected a linear wavelength axis, found CTYPE3={ctype!r}")
        step = header["CD3_3"] if "CD3_3" in header else header["CDELT3"] * header.get("PC3_3", 1)
        wave = header["CRVAL3"] + (np.arange(nplane)+1-header.get("CRPIX3", 1))*step
        unit = header.get("CUNIT3", "m" if ctype in ("WAVE", "AWAV") else "Angstrom")
        return u.Unit(unit).to(u.AA, wave), "linear FITS axis 3"
    raise ValueError("cube requires a wavelength_A vector, wavelength extension or linear spectral WCS")


@dataclass(frozen=True, eq=False)
class FITS2DPSFOptics(Kernel2DOptics):
    """Image-aligned optical PSF or ePSF; the scalar scale is in arcsec/sample.

    For (wavelength,y,x) cubes, pass a vector via wavelength_A or supply a FITS
    wavelength extension or axis-3 WCS. Planes have unit flux before linear
    interpolation; wavelengths beyond the cube use the nearest endpoint.
    """
    fits_path: str | Path
    _: KW_ONLY
    hdu: int | str = 0
    psf_pixel_scale_arcsec: float | None = None
    detector_pixel_scale_arcsec: float = 0.074
    includes_pixel_response: bool = False
    recenter: bool = True
    target_half_size_pix: int = 15
    wavelength_A: float | np.ndarray = 8000.0

    def __post_init__(self):
        path = Path(self.fits_path).expanduser().resolve()
        _positive(self.detector_pixel_scale_arcsec, "detector pixel scale")
        _integer(self.target_half_size_pix, "target_half_size_pix", 1)
        with fits.open(path, memmap=False) as hdus:
            selected = hdus[self.hdu]
            data = np.array(selected.data, dtype=float, copy=True)
            if data.ndim == 2:
                data = data[None, :, :]
            if data.ndim != 3:
                raise ValueError("FITS PSF must have shape (y,x) or (wavelength,y,x)")
            if self.psf_pixel_scale_arcsec is None:
                scale, keyword = _fits_scale(selected.header)
            else:
                scale, keyword = _positive(self.psf_pixel_scale_arcsec, "PSF scale"), "explicit"
            waves, axis = _cube_waves(hdus, selected.header, len(data), self.wavelength_A)
        if (waves.shape != (len(data),) or not np.isfinite(waves).all() or np.any(waves <= 0)
                or np.unique(waves).size != len(waves)):
            raise ValueError("wavelength vector must contain one distinct positive wavelength per plane")
        for plane in data:
            if not np.isfinite(plane).all():
                raise ValueError("FITS PSF contains non-finite samples")
            np.maximum(plane, 0, out=plane)
            _, total = _flux(plane)
            plane /= total
        idx = np.argsort(waves)
        object.__setattr__(self, "fits_path", path)
        object.__setattr__(self, "psf_pixel_scale_arcsec", scale)
        object.__setattr__(self, "_keyword", keyword)
        object.__setattr__(self, "_axis", axis)
        object.__setattr__(self, "_waves", waves[idx])
        object.__setattr__(self, "_data", data[idx])
        object.__setattr__(self, "_support_half_pix", self.target_half_size_pix)

    @property
    def w_edges(self):
        return () if len(self._waves) == 1 else None

    def provenance(self):
        return dict(model="FITS2DPSFOptics", fits_path=str(self.fits_path), hdu=self.hdu,
                    native_scale_arcsec=self.psf_pixel_scale_arcsec, scale_source=self._keyword,
                    detector_pixel_scale_arcsec=self.detector_pixel_scale_arcsec,
                    includes_pixel_response=self.includes_pixel_response, recenter=self.recenter,
                    wavelength_axis=self._axis, wavelength_grid_A=self._waves.tolist(),
                    target_half_size_pix=self.target_half_size_pix)

    def kernel_2d(self, wavelength_A, *, source_xy=None, order=1, oversamp=2):
        return self._kernel(_positive(wavelength_A, "wavelength_A"), _integer(oversamp, "oversamp", 1))

    @lru_cache(maxsize=64)
    def _kernel(self, wave, oversamp):
        hi = int(self._waves.searchsorted(wave))
        if hi == 0 or hi == len(self._waves) or self._waves[hi] == wave:
            plane = self._data[min(hi, len(self._waves)-1)]
        else:
            lo = hi-1
            t = (wave-self._waves[lo]) / (self._waves[hi]-self._waves[lo])
            plane = (1-t)*self._data[lo] + t*self._data[hi]
        stamp, retained = _resample(plane, self.psf_pixel_scale_arcsec,
                                    self.detector_pixel_scale_arcsec/oversamp,
                                    self.target_half_size_pix*oversamp, recenter=self.recenter,
                                    effective=self.includes_pixel_response)
        return PSFKernel2D(stamp, oversamp, self.detector_pixel_scale_arcsec,
                           self.includes_pixel_response, wave,
                           {**self.provenance(), "stamp_flux_fraction": retained})


@lru_cache(maxsize=1)
def _chips():
    with (CSST_V3_ROOT / "ccd" / "chip_definition.json").open() as stream:
        return json.load(stream)


def _chip(chip_id):
    key = str(_integer(chip_id, "chip_id", 1))
    if key not in _chips():
        raise ValueError(f"unknown CSST chip {chip_id}")
    return _chips()[key]


def _chip_center(chip):
    return chip["npix_x"]/2, chip["npix_y"]/2


def _focal_xy_mm(x, y, chip):
    pitch = chip["pix_size"]
    cx, cy = _chip_center(chip)
    return ((x + (chip["x_cen"]/pitch - cx))*pitch,
            (y + (chip["y_cen"]/pitch - cy))*pitch)


@dataclass(frozen=True, eq=False)
class CSSTSLSPSFInterp(Kernel2DOptics):
    """Native SLS_PSF_PCA_fp interpolation using v3 grating pairs and focal positions.

    A (+1) uses order-1 PCs. B (0) and C/D/E (-1/+2/-2) use order-0 PCs.
    The optional +3 extension uses the +2 blur unless order3_sigma_arcsec is
    supplied. This model enables the C/D/E convolution specified but commented
    out in upstream PSFInterpSLS.py. Higher orders extend the nominal stamp.
    By default the reconstructed optical centroid is the kernel origin.
    """
    psf_dir: str | Path
    _: KW_ONLY
    band: str = "GI"
    chip_id: int = 1
    split_x: float = 3685.0
    detector_pixel_scale_arcsec: float = 0.074
    grating_side: str | None = None
    native_pix_size_mm: float = 0.005
    focal_length_m: float = 28.0
    npc: int = 10
    includes_pixel_response: bool = False
    stamp_half_pix: int = 15
    apply_official_orientation: bool = True
    order3_sigma_arcsec: float | None = None
    recenter: bool = True

    def __post_init__(self):
        root = Path(self.psf_dir).expanduser().resolve()
        chip = _chip(self.chip_id)
        if self.grating_side not in (None, 'left', 'right'):
            raise ValueError('grating_side must be left or right')
        band = self.band.upper()
        pair = CHIP_CONF_PAIR.get(self.chip_id)
        if pair is None or pair[0] != band:
            raise ValueError(f"chip {self.chip_id} has no {band} slitless grating pair")
        _integer(self.npc, "npc", 1)
        _integer(self.stamp_half_pix, "stamp_half_pix", 1)
        _positive(self.detector_pixel_scale_arcsec, "detector pixel scale")
        if not math.isfinite(self.split_x):
            raise ValueError("split_x must be finite")
        pitch = _positive(self.native_pix_size_mm, "native_pix_size_mm")
        scale = pitch * 1e-3 / _positive(self.focal_length_m, "focal length") * _ARCSEC_PER_RAD
        waves = np.loadtxt(root / "wavelist.dat")
        if (waves.shape != (4, 3) or not np.isfinite(waves).all()
                or np.any(waves <= 0) or np.any(np.diff(waves, axis=0) <= 0)):
            raise ValueError("wavelist.dat must be an increasing 4 x 3 wavelength table in microns")
        w = waves[:, ("GU", "GV", "GI").index(band)]
        blur3 = _CONTAM_SIGMA[2] if self.order3_sigma_arcsec is None else _positive(
            self.order3_sigma_arcsec, "order3_sigma_arcsec")
        broadening = {**_CONTAM_SIGMA, 3: blur3}
        max_pad = math.ceil(5 * max(broadening.values()) / self.detector_pixel_scale_arcsec)
        object.__setattr__(self, "psf_dir", root)
        object.__setattr__(self, "band", band)
        object.__setattr__(self, "native_scale_arcsec", scale)
        object.__setattr__(self, "_chip", chip)
        object.__setattr__(self, "_gratings", tuple(Path(p).stem.removeprefix("CSST_") for p in pair[1:]))
        object.__setattr__(self, "_midpoints", .5*(w[:-1]+w[1:])*1e4)
        object.__setattr__(self, "_broadening", broadening)
        object.__setattr__(self, "_support_half_pix", self.stamp_half_pix + max_pad)

    @property
    def w_edges(self):
        """Internal observed wavelength boundaries of the four native PCA bands."""
        return self._midpoints.copy()

    def provenance(self):
        return dict(model="CSSTSLSPSFInterp", upstream=_UPSTREAM, chip_geometry=_GEOMETRY,
                    source_file="observation_sim/psf/PSFInterpSLS.py", psf_dir=str(self.psf_dir),
                    band=self.band, chip_id=int(self.chip_id), grating_pair=self._gratings,
                    split_x=self.split_x, grating_side=self.grating_side, native_scale_arcsec=self.native_scale_arcsec,
                    native_pix_size_mm=self.native_pix_size_mm, focal_length_m=self.focal_length_m,
                    detector_pixel_scale_arcsec=self.detector_pixel_scale_arcsec, npc=self.npc,
                    stamp_half_pix=self.stamp_half_pix, includes_pixel_response=self.includes_pixel_response,
                    apply_official_orientation=self.apply_official_orientation, recenter=self.recenter,
                    subband_edges_A=self._midpoints.tolist(),
                    higher_order_sigma_arcsec=dict(self._broadening),
                    order3_width_source="positive order +2 proxy" if self.order3_sigma_arcsec is None
                    else "explicit", negative_samples="clip to zero",
                    pca_file_selection="first visible *_PCs.fits in lexical order")

    @lru_cache(maxsize=16)
    def _pca(self, grating, base_order, subband):
        folder = self.psf_dir / grating / f"PSF_Order_{base_order}" / str(subband)
        paths = sorted(p for p in folder.glob("*_PCs.fits") if not p.name.startswith("."))
        if not paths:
            raise FileNotFoundError(f"no visible *_PCs.fits in {folder}")
        path = paths[0]
        with fits.open(path, memmap=False) as hdus:
            if len(hdus) != 3:
                raise ValueError(f"{path}: expected three image HDUs")
            pcs, pos, coeff = (np.array(h.data, dtype=float) for h in hdus)
        if pcs.ndim != 2 or not pcs.shape[1] or not pcs.shape[0]:
            raise ValueError(f"{path}: expected (m*m, n_pc) PCs")
        m = math.isqrt(pcs.shape[0])
        if (m*m != pcs.shape[0] or pos.ndim != 2 or pos.shape[1] != 2 or len(pos) < 4
                or coeff.shape != (pcs.shape[1], len(pos))):
            raise ValueError(f"{path}: incompatible PCs, (y,x) positions or coefficient dimensions")
        if not all(np.isfinite(a).all() for a in (pcs, pos, coeff)):
            raise ValueError(f"{path}: non-finite PCA data")
        n = min(self.npc, pcs.shape[1])
        return path, m, pcs[:, :n], pos, coeff[:n]

    def kernel_2d(self, wavelength_A, *, source_xy=None, order=1, oversamp=2):
        wave = _positive(wavelength_A, "wavelength_A")
        n = _integer(oversamp, "oversamp", 1)
        order = _integer(order, "order")
        if order not in (0, 1) and order not in self._broadening:
            raise ValueError(f"unsupported slitless spectral order {order}")
        x, y = _chip_center(self._chip) if source_xy is None else _xy(source_xy)
        right = x >= self.split_x if self.grating_side is None else self.grating_side == "right"
        grating = self._gratings[int(right)]
        subband = int(np.searchsorted(self._midpoints, wave, side="right")) + 1
        return self._kernel(wave, x, y, grating, order, subband, n)

    @lru_cache(maxsize=32)
    def _kernel(self, wave, x, y, grating, order, subband, n):
        base_order = int(order == 1)
        path, m, pcs, pos, coeff = self._pca(grating, base_order, subband)
        px, py = _focal_xy_mm(x, y, self._chip)
        distances = np.hypot(pos[:, 1] - px, pos[:, 0] - py)
        idx = np.argsort(distances, kind="stable")[:4]
        if distances[idx[0]] < 1e-12:
            weights = np.array([1., 0., 0., 0.])
            local = coeff[:, idx[0]]
        else:
            weights = 1 / distances[idx]
            weights /= weights.sum()
            local = coeff[:, idx] @ weights
        image = (pcs @ local).reshape(m, m)
        if self.apply_official_orientation:
            image = np.fliplr(np.flipud(np.fliplr(image)).T)
        image = np.maximum(image, 0)
        step = self.detector_pixel_scale_arcsec / n
        stamp, retained = _resample(image, self.native_scale_arcsec, step,
                                    self.stamp_half_pix*n, recenter=self.recenter,
                                    effective=self.includes_pixel_response)
        sigma = self._broadening.get(order, 0)
        if sigma:
            # Keep five Gaussian sigmas beyond the optical core on every side.
            radius = math.ceil(5*sigma/step)
            stamp = ndimage.gaussian_filter(np.pad(stamp, radius), sigma/step,
                                            mode="constant", radius=radius)
        info = dict(self.provenance(), pca_file=str(path), grating=grating, subband=subband,
                    order=order, pca_order=base_order, npc_used=pcs.shape[1], source_xy=(x, y),
                    focal_xy_mm=(px, py), node_indices=idx.tolist(), node_weights=weights.tolist(),
                    stamp_flux_fraction=retained, applied_blur_sigma_arcsec=sigma)
        return PSFKernel2D(stamp, n, self.detector_pixel_scale_arcsec,
                           self.includes_pixel_response, wave, info)


@lru_cache(maxsize=4)
def _pupil(obscuration, spider_width_frac):
    """Sample the annular amplitude and orthonormal full-disk Noll modes 4..11."""
    size = 192
    grid = (np.arange(size) + .5 - size/2) / (size/2)
    x, y = np.meshgrid(grid, grid)
    r2 = x*x + y*y
    # Fractional coverage at mirror and vane boundaries. Width is a fraction of D.
    amplitude = np.zeros_like(x)
    for dx in (-.75, -.25, .25, .75):
        for dy in (-.75, -.25, .25, .75):
            xx, yy = x+dx/size, y+dy/size
            rr = xx*xx + yy*yy
            amplitude += ((rr <= 1) & (rr >= obscuration**2)
                          & (abs(xx) >= spider_width_frac) & (abs(yy) >= spider_width_frac))
    amplitude /= 16
    if not amplitude.any():
        raise ValueError("pupil parameters block the entire aperture")
    modes = np.array([
        np.sqrt(3)*(2*r2-1),
        np.sqrt(6)*2*x*y, np.sqrt(6)*(x*x-y*y),
        np.sqrt(8)*(3*r2-2)*y, np.sqrt(8)*(3*r2-2)*x,
        np.sqrt(8)*y*(3*x*x-y*y), np.sqrt(8)*x*(x*x-3*y*y),
        np.sqrt(5)*(6*r2*r2-6*r2+1),
    ])
    return amplitude, modes


@dataclass(frozen=True, eq=False, kw_only=True)
class CSSTOpticalPSF(Kernel2DOptics):
    """Fraunhofer annular-pupil model anchored to a chip-center reference REE80.

    Each band fits one fixed physical defocus (nm OPD) at its CESS reference
    wavelength. The other wavelengths use that same wavefront. Field terms are
    parametric OPDs; chip geometry fixes their radii and azimuths. Use numeric
    target_ree80_arcsec=0.30 for the technical-specification scenario. Pixel
    integration is available through the returned kernel's with_pixel_response().
    zernike_delta_nm adds Noll Z4 through Z11 OPDs after that calibration.
    calibration_source_xy fixes the optical evaluation at one detector position
    on the same four-pixel field grid used for individual sources.
    """
    band: str = "GI"
    chip_id: int = 1
    target_ree80_arcsec: float | None = None
    detector_pixel_scale_arcsec: float = 0.074
    diameter_m: float = 2.0
    obscuration: float = 0.30
    spider_width_frac: float = 0.025
    jitter_sigma_arcsec: float = 0.015
    field_aberration_strength: float = 1.0
    stamp_half_pix: int = 15
    include_grism_dispersion_blur: bool = False
    grism_sigma_x_arcsec: float = 0.0
    zernike_delta_nm: tuple[float, ...] | None = None
    calibration_source_xy: tuple[float, float] | None = None

    def __post_init__(self):
        band = self.band.upper()
        if band not in BAND_PSF_REFERENCE:
            raise ValueError(f"unknown CSST grating band {band!r}")
        target = self.target_ree80_arcsec
        if target is None:
            target = BAND_PSF_REFERENCE[band][1]
        _positive(self.detector_pixel_scale_arcsec, "detector pixel scale")
        _positive(self.diameter_m, "diameter_m")
        _integer(self.stamp_half_pix, "stamp_half_pix", 1)
        if not (0 <= self.obscuration < 1 and 0 <= self.spider_width_frac < 1):
            raise ValueError("obscuration and fractional vane width must lie in [0,1)")
        for v in (self.jitter_sigma_arcsec, self.field_aberration_strength, self.grism_sigma_x_arcsec):
            if not math.isfinite(v) or v < 0:
                raise ValueError("jitter, field strength and grism width must be finite and nonnegative")
        object.__setattr__(self, "band", band)
        object.__setattr__(self, "target_ree80_arcsec", _positive(target, "target REE80"))
        object.__setattr__(self, "_chip", _chip(self.chip_id))
        object.__setattr__(self, "_center", _chip_center(self._chip))
        object.__setattr__(self, "_reference_A", BAND_PSF_REFERENCE[band][0])
        object.__setattr__(self, "_support_half_pix", self.stamp_half_pix)

        for name, size in (("zernike_delta_nm", 8), ("calibration_source_xy", 2)):
            value = getattr(self, name)
            if value is not None:
                values = np.asarray(value, dtype=float)
                if values.shape != (size,) or not np.isfinite(values).all():
                    raise ValueError(f"{name} requires a finite sequence of length {size}")
                object.__setattr__(self, name, tuple(map(float, values)))

    @property
    def band_range_A(self):
        return BAND_PSF_REFERENCE[self.band][2]

    def _coefficients(self, x, y, defocus_nm):
        # Spin-1, -2 and -3 rotations of coma, astigmatism and trefoil.
        # Each chip is focused at its center. Field growth is measured from
        # that point; the orientation follows the telescope focal-plane radius.
        cx, cy = self._center
        px, py = _focal_xy_mm(x, y, self._chip)
        angle = math.atan2(py, px)
        r = math.hypot(x-cx, y-cy) / math.hypot(cx, cy)
        fp_ratio = math.hypot(px, py) / math.hypot(self._chip["x_cen"], self._chip["y_cen"])
        strength = self.field_aberration_strength * r*r * fp_ratio
        return np.array([
            defocus_nm + 42*strength,
            40*strength*math.sin(2*angle), 40*strength*math.cos(2*angle),
            48*strength*math.sin(angle), 48*strength*math.cos(angle),
            15*strength*math.sin(3*angle), 15*strength*math.cos(3*angle),
            4 + 4*strength,
        ])

    def _diffraction(self, wave, coefficients, n, grism_sigma=0.0):
        amplitude, modes = _pupil(self.obscuration, self.spider_width_frac)
        opd_nm = np.einsum("i,iyx->yx", coefficients, modes)
        field = amplitude * np.exp((2j*np.pi/(wave*.1)) * opd_nm)
        size = 4 * amplitude.shape[0]
        native = wave * 1e-10 / self.diameter_m * _ARCSEC_PER_RAD / 4
        sigmas = np.array((self.jitter_sigma_arcsec, math.hypot(self.jitter_sigma_arcsec,
                                                                grism_sigma))) / native
        # Crop the FFT only after recording the full diffracted flux. Include a
        # guard for the Gaussian and the spline at the stamp boundary.
        half = self.stamp_half_pix*n
        step = self.detector_pixel_scale_arcsec/n
        extent = math.ceil((half+.5)*step/native + 5*max(sigmas)) + 8
        if extent >= size//2:
            raise ValueError("requested stamp or blur exceeds the sampled pupil's FFT field of view")
        # The padded transform is separable. Only these central frequency bins
        # enter the detector stamp. Parseval gives the normalization of the
        # complete padded Fourier plane without allocating its discarded rows.
        frequencies = np.arange(-extent, extent+1) % size
        columns = fft.fft(field, n=size, axis=1)[:, frequencies]
        plane = fft.fft(columns, n=size, axis=0)[frequencies]
        cut = np.abs(plane)**2 / (size**2 * np.sum(amplitude**2))
        if sigmas.any():
            cut = ndimage.gaussian_filter(cut, sigmas, mode="constant", truncate=5)
        # The FFT gives point intensities. Integrate the tensor-product cubic
        # spline over output subcells, retaining coma shifts about the chief ray.
        grid = np.arange(-extent, extent+1)
        edges = (np.arange(-half, half+2)-.5) * (step/native)
        for axis in (1, 0):
            primitive = CubicSpline(grid, cut, axis=axis).antiderivative()
            cut = np.diff(primitive(edges), axis=axis)
        return np.maximum(cut, 0), float(cut.sum())

    @cached_property
    def _defocus_nm(self):
        n = 4
        radius = self.target_ree80_arcsec * n / self.detector_pixel_scale_arcsec

        def residual(defocus_nm):
            coeff = self._coefficients(*self._center, defocus_nm)
            stamp, _ = self._diffraction(self._reference_A, coeff, n)
            flux = stamp.sum()
            cx, cy = _center(stamp, flux)
            return _enclosed_flux(stamp, cx, cy, radius)/flux - .8

        low = residual(0)
        if abs(low) < 1e-10:
            return 0.0
        if low < 0:
            raise ValueError("target REE80 is smaller than the in-focus pupil and jitter allow")
        for high in (16., 32., 64., 128., 256., 512.):
            if residual(high) <= 0:
                return float(brentq(residual, 0, high, xtol=1e-5))
        raise ValueError("target REE80 exceeds the attainable range for this finite stamp")

    def provenance(self):
        return dict(model="CSSTOpticalPSF", band=self.band, chip_id=int(self.chip_id),
                    chip_geometry=_GEOMETRY,
                    calibration="parametric Zernike OPD; chip-center optical REE80 at reference wavelength",
                    reference_wavelength_A=self._reference_A, target_ree80_arcsec=self.target_ree80_arcsec,
                    defocus_nm=self._defocus_nm, diameter_m=self.diameter_m, obscuration=self.obscuration,
                    spider_width_frac=self.spider_width_frac, jitter_sigma_arcsec=self.jitter_sigma_arcsec,
                    field_aberration_strength=self.field_aberration_strength, stamp_half_pix=self.stamp_half_pix,
                    zernike_delta_nm=None if self.zernike_delta_nm is None else list(self.zernike_delta_nm),
                    calibration_source_xy=None if self.calibration_source_xy is None else list(self.calibration_source_xy),
                    detector_pixel_scale_arcsec=self.detector_pixel_scale_arcsec,
                    include_grism_dispersion_blur=self.include_grism_dispersion_blur,
                    grism_sigma_x_arcsec=self.grism_sigma_x_arcsec, includes_pixel_response=False,
                    pupil_samples=192, fft_padding_factor=4, cache_step_A=1.0, cache_step_xy_pix=4.0)

    def kernel_2d(self, wavelength_A, *, source_xy=None, order=1, oversamp=2):
        """Return the PSF at the nearest 1 Angstrom and 4 local detector pixels."""
        wave = _positive(wavelength_A, "wavelength_A")
        n = _integer(oversamp, "oversamp", 1)
        order = _integer(order, "order")
        if self.calibration_source_xy is not None:
            x, y = self.calibration_source_xy
        else:
            x, y = self._center if source_xy is None else _xy(source_xy)
        return self._kernel(round(wave) or wave, 4*round(x/4), 4*round(y/4), order, n)

    @lru_cache(maxsize=32)
    def _field_stamp(self, wave, x, y, n, grism):
        """Share an optical solution across spectral orders with the same blur."""
        coeff = self._coefficients(x, y, self._defocus_nm)
        # Apply the OPD offset after solving for the nominal chip-center focus.
        if self.zernike_delta_nm is not None:
            coeff += self.zernike_delta_nm
        stamp, retained = self._diffraction(wave, coeff, n, grism)
        return stamp, retained, coeff

    @lru_cache(maxsize=128)
    def _kernel(self, wave, x, y, order, n):
        grism = self.grism_sigma_x_arcsec if self.include_grism_dispersion_blur and order != 0 else 0
        stamp, retained, coeff = self._field_stamp(wave, x, y, n, grism)
        info = dict(self.provenance(), source_xy=(x, y), focal_xy_mm=_focal_xy_mm(x, y, self._chip),
                    effective_source_xy=(x, y), applied_zernike_delta_nm=list(self.zernike_delta_nm or (0.0,) * 8),
                    order=order, noll_4_to_11_opd_nm=coeff.tolist(), stamp_flux_fraction=float(retained),
                    applied_grism_sigma_x_arcsec=grism)
        return PSFKernel2D(stamp, n, self.detector_pixel_scale_arcsec, False, wave, info)
