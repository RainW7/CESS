"""CSST MSC v3 focal-plane distortion and aXe slitless trace geometry.

Coordinates are Cartesian (x, y) in pixels. The undistorted focal-plane origin
is the optical reference in chip_definition.json. Both sides of a local-to-local
map use the same chip frame. Wavelengths are in Angstrom in the frame supplied
by the caller and the configuration.

The packaged calibration is from csst-sims/csst_msc_sim, release_v3.0,
e1da914c. Both components of each spline map are evaluated at the same point.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import warnings
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as poly

from .models import LinearGeometry, _field

__all__ = [
    "DistortionResidualSpec", "measure_nominal_distortion_residuals",
    "nominal_distortion_perturbation", "stress_test_distortion_perturbation",
    "CSSTChipGeometry", "load_chip_geometry", "CSSTFieldDistortion",
    "PolynomialGeometry", "load_polynomial_geometry",
]

_DATA = Path(__file__).resolve().parent / "data" / "csst_msc_sim_v3"
_CHIPS = _DATA / "ccd" / "chip_definition.json"
_MODELS = _DATA / "field_distortion"
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)
# The three internal bin edges (Angstrom), entries 2, 4, 6 with zero-based
# indexing, from observation_sim/instruments/data/filters/*_sub.list.
# Filter.py::_get_bandpasses uses the even entries as band boundaries.
# https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim/-/tree/e1da914c/observation_sim/instruments/data/filters
_SUBBAND_EDGES_A = {
    "GI": (6987, 7770, 8591), "GV": (4644, 5248, 5824), "GU": (2933, 3310, 3712),
    "NUV": (2716, 2888, 3050), "U": (3380, 3592, 3813), "G": (4432, 4820, 5179),
    "R": (5821, 6181, 6547), "I": (7255, 7640, 8027), "Z": (8638, 8955, 9363),
    "Y": (9405, 9584, 9832),
}


def _finite(value, name):
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _pair(value, name):
    pair = _finite(value, name)
    if pair.shape != (2,):
        raise ValueError(f"{name} must be an (x, y) pair")
    return pair


def _points(x, y):
    return np.stack(np.broadcast_arrays(_finite(x, "x"), _finite(y, "y")), axis=-1)


def _xy(points):
    return points[..., 0], points[..., 1]


@dataclass(frozen=True)
class CSSTChipGeometry:
    """Mechanical CCD geometry. Pixel centers follow the simulator's local origin."""

    chip_id: int
    chip_name: str
    npix_x: int
    npix_y: int
    pix_size_mm: float
    pix_scale_arcsec: float
    x_cen_mm: float
    y_cen_mm: float
    rotate_angle_deg: float

    def __post_init__(self):
        if _integer(self.chip_id, "chip_id") < 1:
            raise ValueError("chip_id must be positive")
        if min(_integer(self.npix_x, "npix_x"), _integer(self.npix_y, "npix_y")) < 1:
            raise ValueError("chip dimensions must be positive")
        _finite((self.pix_size_mm, self.pix_scale_arcsec, self.x_cen_mm,
                 self.y_cen_mm, self.rotate_angle_deg), "chip geometry")
        if min(self.pix_size_mm, self.pix_scale_arcsec) <= 0:
            raise ValueError("pixel size and scale must be positive")

    @property
    def xcen_fp_pix(self):
        return self.x_cen_mm / self.pix_size_mm

    @property
    def ycen_fp_pix(self):
        return self.y_cen_mm / self.pix_size_mm

    @property
    def x_start_fp_pix(self):
        return self.xcen_fp_pix - self.npix_x / 2

    @property
    def y_start_fp_pix(self):
        return self.ycen_fp_pix - self.npix_y / 2

    @property
    def chip_label(self):
        return f"ccd{self.chip_id:02d}"

    @property
    def _rotation(self):
        angle = math.radians(self.rotate_angle_deg)
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s], [s, c]])

    def local_to_fp(self, x_local, y_local, *, apply_rotation=False) -> tuple[np.ndarray, np.ndarray]:
        """Translate local pixels to focal-plane pixels, optionally rotating CCW."""
        p = _points(x_local, y_local)
        if apply_rotation:
            center = (self.npix_x / 2, self.npix_y / 2)
            return _xy((p - center) @ self._rotation.T + (self.xcen_fp_pix, self.ycen_fp_pix))
        return _xy(p + (self.x_start_fp_pix, self.y_start_fp_pix))

    def fp_to_local(self, x_fp, y_fp, *, apply_rotation=False) -> tuple[np.ndarray, np.ndarray]:
        """Inverse of local_to_fp for the same rotation setting."""
        p = _points(x_fp, y_fp)
        if apply_rotation:
            center = (self.xcen_fp_pix, self.ycen_fp_pix)
            return _xy((p - center) @ self._rotation + (self.npix_x / 2, self.npix_y / 2))
        return _xy(p - (self.x_start_fp_pix, self.y_start_fp_pix))


@lru_cache(maxsize=8)
def _load_chips(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=128, typed=True)
def load_chip_geometry(chip_id: int, json_path=None) -> CSSTChipGeometry:
    """Load a chip by its one-based integer ID from the MSC chip definition."""
    chip_id = _integer(chip_id, "chip_id")
    path = _CHIPS if json_path is None else Path(json_path).resolve()
    chips, _ = _load_chips(path)
    if str(chip_id) not in chips:
        raise ValueError(f"no definition for chip {chip_id} in {path}")
    c = chips[str(chip_id)]
    return CSSTChipGeometry(chip_id, c["chip_name"], c["npix_x"], c["npix_y"],
                            c["pix_size"], c["pix_scale"], c["x_cen"], c["y_cen"],
                            c["rotate_angle"])


@lru_cache(maxsize=4)
def _load_model(path):
    # Legacy module names embedded in the trusted instrument pickle.
    data = path.read_bytes()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"numpy\.core\..* is deprecated", DeprecationWarning)
        warnings.filterwarnings("ignore", r"Please import .*scipy\.interpolate.*", DeprecationWarning)
        return pickle.loads(data), hashlib.sha256(data).hexdigest()


class _SplinePair:
    """Two FITPACK splines on a common rectangular interpolation domain."""

    def __init__(self, data, x_key, y_key, *, tangent_extrapolate: bool = False):
        self.splines = (data[x_key], data[y_key])
        xl, xu, yl, yu = _finite(data["interpLimit"], "interpLimit")
        self.lower = np.array([xl, yl])
        self.upper = np.array([xu, yu])
        if np.any(self.lower >= self.upper):
            raise ValueError("empty spline interpolation domain")
        self.derivatives = tuple((f.partial_derivative(1, 0), f.partial_derivative(0, 1))
                                 for f in self.splines)
        self.tangent_extrapolate = bool(tangent_extrapolate)

    def inside(self, p):
        return np.all((p >= self.lower) & (p <= self.upper), axis=-1)

    def _raw_jacobian(self, pc):
        x, y = _xy(pc)
        rows = [np.stack([f(x, y, grid=False) for f in row], axis=-1)
                for row in self.derivatives]
        return np.stack(rows, axis=-2)

    def evaluate(self, p):
        pc = np.clip(p, self.lower, self.upper)
        x, y = _xy(pc)
        val = np.stack([f(x, y, grid=False) for f in self.splines], axis=-1)
        if self.tangent_extrapolate and not np.all((p >= self.lower) & (p <= self.upper)):
            # Smooth C^1 linear tangent extension across the outer ~130 pix chip rim
            # where pincushion distortion maps rays slightly past the undistorted knot box.
            dp = p - pc
            val = val + (self._raw_jacobian(pc) @ dp[..., None])[..., 0]
        return val

    def jacobian(self, p):
        pc = np.clip(p, self.lower, self.upper)
        j = self._raw_jacobian(pc)
        if self.tangent_extrapolate:
            return j
        # Differentiate the constant extension outside each bound. At a bound
        # itself use the derivative from the interior of the spline domain.
        active = (p >= self.lower) & (p <= self.upper)
        return j * active[..., None, :]


class _Plane:
    def __init__(self, data, label, use_residual):
        self.global_map = _SplinePair(data, "xImagePos", "yImagePos", tangent_extrapolate=True)
        self.residual = None
        if use_residual and "residual" in data:
            self.residual = _SplinePair(data["residual"][label], "xResidual", "yResidual",
                                        tangent_extrapolate=False)

    def inside(self, p):
        ok = self.global_map.inside(p)
        if self.residual is not None:
            ok &= self.residual.inside(self.global_map.evaluate(p))
        return ok

    def check(self, p):
        if not np.all(self.inside(p)):
            raise ValueError("position outside CSST global or chip residual interpolation domain")

    def forward(self, p):
        g = self.global_map.evaluate(p)
        return g if self.residual is None else g + self.residual.evaluate(g)

    def jacobian(self, p):
        j = self.global_map.jacobian(p)
        if self.residual is None:
            return j
        g = self.global_map.evaluate(p)
        return (np.eye(2) + self.residual.jacobian(g)) @ j

    def inverse(self, target, tol, max_iter):
        # Work within the global domain even if the *distorted* image extends
        # past its edges. A clamped forward map has no unique inverse outside.
        p = np.clip(target, self.global_map.lower, self.global_map.upper)
        for step in range(max_iter + 1):
            error = self.forward(p) - target
            active = np.max(np.abs(error), axis=-1) > tol
            if not np.any(active):
                return p
            if step == max_iter:
                break
            try:
                delta = np.linalg.solve(self.jacobian(p[active]), error[active, :, None])[..., 0]
            except np.linalg.LinAlgError as exc:
                raise ValueError("singular CSST distortion Jacobian in inverse") from exc
            p[active] = np.clip(p[active] - delta, self.global_map.lower, self.global_map.upper)
        raise ValueError(f"no converged focal-plane inverse within {tol:g} pix after {max_iter} steps")


class CSSTFieldDistortion:
    """Global + per-chip MSC spline map with discrete chromatic planes.

    The default transform translates the chip as in PSFInterpSLS. Rotation is
    opt-in. Coordinates broadcast, with Jacobians indexed [output, input].
    By default each spline samples its nearest boundary outside its domain.
    strict_bounds=True rejects any such sample. The inverse always seeks a
    solution inside the global input domain.

    The pickle identifies planes by number. By convention wavelength_A selects
    the corresponding ordered MSC filter sub-band for the chip. An internal
    edge belongs to the redder bin. The two end planes also cover out-of-band
    wavelengths; this selection does not define a throughput. Alternatively
    supply four physical plane centers as plane_wavelengths_A for nearest-center
    selection (midpoint ties go to the lower plane).
    model_path accepts a trusted simulator pickle.
    """

    def __init__(self, chip_id: int = 1, *, model_path=None, chip_json_path=None,
                 default_wave_index: int = 1, use_residual: bool = True,
                 apply_chip_rotation: bool = False, strict_bounds: bool = False,
                 plane_wavelengths_A=None):
        if not 1 <= _integer(chip_id, "chip_id") <= 30:
            raise ValueError("main focal-plane distortion requires chip_id in 1..30")
        self.chip_json_path = _CHIPS if chip_json_path is None else Path(chip_json_path).resolve()
        self.chip = load_chip_geometry(chip_id, self.chip_json_path)
        _, self._chip_hash = _load_chips(self.chip_json_path)
        self._subband_edges = _SUBBAND_EDGES_A.get(self.chip.chip_name.split("-")[0].upper())
        if model_path is None:
            model_path = _MODELS / "FieldDistModel_v2.0.pickle"
            if not model_path.exists():
                model_path = _MODELS / "FieldDistModelGlobal_mainFP_v1.0.pickle"
        self.model_path = Path(model_path).resolve()
        self.default_wave_index = _integer(default_wave_index, "default_wave_index")
        if not 1 <= self.default_wave_index <= 4:
            raise ValueError("default_wave_index must be in 1..4")
        self.plane_wavelengths_A = None
        if plane_wavelengths_A is not None:
            centers = _finite(plane_wavelengths_A, "plane_wavelengths_A")
            if centers.shape != (4,) or centers[0] <= 0 or np.any(np.diff(centers) <= 0):
                raise ValueError("require four positive increasing plane wavelengths in Angstrom")
            self.plane_wavelengths_A = tuple(map(float, centers))
        self.use_residual = use_residual
        self.apply_chip_rotation = apply_chip_rotation
        self.strict_bounds = strict_bounds
        model, self._model_hash = _load_model(self.model_path)
        self._date = model.get("date")
        self._planes = {i: _Plane(model[f"wave{i}"], self.chip.chip_label, use_residual)
                        for i in range(1, 5)}

    def _indices(self, wave_index, wavelength_A):
        if wavelength_A is not None:
            if wave_index is not None:
                raise ValueError("supply either wave_index or wavelength_A")
            wave = _finite(wavelength_A, "wavelength_A")
            if np.any(wave <= 0):
                raise ValueError("wavelength_A must be positive")
            if self.plane_wavelengths_A is None:
                if self._subband_edges is None:
                    raise ValueError("unknown chip filter: supply plane_wavelengths_A")
                return np.searchsorted(self._subband_edges, wave, side="right") + 1
            centers = np.asarray(self.plane_wavelengths_A)
            return np.searchsorted(centers[:-1] + np.diff(centers) / 2, wave) + 1
        index = np.asarray(self.default_wave_index if wave_index is None else wave_index)
        if index.dtype.kind not in "iu" or np.any((index < 1) | (index > 4)):
            raise ValueError("wave_index must contain integers in 1..4")
        return index

    def _map(self, x, y, wave_index, wavelength_A, operation, *, check=False,
             shape=(2,), dtype=float):
        index = self._indices(wave_index, wavelength_A)
        p = _points(x, y)

        def sample(i, points):
            plane = self._planes[int(i)]
            if check:
                plane.check(points)
            return operation(plane, points)

        if np.ndim(index) == 0:
            return sample(index, p)
        x, y, index = np.broadcast_arrays(*_xy(p), index)
        p = np.stack((x, y), axis=-1)
        out = np.empty(index.shape + shape, dtype=dtype)
        for i in np.unique(index):
            mask = index == i
            out[mask] = sample(i, p[mask])
        return out

    def is_within_bounds(self, x_fp, y_fp, *, wave_index=None, wavelength_A=None):
        """Inclusive global input and (if enabled) residual interpolation bounds."""
        return self._map(x_fp, y_fp, wave_index, wavelength_A, _Plane.inside, shape=(), dtype=bool)

    def undistorted_to_distorted_fp(self, x_fp, y_fp, *, wave_index=None,
                                    wavelength_A=None, strict_bounds=None):
        """Forward positions in focal-plane pixels, with optional bounds override."""
        strict = self.strict_bounds if strict_bounds is None else strict_bounds
        return _xy(self._map(x_fp, y_fp, wave_index, wavelength_A, _Plane.forward, check=strict))

    def distorted_to_undistorted_fp(self, x_dist, y_dist, *, wave_index=None,
                                    tol=1e-7, max_iter=12, wavelength_A=None):
        """Newton inverse. tol bounds each component of the forward residual in pixels."""
        if np.ndim(tol) != 0 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be a positive finite scalar in pixels")
        if _integer(max_iter, "max_iter") < 1:
            raise ValueError("max_iter must be positive")

        def invert(plane, points):
            p = plane.inverse(points, tol, max_iter)
            if self.strict_bounds:
                plane.check(p)
            return p

        return _xy(self._map(x_dist, y_dist, wave_index, wavelength_A, invert))

    def local_to_distorted_local(self, x_local, y_local, *, wave_index=None, wavelength_A=None):
        """Map undistorted chip pixels to distorted pixels in the same chip frame."""
        fp = self.chip.local_to_fp(x_local, y_local, apply_rotation=self.apply_chip_rotation)
        dist = self.undistorted_to_distorted_fp(*fp, wave_index=wave_index, wavelength_A=wavelength_A)
        return self.chip.fp_to_local(*dist, apply_rotation=self.apply_chip_rotation)

    def distorted_local_to_local(self, x_dist_local, y_dist_local, *, wave_index=None,
                                 wavelength_A=None):
        """Undo local_to_distorted_local for positions in the invertible domain."""
        fp = self.chip.local_to_fp(x_dist_local, y_dist_local, apply_rotation=self.apply_chip_rotation)
        p = self.distorted_to_undistorted_fp(*fp, wave_index=wave_index, wavelength_A=wavelength_A)
        return self.chip.fp_to_local(*p, apply_rotation=self.apply_chip_rotation)

    def jacobian_fp(self, x_fp, y_fp, *, wave_index=None, wavelength_A=None):
        """Exact derivative (I + D residual) @ D global, shape (..., 2, 2)."""
        return self._map(x_fp, y_fp, wave_index, wavelength_A, _Plane.jacobian,
                         shape=(2, 2), check=self.strict_bounds)

    def _local_jacobian(self, x, y, wave_index, wavelength_A):
        fp = self.chip.local_to_fp(x, y, apply_rotation=self.apply_chip_rotation)
        j = self.jacobian_fp(*fp, wave_index=wave_index, wavelength_A=wavelength_A)
        if self.apply_chip_rotation:
            r = self.chip._rotation
            j = r.T @ j @ r
        return j

    def jacobian_and_shear(self, x_local, y_local, *, wave_index=None, wavelength_A=None):
        """Local distortion diagnostics, scalar or broadcast per input position.

        scale_x/y are stretches (output pixels per input pixel) of the local
        coordinate axes. anisotropy is the major/minor principal stretch ratio.
        For J = [[a,b],[c,d]], MSC uses g1=(d-a)/(a+d), g2=-(b+c)/(a+d).
        shear_pa_deg is half the spin-2 phase in chip axes, local_rotation_deg
        is the CCW polar rotation of J. Shift is distorted minus input position.
        """
        j = self._local_jacobian(x_local, y_local, wave_index, wavelength_A)
        a, b = j[..., 0, 0], j[..., 0, 1]
        c, d = j[..., 1, 0], j[..., 1, 1]
        det = np.linalg.det(j)
        trace = a + d
        if np.any(det <= 0) or np.any(trace == 0):
            raise ValueError("shear requires an orientation-preserving nonsingular local map")
        g1, g2 = (d - a) / trace, -(b + c) / trace
        s = np.linalg.svd(j, compute_uv=False)
        x, y = self.local_to_distorted_local(x_local, y_local, wave_index=wave_index,
                                              wavelength_A=wavelength_A)
        return dict(jacobian=j, det_jacobian=det, scale_x=np.hypot(a, c), scale_y=np.hypot(b, d),
                    anisotropy=s[..., 0] / s[..., 1], g1=g1, g2=g2, shear_amp=np.hypot(g1, g2),
                    shear_pa_deg=np.degrees(np.arctan2(g2, g1)) / 2,
                    local_rotation_deg=np.degrees(np.arctan2(c - b, trace)),
                    shift_dx_pix=x - x_local, shift_dy_pix=y - y_local)

    def warp_local_offsets(self, dx, dy, *, anchor_xy_local, wave_index=None,
                           nonlinear: bool = False, wavelength_A=None):
        """Transport source offsets in pixels, preserving the distorted anchor."""
        x, y = _pair(anchor_xy_local, "anchor_xy_local")
        offsets = _points(dx, dy)
        if nonlinear:
            kw = dict(wave_index=wave_index, wavelength_A=wavelength_A)
            x0, y0 = self.local_to_distorted_local(x, y, **kw)
            xd, yd = self.local_to_distorted_local(x + offsets[..., 0], y + offsets[..., 1], **kw)
            return xd - x0, yd - y0
        j = self._local_jacobian(x, y, wave_index, wavelength_A)
        return _xy((j @ offsets[..., None])[..., 0])

    def distort_sky_to_local(self, ra_deg, dec_deg, *, wcs, wave_index=None, wavelength_A=None):
        """Project ICRS degrees using the supplied RA/Dec TAN WCS (zero-based pixels)."""
        ra, dec = np.broadcast_arrays(_finite(ra_deg, "ra_deg"), _finite(dec_deg, "dec_deg"))
        x, y = wcs.world_to_pixel_values(ra, dec)
        return self.local_to_distorted_local(x, y, wave_index=wave_index, wavelength_A=wavelength_A)

    def provenance(self) -> dict:
        """JSON-serializable identities of the calibration files and axis choices."""
        return dict(model_path=str(self.model_path), model_sha256=self._model_hash,
                    model_date=self._date, chip_json_path=str(self.chip_json_path),
                    chip_json_sha256=self._chip_hash, chip_id=self.chip.chip_id,
                    chip_label=self.chip.chip_label, chip_name=self.chip.chip_name,
                    default_wave_index=self.default_wave_index, plane_wavelengths_A=self.plane_wavelengths_A,
                    wavelength_selection=("MSC release_v3.0 e1da914c filter sub-band order"
                                          if self.plane_wavelengths_A is None
                                          else "nearest supplied center, lower index at midpoint"),
                    filter_subband_edges_A=self._subband_edges,
                    use_residual=self.use_residual,
                    residual_planes=[i for i, p in self._planes.items() if p.residual is not None],
                    apply_chip_rotation=self.apply_chip_rotation,
                    strict_bounds=self.strict_bounds,
                    map="simultaneous global position plus residual at global output")


def _monotone_sign(coeffs, lo, hi):
    """Determine polynomial orientation between all stationary points on a branch."""
    deriv = poly.polytrim(poly.polyder(coeffs))
    if deriv.size == 1:
        if deriv[0] == 0:
            raise ValueError("a constant polynomial has no unique inverse")
        return np.sign(deriv[0])
    roots = poly.polyroots(deriv)
    real = roots.real[np.abs(roots.imag) <= 1e-10 * (1 + np.abs(roots.real))]
    edges = np.r_[lo, np.unique(real[(lo < real) & (real < hi)]), hi]
    signs = []
    for a, b in zip(edges[:-1], edges[1:]):
        if np.isfinite(a) and np.isfinite(b):
            probe = a / 2 + b / 2
        elif np.isfinite(b):
            probe = b - max(1., abs(b))
        elif np.isfinite(a):
            probe = a + max(1., abs(a))
        else:
            probe = 0.
        signs.append(np.sign(poly.polyval(probe, deriv)))
    if 0 in signs or min(signs) != max(signs):
        raise ValueError("non-monotone solution on BEAM: specify a unique inverse branch")
    return signs[0]


def _invert_monotone(target, value, derivative, bounds, sign):
    """Bracketed vector Newton on one branch. Return root and closed-domain mask."""
    target = np.asarray(target, dtype=float)
    shape = target.shape
    target = sign * target.ravel()
    lo, hi = bounds
    low_value = sign * value(lo) if np.isfinite(lo) else -np.inf
    high_value = sign * value(hi) if np.isfinite(hi) else np.inf
    inside = (target >= low_value) & (target <= high_value)
    left = target <= low_value
    right = target >= high_value
    result = np.empty_like(target)
    result[left], result[right] = lo, hi
    active = ~(left | right)
    goals = target[active]
    if goals.size:
        # Construct finite brackets also for analytic geometries with unbounded support.
        origin = np.clip(0., lo, hi)
        l = np.full_like(goals, lo if np.isfinite(lo) else origin - 1.)
        r = np.full_like(goals, hi if np.isfinite(hi) else origin + 1.)
        if not np.isfinite(lo) or not np.isfinite(hi):
            for _ in range(1024):
                left = sign * value(l) > goals
                right = sign * value(r) < goals
                if not (left.any() or right.any()):
                    break
                l[left] = origin + 2 * (l[left] - origin)
                r[right] = origin + 2 * (r[right] - origin)
            else:
                raise ValueError("could not bracket the requested wavelength or trace offset")
        x = l / 2 + r / 2
        for _ in range(128):
            residual = sign * value(x) - goals
            gradient = sign * derivative(x)
            correction = np.divide(residual, gradient, out=np.full_like(x, np.inf),
                                   where=gradient != 0)
            tolerance = 4 * np.finfo(float).eps * np.maximum(1., np.abs(x))
            done = (residual == 0) | (np.abs(correction) <= tolerance) | ((r - l) <= tolerance)
            if np.all(done):
                break
            l = np.where(residual < 0, x, l)
            r = np.where(residual > 0, x, r)
            newton = x - correction
            candidate = np.where((l < newton) & (newton < r), newton, l / 2 + r / 2)
            x = np.where(done, x, candidate)
        else:
            raise ValueError("Newton inversion did not converge on the selected BEAM")
        result[active] = x
    return result.reshape(shape), inside.reshape(shape)


@dataclass(frozen=True)
class PolynomialGeometry:
    """aXe geometry evaluated at a fixed source position.

    Coefficients are in ascending powers of relative x (trace, pixels) or
    signed path length (dispersion, Angstrom). dx_range bounds the *total* x
    offset in pixels, including xoff. Its upper edge is open, as in
    LinearGeometry. Reflection transports this half-open interval exactly.

    A curved trace uses adaptive panels of eight-point Gauss-Legendre
    quadrature. Higher-order inverses require monotonic dispersion on the
    specified beam. Wavelengths outside a nonlinear branch return its nearest
    endpoint and valid=False. Affine offsets extrapolate as in LinearGeometry.
    """

    dydx_coeffs: tuple[float, ...]
    dldp_coeffs: tuple[float, ...]
    xoff: float = 0.
    yoff: float = 0.
    dx_range: tuple[float, float] = (-np.inf, np.inf)
    provenance: dict = field(default_factory=dict)
    _upper_closed: bool = field(default=False, repr=False, kw_only=True)
    _trace_matrix: tuple | None = field(default=None, repr=False, kw_only=True)

    def __post_init__(self):
        for name, minimum in (("dydx_coeffs", 1), ("dldp_coeffs", 2)):
            coeff = _finite(getattr(self, name), name)
            if coeff.ndim != 1 or coeff.size < minimum:
                raise ValueError(f"{name} requires at least {minimum} coefficients")
            object.__setattr__(self, name, tuple(map(float, coeff)))
        _pair((self.xoff, self.yoff), "trace offsets")
        bounds = np.asarray(self.dx_range, dtype=float)
        if bounds.shape != (2,) or not bounds[0] < bounds[1]:
            raise ValueError("dx_range must be an ordered pair")
        native_bounds = tuple(map(float, bounds))
        object.__setattr__(self, "_native_range", native_bounds)
        object.__setattr__(self, "dx_range", native_bounds)
        # Check the physical branch at construction, including stationary
        # inflections, which permit a unique inverse despite a zero derivative.
        if len(self.dldp_coeffs) == 2:
            sign = _monotone_sign(self.dldp_coeffs, *self.dx_range)
        else:
            limits = [self._arc(x - self.xoff) if np.isfinite(x) else x for x in bounds]
            sign = _monotone_sign(self.dldp_coeffs, *limits)
        object.__setattr__(self, "_dispersion_sign", sign)
        if self._trace_matrix is not None:
            # A tangent-plane warp acts on total offsets about the source.
            # Parameterizing by native u keeps the calibrated arc length and
            # wavelength fixed even when the projection stretches the trace.
            m = _finite(self._trace_matrix, "local Jacobian")
            if m.shape != (2, 2) or np.linalg.det(m) <= 0:
                raise ValueError("trace warp requires a nonsingular positive-parity Jacobian")
            if not np.all(np.isfinite(bounds)):
                raise ValueError("a projected trace requires finite native BEAM bounds")
            x_coeff = poly.polyadd([m[0, 0] * self.xoff + m[0, 1] * self.yoff, m[0, 0]],
                                   m[0, 1] * np.asarray(self.dydx_coeffs))
            u = bounds - self.xoff
            object.__setattr__(self, "_projected_sign", _monotone_sign(x_coeff, *u))
            object.__setattr__(self, "_projected_x", x_coeff)
            object.__setattr__(self, "dx_range", tuple(sorted(map(float, poly.polyval(u, x_coeff)))))

    @property
    def lambda0_A(self):
        return self.dldp_coeffs[0]

    @property
    def dlambda_dp(self):
        return self.dldp_coeffs[1]

    @property
    def slope(self):
        return self.dydx_coeffs[1] if len(self.dydx_coeffs) > 1 else 0.

    @property
    def intercept(self):
        return self.dydx_coeffs[0]

    @cached_property
    def _trace_derivative(self):
        return poly.polyder(self.dydx_coeffs)

    @cached_property
    def _affine(self):
        if len(self.dydx_coeffs) <= 2 and len(self.dldp_coeffs) == 2:
            return LinearGeometry(self.lambda0_A, self.dlambda_dp, self.slope, self.intercept,
                                  self.xoff, self.yoff, self._native_range)
        return None

    def _speed(self, u):
        return np.hypot(1., poly.polyval(u, self._trace_derivative))

    def _panel(self, a, b):
        half = (b - a) / 2
        nodes = (a + half)[..., None] + half[..., None] * _GL_NODES
        return half * (self._speed(nodes) @ _GL_WEIGHTS)

    def _integrate(self, a, b, coarse, depth=0):
        mid = (a + b) / 2
        left, right = self._panel(a, mid), self._panel(mid, b)
        fine = left + right
        refine = np.abs(coarse - fine) > 2e-13 * (1 + np.abs(fine))
        if np.any(refine):
            if depth >= 24:
                raise ValueError("trace arc-length quadrature did not converge")
            fine[refine] = (self._integrate(a[refine], mid[refine], left[refine], depth + 1)
                            + self._integrate(mid[refine], b[refine], right[refine], depth + 1))
        return fine

    def _arc(self, u):
        u = np.asarray(u, dtype=float)
        if len(self.dydx_coeffs) <= 2:
            return u * math.hypot(1., self.slope)
        b = u.ravel()
        a = np.zeros_like(b)
        return self._integrate(a, b, self._panel(a, b)).reshape(u.shape)

    def _native_wavelength(self, dx):
        if self._affine is not None:
            return self._affine.wavelength(dx)
        u = dx - self.xoff
        return poly.polyval(self._arc(u), self.dldp_coeffs)

    def wavelength(self, dx):
        """Wavelength at total x offset, in the same pixel frame as offsets()."""
        dx = _finite(dx, "dx")
        if self._trace_matrix is not None:
            c = self._projected_x
            if len(c) == 2:
                u = (dx - c[0]) / c[1]
            else:
                dc = poly.polyder(c)
                u, inside = _invert_monotone(dx, lambda x: poly.polyval(x, c),
                                             lambda x: poly.polyval(x, dc),
                                             np.asarray(self._native_range) - self.xoff,
                                             self._projected_sign)
                if not np.all(inside):
                    raise ValueError("x outside the projected nonlinear trace branch")
            dx = self.xoff + u
        return self._native_wavelength(dx)

    def _native_offsets(self, wave):
        lo, hi = self._native_range
        if self._affine is not None:
            dx, dy, valid = self._affine.offsets(wave)
            return dx, dy, ((lo < dx) & (dx <= hi) if self._upper_closed else valid)
        dispersion_deriv = poly.polyder(self.dldp_coeffs)

        def gradient(x):
            u = x - self.xoff
            return poly.polyval(self._arc(u), dispersion_deriv) * self._speed(u)

        dx, inside = _invert_monotone(wave, self._native_wavelength, gradient,
                                      self._native_range, self._dispersion_sign)
        dy = self.yoff + poly.polyval(dx - self.xoff, self.dydx_coeffs)
        valid = (lo < dx) & (dx <= hi) if self._upper_closed else (lo <= dx) & (dx < hi)
        return dx, dy, inside & valid

    def offsets(self, wave_A):
        """Return total (dx, dy) in pixels and the supported-beam mask."""
        dx, dy, valid = self._native_offsets(_finite(wave_A, "wave_A"))
        if self._trace_matrix is not None:
            # Use the same polynomial evaluation as the projected inverse at
            # both beam edges, including when the tangent reverses the x axis.
            native_x = dx
            dx = poly.polyval(native_x - self.xoff, self._projected_x)
            a, b = self._trace_matrix[1]
            dy = a * native_x + b * dy
        return dx, dy, valid

    def y_extrema_wavelengths(self):
        """Wavelengths at interior stationary points of the projected trace height."""
        if len(self.dydx_coeffs) <= 2:
            return np.empty(0)
        a, b = (0., 1.) if self._trace_matrix is None else self._trace_matrix[1]
        derivative = poly.polyadd([a], b*self._trace_derivative)
        roots = poly.polyroots(derivative)
        dx = roots.real[np.isreal(roots)] + self.xoff
        lo, hi = self._native_range
        return self._native_wavelength(dx[(dx > lo) & (dx < hi)])

    def reflected(self) -> PolynomialGeometry:
        """Reflect detector x about the source, transporting offsets and beam support."""
        def reflect_coefficients(coeffs):
            return tuple(-v if k % 2 else v for k, v in enumerate(coeffs))

        lo, hi = self._native_range
        matrix = self._trace_matrix
        if matrix is not None:
            (a, b), (c, d) = matrix
            matrix = ((a, -b), (-c, d))
        return replace(self, dydx_coeffs=reflect_coefficients(self.dydx_coeffs),
                       dldp_coeffs=reflect_coefficients(self.dldp_coeffs), xoff=-self.xoff,
                       dx_range=(-hi, -lo), _trace_matrix=matrix, _upper_closed=not self._upper_closed,
                       provenance={**self.provenance, "transform": "x reflection about source"})


def _axe_field(coeffs, x, y):
    """Evaluate triangular aXe field terms 1, x, y, x², xy, y², ... ."""
    count = len(coeffs)
    if count in (1, 3, 6):
        return _field(coeffs, x, y)
    degree = (math.isqrt(8 * count + 1) - 3) // 2
    if (degree + 1) * (degree + 2) // 2 != count or degree < 0:
        raise ValueError("expected a complete triangular aXe field polynomial")
    terms = (x ** (n - k) * y ** k for n in range(degree + 1) for k in range(n + 1))
    return float(sum(c * term for c, term in zip(coeffs, terms)))


def load_polynomial_geometry(config_path, beam, source_xy, *,
                             detector_to_config_offset=(0., 0.), accept_zero_trace_typo=True,
                             field_distortion=None, apply_trace_warp=False) -> PolynomialGeometry:
    """Read the field-dependent trace and dispersion for one aXe beam letter.

    The evaluation anchor is source_xy + detector_to_config_offset minus the
    scalar configuration XOFF/YOFF. BEAM endpoints follow the existing CESS
    arange convention, with half-pixel exterior edges. If field_distortion is
    supplied, record its local tangent at the *detector* source and its default
    plane. With apply_trace_warp=True, offsets, dx_range and wavelength use the
    transformed pixel frame. Trace and dispersion coefficients retain their
    native aXe meaning. For chromatic or spatially nonlinear warps apply
    warp_local_offsets to the native offsets at each wavelength instead.
    """
    path = Path(config_path).resolve()
    config_bytes = path.read_bytes()
    fields = {}
    for line in config_bytes.decode("utf-8").splitlines():
        parts = line.partition("#")[0].partition(";")[0].split()
        if len(parts) > 1:
            fields[parts[0]] = parts[1:]

    def numbers(key):
        if key not in fields:
            raise ValueError(f"missing mandatory aXe configuration {key}")
        return _finite(fields[key], key)

    def scalar(key):
        values = numbers(key)
        if values.size != 1:
            raise ValueError(f"{key} requires a scalar")
        return float(values[0])

    def order(prefix, minimum):
        key = f"{prefix}_ORDER_{beam}"
        value = scalar(key)
        if not value.is_integer() or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        return int(value)

    p, q = order("DYDX", 0), order("DISP", 1)
    key = f"DYDX_{beam}_0"
    typo = f"DYDX_{beam}_00.0"
    repairs = []
    if key not in fields and accept_zero_trace_typo and p == 0 and typo in fields:
        if np.all(numbers(typo) == 0):
            fields[key] = ["0"]
            repairs.append(f"interpreted all-zero legacy {typo} as {key}")

    source = _pair(source_xy, "source_xy")
    offset = _pair(detector_to_config_offset, "detector_to_config_offset")
    origin = [scalar(k) if k in fields else 0. for k in ("XOFF", "YOFF")]
    anchor = source + offset - origin

    def evaluate(key):
        return _axe_field(numbers(key), *anchor)

    trace = tuple(evaluate(f"DYDX_{beam}_{i}") for i in range(p + 1))
    dispersion = tuple(evaluate(f"DLDP_{beam}_{i}") for i in range(q + 1))
    provenance = dict(path=str(path), sha256=hashlib.sha256(config_bytes).hexdigest(), beam=beam,
                      source_xy_detector=source.tolist(), detector_to_config_offset=offset.tolist(),
                      field_anchor_xy=anchor.tolist(), trace_evaluation="frozen at source centroid",
                      dydx_order=p, disp_order=q, dydx_coeffs=trace, dldp_coeffs=dispersion,
                      interpretations=repairs)
    if "WAVELENGTH" in fields:
        provenance["declared_WAVELENGTH_A"] = numbers("WAVELENGTH").tolist()
    matrix = None
    if field_distortion is not None:
        diagnostics = field_distortion.jacobian_and_shear(*source)
        j = diagnostics["jacobian"]
        provenance.update(field_distortion=field_distortion.provenance(),
                          local_jacobian=j.tolist(), apply_trace_warp=apply_trace_warp)
        if apply_trace_warp:
            matrix = tuple(tuple(row) for row in j)
    elif apply_trace_warp:
        raise ValueError("apply_trace_warp requires field_distortion")
    lo, hi = _pair(numbers(f"BEAM{beam}"), f"BEAM{beam}")
    return PolynomialGeometry(trace, dispersion, evaluate(f"XOFF_{beam}"), evaluate(f"YOFF_{beam}"),
                              (lo - 0.5, hi - 0.5), provenance, _trace_matrix=matrix)


@dataclass(frozen=True)
class DistortionResidualSpec:
    """Equal-weight chip, stamp and stencil statistics in local detector axes."""

    regime: str
    source: str
    chip_ids: tuple[int, ...]
    wave_index: int
    patch_half_pix: float
    post_affine_rms_dx_pix: float
    post_affine_rms_dy_pix: float
    post_affine_max_dxy_pix: float
    residual_jacobian_offdiag_rms: float
    residual_jacobian_offdiag_max: float
    residual_shear_rms: float
    residual_shear_max: float
    chip_residual_dxy_rms_pix: float
    provenance: dict

    @property
    def post_affine_rms_dxy_pix(self):
        return math.hypot(self.post_affine_rms_dx_pix, self.post_affine_rms_dy_pix)


def _stamp_offsets(half):
    axis = np.linspace(-half, half, 5)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def _stamp_centers(model, n, half):
    # Both the incident global and the mapped residual spline have finite support.
    # Retreat from the rim if even one stencil point would require extrapolation.
    size = np.array([model.chip.npix_x, model.chip.npix_y]) - 1.
    offsets = _stamp_offsets(half)
    plane = model._planes[model.default_wave_index]
    if plane.residual is None:
        raise ValueError("nominal_v2 requires a chip residual spline")
    for margin in np.arange(0., size.min()/2-half, 100.):
        axes = [np.linspace(half+margin, length-half-margin, n+2)[1:-1] for length in size]
        centers = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
        fp = _points(*model.chip.local_to_fp(*_xy(centers[:, None]+offsets)))
        g, r = plane.global_map, plane.residual
        if np.all((fp > g.lower) & (fp < g.upper)):
            mapped = g.evaluate(fp)
            if np.all((mapped > r.lower) & (mapped < r.upper)):
                return centers
    raise ValueError("stamp cannot fit inside both interpolation domains")


def _stamp_residuals(model, centers, half):
    offsets = _stamp_offsets(half)
    x, y = _xy(centers[:, None]+offsets)
    xy = _points(*model.local_to_distorted_local(x, y))
    design = np.column_stack((np.ones(len(offsets)), offsets))
    # Subtract the center before projecting out translation and linear terms.
    relative = xy - xy[:, len(offsets)//2, None, :]
    residual = relative - design @ (np.linalg.pinv(design) @ relative)
    j0 = model._local_jacobian(*_xy(centers), None, None)
    j = model._local_jacobian(x, y, None, None) @ np.linalg.inv(j0)[:, None]
    shear = np.hypot(j[..., 1, 1]-j[..., 0, 0], j[..., 0, 1]+j[..., 1, 0])
    shear /= np.trace(j, axis1=-2, axis2=-1)
    return residual, j-np.eye(2), shear


def measure_nominal_distortion_residuals(chip_ids=None, *, n_grid=9, wave_index=1,
                                          patch_half_pix=50., model_path=None) -> DistortionResidualSpec:
    """Measure local curvature on 5x5 stamps and chip residuals at stamp centers.

    Off-diagonal RMS pools both entries. Shear uses the MSC convention on
    I + J_res. The chip spline displacement is measured separately from
    post-affine residuals. Only supply trusted simulator pickles.
    """
    ids = (1, 2, 5, 10, 21, 26, 29, 30) if chip_ids is None else tuple(
        _integer(i, "chip_id") for i in chip_ids)
    n = _integer(n_grid, "n_grid")
    half = float(patch_half_pix)
    if not ids or len(set(ids)) != len(ids) or n < 1 or not 0 < half < np.inf:
        raise ValueError("require unique chips, positive n_grid and finite positive patch_half_pix")
    path = _MODELS / "FieldDistModel_v2.0.pickle" if model_path is None else model_path
    stamps, chip_offsets, bounds = [], [], {}
    for chip in ids:
        kw = dict(model_path=path, strict_bounds=True, default_wave_index=wave_index)
        model = CSSTFieldDistortion(chip, **kw)
        global_only = CSSTFieldDistortion(chip, use_residual=False, **kw)
        centers = _stamp_centers(model, n, half)
        bounds[str(chip)] = centers[[0, -1]].tolist()
        stamps.append(_stamp_residuals(model, centers, half))
        xy = _xy(centers)
        chip_offsets.append(_points(*model.local_to_distorted_local(*xy))
                            - _points(*global_only.local_to_distorted_local(*xy)))
    residual, jac, shear = map(np.concatenate, zip(*stamps))
    off = jac[..., [0, 1], [1, 0]]
    info = model.provenance()
    provenance = {k: info[k] for k in ("model_path", "model_sha256", "chip_json_path", "chip_json_sha256")}
    provenance.update(n_grid=n, stencil_size=5, center_bounds_xy=bounds, strict_bounds=True)

    def rms(a):
        return float(np.sqrt(np.mean(np.square(a))))

    return DistortionResidualSpec(
        regime="nominal_v2", source=model.model_path.name, chip_ids=ids,
        wave_index=model.default_wave_index, patch_half_pix=half,
        post_affine_rms_dx_pix=rms(residual[..., 0]), post_affine_rms_dy_pix=rms(residual[..., 1]),
        post_affine_max_dxy_pix=float(np.linalg.norm(residual, axis=-1).max()),
        residual_jacobian_offdiag_rms=rms(off), residual_jacobian_offdiag_max=float(np.abs(off).max()),
        residual_shear_rms=rms(shear), residual_shear_max=float(shear.max()),
        chip_residual_dxy_rms_pix=rms(np.linalg.norm(chip_offsets, axis=-1)), provenance=provenance)


def nominal_distortion_perturbation(*, chip_id=1, rng=None, wave_index=1, n_grid=9,
                                    patch_half_pix=50., spec=None) -> dict:
    """Resample one measured stencil point, preserving position/Jacobian correlations."""
    if spec is None:
        spec = measure_nominal_distortion_residuals((chip_id,), n_grid=n_grid,
                                                    wave_index=wave_index, patch_half_pix=patch_half_pix)
    if spec.regime != "nominal_v2" or chip_id not in spec.chip_ids:
        raise ValueError("require a nominal_v2 spec covering chip_id")
    info = spec.provenance
    model = CSSTFieldDistortion(chip_id, model_path=info["model_path"], strict_bounds=True,
                                default_wave_index=spec.wave_index)
    if model._model_hash != info["model_sha256"] or model._chip_hash != info["chip_json_sha256"]:
        raise ValueError("distortion calibration differs from measured spec")
    rng = np.random.default_rng(rng)
    n = info["n_grid"]
    axes = np.linspace(*info["center_bounds_xy"][str(chip_id)], n, axis=1)
    center = axes[np.arange(2), rng.integers(n, size=2)]
    residual, jac, shear = _stamp_residuals(model, center[None], spec.patch_half_pix)
    k = rng.integers(shear.shape[1])
    dx, dy = residual[0, k]
    return dict(regime=spec.regime, dx_pix=float(dx), dy_pix=float(dy),
                j_residual=jac[0, k], gamma=float(shear[0, k]), spec=spec)


def stress_test_distortion_perturbation(*, gamma, dx_pix=0., dy_pix=0., shear_pa_deg=0.,
                                        label="tolerance_stress_test") -> dict:
    """Explicit tolerance shear, with spin-2 phase in the MSC g1,g2 convention."""
    gamma, dx, dy, pa = map(float, _finite([gamma, dx_pix, dy_pix, shear_pa_deg], "perturbation"))
    if gamma < 0:
        raise ValueError("gamma must be nonnegative")
    phase = math.radians(pa % 180)*2
    g1, g2 = gamma*math.cos(phase), gamma*math.sin(phase)
    return dict(regime="stress_test", label=label, dx_pix=dx, dy_pix=dy,
                j_residual=np.array([[-g1, -g2], [-g2, g1]]), gamma=gamma, shear_pa_deg=pa)
