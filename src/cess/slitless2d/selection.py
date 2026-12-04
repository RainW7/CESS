"""Conservative finite-kernel candidate selection for static slitless scenes.

This is a geometric research utility, not a CSST field solution. Coordinates
are detector (x,y) pixels, arrays are [y,x], and integer coordinates are pixel
centres. A *single*, centroid-frozen affine geometry, one intrinsic axis-aligned
Gaussian and one Gaussian PSF are supplied explicitly for the whole batch.
The selector retains a conservative rectangle enclosing every trace and every
``k_sigma`` rectangular Gaussian kernel; extra candidates are possible.
"""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from scipy.special import ndtr

from .models import LinearGeometry, Response
from .static import GaussianOptics, IntrinsicGaussian


@dataclass(frozen=True)
class TraceSelection:
    """Row-aligned states and the declared finite-kernel bounds.

    ``status`` is ``candidate``, ``outside``, ``no_trace`` or
    ``unprojectable``. ``outside`` means no intersection with the *enclosing*
    k-sigma rectangle; an infinite Gaussian still has nonzero tails. Assuming
    this exact normalized Gaussian source/PSF, the omitted fraction of each
    source's response-weighted signal is at most ``tail_fraction_bound``.
    This is not an upper bound on summed contamination electrons, which also
    depends on source brightness, unseen catalogue entries, and geometry.
    """
    status: np.ndarray
    trace_dx_bounds: tuple[float, float] | None
    trace_dy_bounds: tuple[float, float] | None
    wavelength_bounds_A: tuple[float, float] | None
    kernel_halfwidth_xy_pixel: tuple[float, float] | None
    k_sigma: float
    tail_fraction_bound: float

    @property
    def candidate(self):
        return self.status == 'candidate'


def _origin(value):
    a = np.asarray(value)
    if (a.shape != (2,) or a.dtype.kind not in 'iuf' or
            not np.isfinite(a).all() or np.any(a != np.floor(a))):
        raise ValueError('origin_xy must be two finite integer pixel centres')
    return a.astype(float)


def select_trace_candidates(source_xy, shape_yx, *, origin_xy, geometry,
                            response, intrinsic, optics, k_sigma=6.0):
    """Select sources whose truncated trace bounding box meets the canvas.

    ``source_xy`` is (N,2) on the *undispersed* detector reference grid. Rows
    with nonfinite coordinates are ``unprojectable``, never classified as
    safely outside. ``shape_yx`` and integer ``origin_xy`` define the output
    canvas. Trace support is the intersection of the explicit ``dx_range``
    and a conservative envelope of the nonzero piecewise-linear response.
    Endpoints are included conservatively even for the half-open dx range.
    All-zero response raises ValueError; a disjoint trace returns ``no_trace``
    for finite coordinates. This excludes no source whose declared finite
    kernel intersects the detector, but bounding-box intersections can be
    false positives. No WCS, catalogue coverage, quality or background is
    inferred; callers must account for missing/unprojectable/invalid rows.

    PSF sigma is maximized at both wavelength endpoints: ``GaussianOptics``
    uses a monotonic power law at positive wavelengths. This bound assumes
    the given static achromatic Gaussian source, PSF and affine trace; it is
    not valid for arbitrary galaxy profiles or spatially varying geometry.
    """
    if not isinstance(geometry, LinearGeometry) or not isinstance(response, Response):
        raise TypeError('geometry and response must use the declared 2-D model types')
    if not isinstance(intrinsic, IntrinsicGaussian) or not isinstance(optics, GaussianOptics):
        raise TypeError('intrinsic and optics must be the declared Gaussian model types')
    if (len(shape_yx) != 2 or any(isinstance(v, (bool, np.bool_)) or
                                  not isinstance(v, Integral) or v <= 0
                                  for v in shape_yx)):
        raise ValueError('shape_yx must contain two positive integers')
    origin = _origin(origin_xy)
    k = float(k_sigma)
    if not np.isfinite(k) or k <= 0:
        raise ValueError('k_sigma must be finite and positive')
    xy = np.asarray(source_xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError('source_xy must have shape (N,2)')
    finite = np.isfinite(xy).all(axis=1)
    anchor = geometry.provenance.get('source_xy_detector')
    if anchor is not None:
        a = np.asarray(anchor, dtype=float)
        if a.shape != (2,) or not np.isfinite(a).all() or np.any(xy[finite] != a):
            raise ValueError('field-anchored geometry cannot be reused for different source positions')
    status = np.full(len(xy), 'unprojectable', dtype='<U13')
    nonzero = np.flatnonzero(response.efficiency > 0)
    if not len(nonzero):
        raise ValueError('response has no positive efficiency')
    first, last = int(nonzero[0]), int(nonzero[-1])
    # Include adjacent zero knots: linearly interpolated response may be >0
    # everywhere on those adjacent intervals. Gaps remain conservatively kept.
    wave_lo = response.wave_A[max(first-1, 0)]
    wave_hi = response.wave_A[min(last+1, len(response.wave_A)-1)]
    dx_response = np.asarray(geometry.offsets([wave_lo, wave_hi])[0], dtype=float)
    dx_lo = max(float(dx_response.min()), float(geometry.dx_range[0]))
    dx_hi = min(float(dx_response.max()), float(geometry.dx_range[1]))
    bound = min(1., float(4*ndtr(-k)))
    if not dx_lo < dx_hi:
        status[finite] = 'no_trace'
        status.setflags(write=False)
        return TraceSelection(status, None, None, None, None, k, bound)
    wavelengths = np.sort(np.asarray(geometry.wavelength([dx_lo, dx_hi]), dtype=float))
    sx, sy = optics.sigma(wavelengths)
    halfx = k * float(np.hypot(intrinsic.sigma_x_pixel, np.max(sx)))
    halfy = k * float(np.hypot(intrinsic.sigma_y_pixel, np.max(sy)))
    dy = geometry.yoff + geometry.intercept + geometry.slope * (
        np.array([dx_lo, dx_hi]) - geometry.xoff)
    dy_lo, dy_hi = float(dy.min()), float(dy.max())
    ny, nx = shape_yx
    xmin, ymin = origin - .5
    xmax, ymax = origin + np.array([nx, ny]) - .5
    points = xy[finite]
    overlaps = ((points[:, 0] + dx_hi + halfx >= xmin) &
                (points[:, 0] + dx_lo - halfx <= xmax) &
                (points[:, 1] + dy_hi + halfy >= ymin) &
                (points[:, 1] + dy_lo - halfy <= ymax))
    status[finite] = np.where(overlaps, 'candidate', 'outside')
    status.setflags(write=False)
    return TraceSelection(status, (dx_lo, dx_hi), (dy_lo, dy_hi),
                          tuple(float(w) for w in wavelengths),
                          (halfx, halfy), k, bound)
