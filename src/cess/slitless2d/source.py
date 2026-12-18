"""Explicit galaxy components and source-plane spectral rendering.

This conditional research model does not select CSST calibrations. Wavelengths
are observed Angstrom, fnu is microJy, lengths are detector pixels, velocities
are km/s, area is cm^2 and time is seconds. Photon packets are Doppler shifted
before response, order geometry and the pixel-integrated optical PSF.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.signal import fftconvolve
from scipy.special import gammainc, gammaincinv, gammaln, ndtr, roots_jacobi

from .models import Response, Spectrum, photon_packets
from .distortion import PolynomialGeometry

C_KMS = 299792.458
HC_ERG_A = 1.9864458571489286e-8


@dataclass(frozen=True)
class Sersic:
    """Intrinsic projected profile; Re is the semi-major half-light radius.

    PA is counterclockwise from detector +x. Axis ratio is a morphology
    parameter, independent of the explicitly supplied kinematic inclination.
    Total flux is normalized to the infinite Sersic, before finite truncation.
    """
    re_pixel: float
    n: float = 1.0
    axis_ratio: float = 1.0
    pa_deg: float = 0.0

    def __post_init__(self):
        if (not np.isfinite(list(asdict(self).values())).all() or
                self.re_pixel <= 0 or not 0.2 <= self.n <= 8 or
                not 0 < self.axis_ratio <= 1):
            raise ValueError('Sersic requires Re>0, 0.2<=n<=8, 0<q<=1 and finite PA')


ROTATION_PROFILES = ('arctan', 'tanh', 'exponential', 'isothermal')


@dataclass(frozen=True)
class Rotation:
    """Axisymmetric disk rotation curve; Rt is independent of the light-profile Re.

    Supported profiles:
      - ``arctan`` (default): V(R) = (2/pi) * Vmax * arctan(R / Rt)
      - ``tanh``:             V(R) = Vmax * tanh(R / Rt)
      - ``exponential``:      V(R) = Vmax * (1 - exp(-R / Rt))
      - ``isothermal``:       V(R) = Vmax * R / sqrt(R^2 + Rt^2)

    The disk radius is defined by deprojecting the component's elliptical
    coordinates. v_los = V(R) * sin(i) * cos(phi) + v_systemic.
    q need not equal cos(i): a mismatch is an explicit phenomenological model.
    Vmax is signed; positive v_los is receding. No relativistic beaming.
    """
    vmax_km_s: float
    rt_pixel: float
    inclination_deg: float
    systemic_velocity_km_s: float = 0.0
    profile: str = 'arctan'

    def __post_init__(self):
        numeric = [self.vmax_km_s, self.rt_pixel, self.inclination_deg, self.systemic_velocity_km_s]
        if (not np.isfinite(numeric).all() or self.rt_pixel <= 0
                or not 0 <= self.inclination_deg <= 90 or
                abs(self.vmax_km_s) + abs(self.systemic_velocity_km_s) >= .1*C_KMS):
            raise ValueError('Invalid nonrelativistic rotation parameters')
        if self.profile not in ROTATION_PROFILES:
            raise ValueError(f'Unknown rotation profile {self.profile!r}; expected one of {ROTATION_PROFILES}')

    def circular_velocity(self, radius_pixel):
        radius = np.asarray(radius_pixel, float)
        if np.any(~np.isfinite(radius)) or np.any(radius < 0):
            raise ValueError('radius must be finite and nonnegative')
        x = radius / self.rt_pixel
        if self.profile == 'arctan':
            return (2.0 / np.pi) * self.vmax_km_s * np.arctan(x)
        if self.profile == 'tanh':
            return self.vmax_km_s * np.tanh(x)
        if self.profile == 'exponential':
            return self.vmax_km_s * (1.0 - np.exp(-x))
        return self.vmax_km_s * x / np.sqrt(1.0 + x * x)


def validate_morphology_kinematics_consistency(morphology, rotation, *, allow_decoupled=False):
    """Require explicit consent for appreciable projected rotation of a round source."""
    if rotation is not None and not allow_decoupled and morphology.axis_ratio >= .999:
        projected = rotation.vmax_km_s * math.sin(math.radians(rotation.inclination_deg))
        if abs(projected) > 10.:
            raise ValueError('Round morphology with projected rotation >10 km/s requires allow_decoupled=True')


@dataclass(frozen=True)
class EmissionLine:
    """Unbroadened line with observed systemic wavelength and integrated flux.

    Flux is erg/s/cm^2 at the telescope, integrated over the full infinite
    source. Set sigma_v_km_s on Component for intrinsic Gaussian broadening.
    Cosmological redshift/distance factors must already be included by caller.
    """
    wavelength_A: float
    flux_erg_cm2_s: float

    def __post_init__(self):
        if (not np.isfinite([self.wavelength_A, self.flux_erg_cm2_s]).all() or
                self.wavelength_A <= 0 or self.flux_erg_cm2_s < 0):
            raise ValueError('Line wavelength must be positive and flux nonnegative')


@dataclass(frozen=True)
class Component:
    morphology: Sersic
    spectrum: Spectrum | EmissionLine
    rotation: Rotation | None = None
    sigma_v_km_s: float = 0.0
    name: str = 'source'

    def __post_init__(self):
        if not isinstance(self.morphology, Sersic) or not isinstance(self.spectrum, (Spectrum, EmissionLine)):
            raise TypeError('Component needs Sersic morphology and Spectrum or EmissionLine')
        if self.rotation is not None and not isinstance(self.rotation, Rotation):
            raise TypeError('rotation must be Rotation or None')
        if not np.isfinite(self.sigma_v_km_s) or not 0 <= self.sigma_v_km_s < .1*C_KMS:
            raise ValueError('sigma_v_km_s must be finite in [0,0.1c)')
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('component name must be nonempty')


@dataclass(frozen=True)
class Sampling:
    """Finite quadrature; every scientific use requires a refinement check."""
    radial_order: int = 48
    azimuthal_order: int = 128
    cutoff_re: float = 8.0
    max_wave_step_A: float = 10.0
    wavelength_order: int = 2
    line_order: int = 7
    psf_tail_sigma: float = 6.0
    packet_block: int = 2048
    adaptive_spatial: bool = False

    def __post_init__(self):
        if not isinstance(self.adaptive_spatial, (bool, np.bool_)):
            raise ValueError('adaptive_spatial must be boolean')
        for name, minimum in [('radial_order', 2), ('azimuthal_order', 4),
                              ('line_order', 2), ('packet_block', 1)]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if self.azimuthal_order % 2 or self.wavelength_order not in (2, 4, 8):
            raise ValueError('azimuthal_order must be even; wavelength_order must be 2,4,8')
        if (not np.isfinite([self.cutoff_re, self.max_wave_step_A, self.psf_tail_sigma]).all()
                or min(self.cutoff_re, self.max_wave_step_A) <= 0 or not 4 <= self.psf_tail_sigma <= 10):
            raise ValueError('Positive spatial/spectral limits and 4<=PSF tail sigma<=10 required')


def _radial_quadrature(n, re, cutoff_re, order):
    b = gammaincinv(2*n, .5)
    tmax = b*cutoff_re**(1/n)
    if n < .5:
        # At n=.2 and cutoff=8, tmax exceeds 4700. Integrate in r/Re
        # instead to resolve the luminous core and avoid a singular t weight.
        limit = min(cutoff_re, (gammaincinv(2*n, 1.-1e-14)/b)**n)
        nodes, weights = np.polynomial.legendre.leggauss(max(32, order))
        u = .5 * limit * (nodes + 1.)
        radial = weights * (.5 * limit) * u * np.exp(
            2*n*np.log(b) - gammaln(2*n) - np.log(n) - b*u**(1/n))
        enclosed = float(gammainc(2*n, tmax))
        radial *= enclosed / radial.sum()
        return re*u, radial, enclosed
    nodes, weights = roots_jacobi(order, 0.0, 2*n - 1.0)
    t = 0.5 * tmax * (nodes + 1.0)
    log_pref = 2*n * np.log(0.5 * tmax) - gammaln(2*n)
    radial = np.exp(np.log(weights) + log_pref - t)
    enclosed = float(gammainc(2*n, tmax))
    if not np.isfinite(radial).all() or abs(radial.sum()-enclosed) > 1e-7:
        raise ValueError('Sersic mass quadrature failed; increase radial_order')
    return re*(t/b)**n, radial, enclosed


@lru_cache(maxsize=64)
def adaptive_spatial_samples(morphology, sampling, *, psf_sigma_pixel=1.0,
                             max_radius_pixel=None, ds_factor=1.35):
    """Sample Sérsic rings in detector pixels at PSF-dependent azimuthal spacing.

    Returns (dx, dy, weight, intrinsic radius, cos(phi), analytic enclosed mass).
    Optional maximum radius coarsens distant rings and drops those beyond 1.7
    times that radius. The surviving rings retain their original mass.
    """
    if not np.isfinite([psf_sigma_pixel, ds_factor]).all() or min(psf_sigma_pixel, ds_factor) < 0:
        raise ValueError('PSF width and spacing factor must be finite and nonnegative')
    re = morphology.re_pixel
    order = max(sampling.radial_order, min(80, math.ceil(.55 * sampling.cutoff_re * re)))
    rings, mass, enclosed = _radial_quadrature(morphology.n, re, sampling.cutoff_re, order)
    ds = max(1., ds_factor * psf_sigma_pixel)
    counts = np.maximum(min(sampling.azimuthal_order, 24),
                        np.minimum(220, 2*np.ceil(np.pi*rings/ds))).astype(int)
    if max_radius_pixel is not None:
        if not np.isfinite(max_radius_pixel) or max_radius_pixel <= 0:
            raise ValueError('max_radius_pixel must be finite and positive')
        keep = rings <= 1.7 * max_radius_pixel
        counts = np.where(rings > 1.2 * max_radius_pixel, 16, counts)[keep]
        rings, mass = rings[keep], mass[keep]
    start = np.repeat(np.cumsum(counts) - counts, counts)
    phi = (np.arange(len(start)) - start + .5) * (2*np.pi / np.repeat(counts, counts))
    radius = np.repeat(rings, counts)
    cp = np.cos(phi)
    u, v = radius * cp, morphology.axis_ratio * radius * np.sin(phi)
    pa = np.deg2rad(morphology.pa_deg)
    arrays = (u*np.cos(pa)-v*np.sin(pa), u*np.sin(pa)+v*np.cos(pa),
              np.repeat(mass/counts, counts), radius, cp)
    for array in arrays:
        array.setflags(write=False)
    return (*arrays, enclosed)


@lru_cache(maxsize=64)
def spatial_samples(morphology, sampling):
    """Polar Gamma quadrature, retaining analytic infinite-profile tail loss.

    Mass closure is necessary but is NOT an image-convergence certificate.
    Returns immutable dx,dy,weight,radius,cos(phi) arrays and enclosed fraction.
    """
    n, re, q, pa = (morphology.n, morphology.re_pixel,
                     morphology.axis_ratio, np.deg2rad(morphology.pa_deg))
    ring_radius, radial, enclosed = _radial_quadrature(n, re, sampling.cutoff_re, sampling.radial_order)
    phi = (np.arange(sampling.azimuthal_order)+.5)*2*np.pi/sampling.azimuthal_order
    radius = np.repeat(ring_radius, len(phi))
    angle = np.tile(phi, len(radial))
    u, v = radius*np.cos(angle), radius*np.sin(angle)
    arrays = (u*np.cos(pa)-q*v*np.sin(pa), u*np.sin(pa)+q*v*np.cos(pa),
              np.repeat(radial/len(phi), len(phi)), radius, np.cos(angle))
    for array in arrays:
        array.setflags(write=False)
    return (*arrays, enclosed)


def _velocity(component, radius, cosphi):
    rot = component.rotation
    if rot is None:
        return np.zeros_like(radius)
    return (rot.circular_velocity(radius)*np.sin(np.deg2rad(rot.inclination_deg))*cosphi
            + rot.systemic_velocity_km_s)


def _shape_origin(shape, origin):
    from .scene import _pair
    return _pair(shape, 'shape', positive=True), _pair(origin, 'origin_xy')


def _probability(pixel, center, sigma):
    lo, hi = (pixel-.5-center)/sigma, (pixel+.5-center)/sigma
    return np.where(lo >= 0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))


def _deposit(image, origin, x, y, amount, wave, optics, sampling):
    """Sparse exact rectangular Gaussian integrals; no CIC or extra blur."""
    ny, nx = image.shape
    ox, oy = origin
    for first in range(0, len(amount), sampling.packet_block):
        sl = slice(first, first+sampling.packet_block)
        cx, cy, a, w = x[sl], y[sl], amount[sl], wave[sl]
        sx, sy = [np.broadcast_to(np.asarray(v, float), w.shape) for v in optics.sigma(w)]
        if (not np.isfinite(np.r_[sx, sy]).all() or np.any(sx <= 0) or np.any(sy <= 0)):
            raise ValueError('PSF sigma must be positive and finite at every wavelength')
        fx = int(np.ceil(sampling.psf_tail_sigma*sx.max()+.5))
        fy = int(np.ceil(sampling.psf_tail_sigma*sy.max()+.5))
        near = (cx >= ox-fx-1) & (cx <= ox+nx+fx) & (cy >= oy-fy-1) & (cy <= oy+ny+fy)
        cx, cy, a, sx, sy = [v[near] for v in (cx, cy, a, sx, sy)]
        if not len(a):
            continue
        xx = np.rint(cx).astype(np.int64)[:, None]+np.arange(-fx, fx+1)
        yy = np.rint(cy).astype(np.int64)[:, None]+np.arange(-fy, fy+1)
        px = _probability(xx, cx[:, None], sx[:, None])
        py = _probability(yy, cy[:, None], sy[:, None])
        good = ((yy[:, :, None] >= oy) & (yy[:, :, None] < oy+ny) &
                (xx[:, None, :] >= ox) & (xx[:, None, :] < ox+nx))
        idx = (yy[:, :, None]-oy)*nx+xx[:, None, :]-ox
        values = a[:, None, None]*py[:, :, None]*px[:, None, :]
        image += np.bincount(idx[good], weights=values[good], minlength=ny*nx).reshape(ny, nx)


def _psf_sampling_width(optics, wave, source_xy, order):
    if getattr(optics, 'is_non_gaussian', False):
        kernel = optics.kernel_2d(wave, source_xy=source_xy, order=order, oversamp=2)
        return min(kernel.effective_sigma_pix())
    return float(min(optics.sigma(wave)))


def _adaptive_psf_samples(morphology, sampling, width, non_gaussian):
    # Diffraction wings inflate the RMS even when a compact core resolves
    # adjacent rings. Refine the radial and angular sampling for such kernels.
    if non_gaussian:
        order = min(100, math.ceil(sampling.cutoff_re*morphology.re_pixel / 1.5))
        sampling = replace(sampling, radial_order=max(order, sampling.radial_order))
    return adaptive_spatial_samples(morphology, sampling, psf_sigma_pixel=width,
                                    ds_factor=.8 if non_gaussian else 1.35)


def _kernel_bins(spectrum, response, optics):
    """Observed wavelength boundaries and representative kernel wavelengths (Å)."""
    if isinstance(spectrum, EmissionLine):
        return np.empty(0), [spectrum.wavelength_A]
    lo, hi = response.wave_A[[0, -1]]
    # Native PCA solutions are piecewise constant with explicit sub-band boundaries.
    edges = getattr(optics, 'w_edges', None)
    if edges is None:
        nominal = getattr(optics, 'band_range_A', (lo, hi))
        low, high = max(lo, nominal[0]), min(hi, nominal[1])
        if low < high:
            lo, hi = low, high
        edges = np.linspace(lo, hi, 5)[1:-1]
    edges = np.asarray(edges)
    cuts = edges[(lo < edges) & (edges < hi)]
    bounds = np.r_[lo, cuts, hi]
    return cuts, .5 * (bounds[1:] + bounds[:-1])


def _detector_kernel(image, oversamp):
    """Convert unit subcell mass to pixel response, normalized at each grid phase."""
    # A sampled input ePSF can have unequal phase sums. Each phase represents
    # a complete set of detector pixels for a point source at that grid offset.
    kernel = image.copy()
    for y in range(oversamp):
        for x in range(oversamp):
            phase = kernel[y::oversamp, x::oversamp]
            total = phase.sum()
            if total <= 0:
                raise ValueError('pixel-convolved PSF has an empty detector sampling phase')
            phase /= total
    return kernel


def _deposit_bilinear(canvas, x, y, amount, *, interior=False):
    """Scatter packets in subgrid coordinates, retaining each in-bounds corner.

    interior=True requires all four stencil corners to be on the canvas.
    """
    ny, nx = canvas.shape
    x, y, amount = x.ravel(), y.ravel(), amount.ravel()
    if interior:
        ix, iy = x.astype(np.intp), y.astype(np.intp)
    else:
        ix, iy = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    fx, fy = x-ix, y-iy
    base = iy*nx + ix
    for j, wy in enumerate((1-fy, fy)):
        row = base + j*nx
        row_amount = amount * wy
        for i, wx in enumerate((1-fx, fx)):
            idx = row + i
            weight = row_amount * wx
            if not interior:
                ok = (ix+i >= 0) & (ix+i < nx) & (iy+j >= 0) & (iy+j < ny)
                idx, weight = idx[ok], weight[ok]
            if canvas.size < 16 * len(idx):
                canvas += np.bincount(idx, weights=weight, minlength=canvas.size).reshape(canvas.shape)
            else:
                np.add.at(canvas.ravel(), idx, weight)


class _KernelCanvas:
    """Intrinsic packet grid padded by the exact ePSF support around a cutout."""

    def __init__(self, shape, origin_xy, kernel, oversamp=2):
        self.kernel = kernel
        self.oversamp = oversamp
        ky, kx = kernel.shape
        self.x0 = origin_xy[0] * oversamp - kx//2
        self.y0 = origin_xy[1] * oversamp - ky//2
        self.grid = np.zeros(((shape[0]-1)*oversamp + ky, (shape[1]-1)*oversamp + kx))

    def deposit(self, x, y, amount):
        _deposit_bilinear(self.grid, x*self.oversamp-self.x0, y*self.oversamp-self.y0, amount)

    def detector_image(self):
        # The valid part starts at the first detector center, including light
        # entering the cutout from packets deposited in its exterior halo.
        conv = fftconvolve(self.grid, self.kernel, mode='valid')
        return np.maximum(conv[::self.oversamp, ::self.oversamp], 0.)


def render_component(component, response, optics, geometry, *, source_xy,
                     shape, origin_xy=(0, 0), area_cm2, total_time_s,
                     sampling=Sampling(), field_distortion=None, order_num: int = 1):
    """Render expected electrons with a finite-domain loss budget."""
    return _render_component(component, response, optics, geometry,
                             source_xy=source_xy, shape=shape, origin_xy=origin_xy,
                             area_cm2=area_cm2, total_time_s=total_time_s, sampling=sampling,
                             field_distortion=field_distortion, order_num=order_num)


def _render_component(component, response, optics, geometry, *, source_xy,
                     shape, origin_xy=(0, 0), area_cm2, total_time_s,
                     sampling=Sampling(), field_distortion=None, order_num=1, sample_mask=None):
    """Return expected electrons and a complete finite-domain loss budget.

    For a tabulated Spectrum the input must cover the response expanded by
    all Doppler/Gaussian quadrature nodes. No spectral extrapolation is used.
    Tabulated intrinsic/template LSF is preserved; sigma_v is an explicitly
    ADDED source-plane Gaussian width. No new instrumental LSF is applied.
    Gaussian tail outside Hermite nodes is not an exact coverage estimate;
    refine line_order and examine band edges before inference.
    """
    shape, origin = _shape_origin(shape, origin_xy)
    source = np.asarray(source_xy, float)
    if source.shape != (2,) or not np.isfinite(source).all():
        raise ValueError('source_xy must be a finite (x,y) pair')
    if not np.isfinite([area_cm2, total_time_s]).all() or min(area_cm2, total_time_s) <= 0:
        raise ValueError('area_cm2 and total_time_s must be positive and finite')
    anchor = geometry.provenance.get('source_xy_detector')
    if anchor is not None and not np.array_equal(source, anchor):
        raise ValueError('Frozen geometry anchor does not match source_xy')
    non_gaussian = getattr(optics, 'is_non_gaussian', False)
    if sampling.adaptive_spatial and sample_mask is None:
        w_ref = (component.spectrum.wavelength_A if isinstance(component.spectrum, EmissionLine)
                 else .5 * (response.wave_A[0] + response.wave_A[-1]))
        width = _psf_sampling_width(optics, w_ref, source_xy, order_num)
        samples = _adaptive_psf_samples(component.morphology, sampling, width, non_gaussian)
    else:
        samples = spatial_samples(component.morphology, sampling)
    dx, dy, sw, radius, cosphi, enclosed = samples
    full_weight = sw.sum()
    if sample_mask is not None:
        mask = np.asarray(sample_mask, bool)
        if mask.shape != dx.shape:
            raise ValueError('sample_mask must match spatial_samples length')
        dx, dy, sw, radius, cosphi = (v[mask] for v in samples[:5])
        if not len(sw):
            return np.zeros(shape), dict(component=component.name, captured_e=0.,
                                         selected_fraction=0., split_seam_subset=True,
                                         closure_error_photon_e_equivalent=0.)
    if field_distortion is not None:
        dx, dy = field_distortion.warp_local_offsets(dx, dy, anchor_xy_local=source_xy)
    canvases = {}
    if non_gaussian:
        cuts, centers = _kernel_bins(component.spectrum, response, optics)
    velocity = _velocity(component, radius, cosphi)
    if component.sigma_v_km_s:
        ghx, ghw = hermgauss(sampling.line_order)
        ghx, ghw = ghx*np.sqrt(2), ghw/np.sqrt(np.pi)
    else:
        ghx, ghw = np.array([0.]), np.array([1.])
    doppler = (1+velocity[:, None]/C_KMS)*(1+ghx[None, :]*component.sigma_v_km_s/C_KMS)
    if np.any(doppler <= 0) or not np.isfinite(doppler).all():
        raise ValueError('Nonpositive/nonfinite Doppler factor')
    if isinstance(component.spectrum, EmissionLine):
        wave = np.array([component.spectrum.wavelength_A])
        rate = np.array([component.spectrum.flux_erg_cm2_s*wave[0]/HC_ERG_A])
        spectrum_provenance = {'kind': 'analytic emission line', **asdict(component.spectrum)}
    else:
        lo, hi = response.wave_A[0]/doppler.max(), response.wave_A[-1]/doppler.min()
        extra_knots = ()
        if non_gaussian and component.rotation is None and component.sigma_v_km_s == 0:
            limits = np.asarray(geometry.dx_range)
            extra_knots = np.r_[response.wave_A, geometry.wavelength(limits[np.isfinite(limits)]), cuts]
        wave, rate = photon_packets(component.spectrum, Response([lo, hi], [1., 1.]),
                                    max_step_A=sampling.max_wave_step_A,
                                    quadrature_order=sampling.wavelength_order, additional_knots_A=extra_knots)
        spectrum_provenance = {'kind': 'tabulated fnu microJy',
                               'integrated_input_interval_A': [float(lo), float(hi)],
                               'provenance': component.spectrum.provenance}
    factor = area_cm2*total_time_s
    input_photons = float(rate.sum()*factor)
    image = np.zeros(shape, float)
    lost_spectral = lost_response = lost_geometry = post_response = 0.
    # Stream source rows so large SEDs never allocate a full source x lambda cube.
    source_block = max(1, sampling.packet_block//max(1, len(wave)))
    for first in range(0, len(sw), source_block):
        sl = slice(first, first+source_block)
        for j, gw in enumerate(ghw):
            local_wave = (doppler[sl, j, None]*wave[None, :]).ravel()
            photons = (sw[sl, None]*rate[None, :]*factor*gw).ravel()
            sx = np.repeat(source[0]+dx[sl], len(wave))
            sy = np.repeat(source[1]+dy[sl], len(wave))
            inside = (local_wave >= response.wave_A[0]) & (local_wave <= response.wave_A[-1])
            lost_spectral += float(photons[~inside].sum())
            w, a, sx, sy = [v[inside] for v in (local_wave, photons, sx, sy)]
            if not len(w):
                continue
            transmission = np.interp(w, response.wave_A, response.efficiency)
            lost_response += float(np.sum(a*(1-transmission)))
            a = a*transmission
            post_response += float(a.sum())
            tx, ty, valid = geometry.offsets(w)
            lost_geometry += float(a[~valid].sum())
            useful = valid & (a > 0)
            x, y, amount, wl = (v[useful] for v in (sx+tx, sy+ty, a, w))
            if non_gaussian:
                bins = np.searchsorted(cuts, wl, side='right')
                for k in np.unique(bins):
                    if k not in canvases:
                        psf = optics.kernel_2d(centers[k], source_xy=source_xy, order=order_num, oversamp=2)
                        kernel = _detector_kernel(psf.with_pixel_response().image, 2)
                        canvases[k] = _KernelCanvas(shape, origin, kernel)
                    sel = bins == k
                    canvases[k].deposit(x[sel], y[sel], amount[sel])
            else:
                _deposit(image, origin, x, y, amount, wl, optics, sampling)
    for canvas in canvases.values():
        image += canvas.detector_image()
    captured = float(image.sum())
    detector_loss = post_response-lost_geometry-captured
    tail = input_photons*(1-enclosed)
    quadrature_delta = input_photons*(enclosed-full_weight)
    unselected = input_photons*(full_weight - sw.sum())
    closure = (input_photons-tail-quadrature_delta-lost_spectral-lost_response
               -lost_geometry-detector_loss-captured-unselected)
    raw_closure = closure
    if non_gaussian and abs(closure) <= 1e-12 * input_photons:
        closure = 0.0
    budget = {
        'status': 'conditional source-plane model; not calibrated CSST performance',
        'component': component.name, 'units': 'electron',
        'source_xy': source.tolist(), 'origin_xy': list(origin), 'shape_yx': list(shape),
        'area_cm2': float(area_cm2), 'total_time_s': float(total_time_s),
        'morphology': asdict(component.morphology),
        'rotation': None if component.rotation is None else asdict(component.rotation),
        'sigma_v_km_s': component.sigma_v_km_s, 'spectrum': spectrum_provenance,
        'sampling': asdict(sampling), 'analytic_enclosed_fraction': enclosed,
        'spatial_quadrature_weight_sum': float(sw.sum()),
        'input_photons_in_integrated_domain': input_photons,
        'spatial_tail_photons': float(tail), 'spatial_quadrature_delta_photons': float(quadrature_delta),
        'spectral_coverage_loss_photons': lost_spectral,
        'response_loss_photon_equivalent': lost_response, 'post_response_e': post_response,
        'geometry_loss_e': lost_geometry, 'detector_and_psf_tail_loss_e': detector_loss,
        'captured_e': captured, 'closure_error_photon_e_equivalent': float(closure),
        'response': {'wave_A': response.wave_A.tolist(), 'efficiency': response.efficiency.tolist(),
                     'provenance': response.provenance},
        'geometry': asdict(geometry),
        'optics': optics.provenance(),
        'limitations': ['finite quadrature must be refined for each application',
                       'geometry frozen at source centroid',
                       'photon-conserving nonrelativistic shift; no relativistic beaming',
                       'tabulated template LSF preserved; no automatic deconvolution or instrumental LSF',
                       'PSF footprint tail and detector truncation combined; no flux renormalization',
                       'q and inclination independent explicit assumptions'],
    }
    if non_gaussian:
        budget['closure_roundoff_photon_e_equivalent'] = float(raw_closure)
        budget['psf_wavelengths_A'] = [float(centers[k]) for k in sorted(canvases)]
        budget['psf_order'] = int(order_num)
    if sample_mask is not None:
        budget.update(selected_fraction=float(sw.sum()), split_seam_subset=True,
                      unselected_photons=float(unselected))
    if field_distortion is not None:
        budget['field_distortion'] = field_distortion.provenance()
    return image, budget


def _sersic_cartesian_stamp(morph, sampling, oversamp, source_xy, field_distortion):
    """Subcell masses on the local detector tangent plane, centered at the source."""
    pa = np.deg2rad(morph.pa_deg)
    c, s = np.cos(pa), np.sin(pa)
    axes = np.array([[c, -s*morph.axis_ratio], [s, c*morph.axis_ratio]])
    if field_distortion is not None:
        axes = field_distortion.jacobian_and_shear(*source_xy)['jacobian'] @ axes
    inverse = np.linalg.inv(axes)
    re, n = morph.re_pixel, morph.n
    b = gammaincinv(2*n, .5)
    rcut = re*sampling.cutoff_re
    hx, hy = np.ceil(oversamp*rcut*np.linalg.norm(axes, axis=1)).astype(int)
    x = np.arange(-hx, hx+1) / oversamp
    y = np.arange(-hy, hy+1) / oversamp

    def radius(x, y):
        return np.hypot(inverse[0, 0]*x + inverse[0, 1]*y,
                        inverse[1, 0]*x + inverse[1, 1]*y)

    def brightness(r):
        return np.where(r <= rcut, np.exp(-b*(r/re)**(1/n)), 0.)

    stamp = brightness(radius(x[None, :], y[:, None]))
    rx, ry = min(hx, int(2.5*oversamp)), min(hy, int(2.5*oversamp))
    core = np.s_[hy-ry:hy+ry+1, hx-rx:hx+rx+1]
    off = (np.arange(9)-4) / (9*oversamp)
    ox, oy = np.meshgrid(off, off)
    cr = radius(x[hx-rx:hx+rx+1][None, :, None] + ox.ravel(),
                y[hy-ry:hy+ry+1][:, None, None] + oy.ravel())
    values = brightness(cr)
    # The subcell containing the cusp needs its area average even at high n.
    # Integrate in four triangles from the origin to the sides of that subcell.
    t, w = np.polynomial.legendre.leggauss(16)
    half = .5/(9*oversamp)
    edge_r = np.r_[radius(half, half*t), radius(half*t, half)]
    arg = b*(np.minimum(edge_r, rcut)/re)**(1/n)
    integral = n*np.exp(gammaln(2*n)-2*n*np.log(b))*(re/edge_r)**2*gammainc(2*n, arg)
    values[ry, rx, 40] = .5 * np.dot(np.tile(w, 2), integral)
    stamp[core] = values.mean(axis=-1)
    enclosed = gammainc(2*n, b*sampling.cutoff_re**(1/n))
    stamp *= enclosed / stamp.sum()
    return stamp, x


def _accumulate_decimated(out, conv, x0, y0, oversamp):
    """Add convolved subgrid samples at integer detector centers in this cutout.

    x0 and y0 locate conv[0,0] in subpixels relative to out[0,0].
    """
    x = max(0, -(-x0 // oversamp))
    y = max(0, -(-y0 // oversamp))
    i, j = x*oversamp-x0, y*oversamp-y0
    view = out[y:, x:]
    part = conv[j:j+oversamp*view.shape[0]:oversamp, i:i+oversamp*view.shape[1]:oversamp]
    view[:part.shape[0], :part.shape[1]] += np.maximum(0., part)


def render_static_separable_fft(component, response, optics, geometry, *, source_xy,
                                shape, origin_xy=(0, 0), area_cm2, total_time_s,
                                sampling=Sampling(), split_x=None, split_side=None,
                                oversamp=2, field_distortion=None, order_num=1) -> np.ndarray:
    """Convolve a static Sérsic continuum with its dispersed point-source trace.

    Coordinates and optional grating divider are in detector pixels. The result
    contains electrons per detector pixel for the supplied area and exposure.
    Each chromatic kernel is evaluated at the midpoint of its observed sub-band.
    """
    if (not isinstance(component.spectrum, Spectrum) or component.rotation is not None
            or component.sigma_v_km_s != 0):
        raise ValueError('separable rendering requires a static continuum Spectrum')
    if isinstance(oversamp, bool) or not isinstance(oversamp, (int, np.integer)) or oversamp < 1:
        raise ValueError('oversamp must be a positive integer')
    if ((split_x is None) != (split_side is None) or split_side not in (None, 'left', 'right')
            or (split_x is not None and not np.isfinite(split_x))):
        raise ValueError('supply a finite split_x with split_side left or right')
    shape, origin = _shape_origin(shape, origin_xy)
    source = np.asarray(source_xy, float)
    if source.shape != (2,) or not np.isfinite(source).all():
        raise ValueError('source_xy must be a finite (x,y) pair')
    if not np.isfinite([area_cm2, total_time_s]).all() or min(area_cm2, total_time_s) <= 0:
        raise ValueError('area_cm2 and total_time_s must be positive and finite')
    out = np.zeros(shape)
    limits = np.asarray(geometry.dx_range)
    knots = geometry.wavelength(limits[np.isfinite(limits)])
    non_gaussian = getattr(optics, 'is_non_gaussian', False)
    if non_gaussian:
        cuts, centers = _kernel_bins(component.spectrum, response, optics)
        knots = np.r_[knots, cuts]
    w, ph = photon_packets(component.spectrum, response, max_step_A=sampling.max_wave_step_A,
                           quadrature_order=sampling.wavelength_order, additional_knots_A=knots)
    tx, ty, ok = geometry.offsets(w)
    ok &= ph > 0
    if not ok.any():
        return out
    w, e = w[ok], ph[ok] * area_cm2 * total_time_s
    tx = tx[ok] + (source[0]-origin[0])
    ty = ty[ok] + (source[1]-origin[1])
    g, x = _sersic_cartesian_stamp(component.morphology, sampling, oversamp, source_xy, field_distortion)
    if split_side is not None:
        left = x + source[0] < split_x
        g[:, ~left if split_side == 'left' else left] = 0.

    if non_gaussian:
        bins = np.searchsorted(cuts, w, side='right')
        traces = []
        for k in np.unique(bins):
            sel = bins == k
            x, y = oversamp*tx[sel], oversamp*ty[sel]
            x0, y0 = math.floor(x.min()), math.floor(y.min())
            trace = np.zeros((math.ceil(y.max())-y0+1, math.ceil(x.max())-x0+1))
            _deposit_bilinear(trace, x-x0, y-y0, e[sel])
            psf = optics.kernel_2d(centers[k], source_xy=source_xy, order=order_num, oversamp=oversamp)
            kernel = _detector_kernel(psf.with_pixel_response().image, oversamp)
            traces.append((x0-kernel.shape[1]//2, y0-kernel.shape[0]//2,
                           fftconvolve(trace, kernel)))
        # Morphology is achromatic for this separable renderer. Accumulate the
        # chromatic point-source traces on their common subpixel grid before
        # applying the same (possibly seam-clipped) galaxy kernel once.
        left = min(x for x, _, _ in traces)
        bottom = min(y for _, y, _ in traces)
        right = max(x+part.shape[1] for x, _, part in traces)
        top = max(y+part.shape[0] for _, y, part in traces)
        trace = np.zeros((top-bottom, right-left))
        for x, y, part in traces:
            i, j = x-left, y-bottom
            trace[j:j+part.shape[0], i:i+part.shape[1]] += part
        conv = fftconvolve(trace, g)
        _accumulate_decimated(out, conv, left-g.shape[1]//2, bottom-g.shape[0]//2, oversamp)
    else:
        sx, sy = (np.broadcast_to(v, w.shape) for v in optics.sigma(w))
        px = math.ceil(sampling.psf_tail_sigma*sx.max()+1)
        py = math.ceil(sampling.psf_tail_sigma*sy.max()+1)
        x0, y0 = math.floor(tx.min())-px, math.floor(ty.min())-py
        x = np.arange((math.ceil(tx.max())+px-x0)*oversamp+1)/oversamp + x0
        y = np.arange((math.ceil(ty.max())+py-y0)*oversamp+1)/oversamp + y0
        trace = np.zeros((len(y), len(x)))
        block = max(1, 2_000_000 // max(len(x), len(y)))
        for first in range(0, len(w), block):
            sl = slice(first, first+block)
            wx = _probability(x, tx[sl, None], sx[sl, None])
            wy = _probability(y, ty[sl, None], sy[sl, None])
            trace += (wy * e[sl, None]).T @ wx
        _accumulate_decimated(out, fftconvolve(trace, g), x0*oversamp-g.shape[1]//2,
                              y0*oversamp-g.shape[0]//2, oversamp)
    return out


def component_bounds(component, response, optics, geometry, source_xy, sampling=Sampling(), *,
                     field_distortion=None, order_num: int = 1):
    """Conservative box for the finite source/response and finite PSF footprint.

    Useful for including off-detector sources. Omitted infinite Sersic/PSF tails
    remain explicit approximations, not a proof of catalogue completeness.
    """
    extent = component.morphology.re_pixel*sampling.cutoff_re
    if field_distortion is not None:
        jac = field_distortion.jacobian_and_shear(*source_xy)['jacobian']
        extent *= np.linalg.norm(jac, ord=2)
    sx, sy = source_xy
    wave = response.wave_A
    tx, ty, _ = geometry.offsets(wave)
    if isinstance(geometry, PolynomialGeometry):
        # An interior extremum of a curved trace can fall between tabulated
        # response knots. Include the stationary points of projected y(u).
        extrema = geometry.y_extrema_wavelengths()
        interior = extrema[(wave[0] < extrema) & (extrema < wave[-1])]
        if interior.size:
            ex, ey, _ = geometry.offsets(interior)
            tx, ty = np.r_[tx, ex], np.r_[ty, ey]
    if getattr(optics, 'is_non_gaussian', False):
        _, centers = _kernel_bins(component.spectrum, response, optics)
        shapes = [optics.kernel_2d(w, source_xy=source_xy, order=order_num,
                                   oversamp=2).with_pixel_response().image.shape for w in centers]
        # Half the stamp width in 2x subcells, plus bilinear placement support.
        fy, fx = (np.max(shapes, axis=0)-1) / 4.
    else:
        psx, psy = optics.sigma(wave)
        fx, fy = np.max(psx)*sampling.psf_tail_sigma, np.max(psy)*sampling.psf_tail_sigma
    padx, pady = extent+fx+2, extent+fy+2
    return (int(np.floor(sx+np.min(tx)-padx)), int(np.floor(sy+np.min(ty)-pady)),
            int(np.ceil(sx+np.max(tx)+padx))+1, int(np.ceil(sy+np.max(ty)+pady))+1)


# Standard vacuum/air rest wavelengths (Angstrom) for CSST optical/NIR ELGs.
LINE_COMPLEX_TEMPLATES = {
    'Halpha': ((6562.80, 1.0, 'Halpha'),),
    'Halpha_NII': (
        (6548.05, 1.0 / 3.96, 'NII_6548'),
        (6562.80, 1.0, 'Halpha'),
        (6583.45, 2.96 / 3.96, 'NII_6583'),
    ),
    'Halpha_NII_SII': (
        (6548.05, 1.0 / 3.96, 'NII_6548'),
        (6562.80, 1.0, 'Halpha'),
        (6583.45, 2.96 / 3.96, 'NII_6583'),
        (6716.44, .30 * 1.2 / 2.2, 'SII_6716'),
        (6730.82, .30 / 2.2, 'SII_6731'),
    ),
    'OIII_Hbeta': (
        (4861.33, 0.35, 'Hbeta'),
        (4958.91, 1.0 / 3.98, 'OIII_4959'),
        (5006.84, 2.98 / 3.98, 'OIII_5007'),
    ),
    'OII': (
        (3726.03, 0.45, 'OII_3726'),
        (3728.82, 0.55, 'OII_3729'),
    ),
}


def line_complex_specs(complex_name, redshift, *, nii_to_ha=.35, sii_to_ha=.30,
                       sii_doublet_ratio=1.2, oiii_to_hb=3.):
    """Observed wavelengths (Å), primary-relative fluxes and names, including zero-flux lines."""
    specs = _line_specs(complex_name, redshift, 1., nii_to_ha, sii_to_ha, sii_doublet_ratio, oiii_to_hb)
    return tuple(zip(*specs))


def make_line_complex_components(
    morphology,
    *,
    redshift,
    primary_flux_erg_cm2_s,
    complex_name='Halpha_NII',
    nii_to_ha=0.35,
    sii_to_ha=0.30,
    sii_doublet_ratio=1.2,
    oiii_to_hb=3.0,
    rotation=None,
    sigma_v_km_s=30.0,
):
    """Build physically coupled emission-line Components sharing morphology/kinematics.

    For ``Halpha_NII``, ``primary_flux_erg_cm2_s`` is the Halpha flux and
    ``nii_to_ha`` sets total ([N II] 6548 + 6583) / Halpha with theoretical
    doublet ratio F(6583)/F(6548) = 2.96.
    For ``OIII_Hbeta``, ``primary_flux_erg_cm2_s`` is the [O III] 5007 flux,
    F(4959) = F(5007) / 2.98, and F(Hbeta) = F(5007) / oiii_to_hb.
    """
    specs = _line_specs(complex_name, redshift, primary_flux_erg_cm2_s, nii_to_ha,
                        sii_to_ha, sii_doublet_ratio, oiii_to_hb)
    return tuple(
        Component(
            morphology=morphology,
            spectrum=EmissionLine(w_obs, flux),
            rotation=rotation,
            sigma_v_km_s=float(sigma_v_km_s),
            name=name,
        )
        for w_obs, flux, name in specs
        if flux > 0
    )


def _line_specs(complex_name, redshift, primary_flux_erg_cm2_s, nii_to_ha,
                sii_to_ha, sii_doublet_ratio, oiii_to_hb):
    if not np.isfinite(redshift) or redshift < 0:
        raise ValueError('redshift must be finite and nonnegative')
    if not np.isfinite(primary_flux_erg_cm2_s) or primary_flux_erg_cm2_s < 0:
        raise ValueError('primary_flux_erg_cm2_s must be finite and nonnegative')
    z1 = 1.0 + float(redshift)
    if complex_name == 'Halpha':
        specs = [(6562.80, float(primary_flux_erg_cm2_s), 'Halpha')]
    elif complex_name in ('Halpha_NII', 'Halpha_NII_SII'):
        if nii_to_ha < 0 or not np.isfinite(nii_to_ha):
            raise ValueError('nii_to_ha must be finite and nonnegative')
        f_ha = float(primary_flux_erg_cm2_s)
        f_nii_tot = f_ha * float(nii_to_ha)
        specs = [
            (6548.05, f_nii_tot / 3.96, 'NII_6548'),
            (6562.80, f_ha, 'Halpha'),
            (6583.45, f_nii_tot * 2.96 / 3.96, 'NII_6583'),
        ]
        if complex_name == 'Halpha_NII_SII':
            if not np.isfinite([sii_to_ha, sii_doublet_ratio]).all() or sii_to_ha < 0 or sii_doublet_ratio <= 0:
                raise ValueError('require finite sii_to_ha >= 0 and sii_doublet_ratio > 0')
            f6731 = f_ha * sii_to_ha / (1. + sii_doublet_ratio)
            specs.extend([(6716.44, f6731*sii_doublet_ratio, 'SII_6716'),
                          (6730.82, f6731, 'SII_6731')])
    elif complex_name == 'OIII_Hbeta':
        if oiii_to_hb <= 0 or not np.isfinite(oiii_to_hb):
            raise ValueError('oiii_to_hb must be finite and positive')
        f_5007 = float(primary_flux_erg_cm2_s)
        specs = [
            (4861.33, f_5007 / float(oiii_to_hb), 'Hbeta'),
            (4958.91, f_5007 / 2.98, 'OIII_4959'),
            (5006.84, f_5007, 'OIII_5007'),
        ]
    elif complex_name == 'OII':
        f_tot = float(primary_flux_erg_cm2_s)
        specs = [
            (3726.03, 0.45 * f_tot, 'OII_3726'),
            (3728.82, 0.55 * f_tot, 'OII_3729'),
        ]
    else:
        raise ValueError(f'Unknown complex_name {complex_name!r}')
    return [(wave*z1, flux, name) for wave, flux, name in specs]


def render_component_subset(component, response, optics, geometry, *, source_xy,
                            shape, origin_xy=(0, 0), area_cm2, total_time_s,
                            sampling=Sampling(), sample_mask=None,
                            field_distortion=None, order_num: int = 1):
    """Render all or a masked subset of source-plane samples (for split-seam gratings).

    When ``sample_mask`` is None this is identical to ``render_component``.
    When provided, ``sample_mask`` is a boolean array selecting source-plane
    quadrature points (e.g., ``source_xy[0] + dx < split_x`` for the left
    grating of a CSST dual-grating CCD).
    """
    return _render_component(component, response, optics, geometry, source_xy=source_xy,
                             shape=shape, origin_xy=origin_xy, area_cm2=area_cm2,
                             total_time_s=total_time_s, sampling=sampling, sample_mask=sample_mask,
                             field_distortion=field_distortion, order_num=order_num)
