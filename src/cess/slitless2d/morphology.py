"""Source-plane morphology and line-ratio systematics for slitless stamps.

Lengths are detector pixels before the local field distortion. Line fluxes
normalize the infinite Sérsic profiles, so truncation, throughput and the
finite detector window retain the same meaning as in FastMultiLineRenderer.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincinv, gammaln, ndtr

from .kinematics import FastMultiLineRenderer
from .models import Spectrum
from .source import (
    C_KMS,
    HC_ERG_A,
    Component,
    Rotation,
    Sampling,
    Sersic,
    _KernelCanvas,
    _adaptive_psf_samples,
    _detector_kernel,
    _psf_sampling_width,
    _radial_quadrature,
    make_line_complex_components,
    render_static_separable_fft,
    spatial_samples,
)


def _render_weighted_line_samples(
    dx_sky,
    dy_sky,
    weights_per_line,
    v_los,
    sigma_v_km_s,
    *,
    line_wavelengths_A,
    order,
    source_xy,
    shape_yx,
    origin_xy,
    area_cm2,
    total_time_s,
    field_distortion=None,
    order_num=None,
    line_gh_order=5,
):
    """Render integrated energy fluxes [line, sample] to electrons [y, x].

    Velocities and Gaussian dispersions are in km/s. Optics and the photon
    conversion are evaluated at each systemic line wavelength as in the fitter.
    """
    dx, dy = np.asarray(dx_sky, float), np.asarray(dy_sky, float)
    if field_distortion is not None:
        j = field_distortion.jacobian_and_shear(*source_xy)['jacobian']
        dx, dy = j[0, 0] * dx + j[0, 1] * dy, j[1, 0] * dx + j[1, 1] * dy
    x = (source_xy[0] - origin_xy[0]) + dx
    y = (source_xy[1] - origin_xy[1]) + dy
    velocity_factor = 1 + np.broadcast_to(v_los, dx.shape) / C_KMS
    sigma = np.asarray(sigma_v_km_s, float)
    if not np.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError('velocity dispersion must be finite and nonnegative')
    if sigma.any():
        nodes, weights = hermgauss(line_gh_order)
        nodes, weights = np.sqrt(2.0) * nodes, weights / np.sqrt(np.pi)
    else:
        nodes, weights = [0.0], [1.0]
    out = np.zeros(shape_yx)
    x_edges = np.arange(shape_yx[1] + 1) - 0.5
    y_edges = np.arange(shape_yx[0] + 1) - 0.5
    optics = order.optics
    use_kernel = getattr(optics, 'is_non_gaussian', False)
    if order_num is None:
        order_num = getattr(order, 'order', 1)
    for w0, flux in zip(line_wavelengths_A, np.asarray(weights_per_line, float), strict=True):
        if not np.any(flux):
            continue
        if use_kernel:
            psf = optics.kernel_2d(w0, source_xy=source_xy, order=order_num, oversamp=2)
            kernel = _detector_kernel(psf.with_pixel_response().image, 2)
            canvas = _KernelCanvas(shape_yx, (0, 0), kernel)
        else:
            sx, sy = optics.sigma(w0)
        electrons = flux * (w0 / HC_ERG_A * area_cm2 * total_time_s)
        for node, weight in zip(nodes, weights):
            wave = w0 * velocity_factor * (1 + node * sigma / C_KMS)
            tx, ty, valid = order.geometry.offsets(wave)
            efficiency = np.interp(
                wave, order.response.wave_A, order.response.efficiency, left=0.0, right=0.0
            )
            active = valid & (efficiency > 0)
            cx, cy = (x + tx)[active], (y + ty)[active]
            amount = (electrons * efficiency * weight)[active]
            if use_kernel:
                canvas.deposit(cx, cy, amount)
            else:
                # Bound temporary memory for extended, finely sampled disks.
                block = max(1, 1_000_000 // max(shape_yx))
                for i in range(0, len(cx), block):
                    sl = slice(i, i + block)
                    px = np.diff(ndtr((x_edges - cx[sl, None]) / sx), axis=1)
                    py = np.diff(ndtr((y_edges - cy[sl, None]) / sy), axis=1)
                    out += py.T @ (amount[sl, None] * px)
        if use_kernel:
            out += canvas.detector_image()
    return np.maximum(out, 0.0)


def _smooth_line(morphology, rotation, sigma, waves, fluxes, **options):
    renderer = FastMultiLineRenderer(
        base_morphology=morphology,
        line_wavelengths_A=waves,
        line_relative_fluxes=fluxes,
        reference_flux_erg_cm2_s=1.0,
        rotation_profile=rotation.profile if rotation else 'arctan',
        **options,
    )
    return renderer.render(
        vproj_km_s=rotation.vmax_km_s * np.sin(np.deg2rad(rotation.inclination_deg)) if rotation else 0.0,
        rt_pixel=rotation.rt_pixel if rotation else morphology.re_pixel,
        v_sys_km_s=rotation.systemic_velocity_km_s if rotation else 0.0,
        sigma_v_km_s=sigma,
    )


def _los(rotation, radius, cosphi):
    if rotation is None:
        return np.zeros_like(radius)
    return (
        rotation.circular_velocity(radius) * np.sin(np.deg2rad(rotation.inclination_deg)) * cosphi
        + rotation.systemic_velocity_km_s
    )


@dataclass(frozen=True)
class ClumpSpec:
    """H II region in host disk polar coordinates, with a fraction of primary line flux."""

    radius_re: float
    azimuth_deg: float
    flux_fraction: float
    re_pixel: float | None = None
    re_over_disk_re: float = 0.15
    n: float = 0.5
    axis_ratio: float = 1.0
    delta_v_km_s: float = 0.0
    sigma_v_km_s: float | None = None
    nii_to_ha: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.azimuth_deg) or not 0 <= self.radius_re < np.inf:
            raise ValueError('clump radius must be finite and nonnegative and azimuth finite')
        if not 0 < self.flux_fraction < 1:
            raise ValueError('clump flux_fraction must be in (0,1)')
        if (
            not 0 < self.re_over_disk_re < np.inf
            or self.re_pixel is not None
            and not 0 < self.re_pixel < np.inf
        ):
            raise ValueError('clump sizes must be positive and finite')
        if not 0.2 <= self.n <= 8 or not 0 < self.axis_ratio <= 1:
            raise ValueError('clump requires 0.2 <= n <= 8 and 0 < axis_ratio <= 1')
        if not abs(self.delta_v_km_s) < 0.05 * C_KMS:
            raise ValueError('clump velocity offset must be below 0.05c in magnitude')
        if self.sigma_v_km_s is not None and not 0 <= self.sigma_v_km_s < 0.05 * C_KMS:
            raise ValueError('clump dispersion must be in [0,0.05c)')
        if self.nii_to_ha is not None and not 0 <= self.nii_to_ha < np.inf:
            raise ValueError('clump nii_to_ha must be finite and nonnegative')


@dataclass(frozen=True)
class ClumpyDiskSpec:
    """Host disk and embedded clumps sharing the host's projected velocity field."""

    disk_morphology: Sersic
    clumps: tuple[ClumpSpec, ...] = ()
    rotation: Rotation | None = None
    sigma_v_km_s: float = 35.0

    def __post_init__(self):
        if not isinstance(self.disk_morphology, Sersic):
            raise TypeError('disk_morphology must be a Sersic')
        object.__setattr__(self, 'clumps', tuple(self.clumps))
        if not all(isinstance(c, ClumpSpec) for c in self.clumps):
            raise TypeError('clumps must contain ClumpSpec objects')
        if self.total_clump_fraction > 1.0:
            raise ValueError('total clump flux fraction exceeds unity')
        if self.rotation is not None and not isinstance(self.rotation, Rotation):
            raise TypeError('rotation must be a Rotation')
        if not 0 <= self.sigma_v_km_s < 0.1 * C_KMS:
            raise ValueError('disk dispersion must be in [0,0.1c)')

    @property
    def total_clump_fraction(self) -> float:
        return math.fsum(c.flux_fraction for c in self.clumps)

    def clump_sky_offset(self, clump: ClumpSpec) -> tuple[float, float]:
        disk = self.disk_morphology
        radius = clump.radius_re * disk.re_pixel
        az, pa = np.deg2rad([clump.azimuth_deg, disk.pa_deg])
        u, v = radius * np.cos(az), disk.axis_ratio * radius * np.sin(az)
        return float(u * np.cos(pa) - v * np.sin(pa)), float(u * np.sin(pa) + v * np.cos(pa))

    def clump_los_velocity(self, clump: ClumpSpec) -> float:
        radius = clump.radius_re * self.disk_morphology.re_pixel
        return float(
            _los(self.rotation, radius, np.cos(np.deg2rad(clump.azimuth_deg))) + clump.delta_v_km_s
        )

    def morphology_asymmetry_metrics(self) -> dict:
        x, y = np.array([self.clump_sky_offset(c) for c in self.clumps]).reshape(-1, 2).T
        f = np.array([c.flux_fraction for c in self.clumps])
        re2 = self.disk_morphology.re_pixel ** 2
        return dict(
            total_clump_fraction=self.total_clump_fraction,
            n_clumps=len(f),
            flux_centroid_offset_pix=[float(f @ x), float(f @ y)],
            quadrupole_xy_over_re2=float(f @ (x * y) / re2),
            quadrupole_xx_minus_yy_over_re2=float(f @ (x * x - y * y) / re2),
        )


def generate_random_clumps(
    rng: np.random.Generator,
    *,
    n_clumps: int = 3,
    total_clump_fraction: float = 0.25,
    r_range_re: tuple[float, float] = (0.35, 1.50),
    re_over_disk_re: float = 0.15,
    n_clump: float = 0.5,
    delta_v_sigma_km_s: float = 0.0,
    quadrant_mode: str = 'random',
) -> tuple[ClumpSpec, ...]:
    """Draw clumps using the supplied RNG. opposite_pair always returns two equal-flux antipodes."""
    if total_clump_fraction == 0 or n_clumps == 0:
        return ()
    if not isinstance(n_clumps, (int, np.integer)) or n_clumps < 1 or not 0 < total_clump_fraction <= 0.95:
        raise ValueError('positive integer count and total_clump_fraction in (0,0.95] required')
    lo, hi = r_range_re
    if not 0 <= lo <= hi < np.inf or not 0 <= delta_v_sigma_km_s < np.inf:
        raise ValueError('invalid radial range or velocity scatter')
    count = 2 if quadrant_mode == 'opposite_pair' else n_clumps
    if quadrant_mode == 'opposite_pair':
        fractions = np.full(count, total_clump_fraction / 2)
        angles = (rng.uniform(0.0, 360.0) + np.array([0.0, 180.0])) % 360.0
        radii = np.full(count, rng.uniform(lo, hi))
    else:
        fractions = total_clump_fraction * rng.dirichlet(np.full(count, 2.0))
        # Compute one residual with a compensated sum to conserve the drawn total.
        i = int(np.argmin(fractions))
        fractions[i] = 0.
        fractions[i] = math.fsum([total_clump_fraction, *(-fractions)])
        if quadrant_mode == 'diagonal_shear':
            angles = 45.0 + 180.0 * (np.arange(count) % 2) + rng.uniform(-10.0, 10.0, count)
        elif quadrant_mode in ('random', 'exponential_disk'):
            angles = rng.uniform(0.0, 360.0, count)
        else:
            raise ValueError(f'unknown quadrant_mode {quadrant_mode!r}')
        if quadrant_mode == 'exponential_disk' and lo < hi:
            # Invert the truncated cumulative of r exp(-1.678 r).
            scale = 1.678
            # Work relative to the lower-edge survival probability, even far out in the disk.
            def log_survival(r):
                return np.log1p(scale * (r - lo) / (1 + scale * lo)) - scale * (r - lo)

            targets = np.log1p(rng.random(count) * np.expm1(log_survival(hi)))
            radii = [brentq(lambda r: log_survival(r) - target, lo, hi) for target in targets]
        else:
            radii = rng.uniform(lo, hi, count)
    velocities = rng.normal(0.0, delta_v_sigma_km_s, count)
    return tuple(
        ClumpSpec(
            float(r), float(a), float(f), re_over_disk_re=re_over_disk_re, n=n_clump, delta_v_km_s=float(v)
        )
        for r, a, f, v in zip(radii, angles, fractions, velocities)
    )


def render_clumpy_emission_line(
    spec: ClumpyDiskSpec,
    *,
    redshift: float,
    primary_flux_erg_cm2_s: float,
    order,
    source_xy,
    shape_yx,
    origin_xy,
    area_cm2,
    total_time_s,
    complex_name='Halpha_NII',
    nii_to_ha=0.35,
    oiii_to_hb=3.0,
    radial_order=32,
    azimuthal_order=64,
    clump_radial_order=12,
    clump_azimuthal_order=24,
    cutoff_re=6.0,
    line_gh_order=5,
    field_distortion=None,
    order_num=None,
) -> np.ndarray:
    """Render primary flux (erg/cm²/s) partitioned between smooth gas and finite clumps."""
    disk = spec.disk_morphology

    def lines(ratio):
        components = make_line_complex_components(
            disk,
            redshift=redshift,
            primary_flux_erg_cm2_s=primary_flux_erg_cm2_s,
            complex_name=complex_name,
            nii_to_ha=ratio,
            oiii_to_hb=oiii_to_hb,
        )
        return (
            [c.spectrum.wavelength_A for c in components],
            np.array([c.spectrum.flux_erg_cm2_s for c in components]),
        )

    waves, flux = lines(nii_to_ha)
    options = dict(
        order=order,
        source_xy=source_xy,
        shape_yx=shape_yx,
        origin_xy=origin_xy,
        area_cm2=area_cm2,
        total_time_s=total_time_s,
        field_distortion=field_distortion,
        order_num=order_num,
        line_gh_order=line_gh_order,
    )
    image = np.zeros(shape_yx)
    smooth = 1.0 - spec.total_clump_fraction
    if smooth > 0 and len(waves):
        image = _smooth_line(
            disk,
            spec.rotation,
            spec.sigma_v_km_s,
            waves,
            flux * smooth,
            radial_order=radial_order,
            azimuthal_order=azimuthal_order,
            cutoff_re=cutoff_re,
            **options,
        )
    pa = np.deg2rad(disk.pa_deg)
    for c in spec.clumps:
        region = Sersic(
            max(0.35, c.re_pixel or c.re_over_disk_re * disk.re_pixel), c.n, c.axis_ratio, disk.pa_deg
        )
        sampling = Sampling(
            radial_order=clump_radial_order, azimuthal_order=clump_azimuthal_order, cutoff_re=5.0
        )
        dx, dy, weights, *_ = spatial_samples(region, sampling)
        xc, yc = spec.clump_sky_offset(c)
        x, y = dx + xc, dy + yc
        u = x * np.cos(pa) + y * np.sin(pa)
        v = (-x * np.sin(pa) + y * np.cos(pa)) / disk.axis_ratio
        radius = np.hypot(u, v)
        cosphi = np.divide(u, radius, out=np.zeros_like(u), where=radius > 0)
        velocity = _los(spec.rotation, radius, cosphi) + c.delta_v_km_s
        local_waves, local_flux = lines(c.nii_to_ha) if c.nii_to_ha is not None else (waves, flux)
        image += _render_weighted_line_samples(
            x,
            y,
            local_flux[:, None] * c.flux_fraction * weights,
            velocity,
            spec.sigma_v_km_s if c.sigma_v_km_s is None else c.sigma_v_km_s,
            line_wavelengths_A=local_waves,
            **options,
        )
    return image


@dataclass(frozen=True)
class BulgeDiskSpec:
    """Continuum decomposition at the observed pivot; slopes are powers of wavelength in fν."""

    disk_morphology: Sersic
    bulge_morphology: Sersic
    bulge_to_total: float = 0.30
    total_fnu_uJy: float = 100.0
    bulge_spectral_slope: float = 0.0
    disk_spectral_slope: float = 0.0
    pivot_wave_A: float = 7875.0
    disk_balmer_abs_ew_rest_A: float = 0.0
    bulge_balmer_abs_ew_rest_A: float = 0.0
    disk_balmer_sigma_v_km_s: float = 100.0
    bulge_balmer_sigma_v_km_s: float = 180.0
    balmer_rest_wave_A: float = 6562.80
    disk_rotation: Rotation | None = None

    def __post_init__(self):
        if not all(isinstance(m, Sersic) for m in (self.disk_morphology, self.bulge_morphology)):
            raise TypeError('disk and bulge morphologies must be Sersic')
        if self.disk_rotation is not None and not isinstance(self.disk_rotation, Rotation):
            raise TypeError('disk_rotation must be a Rotation')
        if not 0 <= self.bulge_to_total <= 1:
            raise ValueError('bulge_to_total must be in [0,1]')
        if not all(
            0 < v < np.inf for v in (self.total_fnu_uJy, self.pivot_wave_A, self.balmer_rest_wave_A)
        ):
            raise ValueError('flux density and wavelengths must be positive and finite')
        if not np.isfinite([self.bulge_spectral_slope, self.disk_spectral_slope]).all():
            raise ValueError('spectral slopes must be finite')
        if not all(
            0 <= v < np.inf
            for v in (
                self.disk_balmer_abs_ew_rest_A,
                self.bulge_balmer_abs_ew_rest_A,
                self.disk_balmer_sigma_v_km_s,
                self.bulge_balmer_sigma_v_km_s,
            )
        ):
            raise ValueError('equivalent widths and dispersions must be finite and nonnegative')


def effective_single_sersic(spec: BulgeDiskSpec) -> Sersic:
    """Match the mixture's elliptical radial half-light radius and R80/R20 at the pivot."""
    disk, bulge, bt = spec.disk_morphology, spec.bulge_morphology, spec.bulge_to_total
    if bt == 0 or bt == 1:
        return disk if bt == 0 else bulge
    n = np.array([disk.n, bulge.n])
    re = np.array([disk.re_pixel, bulge.re_pixel])
    bn = gammaincinv(2 * n, 0.5)
    fractions = np.array([1 - bt, bt])

    def radius(p):
        # The mixture quantile is bracketed by the component quantiles.
        hi = np.max(re * (gammaincinv(2 * n, p) / bn) ** n)
        return hi * brentq(
            lambda x: fractions @ gammainc(2 * n, bn * (x * hi / re) ** (1 / n)) - p, 0.0, 1.001
        )

    def concentration(index):
        return (gammaincinv(2 * index, 0.8) / gammaincinv(2 * index, 0.2)) ** index

    lower = .2 if min(n) < .5 else .5
    target = np.clip(radius(0.8) / radius(0.2), concentration(lower), concentration(6.0))
    index = brentq(lambda i: concentration(i) - target, lower, 6.0)
    return Sersic(radius(0.5), index, (1 - bt) * disk.axis_ratio + bt * bulge.axis_ratio, disk.pa_deg)


def _continuum_image(
    morphology, spectrum, *, order, cutoff_re, max_wave_step_A, shape_yx, order_num, **stamp
):
    sampling = Sampling(cutoff_re=cutoff_re, max_wave_step_A=max_wave_step_A)
    image = render_static_separable_fft(
        Component(morphology, spectrum),
        order.response,
        order.optics,
        order.geometry,
        shape=shape_yx,
        sampling=sampling,
        order_num=getattr(order, 'order', 1) if order_num is None else order_num,
        **stamp,
    )
    return np.maximum(image, 0.0)


def render_bulge_disk_continuum(
    spec: BulgeDiskSpec,
    *,
    redshift,
    order,
    source_xy,
    shape_yx,
    origin_xy,
    area_cm2,
    total_time_s,
    cutoff_re=6.0,
    max_wave_step_A=16.0,
    field_distortion=None,
    order_num=None,
    include_effective_single=True,
) -> dict:
    """Render smooth continua and subtract component-specific rest-frame Balmer EWs.

    Returned images are electrons/pixel. Absorbed line fluxes are positive,
    integrated before throughput, truncation and per-component pixel clipping.
    """
    if not 0 <= redshift < np.inf or not 0 < max_wave_step_A < np.inf:
        raise ValueError('require nonnegative finite redshift and positive finite wavelength step')
    options = dict(
        order=order,
        source_xy=source_xy,
        shape_yx=shape_yx,
        origin_xy=origin_xy,
        area_cm2=area_cm2,
        total_time_s=total_time_s,
        field_distortion=field_distortion,
        order_num=order_num,
        cutoff_re=cutoff_re,
    )
    lo, hi = order.response.wave_A[[0, -1]] + [-500.0, 500.0]
    count = (
        max(2, math.ceil((hi - lo) / max_wave_step_A) + 1)
        if (spec.disk_spectral_slope or spec.bulge_spectral_slope)
        else 2
    )
    wave = np.linspace(lo, hi, count)
    obs = spec.balmer_rest_wave_A * (1.0 + redshift)

    def component(morph, fraction, slope, ew, sigma, rotation):
        norm = spec.total_fnu_uJy * fraction
        fnu = norm * (wave / spec.pivot_wave_A) ** slope
        smooth = (
            _continuum_image(morph, Spectrum(wave, fnu), max_wave_step_A=max_wave_step_A, **options)
            if fraction
            else np.zeros(shape_yx)
        )
        flux = (
            norm
            * (obs / spec.pivot_wave_A) ** slope
            * 1e-29
            * 2.99792458e18
            / obs ** 2
            * ew
            * (1.0 + redshift)
        )
        if flux:
            deficit = _smooth_line(morph, rotation, sigma, [obs], [flux], **options)
            absorbed = np.maximum(smooth - deficit, 0.0)
        else:
            absorbed = smooth
        return smooth, absorbed, float(flux), fnu

    disk, disk_after, disk_flux, disk_fnu = component(
        spec.disk_morphology,
        1 - spec.bulge_to_total,
        spec.disk_spectral_slope,
        spec.disk_balmer_abs_ew_rest_A,
        spec.disk_balmer_sigma_v_km_s,
        spec.disk_rotation,
    )
    bulge, bulge_after, bulge_flux, bulge_fnu = component(
        spec.bulge_morphology,
        spec.bulge_to_total,
        spec.bulge_spectral_slope,
        spec.bulge_balmer_abs_ew_rest_A,
        spec.bulge_balmer_sigma_v_km_s,
        None,
    )
    effective = effective_single_sersic(spec)
    single = None
    if include_effective_single:
        single = _continuum_image(
            effective, Spectrum(wave, disk_fnu + bulge_fnu), max_wave_step_A=max_wave_step_A, **options
        )
    total = disk_after + bulge_after
    smooth = disk + bulge
    return dict(
        total_continuum_e=total,
        smooth_total_continuum_e=smooth,
        disk_continuum_e=disk,
        bulge_continuum_e=bulge,
        balmer_absorption_deficit_e=smooth - total,
        disk_balmer_flux_erg_cm2_s=disk_flux,
        bulge_balmer_flux_erg_cm2_s=bulge_flux,
        effective_single_sersic=effective,
        effective_single_continuum_e=single,
    )


def build_bulge_disk_fit_templates(
    spec: BulgeDiskSpec,
    *,
    order,
    source_xy,
    shape_yx,
    origin_xy,
    area_cm2,
    total_time_s,
    cutoff_re=6.0,
    field_distortion=None,
    order_num=None,
) -> dict:
    """Smooth additive electron images for a flat 1 µJy disk, bulge or effective profile."""
    spectrum = Spectrum(order.response.wave_A[[0, -1]] + [-500.0, 500.0], np.ones(2))
    profiles = {
        'disk_template_e': spec.disk_morphology,
        'bulge_template_e': spec.bulge_morphology,
        'effective_single_template_e': effective_single_sersic(spec),
    }
    return {
        name: _continuum_image(
            profile,
            spectrum,
            order=order,
            source_xy=source_xy,
            shape_yx=shape_yx,
            origin_xy=origin_xy,
            area_cm2=area_cm2,
            total_time_s=total_time_s,
            cutoff_re=cutoff_re,
            max_wave_step_A=16.0,
            field_distortion=field_distortion,
            order_num=order_num,
        )
        for name, profile in profiles.items()
    }


@dataclass(frozen=True)
class RadialNIIGradientSpec:
    """Total [N II] doublet/Hα as a clipped log-linear function of elliptical R/Re."""

    nii_to_ha_at_re: float = 0.35
    gradient_dex_per_re: float = 0.0
    ratio_bounds: tuple[float, float] = (0.02, 2.50)

    def __post_init__(self):
        lo, hi = self.ratio_bounds
        if not 0 <= self.nii_to_ha_at_re < np.inf or not np.isfinite(self.gradient_dex_per_re):
            raise ValueError('invalid [N II]/Halpha normalization or gradient')
        if not (np.isfinite(lo) and 0 <= lo <= hi):
            raise ValueError('ratio bounds require a finite nonnegative lower limit and an ordered upper limit')
        object.__setattr__(self, 'ratio_bounds', (lo, hi))

    def ratio_at_radius_over_re(self, r_over_re):
        radius = np.asarray(r_over_re, float)
        if self.nii_to_ha_at_re == 0:
            return np.zeros_like(radius)
        with np.errstate(over='ignore'):
            ratio = self.nii_to_ha_at_re * 10.0 ** (self.gradient_dex_per_re * (radius - 1.0))
        return np.clip(ratio, *self.ratio_bounds)


def effective_radial_nii_metrics(spec: RadialNIIGradientSpec, morphology: Sersic, *, cutoff_re=6.0) -> dict:
    """Integrated ratio and half-light size ratio inside cutoff_re; absent [N II] has undefined size."""
    if not 0 < cutoff_re < np.inf:
        raise ValueError('cutoff_re must be finite and positive')
    center = float(spec.ratio_at_radius_over_re(0.0))
    metrics = dict(nii_to_ha_center=center, nii_to_ha_2re=float(spec.ratio_at_radius_over_re(2.0)))
    if center == spec.ratio_at_radius_over_re(cutoff_re):
        return dict(**metrics, integrated_nii_to_ha=center, nii_re_over_ha_re=1.0 if center > 0 else np.nan)

    # Split at both clipping radii. A single fixed quadrature across a kink
    # biases the integrated ratio and the inferred half-light radius.
    n = morphology.n
    bn = gammaincinv(2 * n, 0.5)
    knees = sorted(
        1.0 + (np.log10(bound) - np.log10(spec.nii_to_ha_at_re)) / spec.gradient_dex_per_re
        for bound in spec.ratio_bounds
        if 0 < bound < np.inf
    )

    def enclosed(limit):
        edges = [0.0, *(r for r in knees if 0 < r < limit), limit]
        total = 0.0
        for lo, hi in zip(edges, edges[1:]):
            if hi == lo:
                continue
            if lo == 0:
                radius, mass, _ = _radial_quadrature(n, 1.0, hi, 96)
                total += mass @ spec.ratio_at_radius_over_re(radius)
            else:
                # In the Sérsic coordinate t the radial mass is Gamma(2n, 1).
                t0, t1 = bn * lo ** (1 / n), bn * hi ** (1 / n)

                def integrand(t):
                    density = np.exp((2 * n - 1) * np.log(t) - t - gammaln(2 * n))
                    return density * spec.ratio_at_radius_over_re((t / bn) ** n)

                total += quad(integrand, t0, t1, epsabs=0.0, epsrel=1e-11)[0]
        return total

    ha_mass = gammainc(2 * n, bn * cutoff_re ** (1 / n))
    ha_half = (gammaincinv(2 * n, 0.5 * ha_mass) / bn) ** n
    nii_mass = enclosed(cutoff_re)
    nii_half = brentq(lambda r: enclosed(r) - 0.5 * nii_mass, 0.0, cutoff_re)
    return dict(
        **metrics,
        integrated_nii_to_ha=float(nii_mass / ha_mass),
        nii_re_over_ha_re=float(nii_half / ha_half),
    )


def render_radial_nii_halpha(
    morphology: Sersic,
    gradient: RadialNIIGradientSpec,
    *,
    redshift,
    ha_flux_erg_cm2_s,
    order,
    source_xy,
    shape_yx,
    origin_xy,
    area_cm2,
    total_time_s,
    rotation=None,
    sigma_v_km_s=35.0,
    radial_order=40,
    azimuthal_order=80,
    cutoff_re=6.0,
    line_gh_order=5,
    field_distortion=None,
    order_num=None,
) -> np.ndarray:
    """Render a Sérsic Hα distribution and a locally weighted [N II] doublet."""
    options = dict(
        order=order,
        source_xy=source_xy,
        shape_yx=shape_yx,
        origin_xy=origin_xy,
        area_cm2=area_cm2,
        total_time_s=total_time_s,
        line_gh_order=line_gh_order,
        field_distortion=field_distortion,
        order_num=order_num,
    )
    # Unit total doublet/Hα yields the two branching fractions, even for a zero gradient normalization.
    components = make_line_complex_components(
        morphology,
        redshift=redshift,
        primary_flux_erg_cm2_s=1.0,
        nii_to_ha=1.0,
        rotation=rotation,
        sigma_v_km_s=sigma_v_km_s,
    )
    waves = [c.spectrum.wavelength_A for c in components]
    if not 0 <= ha_flux_erg_cm2_s < np.inf:
        raise ValueError('ha_flux_erg_cm2_s must be finite and nonnegative')
    flux = ha_flux_erg_cm2_s * np.array([c.spectrum.flux_erg_cm2_s for c in components])
    if gradient.gradient_dex_per_re == 0 or gradient.nii_to_ha_at_re == 0:
        # Match the fit renderer's analytic broadening for nearly horizontal Gaussian traces.
        flux[[0, 2]] *= gradient.ratio_at_radius_over_re(1.0)
        return _smooth_line(
            morphology,
            rotation,
            sigma_v_km_s,
            waves,
            flux,
            radial_order=radial_order,
            azimuthal_order=azimuthal_order,
            cutoff_re=cutoff_re,
            **options,
        )
    width = _psf_sampling_width(
        order.optics, waves[0], source_xy, getattr(order, 'order', 1) if order_num is None else order_num
    )
    sampling = Sampling(radial_order=radial_order, azimuthal_order=azimuthal_order, cutoff_re=cutoff_re)
    u, v, w, radius, cp, _ = _adaptive_psf_samples(
        replace(morphology, pa_deg=0.0), sampling, width, getattr(order.optics, 'is_non_gaussian', False)
    )
    pa = np.deg2rad(morphology.pa_deg)
    weights = flux[:, None] * w
    weights[[0, 2]] *= gradient.ratio_at_radius_over_re(radius / morphology.re_pixel)
    return _render_weighted_line_samples(
        u * np.cos(pa) - v * np.sin(pa),
        u * np.sin(pa) + v * np.cos(pa),
        weights,
        _los(rotation, radius, cp),
        sigma_v_km_s,
        line_wavelengths_A=waves,
        **options,
    )
