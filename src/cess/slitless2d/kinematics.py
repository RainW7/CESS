"""2D slitless galaxy rotation-curve recovery pipeline (forward modeling + PV extraction).

Implements two complementary recovery methods for CSST slitless spectroscopy:
1. ``extract_pv_curve``: model-independent row-by-row continuum subtraction and
   sub-pixel dispersion centroid position-velocity (PV) curve extraction.
2. ``fit_kinematics_2d`` & ``fit_multiroll_kinematics_2d``: continuous source-plane
   forward-modeling joint inference of rotation curves with:
   - free continuous signed projected velocity Vproj = Vmax * sin(i) and Rt,
   - free systemic velocity v_sys (wavelength zero-point / redshift offset),
   - free intrinsic gas velocity dispersion sigma_v,
   - optional imaging-prior-constrained gas morphology (Re_gas, PA_gas),
   - multi-line complex support (e.g. Halpha + [N II] 6548/6583, [O III] + Hbeta),
   - unbiased two-stage IRLS model-variance weighting (eliminating Mighell
     single-pixel noise bias while keeping exact nested null/rotating chi2),
   - Gauss-Newton / Hessian covariance uncertainties on V(2 Re), Vproj, Rt, and
     the full projected rotation curve V(R).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear, minimize
from scipy.special import ndtr

from .diagnostics import sign_aligned_velocity_error
from .models import LinearGeometry
from .recentering import (
    _offset_sigmas, _rotation_curve_eval, _scaled_inverse, _velocity_errors,
    _velocity_search, shift_image_cubic,
)

from .source import (
    C_KMS,
    HC_ERG_A,
    Component,
    EmissionLine,
    Rotation,
    Sampling,
    Sersic,
    make_line_complex_components,
    render_component,
    _adaptive_psf_samples,
    _KernelCanvas,
    _deposit_bilinear,
    _detector_kernel,
)


def _doublet_masks(waves, names):
    if names is not None:
        if len(names) != len(waves):
            raise ValueError('line_names must match line_wavelengths_A')
        labels = [str(name).upper().replace(' ', '').replace('[', '').replace(']', '') for name in names]
        return tuple(np.array([label.startswith(ion) for label in labels]) for ion in ('NII', 'SII'))
    # Try every possible Halpha anchor. Require a unique nearest counterpart
    # for each rest line, so a close doublet such as [O II] cannot mimic [N II].
    rest = np.array([6562.80, 6548.05, 6583.45, 6716.44, 6730.82])
    best = (-1, -np.inf)
    for ha in waves:
        error = np.abs(waves[:, None] * (rest[0]/ha) - rest)
        ids = error.argmin(axis=0)
        good = (error[ids, np.arange(5)] < 15.) & (error.argmin(axis=1)[ids] == np.arange(5))
        score = (good.sum(), -error[ids[good], np.flatnonzero(good)].sum())
        if score > best:
            best = score
            labels = np.zeros(len(waves), int)
            labels[ids[good]] = np.flatnonzero(good)
    return (labels == 1) | (labels == 2), labels >= 3


class FastMultiLineRenderer:
    """Fast vectorized source-plane renderer for single or blended emission lines.

    Handles arbitrary linear trace slopes (including official csst_msc_sim v3.0
    slopes ~0.017-0.029) accurately by either analytical dispersion folding
    (when trace tilt * line width is negligible) or vectorized Gauss-Hermite
    quadrature along velocity dispersion. Supports arbitrary continuous shifts
    in (vproj, rt, v_sys, sigma_v, log_re_ratio, delta_pa_deg).
    """

    def __init__(
        self,
        *,
        base_morphology: Sersic,
        line_wavelengths_A: tuple[float, ...],
        line_relative_fluxes: tuple[float, ...],
        reference_flux_erg_cm2_s: float,
        order,
        source_xy: tuple[float, float],
        shape_yx: tuple[int, int],
        origin_xy: tuple[int, int],
        area_cm2: float,
        total_time_s: float,
        rotation_profile: str = 'arctan',
        radial_order: int = 32,
        azimuthal_order: int = 64,
        cutoff_re: float = 7.0,
        line_gh_order: int = 5,
        field_distortion=None,
        order_num: int | None = None,
        line_names: tuple[str, ...] | None = None,
        stellar_re_pixel: float | None = None,
    ):
        self.base_morphology = base_morphology
        self.line_waves = np.asarray(line_wavelengths_A, float)
        self.line_rel_flux = np.asarray(line_relative_fluxes, float)
        self.stellar_re_pixel = base_morphology.re_pixel if stellar_re_pixel is None else float(stellar_re_pixel)
        if not np.isfinite(self.stellar_re_pixel) or self.stellar_re_pixel <= 0:
            raise ValueError('stellar_re_pixel must be finite and positive')
        if (self.line_waves.ndim != 1 or self.line_waves.size == 0
                or self.line_rel_flux.shape != self.line_waves.shape
                or not np.isfinite(self.line_waves).all() or np.any(self.line_waves <= 0)):
            raise ValueError('Expected matching line arrays with positive finite wavelengths')
        self.line_names = line_names
        self._nii_lines, self._sii_lines = _doublet_masks(self.line_waves, line_names)
        self.ref_flux = float(reference_flux_erg_cm2_s)
        self.order = order
        self.source_xy = tuple(float(v) for v in source_xy)
        self.shape_yx = tuple(int(v) for v in shape_yx)
        self.origin_xy = tuple(int(v) for v in origin_xy)
        self.area_cm2 = float(area_cm2)
        self.total_time_s = float(total_time_s)
        self.rotation_profile = rotation_profile

        self.order_num = getattr(order, 'order', 1) if order_num is None else order_num
        self._jacobian = (None if field_distortion is None else
                          field_distortion.jacobian_and_shear(*source_xy)['jacobian'])
        self._is_non_gaussian = getattr(order.optics, 'is_non_gaussian', False)
        self._psf_kernels = []
        self._detector_kernels = []
        if self._is_non_gaussian:
            kernels = [order.optics.kernel_2d(w, source_xy=source_xy, order=self.order_num, oversamp=2)
                       for w in self.line_waves]
            self._psf_kernels = [k.with_pixel_response().image for k in kernels]
            self._detector_kernels = [_detector_kernel(k, 2) for k in self._psf_kernels]
            # Only the valid linear convolution is needed. Circular wraparound
            # resides entirely in the discarded exterior halo. All lines can
            # share one inverse transform, with fixed kernel transforms cached.
            self._transfers = []
            if len(kernels) > 1:
                kh, kw = np.max([k.shape for k in self._detector_kernels], axis=0)
                self._halo = (kh//2+2, kw//2+2)
                self._subshape = tuple(next_fast_len(2*(n-1)+k+4, real=True)
                                       for n, k in zip(self.shape_yx, (kh, kw)))
                for k in self._detector_kernels:
                    padded = np.zeros(self._subshape)
                    padded[:k.shape[0], :k.shape[1]] = k
                    centered = np.roll(padded, (-(k.shape[0]//2), -(k.shape[1]//2)), axis=(0, 1))
                    self._transfers.append(rfft2(centered))
            psf_sig = min(kernels[0].effective_sigma_pix())
        else:
            psf_sig = float(min(order.optics.sigma(self.line_waves[0])))
        sampling = Sampling(radial_order=radial_order, azimuthal_order=azimuthal_order,
                            cutoff_re=cutoff_re)
        # Orient the unit disk at render time. The physical base Re sets the
        # ring density, while radius and velocities remain in the intrinsic frame.
        re0 = base_morphology.re_pixel
        dx, dy, self.w, radii, self.cp, _ = _adaptive_psf_samples(
            replace(base_morphology, pa_deg=0.), sampling, psf_sig, self._is_non_gaussian)
        self.u, self.v, self.r = dx/re0, dy/re0, radii/re0

        self.x_edges = np.arange(self.shape_yx[1] + 1, dtype=float) - 0.5
        self.y_edges = np.arange(self.shape_yx[0] + 1, dtype=float) - 0.5
        self.x_anchor = self.source_xy[0] - self.origin_xy[0]
        self.y_anchor = self.source_xy[1] - self.origin_xy[1]

        # Precompute photon factors per line at unit reference flux
        self.line_factors = (
            self.ref_flux * self.line_rel_flux * self.line_waves / HC_ERG_A
            * self.area_cm2 * self.total_time_s
        )
        # Precompute Gauss-Hermite nodes for tilted traces
        ghx, ghw = hermgauss(line_gh_order)
        self.ghx = ghx * np.sqrt(2.0)
        self.ghw = ghw / np.sqrt(np.pi)
        if self._is_non_gaussian:
            # Flux per spatial and Hermite node is independent of the fitted velocities.
            weights = self.line_factors[:, None, None] * self.w[None, None, :]
            self._packet_rates = (weights, weights*self.ghw[None, :, None])
        self._geom_scale = abs(order.geometry.dlambda_dp) * math.sqrt(1.0 + order.geometry.slope ** 2)
        self._affine_lines = []
        if self._is_non_gaussian and isinstance(order.geometry, LinearGeometry):
            geom = order.geometry
            scale = geom.dlambda_dp * np.hypot(1., geom.slope)
            for w in self.line_waves:
                x, y, _ = geom.offsets(w)
                bounds = np.sort((np.asarray(geom.dx_range)-x) * (scale/w))
                self._affine_lines.append((2*x, 2*y, 2*w/scale, 2*w*geom.slope/scale,
                                           bounds, (order.response.wave_A-w)/w))


    def render(
        self,
        *,
        vproj_km_s: float,
        rt_pixel: float,
        v_sys_km_s: float = 0.0,
        sigma_v_km_s: float = 30.0,
        log_re_ratio: float = 0.0,
        delta_pa_deg: float = 0.0,
        nii_scale: float = 1.0,
        sii_scale: float = 1.0,
        dx_pix: float = 0.0,
        dy_pix: float = 0.0,
    ) -> np.ndarray:
        """Render the expected electron image for the emission lines."""
        return self.render_custom_packets(
            self.u, self.v, self.w, self.r, self.cp, vproj_km_s=vproj_km_s,
            rt_pixel=rt_pixel, v_sys_km_s=v_sys_km_s, sigma_v_km_s=sigma_v_km_s,
            log_re_ratio=log_re_ratio, delta_pa_deg=delta_pa_deg, nii_scale=nii_scale,
            sii_scale=sii_scale, dx_pix=dx_pix, dy_pix=dy_pix)

    def render_custom_packets(
        self, dx_unit, dy_unit, weights, r_unit, cosphi,
        *,
        vproj_km_s: float,
        rt_pixel: float,
        v_sys_km_s: float = 0.0,
        sigma_v_km_s: float = 30.0,
        log_re_ratio: float = 0.0,
        delta_pa_deg: float = 0.0,
        nii_scale: float = 1.0,
        sii_scale: float = 1.0,
        dx_pix: float = 0.0,
        dy_pix: float = 0.0,
    ) -> np.ndarray:
        """Deposit unrotated projected (x,y) and intrinsic radii in gas Re units.

        One weight (fraction of total flux) and intrinsic cos(phi) per packet.
        The packet weights retain any truncation losses.
        """
        if (weights is not self.w or dx_unit is not self.u or dy_unit is not self.v
                or r_unit is not self.r or cosphi is not self.cp):
            arrays = [np.asarray(a, float) for a in (dx_unit, dy_unit, weights, r_unit, cosphi)]
            dx_unit, dy_unit, weights, r_unit, cosphi = arrays
            if (not weights.size or weights.ndim != 1 or
                    any(a.shape != weights.shape or not np.isfinite(a).all() for a in arrays)
                    or np.any(weights < 0) or np.any(r_unit < 0) or np.any(abs(cosphi) > 1.+1e-12)):
                raise ValueError('Invalid packet arrays')
        re = self.base_morphology.re_pixel * math.exp(log_re_ratio)
        phi = math.radians(self.base_morphology.pa_deg + delta_pa_deg)
        c_p, s_p = math.cos(phi), math.sin(phi)
        dx = re * (dx_unit * c_p - dy_unit * s_p)
        dy = re * (dx_unit * s_p + dy_unit * c_p)

        if self._jacobian is not None:
            j = self._jacobian
            dx, dy = j[0, 0]*dx + j[0, 1]*dy, j[1, 0]*dx + j[1, 1]*dy

        # Visit registration acts in detector coordinates, after field distortion.
        if dx_pix or dy_pix:
            dx, dy = dx + dx_pix, dy + dy_pix
        scales = np.where(self._nii_lines, nii_scale, np.where(self._sii_lines, sii_scale, 1.))
        if vproj_km_s == 0.0:
            v_rot = np.zeros_like(r_unit)
        else:
            v_rot = _rotation_curve_eval(r_unit * re, vproj_km_s, rt_pixel, self.rotation_profile) * cosphi
        v_los = v_rot + v_sys_km_s

        if self._is_non_gaussian:
            return self._render_kernels(dx, dy, v_los, sigma_v_km_s, scales, weights)

        o = self.order
        slope = o.geometry.slope
        use_analytic_sigma_v = False
        if isinstance(o.geometry, LinearGeometry) and not self._is_non_gaussian:
            max_disp_pix = self.line_waves.max()*sigma_v_km_s / (C_KMS*self._geom_scale)
            use_analytic_sigma_v = abs(slope)*max_disp_pix < .03

        out = np.zeros(self.shape_yx, dtype=float)
        resp_w = o.response.wave_A
        resp_e = o.response.efficiency
        w_lo, w_hi = resp_w[0], resp_w[-1]

        for idx_line, (w0, factor0) in enumerate(zip(self.line_waves, self.line_factors)):
            factor = factor0 * scales[idx_line]
            if factor <= 0.0:
                continue
            sx_opt, sy_opt = o.optics.sigma(w0)
            if use_analytic_sigma_v:
                wave = w0 * (1.0 + v_los / C_KMS)
                tx, ty, valid = o.geometry.offsets(wave)
                ok = valid & (wave >= w_lo) & (wave <= w_hi)
                if not np.any(ok):
                    continue
                w_ok = wave[ok]
                d_pix = w_ok * sigma_v_km_s / C_KMS / self._geom_scale
                sx = np.sqrt(sx_opt * sx_opt + d_pix * d_pix)
                sy = np.sqrt(sy_opt * sy_opt + (d_pix * slope) ** 2)
                cx = self.x_anchor + dx[ok] + tx[ok]
                cy = self.y_anchor + dy[ok] + ty[ok]
                amp = weights[ok] * factor * np.interp(w_ok, resp_w, resp_e)
                px = np.diff(ndtr((self.x_edges[None, :] - cx[:, None]) / sx[:, None]), axis=1)
                py = np.diff(ndtr((self.y_edges[None, :] - cy[:, None]) / sy[:, None]), axis=1)
                out += py.T @ (amp[:, None] * px)
            else:
                for gx, gw in zip(self.ghx, self.ghw):
                    wave = w0 * (1.0 + v_los / C_KMS) * (1.0 + gx * sigma_v_km_s / C_KMS)
                    tx, ty, valid = o.geometry.offsets(wave)
                    ok = valid & (wave >= w_lo) & (wave <= w_hi)
                    if not np.any(ok):
                        continue
                    cx = self.x_anchor + dx[ok] + tx[ok]
                    cy = self.y_anchor + dy[ok] + ty[ok]
                    amp = weights[ok] * factor * gw * np.interp(wave[ok], resp_w, resp_e)
                    px = np.diff(ndtr((self.x_edges[None, :] - cx[:, None]) / sx_opt), axis=1)
                    py = np.diff(ndtr((self.y_edges[None, :] - cy[:, None]) / sy_opt), axis=1)
                    out += py.T @ (amp[:, None] * px)
        return out


    def _render_kernels(self, dx, dy, velocity, sigma_v, scales, weights):
        """Exact Hermite packet shifts and the valid part of each 2x convolution."""
        doppler = (1 + velocity/C_KMS)[None, :]
        if weights is self.w:
            rates = self._packet_rates[int(sigma_v > 0)]
        else:
            rates = self.line_factors[:, None, None] * weights[None, None, :]
            if sigma_v > 0:
                rates = rates*self.ghw[None, :, None]
        if sigma_v > 0:
            doppler = doppler * (1 + self.ghx[:, None]*(sigma_v/C_KMS))
        resp = self.order.response
        source_x = dx + self.x_anchor
        source_y = dy + self.y_anchor
        if not self._transfers:
            wave = self.line_waves[0]*doppler
            tx, ty, valid = self.order.geometry.offsets(wave)
            amp = rates[0]*np.interp(wave, resp.wave_A, resp.efficiency, left=0., right=0.)
            canvas = _KernelCanvas(self.shape_yx, (0, 0), self._detector_kernels[0])
            canvas.deposit(source_x + tx, source_y + ty, amp*valid*max(0., scales[0]))
            return canvas.detector_image()
        hy, hx = self._halo
        source_x = 2*source_x + hx
        source_y = 2*source_y + hy
        combined = np.zeros_like(self._transfers[0])
        geom = self.order.geometry
        shift = doppler - 1.
        shift_min, shift_max = shift.min(), shift.max()
        for idx, w0 in enumerate(self.line_waves):
            # An affine trace and a linearly interpolated response can both be
            # evaluated directly in fractional wavelength shift for every node.
            if self._affine_lines:
                x0, y0, xrate, yrate, bounds, response_shift = self._affine_lines[idx]
                x = (source_x + x0) + xrate*shift
                y = (source_y + y0) + yrate*shift
                amp = np.interp(shift, response_shift, resp.efficiency, left=0., right=0.)
                if shift_min <= bounds[0] or shift_max >= bounds[1]:
                    amp *= geom.offsets(w0*doppler)[2]
            else:
                wave = doppler * w0
                tx, ty, valid = geom.offsets(wave)
                x, y = source_x + 2*tx, source_y + 2*ty
                amp = np.interp(wave, resp.wave_A, resp.efficiency, left=0., right=0.) * valid
            amp *= rates[idx]
            if scales[idx] != 1:
                amp *= max(0., scales[idx])
            # The guard cells lie outside every detector pixel's PSF support.
            np.clip(x, 0, self._subshape[1]-2, out=x)
            np.clip(y, 0, self._subshape[0]-2, out=y)
            grid = np.zeros(self._subshape)
            _deposit_bilinear(grid, x, y, amp, interior=True)
            combined += rfft2(grid) * self._transfers[idx]
        ny, nx = self.shape_yx
        conv = irfft2(combined, s=self._subshape)
        return np.maximum(0., conv[hy:hy+2*ny:2, hx:hx+2*nx:2])


def extract_pv_curve(
    observed_minus_bkg: np.ndarray,
    variance: np.ndarray,
    *,
    line_center_xy_local: tuple[float, float],
    wavelength_A: float,
    dlambda_dp: float,
    trace_slope: float = 0.0,
    continuum_model: np.ndarray | None = None,
    line_half_width_pix: int = 12,
    sideband_gap_pix: int = 3,
    sideband_width_pix: int = 8,
    min_row_snr: float = 2.5,
):
    """Model-independent row-by-row Position-Velocity (PV) centroid extraction.

    Subtracts local continuum (either an explicit ``continuum_model`` or left/right
    spectral sidebands), then fits a weighted 1D Gaussian + linear baseline
    ``A * exp(-0.5 * ((x - mu)/sig)^2) + c0 + c1 * (x - xc0)`` to each
    cross-dispersion row y. Including the linear baseline ``c1`` removes tilted
    continuum ramps introduced by CSST's nonzero trace slope (dy/dx ~ 0.017-0.029)
    and eliminates hard-window clipping bias on extended disks.
    """
    from scipy.optimize import least_squares

    data = np.asarray(observed_minus_bkg, float)
    if continuum_model is not None:
        data = data - np.asarray(continuum_model, float)
    var = np.asarray(variance, float)
    ny, nx = data.shape
    xc0, yc0 = float(line_center_xy_local[0]), float(line_center_xy_local[1])
    ix0 = int(round(xc0))

    max_hw = max(5, min(int(line_half_width_pix), (nx - 6) // 2))
    lo = max(0, ix0 - max_hw)
    hi = min(nx, ix0 + max_hw + 1)
    l_sb0 = max(0, lo - sideband_gap_pix - sideband_width_pix)
    l_sb1 = max(0, lo - sideband_gap_pix)
    r_sb0 = min(nx, hi + sideband_gap_pix)
    r_sb1 = min(nx, hi + sideband_gap_pix + sideband_width_pix)

    x_win = np.arange(lo, hi, dtype=float)
    x_rel = x_win - xc0
    disp_scale = float(dlambda_dp) * math.sqrt(1.0 + float(trace_slope) ** 2)
    kms_per_pix = C_KMS * disp_scale / float(wavelength_A)

    y_off, x_cent, x_err, v_raw, v_err, row_snr, row_flux = [], [], [], [], [], [], []
    for iy in range(ny):
        if continuum_model is not None:
            cont_row = np.zeros_like(x_win)
            sb_var = 0.0
        else:
            sb_x, sb_y = [], []
            if l_sb1 > l_sb0:
                sb_x.append(0.5 * (l_sb0 + l_sb1 - 1))
                sb_y.append(float(np.median(data[iy, l_sb0:l_sb1])))
            if r_sb1 > r_sb0:
                sb_x.append(0.5 * (r_sb0 + r_sb1 - 1))
                sb_y.append(float(np.median(data[iy, r_sb0:r_sb1])))
            if len(sb_x) == 2 and sb_x[1] > sb_x[0]:
                cont_row = sb_y[0] + (sb_y[1] - sb_y[0]) * (x_win - sb_x[0]) / (sb_x[1] - sb_x[0])
                n_sb = max(1, (l_sb1 - l_sb0) + (r_sb1 - r_sb0))
                sb_var = float(np.mean(np.concatenate([var[iy, l_sb0:l_sb1], var[iy, r_sb0:r_sb1]]))) / n_sb
            elif len(sb_x) == 1:
                cont_row = np.full_like(x_win, sb_y[0])
                sb_var = float(np.mean(var[iy, lo:hi])) / max(1, sideband_width_pix)
            else:
                cont_row = np.zeros_like(x_win)
                sb_var = 0.0

        f_row = data[iy, lo:hi] - cont_row
        v_row = np.maximum(var[iy, lo:hi] + sb_var, 1e-6)
        f_sum = float(np.sum(f_row))
        f_err = math.sqrt(float(np.sum(v_row)))
        snr = f_sum / f_err
        if snr < min_row_snr or f_sum <= 0.0:
            continue

        inv_sig = 1.0 / np.sqrt(v_row)
        peak_init = max(float(np.max(f_row)), 1.0)
        sig_init = max(1.5, min(6.0, float(f_sum / (math.sqrt(2.0 * math.pi) * peak_init))))
        bg_init = float(0.5 * (f_row[0] + f_row[-1])) if len(f_row) >= 5 else 0.0
        sl_init = float((f_row[-1] - f_row[0]) / max(x_win[-1] - x_win[0], 1.0)) if len(f_row) >= 5 else 0.0

        def _resid(p):
            amp, mu, sig, c0, c1 = p
            model = amp * np.exp(-0.5 * ((x_win - mu) / sig) ** 2) + c0 + c1 * x_rel
            return (model - f_row) * inv_sig

        try:
            res = least_squares(
                _resid,
                x0=[peak_init, xc0, sig_init, bg_init, sl_init],
                bounds=(
                    [0.0, max(lo + 0.5, xc0 - 5.0), 0.7, -np.inf, -np.inf],
                    [np.inf, min(hi - 1.5, xc0 + 5.0), max(8.0, float(max_hw)), np.inf, np.inf],
                ),
                max_nfev=100,
            )
            xc = float(res.x[1])
            jtj = res.jac.T @ res.jac
            try:
                cov_g = np.linalg.inv(jtj + np.diag([1e-12] * 5))
                xc_var = max(float(cov_g[1, 1]), 1e-6)
            except np.linalg.LinAlgError:
                xc_var = (float(res.x[2]) / max(snr, 1.0)) ** 2
        except Exception:
            pos = np.maximum(f_row, 0.0)
            p_sum = float(np.sum(pos))
            if p_sum <= 0.0:
                continue
            xc = float(np.sum(x_win * pos) / p_sum)
            xc_var = float(np.sum(((x_win - xc) ** 2) * v_row)) / (p_sum ** 2)

        dy_row = iy - yc0
        dx_meas = xc - xc0
        y_off.append(dy_row)
        x_cent.append(xc)
        x_err.append(math.sqrt(max(xc_var, 1e-12)))
        v_raw.append(dx_meas * kms_per_pix)
        v_err.append(math.sqrt(max(xc_var, 1e-12)) * abs(kms_per_pix))
        row_snr.append(snr)
        row_flux.append(f_sum)

    y_arr = np.asarray(y_off, float)
    v_arr = np.asarray(v_raw, float)
    ve_arr = np.asarray(v_err, float)
    snr_arr = np.asarray(row_snr, float)
    f_arr = np.asarray(row_flux, float)

    if len(y_arr) >= 2:
        w_fit = 1.0 / np.maximum(ve_arr ** 2, 1.0)
        s0 = float(np.sum(w_fit))
        sy = float(np.sum(w_fit * y_arr))
        syy = float(np.sum(w_fit * y_arr * y_arr))
        sv = float(np.sum(w_fit * v_arr))
        syv = float(np.sum(w_fit * y_arr * v_arr))
        det = s0 * syy - sy * sy
        if det > 1e-12:
            v_sys_est = (syy * sv - sy * syv) / det
            slope_est = (s0 * syv - sy * sv) / det
            slope_err = math.sqrt(s0 / det)
        else:
            v_sys_est, slope_est, slope_err = float(np.median(v_arr)), 0.0, np.nan
    elif len(y_arr) == 1:
        v_sys_est, slope_est, slope_err = float(v_arr[0]), 0.0, np.nan
    else:
        v_sys_est, slope_est, slope_err = 0.0, 0.0, np.nan

    return {
        'y_offset_pix': y_arr,
        'x_centroid_pix': np.asarray(x_cent, float),
        'x_centroid_err_pix': np.asarray(x_err, float),
        'v_los_raw_km_s': v_arr,
        'v_los_centered_km_s': v_arr - v_sys_est,
        'v_err_km_s': ve_arr,
        'row_snr': snr_arr,
        'row_flux_e': f_arr,
        'v_sys_est_km_s': float(v_sys_est),
        'pv_slope_km_s_per_pix': float(slope_est),
        'pv_slope_err_km_s_per_pix': float(slope_err),
        'kms_per_pix': float(kms_per_pix),
    }


def _profile_amplitudes(data_flat, line_flat, cont_flat, inv_var_flat, fit_bkg=True):
    """Exact 2-variable NNLS for (a_line >= 0, a_cont >= 0) with optional free background."""
    w = inv_var_flat
    if fit_bkg:
        wsum = float(np.sum(w))
        ym = float((data_flat @ w) / wsum)
        lm = float((line_flat @ w) / wsum)
        cm = float((cont_flat @ w) / wsum)
        yc = data_flat - ym
        lc = line_flat - lm
        cc = cont_flat - cm
    else:
        ym = lm = cm = 0.0
        yc, lc, cc = data_flat, line_flat, cont_flat

    yy = float(yc @ (w * yc))
    ll = float(lc @ (w * lc))
    cc2 = float(cc @ (w * cc))
    lc_dot = float(lc @ (w * cc))
    ly = float(lc @ (w * yc))
    cy = float(cc @ (w * yc))

    cands = [
        (0.0, 0.0),
        (max(ly / ll, 0.0) if ll > 1e-300 else 0.0, 0.0),
        (0.0, max(cy / cc2, 0.0) if cc2 > 1e-300 else 0.0),
    ]
    det = ll * cc2 - lc_dot * lc_dot
    if det > max(ll * cc2, 1e-300) * 1e-12:
        a = (ly * cc2 - cy * lc_dot) / det
        b = (cy * ll - ly * lc_dot) / det
        if a >= 0.0 and b >= 0.0:
            cands.append((a, b))

    best_chi2 = math.inf
    best_ab = (0.0, 0.0)
    for a, b in cands:
        chi2 = yy + a * a * ll + b * b * cc2 + 2.0 * a * b * lc_dot - 2.0 * a * ly - 2.0 * b * cy
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_ab = (a, b)
    a, b = best_ab
    bkg = ym - a * lm - b * cm
    return max(0.0, float(best_chi2)), float(a), float(b), float(bkg)


def _linear_constraints(count, bounds=(), priors=()):
    bounds = tuple(bounds) if len(bounds) else ((0.0, np.inf),) * count
    priors = tuple(priors) if len(priors) else (None,) * count
    if len(bounds) != count or len(priors) != count:
        raise ValueError('supply one bound and one prior per contaminant template')
    for lo, hi in bounds:
        if not (lo <= hi and lo < np.inf and hi > -np.inf):
            raise ValueError('invalid contaminant amplitude bounds')
    for prior in priors:
        if prior is not None:
            mu, sigma = prior
            if not np.isfinite(mu) or not sigma > 0:
                raise ValueError('contaminant priors require finite means and positive sigmas')
    return bounds, priors


def _active_pixels(mask, weight):
    good = np.isfinite(weight) & (weight > 0)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != weight.shape:
            raise ValueError('active_mask must be boolean and match the flattened weights')
        good &= mask
    if np.count_nonzero(good) < 4:
        raise ValueError('at least four active pixels with positive weight are required')
    return good


def _weighted_block(y, columns, w, fit_bkg):
    """Eliminate one visit's free sky offset before applying inverse-variance weights."""
    A = np.column_stack(columns)
    if fit_bkg:
        wn = w / w.sum()
        # Subtract a reference before the weighted mean. A constant column
        # (exactly degenerate with sky) then vanishes even at high count levels.
        ref = A[0].copy()
        A -= ref
        offset = wn @ A
        A -= offset
        centered_y = y - y[0]
        y_offset = float(wn @ centered_y)
        centered_y -= y_offset
        ym, means = y[0] + y_offset, ref + offset
    else:
        centered_y = y
        ym, means = 0.0, np.zeros(A.shape[1])
    root = np.sqrt(w)
    return A * root[:, None], centered_y * root, ym, means


def _reduce_linear_system(A, y):
    """Retain the orthogonal residual explicitly, including for rank-deficient A."""
    if A.shape[0] <= A.shape[1] + 4:
        return A, y, 0.0
    Q, R = np.linalg.qr(A, mode='reduced')
    qty = Q.T @ y
    perp = y - Q @ qty
    return R, qty, float(perp @ perp)


def _bounded_profile(A, y, bounds, priors):
    """Profile line, continuum and extra amplitudes, including Gaussian prior rows."""
    rows, targets = [], []
    for j, prior in enumerate(priors, start=2):
        if prior is not None and np.isfinite(prior[1]):
            mu, sigma = prior
            row = np.zeros(A.shape[1])
            row[j] = 1.0 / sigma
            rows.append(row)
            targets.append(mu / sigma)
    if rows:
        A = np.vstack([A, *rows])
        y = np.r_[y, targets]
    R, qty, perp2 = _reduce_linear_system(A, y)
    lo, hi = np.asarray(((0.0, np.inf),) * 2 + bounds).T
    # Zero columns have arbitrary feasible amplitudes. Equality bounds fix a
    # coefficient exactly and are eliminated before calling SciPy's BVLS.
    coeff = np.clip(np.zeros_like(lo), lo, hi)
    free = (lo < hi) & np.any(R != 0, axis=0)
    if free.any():
        rhs = qty - R[:, ~free] @ coeff[~free]
        matrix = R[:, free]
        limits = lo[free], hi[free]
        try:
            result = lsq_linear(matrix, rhs, bounds=limits, method='bvls')
        except np.linalg.LinAlgError:
            result = None
        if result is None or not result.success:
            result = lsq_linear(matrix, rhs, bounds=limits, method='trf')
        if not result.success:
            raise RuntimeError(f'bounded template fit failed: {result.message}')
        coeff[free] = result.x
    residual = qty - R @ coeff
    return float(residual @ residual + perp2), coeff


def _profile_linear_templates(
    data_flat: np.ndarray, line_flat: np.ndarray, cont_flat: np.ndarray, inv_var_flat: np.ndarray,
    *, extra_templates: tuple[np.ndarray, ...] = (), extra_bounds: tuple[tuple[float, float], ...] = (),
    extra_priors: tuple[tuple[float, float] | None, ...] = (), fit_bkg: bool = True,
    active_mask: np.ndarray | None = None,
) -> tuple[float, float, float, float, np.ndarray]:
    """Profile a single stamp. Return penalized chi-square, amplitudes, sky and extras."""
    if not extra_templates and active_mask is None:
        return (*_profile_amplitudes(data_flat, line_flat, cont_flat, inv_var_flat, fit_bkg),
                np.empty(0, float))
    m = _active_pixels(active_mask, inv_var_flat)
    y, line, cont, w = data_flat[m], line_flat[m], cont_flat[m], inv_var_flat[m]
    if not extra_templates:
        return (*_profile_amplitudes(y, line, cont, w, fit_bkg), np.empty(0, float))
    bounds, priors = _linear_constraints(len(extra_templates), extra_bounds, extra_priors)
    extras = [t[m] for t in extra_templates]
    if not any(t.any() for t in extras):
        # Exactly recover the legacy two-column profile even at very high counts.
        chi2, a, b, bkg = _profile_amplitudes(y, line, cont, w, fit_bkg)
        coeff = np.array([np.clip(p[0] if p is not None else 0.0, lo, hi)
                          for (lo, hi), p in zip(bounds, priors)])
        return chi2 + _prior_cost(coeff, priors), a, b, bkg, coeff
    A, yw, ym, means = _weighted_block(y, [line, cont, *extras], w, fit_bkg)
    chi2, coeff = _bounded_profile(A, yw, bounds, priors)
    return chi2, float(coeff[0]), float(coeff[1]), float(ym - means @ coeff), coeff[2:]


def _prior_cost(coeff, priors):
    return sum(((c - p[0]) / p[1]) ** 2 for c, p in zip(coeff, priors) if p is not None)


@dataclass
class _FitPixels:
    """Per-visit flat templates and inclusion mask; extra variance is in image coordinates."""
    mask: np.ndarray | None
    templates: tuple
    bounds: tuple
    priors: tuple
    variance: np.ndarray | None

    @classmethod
    def from_visit(cls, shape, *, pixel_mask=None, contaminant_templates=None,
                   contaminant_bounds=None, contaminant_priors=None, contaminant_variance_e=None):
        mask = None
        if pixel_mask is not None:
            m = np.asarray(pixel_mask)
            if m.shape != shape or m.dtype != bool or m.sum() < 4:
                raise ValueError('pixel_mask must match the stamp and include at least four pixels')
            mask = m.ravel()
        templates = []
        for img in (() if contaminant_templates is None else contaminant_templates):
            t = np.asarray(img, float)
            if t.shape != shape or not np.isfinite(t.ravel() if mask is None else t.ravel()[mask]).all():
                raise ValueError('contaminant templates must match the stamp and be finite on active pixels')
            templates.append(t.ravel())
        for values in (contaminant_bounds, contaminant_priors):
            if values is not None and len(values) != len(templates):
                raise ValueError('expected one bound/prior per contaminant template')
        bounds, priors = _linear_constraints(len(templates),
                                            () if contaminant_bounds is None else contaminant_bounds,
                                            () if contaminant_priors is None else contaminant_priors)
        variance = None
        if contaminant_variance_e is not None:
            variance = np.asarray(contaminant_variance_e, float)
            if variance.shape != shape or not np.isfinite(variance).all() or (variance < 0).any():
                raise ValueError('contaminant_variance_e must be finite, nonnegative and match the stamp')
        return cls(mask, tuple(templates), bounds, priors, variance)

    def contaminant_image(self, coeff, shape):
        image = np.zeros(shape)
        for c, t in zip(coeff, self.templates):
            image += c * t.reshape(shape)
        return image

    def clip(self, data, model, variance, threshold):
        active = np.arange(data.size) if self.mask is None else np.flatnonzero(self.mask)
        z = np.abs((data.ravel()[active] - model.ravel()[active]) / np.sqrt(variance.ravel()[active]))
        keep = z <= threshold
        minimum = min(active.size, max(16, int(0.4 * active.size)))
        if keep.sum() < minimum:
            keep[np.argsort(z, kind='stable')[:minimum]] = True
        self.mask = np.zeros(data.size, dtype=bool)
        self.mask[active[keep]] = True


def _initial_variance(data, continuum, mask, floor):
    active = slice(None) if mask is None else mask
    if not (np.isfinite(data.ravel()[active]).all() and np.isfinite(continuum.ravel()[active]).all()):
        raise ValueError('science data and continuum must be finite on included pixels')
    if mask is None:
        smooth = gaussian_filter(data, sigma=1.0)
    else:
        # Excluded pixels (including NaNs) must not leak into nearby IRLS weights.
        m = mask.reshape(data.shape)
        norm = gaussian_filter(m.astype(float), sigma=1.0)
        smooth = gaussian_filter(np.where(m, data, 0.0), sigma=1.0) / np.where(norm > 0, norm, 1)
    return np.maximum(smooth, 0.0) + floor


def _check_clip(threshold):
    if threshold is not None and not (np.isfinite(threshold) and threshold > 0):
        raise ValueError('robust_sigma_clip must be finite and positive')


# Default realistic physical priors (in parameter units)
DEFAULT_PRIORS = {
    'sii_scale_bounds': (0., 4.),
    'sii_scale_prior_center': 1.,
    'sii_scale_prior_sigma': np.inf,
    'nii_scale_bounds': (0.0, 4.0),
    'nii_scale_prior_center': 1.0,
    'nii_scale_prior_sigma': np.inf,
    'vproj_bounds': (-450.0, 450.0),
    'log_rt_over_re_bounds': (math.log(0.15), math.log(3.0)),
    'log_rt_over_re_prior_center': math.log(0.70),
    'log_rt_over_re_prior_sigma': 0.85,  # weak physical disk prior; set None/inf for flat
    'v_sys_bounds': (-350.0, 350.0),
    'v_sys_prior_sigma': np.inf,  # flat on systemic velocity / wavelength zero point
    'sigma_v_bounds': (5.0, 150.0),
    'sigma_v_prior_center': 35.0,
    'sigma_v_prior_sigma': 40.0,
    'log_re_ratio_bounds': (math.log(0.55), math.log(1.80)),
    'log_re_ratio_prior_sigma': 0.25,  # ~25% gas vs stellar continuum Re prior
    'delta_pa_bounds': (-35.0, 35.0),
    'delta_pa_prior_sigma': 10.0,  # ~10 deg gas vs stellar PA prior from CSST 0.15" imaging
}


def _nested_null_log_rt(cfg):
    if not cfg['vproj_bounds'][0] <= 0 <= cfg['vproj_bounds'][1]:
        raise ValueError('vproj_bounds must include zero for a nested null')
    center = (cfg['log_rt_over_re_prior_center'] if np.isfinite(cfg['log_rt_over_re_prior_sigma'])
              else math.log(0.7))
    return float(np.clip(center, *cfg['log_rt_over_re_bounds']))


class _FitExtras:
    """Shared layout for optional line ratios and detector registrations."""

    def __init__(self, cfg, bounds, scales, nii, sii, fit_xy, prior, n_visits):
        self.cfg = cfg
        self.ratios = {}
        self.bounds = list(bounds)
        self.scales = list(scales)
        self.sigmas = []
        self.steps = []
        for key, enabled in [('nii_scale', nii), ('sii_scale', sii)]:
            if enabled:
                self.ratios[key] = len(self.bounds)
                self.bounds.append(cfg[key+'_bounds'])
                self.scales.append(.5)
                self.steps.append(.02)
                self.sigmas.append(cfg[key+'_prior_sigma'])
        self.xy_start = len(self.bounds)
        self.fit_xy = fit_xy
        if fit_xy:
            self.bounds.extend([(-np.inf, np.inf)]*(2*n_visits))
            self.scales.extend([.5]*(2*n_visits))
            self.steps.extend([.005]*(2*n_visits))
            self.sigmas.extend(np.repeat(_offset_sigmas(prior, n_visits), 2))

    def initialize(self, p):
        for key, j in self.ratios.items():
            p[j] = np.clip(self.cfg[key+'_prior_center'], *self.bounds[j])

    def xy(self, p, k):
        start = self.xy_start+2*k
        return tuple(map(float, p[start:start+2])) if self.fit_xy else (0., 0.)

    def kwargs(self, p, k):
        result = {key: float(p[j]) for key, j in self.ratios.items()}
        if self.fit_xy:
            result['dx_pix'], result['dy_pix'] = self.xy(p, k)
        return result

    def continuum(self, p, k, template):
        return shift_image_cubic(template, self.xy(p, k)) if self.fit_xy else template

    def penalty(self, p):
        cost = 0.
        for key, j in self.ratios.items():
            sigma = self.cfg[key+'_prior_sigma']
            if np.isfinite(sigma):
                cost += ((p[j]-self.cfg[key+'_prior_center'])/sigma)**2
        if self.fit_xy:
            cost += np.sum((p[self.xy_start:]/self.sigmas[len(self.ratios):])**2)
        return cost

    def results(self, p, cov=None):
        results = {}
        for key in ('nii_scale', 'sii_scale'):
            j = self.ratios.get(key)
            results[key] = 1. if j is None else float(p[j])
            results[key+'_err'] = (float(np.sqrt(cov[j, j])) if j is not None and cov is not None
                                   and cov[j, j] > 0 else np.nan)
        return results


def _extend_velocity_bounds(cfg, limit):
    if not 0 < limit < np.inf:
        raise ValueError('v_sys_search_limit_km_s must be positive and finite')
    lo, hi = cfg['v_sys_bounds']
    cfg['v_sys_bounds'] = min(lo, -limit), max(hi, limit)


def _fit_diagnostics(renderer, vproj, rt, lre, ok, null_ok, early, amplitude):
    star = renderer.stellar_re_pixel
    gas = renderer.base_morphology.re_pixel * math.exp(lre)
    return dict(re_star_pixel=star, re_gas_pixel=gas, rt_over_re_star=rt/star, rt_over_re_gas=rt/gas,
                v2re_star_km_s=float(_rotation_curve_eval(2*star, vproj, rt, renderer.rotation_profile)),
                v2re_gas_km_s=float(_rotation_curve_eval(2*gas, vproj, rt, renderer.rotation_profile)),
                optimizer_success=bool(ok), null_optimizer_success=bool(null_ok),
                early_stopped=bool(early), bad_fit=bool(not ok or not null_ok or amplitude <= 1.e-10))


def _fit_errors(p, bounds, steps, sigmas, render_pair, pixels, weights, lines, conts,
                independent, radii, re_star, profile, enabled):
    """Full weighted model Jacobian, including linear and per-pixel nuisance terms."""
    if not enabled or max(lines) <= 1.e-10:
        return dict.fromkeys(('vproj_err_km_s', 'v2re_err_km_s', 'vproj_err_conditional_km_s',
                              'vproj_err_marginal_km_s', 'v2re_err_conditional_km_s',
                              'v2re_err_marginal_km_s'), np.nan) | {
                                  'projected_curve_err_km_s': np.full_like(radii, np.nan).tolist()}, None
    n = len(p)
    amp_count = 2*len(pixels) if independent else 2
    sky = n + amp_count
    extra = sky + len(pixels)
    size = extra + sum(len(pix.templates) for pix in pixels)
    h = np.zeros((size, size))
    for k, pix in enumerate(pixels):
        active = slice(None) if pix.mask is None else pix.mask
        w = np.sqrt(weights[k][active])
        jac = np.zeros((w.size, size))
        for j, (step, (lo, hi)) in enumerate(zip(steps, bounds, strict=True)):
            plus, minus = p.copy(), p.copy()
            plus[j], minus[j] = min(hi, p[j]+step), max(lo, p[j]-step)
            if plus[j] <= minus[j]:
                continue
            lp, cp = render_pair(plus, k)
            lm, cm = render_pair(minus, k)
            column = (lines[k]*(lp-lm)+conts[k]*(cp-cm))/(plus[j]-minus[j])
            jac[:, j] = column.ravel()[active]
        line, cont = render_pair(p, k)
        idx = n + (2*k if independent else 0)
        jac[:, idx] = line.ravel()[active]
        jac[:, idx+1] = cont.ravel()[active]
        jac[:, sky+k] = 1.
        for template, (lo, hi), prior in zip(pix.templates, pix.bounds, pix.priors):
            if lo < hi:
                jac[:, extra] = template[active]
                if prior is not None:
                    h[extra, extra] += 1./prior[1]**2
            extra += 1
        jac *= w[:, None]
        h += jac.T @ jac
    for j, sigma in enumerate(sigmas):
        if np.isfinite(sigma) and sigma > 0:
            h[j, j] += 1./sigma**2
    errors = _velocity_errors(h, p[0], re_star*math.exp(p[1]), np.r_[radii, 2*re_star], profile)
    return errors, _scaled_inverse(h)[:n, :n]


def fit_kinematics_2d(
    observed_minus_bkg: np.ndarray,
    *,
    background_e: float,
    read_noise_e: float,
    renderer: FastMultiLineRenderer,
    continuum_template: np.ndarray,
    nuisance_mode: str = 'realistic',
    priors: dict | None = None,
    curve_radii_over_re: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    compute_covariance: bool = True,
    use_irls: bool = True,
    rt_prior: bool = False,
    pixel_mask: np.ndarray | None = None,
    contaminant_templates: list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
    contaminant_priors: list[tuple[float, float] | None] | tuple[tuple[float, float] | None, ...] | None = None,
    contaminant_bounds: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
    contaminant_variance_e: np.ndarray | None = None,
    robust_sigma_clip: float | None = None,
    fit_nii_ratio: bool = False,
    fit_sii_ratio: bool = False,
    blind_vsys_search: bool = False,
    fit_xy_offset: bool = False,
    xy_offset_prior_sigma_pix: float | None = None,
    v_sys_search_limit_km_s: float = 1800.,
):
    """Continuous 2D forward-modeling fit of a rotating disk emission line.

    Parameters
    ----------
    observed_minus_bkg : 2D ndarray
        Background-subtracted science stamp (electrons/pixel).
    background_e, read_noise_e : float
        Public sky+dark background (e-/pix) and effective read noise (e-/pix).
    renderer : FastMultiLineRenderer
        Source-plane emission-line renderer built from public morphology & order.
    continuum_template : 2D ndarray
        Unit-normalized continuum model image on the same stamp.
    nuisance_mode : {'realistic', 'free_kinematics', 'oracle_fixed'}
        - ``realistic``: frees (vproj, log_rt, v_sys, sigma_v, log_re_ratio, delta_pa).
        - ``free_kinematics``: frees (vproj, log_rt, v_sys, sigma_v); morphology fixed.
        - ``oracle_fixed``: frees only (vproj, log_rt) (v1 comparison baseline).
    fit_nii_ratio : bool
        Fit a multiplier on the template [N II] doublet flux in both hypotheses.
    fit_sii_ratio : bool
        Fit one multiplier for both [S II] lines, also in the null model.
    blind_vsys_search, fit_xy_offset : bool
        Search signed systemic velocity in km/s and/or fit detector registration
        with an optional isotropic zero-centered prior in pixels.
    rt_prior : bool
        If True, applies weak Gaussian prior on log(Rt/Re); default False (flat).
    pixel_mask, robust_sigma_clip : boolean image, optional positive float
        True includes a pixel. Optional clipping uses the first null fit once.
    contaminant_templates, contaminant_bounds, contaminant_priors : sequences
        Additive electron images with bounded amplitudes and optional (mean, sigma)
        Gaussian priors. The reported objectives include all prior penalties.
    contaminant_variance_e : 2D ndarray, optional
        Additional electron-count variance, e.g. shot noise from a removed neighbor.
    """
    if not isinstance(fit_nii_ratio, (bool, np.bool_)):
        raise ValueError('fit_nii_ratio must be boolean')
    if fit_nii_ratio and not renderer._nii_lines.any():
        raise ValueError('fit_nii_ratio=True requires an Halpha+[N II] renderer with [N II] lines')
    if not isinstance(fit_sii_ratio, (bool, np.bool_)):
        raise ValueError('fit_sii_ratio must be boolean')
    if fit_sii_ratio and not renderer._sii_lines.any():
        raise ValueError('fit_sii_ratio requires [S II] lines')
    t0 = time.perf_counter()
    data = np.asarray(observed_minus_bkg, float)
    cont = np.asarray(continuum_template, float)
    if data.shape != renderer.shape_yx or cont.shape != renderer.shape_yx:
        raise ValueError('data, continuum_template, and renderer shapes must match')
    var_floor = float(background_e) + float(read_noise_e) ** 2
    if not np.isfinite(var_floor) or var_floor <= 0:
        raise ValueError('background_e + read_noise_e^2 must be positive')
    _check_clip(robust_sigma_clip)
    pixels = _FitPixels.from_visit(data.shape, pixel_mask=pixel_mask, contaminant_templates=contaminant_templates,
                                   contaminant_priors=contaminant_priors, contaminant_bounds=contaminant_bounds,
                                   contaminant_variance_e=contaminant_variance_e)
    if pixels.variance is not None:
        var_floor = var_floor + pixels.variance

    cfg = dict(DEFAULT_PRIORS)
    if priors:
        cfg.update(priors)
    if not rt_prior:
        cfg['log_rt_over_re_prior_sigma'] = np.inf

    # Stage 1 variance: lightly smoothed public data prevents single-pixel Mighell bias
    var1 = _initial_variance(data, cont, pixels.mask, var_floor)

    data_flat = data.ravel()
    re0 = renderer.stellar_re_pixel
    if blind_vsys_search:
        _extend_velocity_bounds(cfg, v_sys_search_limit_km_s)

    # Parameter vector schema per nuisance_mode
    if nuisance_mode == 'realistic':
        # [vproj, log_rt_over_re, v_sys, sigma_v, log_re_ratio, delta_pa]
        param_names = ('vproj_km_s', 'log_rt_over_re', 'v_sys_km_s', 'sigma_v_km_s', 'log_re_ratio', 'delta_pa_deg')
        bounds = [
            cfg['vproj_bounds'], cfg['log_rt_over_re_bounds'], cfg['v_sys_bounds'],
            cfg['sigma_v_bounds'], cfg['log_re_ratio_bounds'], cfg['delta_pa_bounds'],
        ]
        scales = np.array([150.0, 0.7, 80.0, 35.0, 0.25, 10.0])
    elif nuisance_mode == 'free_kinematics':
        param_names = ('vproj_km_s', 'log_rt_over_re', 'v_sys_km_s', 'sigma_v_km_s')
        bounds = [cfg['vproj_bounds'], cfg['log_rt_over_re_bounds'], cfg['v_sys_bounds'], cfg['sigma_v_bounds']]
        scales = np.array([150.0, 0.7, 80.0, 35.0])
    elif nuisance_mode == 'oracle_fixed':
        param_names = ('vproj_km_s', 'log_rt_over_re')
        bounds = [cfg['vproj_bounds'], cfg['log_rt_over_re_bounds']]
        scales = np.array([150.0, 0.7])
    else:
        raise ValueError(f'Unknown nuisance_mode {nuisance_mode!r}')

    if blind_vsys_search and nuisance_mode == 'oracle_fixed':
        param_names += ('v_sys_km_s',)
        bounds.append(cfg['v_sys_bounds'])
        scales = np.append(scales, 80.)
    n_phys = len(param_names)
    extras = _FitExtras(cfg, bounds, scales, fit_nii_ratio, fit_sii_ratio,
                        fit_xy_offset, xy_offset_prior_sigma_pix, 1)
    bounds, scales = extras.bounds, np.asarray(extras.scales)
    n_par = len(bounds)
    null_free = list(range(2, n_par))
    extended = bool(extras.ratios or fit_xy_offset or blind_vsys_search)
    lo_b = np.array([b[0] for b in bounds], float)
    hi_b = np.array([b[1] for b in bounds], float)

    null_log_rt = _nested_null_log_rt(cfg) if extended else math.log(0.7)

    def _unpack(p):
        vproj = float(p[0])
        rt = re0 * math.exp(float(p[1]))
        v_sys = float(p[2]) if n_phys > 2 else 0.0
        sig_v = float(p[3]) if n_phys > 3 else 30.0
        lre = float(p[4]) if n_phys > 4 else 0.0
        dpa = float(p[5]) if n_phys > 5 else 0.0
        return vproj, rt, v_sys, sig_v, lre, dpa

    def _penalty(p, *, is_null=False):
        pen = 0.0
        if (extended or not is_null) and np.isfinite(cfg['log_rt_over_re_prior_sigma']):
            pen += ((p[1] - cfg['log_rt_over_re_prior_center']) / cfg['log_rt_over_re_prior_sigma']) ** 2
        if n_phys > 2 and np.isfinite(cfg['v_sys_prior_sigma']):
            pen += (p[2] / cfg['v_sys_prior_sigma']) ** 2
        if n_phys > 3 and np.isfinite(cfg['sigma_v_prior_sigma']):
            pen += ((p[3] - cfg['sigma_v_prior_center']) / cfg['sigma_v_prior_sigma']) ** 2
        if n_phys > 4 and np.isfinite(cfg['log_re_ratio_prior_sigma']):
            pen += (p[4] / cfg['log_re_ratio_prior_sigma']) ** 2
        if n_phys > 5 and np.isfinite(cfg['delta_pa_prior_sigma']):
            pen += (p[5] / cfg['delta_pa_prior_sigma']) ** 2
        return float(pen + extras.penalty(p))

    def _render(p, is_null=False):
        vproj, rt, v_sys, sig_v, lre, dpa = _unpack(p)
        return renderer.render(
            vproj_km_s=0.0 if is_null else vproj,
            rt_pixel=rt,
            v_sys_km_s=v_sys,
            sigma_v_km_s=sig_v,
            log_re_ratio=lre,
            delta_pa_deg=dpa,
            **extras.kwargs(p, 0),
        )

    def _eval_obj(p, inv_var_flat, *, is_null=False):
        img = _render(p, is_null)
        total, a, b, bkg, coeff = _profile_linear_templates(
            data_flat, img.ravel(), extras.continuum(p, 0, cont).ravel(), inv_var_flat, active_mask=pixels.mask,
            extra_templates=pixels.templates, extra_bounds=pixels.bounds, extra_priors=pixels.priors)
        q = total + _penalty(p, is_null=is_null)
        return q, max(0.0, total - _prior_cost(coeff, pixels.priors)), a, b, bkg, img, coeff

    def _fit_null(inv_var_flat, p0_full):
        if not null_free:
            p_null = p0_full.copy()
            p_null[0] = 0.0
            p_null[1] = null_log_rt
            return p_null, *_eval_obj(p_null, inv_var_flat, is_null=True), True
        z0 = p0_full[null_free] / scales[null_free]
        zb = [(lo_b[i] / scales[i], hi_b[i] / scales[i]) for i in null_free]

        def fun_null(z):
            p = p0_full.copy()
            p[0] = 0.0
            p[1] = null_log_rt
            p[null_free] = z * scales[null_free]
            return _eval_obj(p, inv_var_flat, is_null=True)[0]

        res = minimize(fun_null, z0, method='L-BFGS-B', bounds=zb,
                       jac='3-point' if extended else None,
                       options={'ftol': 1e-7, 'gtol': 1e-3, 'eps': 1e-3, 'maxiter': 150 if extended else 55})
        p_null = p0_full.copy()
        p_null[0] = 0.0
        p_null[1] = null_log_rt
        p_null[null_free] = res.x * scales[null_free]
        return p_null, *_eval_obj(p_null, inv_var_flat, is_null=True), bool(res.success or res.status == 0)

    # Initial neutral vector
    p_init = np.zeros(n_par, float)
    extras.initialize(p_init)
    p_init[1] = null_log_rt
    if n_phys > 3:
        p_init[3] = cfg['sigma_v_prior_center']

    if blind_vsys_search:
        initial_weights = 1./var1.ravel()

        def cost(v):
            trial = p_init.copy()
            trial[2] = v
            return _eval_obj(trial, initial_weights, is_null=True)[0]

        _, p_init[2] = _velocity_search(cost, v_sys_search_limit_km_s)

    # Step 1: Fit null model under stage-1 smoothed variance, then build unbiased model variance!
    stage1 = _fit_null(1.0 / var1.ravel(), p_init)
    p_null1, _, _, a_n1, b_n1, bkg_n1, img_n1, coeff_n1, _ = stage1
    if use_irls or robust_sigma_clip is not None:
        model_null1 = a_n1 * img_n1 + b_n1 * extras.continuum(p_null1, 0, cont) + bkg_n1
        if pixels.templates:
            model_null1 += pixels.contaminant_image(coeff_n1, data.shape)
    var_final = np.maximum(model_null1, 0.0) + var_floor if use_irls else var1
    inv_var = 1.0 / var_final.ravel()
    if robust_sigma_clip is not None:
        pixels.clip(data, model_null1, var_final, robust_sigma_clip)
    final_null = _fit_null(inv_var, p_null1) if use_irls or robust_sigma_clip is not None else stage1
    p_null, q_null, chi2_null, a_null, b_null, bkg_null, img_null, coeff_null, ok_null = final_null

    # Step 2: Multi-start continuous rotating fit (symmetric signed starts + nested null baseline)
    zb_full = [(lo_b[i] / scales[i], hi_b[i] / scales[i]) for i in range(n_par)]
    neg_probes = []
    for v_probe in (-220.0, -100.0):
        pp = p_null.copy(); pp[0] = v_probe; pp[1] = null_log_rt
        neg_probes.append((_eval_obj(pp, inv_var, is_null=False)[0], v_probe))
    pos_probes = []
    for v_probe in (100.0, 220.0):
        pp = p_null.copy(); pp[0] = v_probe; pp[1] = null_log_rt
        pos_probes.append((_eval_obj(pp, inv_var, is_null=False)[0], v_probe))
    starts = []
    for v_start in (min(neg_probes)[1], min(pos_probes)[1]):
        ps = p_null.copy()
        ps[0] = v_start
        ps[1] = null_log_rt
        starts.append(ps)

    def fun_rot(z):
        p = z * scales
        return _eval_obj(p, inv_var, is_null=False)[0]

    best_p = p_null.copy()
    best_q = q_null
    best_ok = ok_null
    optimizer_ok, early, optimizer_q = False, False, np.inf
    for ps in starts:
        z0 = np.clip(ps / scales, [b[0] for b in zb_full], [b[1] for b in zb_full])
        res = minimize(fun_rot, z0, method='L-BFGS-B', bounds=zb_full,
                       jac='3-point' if extended else None,
                       options={'ftol': 1e-7, 'gtol': 1e-3, 'eps': 1e-3, 'maxiter': 150 if extended else 55})
        cand_p = res.x * scales
        cand_q = float(res.fun)
        if cand_q < best_q:
            best_q = cand_q
            best_p = cand_p
            best_ok = True
        if res.fun < optimizer_q:
            optimizer_ok, early, optimizer_q = res.success, res.status == 1, res.fun

    q_rot, chi2_rot, a_rot, b_rot, bkg_rot, img_rot, coeff_rot = _eval_obj(best_p, inv_var, is_null=False)
    # Protect exact nesting
    if q_rot > q_null:
        best_p = p_null.copy()
        q_rot, chi2_rot, a_rot, b_rot, bkg_rot, img_rot, coeff_rot = final_null[1:-1]

    vproj_fit, rt_fit, vsys_fit, sigv_fit, lre_fit, dpa_fit = _unpack(best_p)
    delta_q = max(0.0, float(q_null - q_rot))
    radii_pix = re0 * np.asarray(curve_radii_over_re, float)
    curve_fit = _rotation_curve_eval(radii_pix, vproj_fit, rt_fit, renderer.rotation_profile)
    v2re_fit = float(_rotation_curve_eval(2.0 * re0, vproj_fit, rt_fit, renderer.rotation_profile))

    steps = [5., .05, 5., 2., .02, 1.][:n_phys] + extras.steps
    sigmas = [np.inf, cfg['log_rt_over_re_prior_sigma'], cfg['v_sys_prior_sigma'],
              cfg['sigma_v_prior_sigma'], cfg['log_re_ratio_prior_sigma'],
              cfg['delta_pa_prior_sigma']][:n_phys] + extras.sigmas
    errors, cov = _fit_errors(
        best_p, bounds, steps, sigmas, lambda p, k: (_render(p), extras.continuum(p, k, cont)),
        [pixels], [inv_var], [a_rot], [b_rot], False, radii_pix, re0, renderer.rotation_profile,
        compute_covariance)

    contaminant_model = pixels.contaminant_image(coeff_rot, data.shape)
    model_rot = a_rot * img_rot + b_rot * extras.continuum(best_p, 0, cont) + bkg_rot + contaminant_model
    model_null = a_null * img_null + b_null * extras.continuum(p_null, 0, cont) + bkg_null + pixels.contaminant_image(coeff_null, data.shape)
    used = np.ones(data.shape, bool) if pixels.mask is None else pixels.mask.reshape(data.shape).copy()
    v_at_bound = bool(abs(vproj_fit - lo_b[0]) < 1.0 or abs(vproj_fit - hi_b[0]) < 1.0)
    rt_at_bound = bool(abs(best_p[1] - lo_b[1]) < 1e-3 or abs(best_p[1] - hi_b[1]) < 1e-3)

    return {
        'status': 'ok' if (best_ok and a_rot > 1e-10) else ('flat_velocity' if best_ok else 'fit_failed'),
        'nuisance_mode': nuisance_mode,
        **extras.results(best_p, cov),
        **_fit_diagnostics(renderer, vproj_fit, rt_fit, lre_fit, optimizer_ok, ok_null, early, a_rot),
        **errors,
        'xy_offset_pix': extras.xy(best_p, 0),
        'vproj_km_s': vproj_fit,
        'rt_pixel': rt_fit,
        'rt_over_re': rt_fit / re0,
        'v2re_km_s': v2re_fit,
        'v_sys_km_s': vsys_fit,
        'sigma_v_km_s': sigv_fit,
        'gas_re_ratio': math.exp(lre_fit),
        'gas_pa_offset_deg': dpa_fit,
        'line_amplitude': a_rot,
        'continuum_amplitude': b_rot,
        'background_offset_e': bkg_rot,
        'chi2_rot': chi2_rot,
        'chi2_null': chi2_null,
        'objective_rot': q_rot,
        'objective_null': q_null,
        'delta_chi2_rot': delta_q,
        'velocity_boundary': v_at_bound,
        'rt_boundary': rt_at_bound,
        'curve_radii_pixel': radii_pix.tolist(),
        'projected_curve_km_s': curve_fit.tolist(),
        'model_rot': model_rot,
        'model_null': model_null,
        'contaminant_amplitudes': coeff_rot.tolist(),
        'contaminant_model': contaminant_model,
        'pixel_mask_used': used,
        'n_valid_pixels': int(used.sum()),
        'masked_fraction': 1.0 - float(used.mean()),
        'variance_used': var_final,
        'fit_seconds': time.perf_counter() - t0,
    }


def _profile_visit_blocks(data, images, continuum, weights, pixels):
    """Stack two shared columns and disjoint neighbor columns after profiling each sky."""
    offsets = 2 + np.r_[0, np.cumsum([len(p.templates) for p in pixels], dtype=int)]
    blocks, targets, means = [], [], []
    perp2 = 0.0
    for k, p in enumerate(pixels):
        m = _active_pixels(p.mask, weights[k])
        cols = [images[k].ravel()[m], continuum[k][m], *(t[m] for t in p.templates)]
        A, y, ym, am = _weighted_block(data[k][m], cols, weights[k][m], True)
        R, qty, loss = _reduce_linear_system(A, y)
        block = np.zeros((R.shape[0], offsets[-1]))
        block[:, :2] = R[:, :2]
        block[:, offsets[k]:offsets[k+1]] = R[:, 2:]
        blocks.append(block)
        targets.append(qty)
        means.append((ym, am))
        perp2 += loss
    bounds = tuple(b for p in pixels for b in p.bounds)
    priors = tuple(v for p in pixels for v in p.priors)
    total, coeff = _bounded_profile(np.vstack(blocks), np.concatenate(targets), bounds, priors)
    total += perp2
    extras = [coeff[i:j] for i, j in zip(offsets[:-1], offsets[1:])]
    bkgs = [float(ym - am[:2] @ coeff[:2] - am[2:] @ c) for (ym, am), c in zip(means, extras)]
    chi2 = max(0.0, total - _prior_cost(coeff[2:], priors))
    return total, chi2, float(coeff[0]), float(coeff[1]), bkgs, extras


def fit_multiroll_kinematics_2d(
    visits: list[dict],
    *,
    nuisance_mode: str = 'realistic',
    priors: dict | None = None,
    curve_radii_over_re: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    free_per_visit_vsys: bool = True,
    rt_prior: bool = False,
    robust_sigma_clip: float | None = None,
    independent_visit_amplitudes: bool = False,
    fit_nii_ratio: bool = False,
    fit_sii_ratio: bool = False,
    blind_vsys_search: bool = False,
    fit_visit_offsets: bool = False,
    visit_offset_prior_sigma_pix: float | tuple[float, ...] | None = None,
    v_sys_search_limit_km_s: float = 1800.,
    compute_covariance: bool = False,
):
    """Jointly fit K >= 2 independent slitless roll visits of the same galaxy.

    Each visit dict contains:
        ``observed_minus_bkg``, ``background_e``, ``read_noise_e``,
        ``renderer`` (FastMultiLineRenderer built at that visit's detector PA),
        ``continuum_template``.
        Optional pixel_mask, contaminant_templates, contaminant_bounds,
        contaminant_priors and contaminant_variance_e apply to that visit.
        Clipping uses its initial null fit and is frozen for the joint comparison.

    Visits share (vproj, log_rt, sigma_v, log_re_ratio, delta_pa). The first
    visit defines the reference Re in pixels for rt and the reported curve.
    Line and continuum amplitudes are shared by default. Set
    independent_visit_amplitudes for distinct line complexes or epoch fluxes.
    The scalar amplitude summaries are arithmetic means over the visits.
    fit_nii_ratio fits one shared multiplier on the template [N II] doublet flux.
    fit_sii_ratio similarly frees the [S II] doublet. Blind search initializes
    the systemic velocity in km/s. Optional detector shifts have independent
    zero-centered Gaussian priors in pixels. Set compute_covariance for local
    errors marginalized over all fitted nuisance parameters.
    Each visit has its own sky offset and optional wavelength zero-point shift.
    """
    if not isinstance(fit_nii_ratio, (bool, np.bool_)):
        raise ValueError('fit_nii_ratio must be boolean')
    if fit_nii_ratio and not any(vis['renderer']._nii_lines.any() for vis in visits):
        raise ValueError('fit_nii_ratio=True requires at least one Halpha+[N II] visit renderer')
    if not isinstance(fit_sii_ratio, (bool, np.bool_)):
        raise ValueError('fit_sii_ratio must be boolean')
    if fit_sii_ratio and not any(vis['renderer']._sii_lines.any() for vis in visits):
        raise ValueError('fit_sii_ratio requires [S II] lines')
    t0 = time.perf_counter()
    if len(visits) < 2:
        raise ValueError('Multi-roll fitting requires at least 2 visits')
    if not isinstance(independent_visit_amplitudes, (bool, np.bool_)):
        raise ValueError('independent_visit_amplitudes must be boolean')

    cfg = dict(DEFAULT_PRIORS)
    if priors:
        cfg.update(priors)
    if not rt_prior:
        cfg['log_rt_over_re_prior_sigma'] = np.inf

    n_visits = len(visits)
    re0 = visits[0]['renderer'].stellar_re_pixel
    if blind_vsys_search:
        _extend_velocity_bounds(cfg, v_sys_search_limit_km_s)

    # Build stage-1 smoothed variances and unbiased null variances per visit
    inv_vars = []
    data_flats = []
    cont_flats = []
    pixels = []
    floors = []
    _check_clip(robust_sigma_clip)
    for vis in visits:
        d = np.asarray(vis['observed_minus_bkg'], float)
        c = np.asarray(vis['continuum_template'], float)
        if d.shape != vis['renderer'].shape_yx or c.shape != d.shape:
            raise ValueError('visit data, continuum and renderer shapes must match')
        p = _FitPixels.from_visit(d.shape, **{key: vis.get(key) for key in (
            'pixel_mask', 'contaminant_templates', 'contaminant_priors', 'contaminant_bounds',
            'contaminant_variance_e')})
        pixels.append(p)
        vf = float(vis['background_e']) + float(vis['read_noise_e']) ** 2
        if not np.isfinite(vf) or vf <= 0:
            raise ValueError('background_e + read_noise_e^2 must be positive')
        if p.variance is not None:
            vf = vf + p.variance
        floors.append(vf)
        v1 = _initial_variance(d, c, p.mask, vf)
        data_flats.append(d.ravel())
        cont_flats.append(c.ravel())
        inv_vars.append(1.0 / v1.ravel())
    joint_deblend = robust_sigma_clip is not None or any(
        p.templates or p.mask is not None or p.variance is not None for p in pixels)
    empty_coeffs = [np.empty(0, float)] * n_visits

    # Shared parameter layout:
    # [vproj, log_rt, (sigma_v, log_re_ratio, delta_pa)?, v_sys_0, (v_sys_1, ...)?]
    if nuisance_mode == 'realistic':
        shared_bounds = [
            cfg['vproj_bounds'], cfg['log_rt_over_re_bounds'],
            cfg['sigma_v_bounds'], cfg['log_re_ratio_bounds'], cfg['delta_pa_bounds'],
        ]
        shared_scales = [150.0, 0.7, 35.0, 0.25, 10.0]
        n_shared_phys = 5
    elif nuisance_mode == 'free_kinematics':
        shared_bounds = [cfg['vproj_bounds'], cfg['log_rt_over_re_bounds'], cfg['sigma_v_bounds']]
        shared_scales = [150.0, 0.7, 35.0]
        n_shared_phys = 3
    else:
        shared_bounds = [cfg['vproj_bounds'], cfg['log_rt_over_re_bounds']]
        shared_scales = [150.0, 0.7]
        n_shared_phys = 2

    free_vsys = nuisance_mode != 'oracle_fixed' or blind_vsys_search
    n_vsys = (n_visits if free_per_visit_vsys else 1) if free_vsys else 0
    extras = _FitExtras(
        cfg, shared_bounds + [cfg['v_sys_bounds']]*n_vsys, shared_scales + [80.]*n_vsys,
        fit_nii_ratio, fit_sii_ratio, fit_visit_offsets, visit_offset_prior_sigma_pix, n_visits)
    bounds, scales = extras.bounds, np.asarray(extras.scales)
    extended = bool(extras.ratios or fit_visit_offsets or blind_vsys_search)
    lo_b = np.array([b[0] for b in bounds], float)
    hi_b = np.array([b[1] for b in bounds], float)
    n_par = len(bounds)
    null_free = list(range(2, n_par))
    null_log_rt = (_nested_null_log_rt(cfg) if independent_visit_amplitudes or extended
                   else math.log(0.7))

    def _unpack_shared(p):
        vproj = float(p[0])
        rt = re0 * math.exp(float(p[1]))
        sigv = float(p[2]) if n_shared_phys > 2 else 30.0
        lre = float(p[3]) if n_shared_phys > 3 else 0.0
        dpa = float(p[4]) if n_shared_phys > 4 else 0.0
        if n_vsys == 0:
            vsys_list = [0.0] * n_visits
        elif n_vsys == 1:
            vsys_list = [float(p[n_shared_phys])] * n_visits
        else:
            vsys_list = [float(p[n_shared_phys + k]) for k in range(n_visits)]
        return vproj, rt, sigv, lre, dpa, vsys_list

    def _penalty(p, *, is_null=False):
        pen = 0.0
        if (independent_visit_amplitudes or extended or not is_null) and np.isfinite(cfg['log_rt_over_re_prior_sigma']):
            pen += ((p[1] - cfg['log_rt_over_re_prior_center']) / cfg['log_rt_over_re_prior_sigma']) ** 2
        if n_shared_phys > 2 and np.isfinite(cfg['sigma_v_prior_sigma']):
            pen += ((p[2] - cfg['sigma_v_prior_center']) / cfg['sigma_v_prior_sigma']) ** 2
        if n_shared_phys > 3 and np.isfinite(cfg['log_re_ratio_prior_sigma']):
            pen += (p[3] / cfg['log_re_ratio_prior_sigma']) ** 2
        if n_shared_phys > 4 and np.isfinite(cfg['delta_pa_prior_sigma']):
            pen += (p[4] / cfg['delta_pa_prior_sigma']) ** 2
        if n_vsys and np.isfinite(cfg['v_sys_prior_sigma']):
            pen += np.sum((p[n_shared_phys:n_shared_phys+n_vsys]/cfg['v_sys_prior_sigma'])**2)
        return float(pen + extras.penalty(p))

    def _render_pair(p, k, is_null=False):
        vproj, rt, sigv, lre, dpa, vsys_list = _unpack_shared(p)
        renderer = visits[k]['renderer']
        line = renderer.render(
            vproj_km_s=0. if is_null else vproj, rt_pixel=rt, v_sys_km_s=vsys_list[k],
            sigma_v_km_s=sigv, log_re_ratio=lre, delta_pa_deg=dpa, **extras.kwargs(p, k))
        cont = extras.continuum(p, k, cont_flats[k].reshape(renderer.shape_yx))
        return line, cont

    def _eval_joint(p, iv_list, *, is_null=False):
        shifted_cont = []
        # The simple shared-amplitude fit accumulates centered normal equations.
        yy = ll = cc2 = lc_dot = ly = cy = 0.0
        imgs = []
        means = []
        for k, vis in enumerate(visits):
            img, template = _render_pair(p, k, is_null)
            shifted_cont.append(template.ravel())
            imgs.append(img)
            if independent_visit_amplitudes or joint_deblend:
                continue
            w = iv_list[k]
            wsum = float(np.sum(w))
            lf = img.ravel()
            cf = shifted_cont[k]
            df = data_flats[k]
            ym = float((df @ w) / wsum)
            lm = float((lf @ w) / wsum)
            cm = float((cf @ w) / wsum)
            means.append((ym, lm, cm))
            yc, lc, cc = df - ym, lf - lm, cf - cm
            yy += float(yc @ (w * yc))
            ll += float(lc @ (w * lc))
            cc2 += float(cc @ (w * cc))
            lc_dot += float(lc @ (w * cc))
            ly += float(lc @ (w * yc))
            cy += float(cc @ (w * yc))

        if independent_visit_amplitudes:
            profiles = [
                _profile_linear_templates(
                    data, img.ravel(), cont, iv, extra_templates=pix.templates,
                    extra_bounds=pix.bounds, extra_priors=pix.priors, active_mask=pix.mask,
                )
                for data, img, cont, iv, pix in zip(data_flats, imgs, shifted_cont, iv_list, pixels)
            ]
            costs, lines, conts, bkgs, coeffs = zip(*profiles)
            total = sum(costs)
            chi2 = sum(max(0., cost - _prior_cost(c, pix.priors))
                       for cost, c, pix in zip(costs, coeffs, pixels))
            return total + _penalty(p, is_null=is_null), chi2, lines, conts, list(bkgs), imgs, coeffs

        if joint_deblend:
            total, chi2, a, b, bkgs, coeffs = _profile_visit_blocks(data_flats, imgs, shifted_cont, iv_list, pixels)
            return total + _penalty(p, is_null=is_null), chi2, [a] * n_visits, [b] * n_visits, bkgs, imgs, coeffs

        cands = [
            (0.0, 0.0),
            (max(ly / ll, 0.0) if ll > 1e-300 else 0.0, 0.0),
            (0.0, max(cy / cc2, 0.0) if cc2 > 1e-300 else 0.0),
        ]
        det = ll * cc2 - lc_dot * lc_dot
        if det > max(ll * cc2, 1e-300) * 1e-12:
            a = (ly * cc2 - cy * lc_dot) / det
            b = (cy * ll - ly * lc_dot) / det
            if a >= 0.0 and b >= 0.0:
                cands.append((a, b))
        best_chi2, best_ab = math.inf, (0.0, 0.0)
        for a, b in cands:
            cval = yy + a * a * ll + b * b * cc2 + 2.0 * a * b * lc_dot - 2.0 * a * ly - 2.0 * b * cy
            if cval < best_chi2:
                best_chi2, best_ab = cval, (a, b)
        a, b = best_ab
        bkgs = [ym - a * lm - b * cm for ym, lm, cm in means]
        chi2 = max(0.0, float(best_chi2))
        return chi2 + _penalty(p, is_null=is_null), chi2, [a] * n_visits, [b] * n_visits, bkgs, imgs, empty_coeffs

    def _fit_null_joint(iv_list, p0):
        pn = p0.copy()
        pn[:2] = (0.0, null_log_rt)
        if not null_free:
            return pn, *_eval_joint(pn, iv_list, is_null=True), True
        zb = [(lo_b[i] / scales[i], hi_b[i] / scales[i]) for i in null_free]
        z0 = p0[null_free] / scales[null_free]

        def fn(z):
            p = pn.copy()
            p[null_free] = z * scales[null_free]
            return _eval_joint(p, iv_list, is_null=True)[0]

        # The profiled objective can be nearly zero for a noiseless visit pair.
        # A coarse forward difference biases its gradient at that minimum.
        res = minimize(fn, z0, method='L-BFGS-B', bounds=zb, jac='3-point',
                       options={'ftol': 1e-7, 'gtol': 1e-3, 'maxiter': 160 if extended else 55})
        pn[null_free] = res.x * scales[null_free]
        return pn, *_eval_joint(pn, iv_list, is_null=True), bool(res.success or res.status == 0)

    p_init = np.zeros(n_par, float)
    extras.initialize(p_init)
    p_init[1] = math.log(0.7)
    if n_shared_phys > 2:
        p_init[2] = cfg['sigma_v_prior_center']

    if blind_vsys_search and n_vsys == 1:
        indices = slice(n_shared_phys, n_shared_phys+n_vsys)

        def cost(v):
            trial = p_init.copy()
            trial[indices] = v
            return _eval_joint(trial, inv_vars, is_null=True)[0]

        _, p_init[indices] = _velocity_search(cost, v_sys_search_limit_km_s)
    elif blind_vsys_search:
        # Independent wavelength zero points can lie on opposite sides of zero.
        # Profile each view locally for initialization only.
        def visit_cost(v, k):
            trial = p_init.copy()
            trial[n_shared_phys+k] = v
            line, continuum = _render_pair(trial, k, is_null=True)
            pix = pixels[k]
            total = _profile_linear_templates(
                data_flats[k], line.ravel(), continuum.ravel(), inv_vars[k],
                extra_templates=pix.templates, extra_bounds=pix.bounds,
                extra_priors=pix.priors, active_mask=pix.mask)[0]
            return total + (v/cfg['v_sys_prior_sigma'])**2

        for k in range(n_visits):
            _, p_init[n_shared_phys+k] = _velocity_search(
                lambda v: visit_cost(v, k), v_sys_search_limit_km_s)

    # Stage 1 null -> unbiased IRLS model variances per visit
    p_n1, _, _, a_n1, b_n1, bkgs_n1, imgs_n1, coeffs_n1, _ = _fit_null_joint(inv_vars, p_init)
    iv_final = []
    for k, vis in enumerate(visits):
        continuum = extras.continuum(p_n1, k, cont_flats[k].reshape(imgs_n1[k].shape))
        m_null = a_n1[k] * imgs_n1[k] + b_n1[k] * continuum + bkgs_n1[k]
        if pixels[k].templates:
            m_null += pixels[k].contaminant_image(coeffs_n1[k], m_null.shape)
        variance = np.maximum(m_null, 0.0) + floors[k]
        iv_final.append(1.0 / variance.ravel())
        if robust_sigma_clip is not None:
            pixels[k].clip(data_flats[k], m_null, variance, robust_sigma_clip)

    final_null = _fit_null_joint(iv_final, p_n1)
    p_null, q_null, chi2_null, a_null, b_null, bkgs_null, imgs_null, coeffs_null, ok_null = final_null

    zb_full = [(lo_b[i] / scales[i], hi_b[i] / scales[i]) for i in range(n_par)]

    def fun_rot(z):
        return _eval_joint(z * scales, iv_final, is_null=False)[0]

    best_p, best_q, best_ok = p_null.copy(), q_null, ok_null
    optimizer_ok, early, optimizer_q = False, False, np.inf
    starts = (-180., 180.)
    if independent_visit_amplitudes:
        def probe_cost(velocity):
            trial = p_null.copy()
            trial[0] = np.clip(velocity, lo_b[0], hi_b[0])
            return _eval_joint(trial, iv_final)[0]

        starts = (min((-220., -100.), key=probe_cost), min((100., 220.), key=probe_cost))
    for velocity in starts:
        ps = p_null.copy()
        ps[0] = velocity
        z0 = np.clip(ps / scales, [b[0] for b in zb_full], [b[1] for b in zb_full])
        res = minimize(fun_rot, z0, method='L-BFGS-B', bounds=zb_full, jac='3-point',
                       options={'ftol': 1e-7, 'gtol': 1e-3, 'maxiter': 160 if extended else 60})
        if float(res.fun) < best_q:
            best_q = float(res.fun)
            best_p = res.x * scales
            best_ok = True
        if res.fun < optimizer_q:
            optimizer_ok, early, optimizer_q = res.success, res.status == 1, res.fun

    q_rot, chi2_rot, a_rot, b_rot, bkgs_rot, imgs_rot, coeffs_rot = _eval_joint(best_p, iv_final, is_null=False)
    if q_rot > q_null:
        best_p = p_null.copy()
        best_ok = ok_null
        q_rot, chi2_rot, a_rot, b_rot, bkgs_rot, imgs_rot, coeffs_rot = final_null[1:-1]

    vproj_fit, rt_fit, sigv_fit, lre_fit, dpa_fit, vsys_list = _unpack_shared(best_p)
    radii_pix = re0 * np.asarray(curve_radii_over_re, float)
    prof = visits[0]['renderer'].rotation_profile
    curve_fit = _rotation_curve_eval(radii_pix, vproj_fit, rt_fit, prof)
    v2re_fit = float(_rotation_curve_eval(2.0 * re0, vproj_fit, rt_fit, prof))
    v_at_bound = bool(abs(vproj_fit - lo_b[0]) < 1.0 or abs(vproj_fit - hi_b[0]) < 1.0)
    rt_at_bound = bool(abs(best_p[1] - lo_b[1]) < 1e-3 or abs(best_p[1] - hi_b[1]) < 1e-3)

    steps = [5., .05, 2., .02, 1.][:n_shared_phys] + [5.]*n_vsys + extras.steps
    sigmas = ([np.inf, cfg['log_rt_over_re_prior_sigma'], cfg['sigma_v_prior_sigma'],
               cfg['log_re_ratio_prior_sigma'], cfg['delta_pa_prior_sigma']][:n_shared_phys]
              + [cfg['v_sys_prior_sigma']]*n_vsys + extras.sigmas)
    errors, cov = _fit_errors(
        best_p, bounds, steps, sigmas, _render_pair, pixels, iv_final, a_rot, b_rot,
        independent_visit_amplitudes, radii_pix, re0, prof, compute_covariance)

    counts = [d.size if p.mask is None else int(p.mask.sum()) for d, p in zip(data_flats, pixels)]
    return {
        'status': 'ok' if (best_ok and max(a_rot) > 1e-10) else ('flat_velocity' if best_ok else 'fit_failed'),
        'nuisance_mode': nuisance_mode,
        'n_visits': n_visits,
        'contaminant_amplitudes_per_visit': [c.tolist() for c in coeffs_rot],
        'n_valid_pixels_per_visit': counts,
        'masked_fraction_per_visit': [1.0 - n / d.size for n, d in zip(counts, data_flats)],
        **extras.results(best_p, cov),
        **_fit_diagnostics(visits[0]['renderer'], vproj_fit, rt_fit, lre_fit, optimizer_ok,
                           ok_null, early, max(a_rot)),
        **errors,
        'visit_offsets_xy_pix': [extras.xy(best_p, k) for k in range(n_visits)],
        'vproj_km_s': vproj_fit,
        'rt_pixel': rt_fit,
        'rt_over_re': rt_fit / re0,
        'v2re_km_s': v2re_fit,
        'v_sys_list_km_s': vsys_list,
        'sigma_v_km_s': sigv_fit,
        'gas_re_ratio': math.exp(lre_fit),
        'gas_pa_offset_deg': dpa_fit,
        'line_amplitude': float(np.mean(a_rot)) if independent_visit_amplitudes else float(a_rot[0]),
        'continuum_amplitude': float(np.mean(b_rot)) if independent_visit_amplitudes else float(b_rot[0]),
        'line_amplitudes_per_visit': [float(a) for a in a_rot],
        'continuum_amplitudes_per_visit': [float(b) for b in b_rot],
        'independent_visit_amplitudes': bool(independent_visit_amplitudes),
        'background_offsets_e': bkgs_rot,
        'chi2_rot': chi2_rot,
        'chi2_null': chi2_null,
        'objective_rot': q_rot,
        'objective_null': q_null,
        'delta_chi2_rot': max(0.0, float(q_null - q_rot)),
        'velocity_boundary': v_at_bound,
        'rt_boundary': rt_at_bound,
        'curve_radii_pixel': radii_pix.tolist(),
        'projected_curve_km_s': curve_fit.tolist(),
        'fit_seconds': time.perf_counter() - t0,
    }


def score_kinematics_fit(
    fit_result: dict,
    *,
    truth_vproj_km_s: float,
    truth_rt_pixel: float,
    re_pixel: float,
    detection_threshold: float,
    rotation_profile: str = 'arctan',
    v2re_abs_tol_km_s: float = 35.0,
    v2re_rel_tol: float = 0.20,
    curve_rms_tol_km_s: float = 40.0,
    vmax_tol_km_s: float = 50.0,
    rt_dex_tol: float = 0.30,
):
    """Multi-tier astrophysical evaluation of a rotation-curve recovery fit.

    Separates:
    1. ``detected_rotation``: delta_chi2_rot > empirically calibrated null threshold.
    2. ``v2re_success``: detected + characteristic velocity V(2 Re) recovered within
       max(v2re_abs_tol_km_s, v2re_rel_tol * |V_true(2 Re)|) (and correct sign!).
    3. ``curve_rms_success``: detected + curve RMSE over [0.5, 2.0] Re <= curve_rms_tol_km_s.
    4. ``full_param_success``: detected + both Vproj and Rt individually constrained
       (not at bounds, |dVproj| <= vmax_tol_km_s, |log10(Rt_fit/Rt_true)| <= rt_dex_tol).
    """
    ok = fit_result['status'] == 'ok'
    detected = bool(ok and fit_result['delta_chi2_rot'] > detection_threshold)
    radii = np.asarray(fit_result['curve_radii_pixel'], float)
    true_curve = _rotation_curve_eval(radii, truth_vproj_km_s, truth_rt_pixel, rotation_profile)
    fit_curve = np.asarray(fit_result['projected_curve_km_s'], float)
    curve_rms = float(np.sqrt(np.mean((fit_curve - true_curve) ** 2)))
    v2re_true = float(_rotation_curve_eval(2.0 * re_pixel, truth_vproj_km_s, truth_rt_pixel, rotation_profile))
    v2re_err = float(fit_result['v2re_km_s'] - v2re_true)
    v2re_tol = max(float(v2re_abs_tol_km_s), float(v2re_rel_tol) * abs(v2re_true))
    vproj_err = float(fit_result['vproj_km_s'] - truth_vproj_km_s)
    rt_log_err = float(math.log10(max(fit_result['rt_pixel'], 1e-6) / truth_rt_pixel))

    is_rot = abs(truth_vproj_km_s) > 0.0
    v2re_ok = bool(detected and is_rot and abs(v2re_err) <= v2re_tol and (fit_result['v2re_km_s'] * v2re_true > 0))
    curve_ok = bool(detected and is_rot and curve_rms <= curve_rms_tol_km_s)
    full_ok = bool(
        detected and is_rot
        and not fit_result['velocity_boundary']
        and not fit_result['rt_boundary']
        and abs(vproj_err) <= vmax_tol_km_s
        and abs(rt_log_err) <= rt_dex_tol
    )
    return {
        'numerical_ok': ok,
        'detected_rotation': detected,
        'false_positive': bool(detected and not is_rot),
        'v2re_success': v2re_ok,
        'curve_rms_success': curve_ok,
        'full_param_success': full_ok,
        'v2re_true_km_s': v2re_true,
        'sign_aligned_v2re_error_km_s': float(sign_aligned_velocity_error(
            fit_result['v2re_km_s'], v2re_true)) if ok and is_rot else None,
        'sign_aligned_vproj_error_km_s': float(sign_aligned_velocity_error(
            fit_result['vproj_km_s'], truth_vproj_km_s)) if ok and is_rot else None,
        'v2re_error_km_s': v2re_err if ok else None,
        'vproj_error_km_s': vproj_err if ok else None,
        'rt_log10_error_dex': rt_log_err if ok else None,
        'curve_rms_km_s': curve_rms if ok else None,
    }
