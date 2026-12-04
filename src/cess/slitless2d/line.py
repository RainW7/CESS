"""Toy source-plane single-line rotating exponential disk, not a CSST model.

Face-on exponential photon weights are integrated before projection, local
Doppler shift and intrinsic Gaussian line dispersion. The frozen affine trace
then maps each source position/wavelength; a monochromatic Gaussian optical
kernel is applied only in detector coordinates, with exact rectangular pixel
integrals. No input SED, BayeSED LSF, preblurred source, CIC or extra LSF is used.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr

C_KM_S = 299792.458


def _pixel_probability(pixels, centers, sigma):
    low = (pixels[None, :] - .5 - centers[:, None]) / sigma[:, None]
    high = (pixels[None, :] + .5 - centers[:, None]) / sigma[:, None]
    return np.where(low >= 0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))


def _provenance(obj):
    value = getattr(obj, "provenance", {})
    return value() if callable(value) else dict(value)


def render_rotating_line(
    response, optics, geometry, *, source_xy, shape, origin_xy,
    photon_rate_cm2_s, lambda_systemic_A, rd_pixel, rt_pixel, vmax_km_s,
    inclination_deg, pa_deg, sigma_v_km_s=0., rmax_rd=6., area_cm2,
    total_time_s, radial_order=16, azimuthal_order=48, line_order=7,
    coverage_policy="loss", coverage_tail_tolerance=1e-10, work_elements=262144,
):
    """Return expected electrons[y,x] and explicit loss/quadrature bookkeeping.

    Input photon rate is the full infinite-disk single-line rate per cm^2/s at
    the telescope, integrated over wavelength. No distance/redshift flux factor
    is applied. R_d/R_t are disk-plane pixels; PA is mathematical CCW from +x.
    Projection is (X,Y)=rotate_PA(R cos(phi),R sin(phi) cos(i)).

    V=(2/pi)Vmax atan(R/Rt), v_los=V sin(i) cos(phi), positive receding.
    lambda_local=lambda_systemic*(1+v_los/c), sigma_lambda=lambda_local*sigma_v/c.
    These are declared nonrelativistic velocity conventions. Signed Vmax is
    accepted, 0<=i<=90, |Vmax| and sigma_v must be <0.1c.

    Gauss-Legendre integrates R/Rd on [0,rmax_rd], uniform azimuth integrates
    phi, and Gauss-Hermite integrates the local Gaussian line distribution.
    Neither finite disk weights nor surviving spectral/geometry/detector
    weights are renormalized. Analytic disk tail and radial quadrature delta
    are separate. A finite Hermite rule estimates coverage loss only at nodes;
    discontinuous response/beam boundaries require explicit order convergence.
    Error mode also rejects analytic Gaussian probability outside the joint
    response/affine-beam interval above coverage_tail_tolerance (fraction of the
    full input disk). Loss mode reports this probability and the Hermite tail
    discrepancy; it does not silently repair the discrete quadrature weights.
    """
    values = [photon_rate_cm2_s, lambda_systemic_A, rd_pixel, rt_pixel,
              vmax_km_s, inclination_deg, pa_deg, sigma_v_km_s,
              rmax_rd, area_cm2, total_time_s]
    if (not np.isfinite(values).all() or photon_rate_cm2_s < 0 or
            min(lambda_systemic_A, rd_pixel, rt_pixel, rmax_rd, area_cm2, total_time_s) <= 0 or
            not 0 <= inclination_deg <= 90 or sigma_v_km_s < 0 or
            max(abs(vmax_km_s), sigma_v_km_s) >= .1 * C_KM_S):
        raise ValueError("Invalid finite disk/line/exposure parameters or nonrelativistic velocity range")
    if len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1 for v in shape):
        raise ValueError("shape must be positive integer (ny,nx)")
    source, origin = np.asarray(source_xy, float), np.asarray(origin_xy, float)
    if source.shape != (2,) or origin.shape != (2,) or not np.isfinite(np.r_[source, origin]).all():
        raise ValueError("source_xy and origin_xy must be finite detector coordinate pairs")
    if np.any(origin != np.floor(origin)):
        raise ValueError("origin_xy must be integer detector pixel centers")
    for value, minimum in ((radial_order, 2), (azimuthal_order, 4), (line_order, 1), (work_elements, 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError("Quadrature/work orders must be positive integers with R>=2, phi>=4")
    if azimuthal_order % 2:
        raise ValueError("azimuthal_order must be even to retain antipodal symmetry")
    if coverage_policy not in ("loss", "error"):
        raise ValueError("coverage_policy must be 'loss' or 'error'")
    if not np.isfinite(coverage_tail_tolerance) or not 0 <= coverage_tail_tolerance < 1:
        raise ValueError("coverage_tail_tolerance must be finite in [0,1)")
    gvalues = np.asarray([getattr(geometry, key) for key in
                          ("lambda0_A", "dlambda_dp", "slope", "intercept", "xoff", "yoff")], float)
    grange = np.asarray(geometry.dx_range, float)
    if not np.isfinite(gvalues).all() or gvalues[1] == 0 or grange.shape != (2,) or not grange[0] < grange[1]:
        raise ValueError("An explicit finite invertible affine geometry and ordered dx_range are required")
    anchor = _provenance(geometry).get("source_xy_detector")
    if anchor is not None and not np.array_equal(anchor, source):
        raise ValueError("Frozen geometry source anchor must equal source_xy")
    rw, efficiency = np.asarray(response.wave_A, float), np.asarray(response.efficiency, float)
    if (rw.ndim != 1 or rw.size < 2 or efficiency.shape != rw.shape or
            not np.isfinite(rw).all() or np.any(rw <= 0) or np.any(np.diff(rw) <= 0) or
            not np.isfinite(efficiency).all() or np.any((efficiency < 0) | (efficiency > 1))):
        raise ValueError("Response needs increasing positive Angstrom grid and efficiency in [0,1]")
    nodes, weights = leggauss(radial_order)
    rho = (nodes + 1) * rmax_rd / 2
    radial_weights = weights * rmax_rd / 2 * rho * np.exp(-rho)
    phi = np.arange(azimuthal_order) * (2 * np.pi / azimuthal_order)
    radius = np.repeat(rho * rd_pixel, azimuthal_order)
    angle = np.tile(phi, radial_order)
    disk_weights = np.repeat(radial_weights / azimuthal_order, azimuthal_order)
    inclination, pa = np.deg2rad(inclination_deg), np.deg2rad(pa_deg)
    q = np.cos(inclination)
    major, minor = radius * np.cos(angle), radius * np.sin(angle) * q
    source_x = source[0] + major * np.cos(pa) - minor * np.sin(pa)
    source_y = source[1] + major * np.sin(pa) + minor * np.cos(pa)
    velocity = (2 / np.pi) * vmax_km_s * np.arctan(radius / rt_pixel) * np.sin(inclination) * np.cos(angle)
    local_center = lambda_systemic_A * (1 + velocity / C_KM_S)
    beam_wave = np.sort(gvalues[0] + gvalues[1] * np.sqrt(1 + gvalues[2]**2) * (grange - gvalues[4]))
    joint_lo, joint_hi = max(rw[0], beam_wave[0]), min(rw[-1], beam_wave[1])
    if sigma_v_km_s == 0:
        response_tail = ((local_center < rw[0]) | (local_center > rw[-1])).astype(float)
        center_valid = np.asarray(geometry.offsets(local_center)[2], bool)
        joint_tail = np.maximum(response_tail, (~center_valid).astype(float))
    else:
        local_sigma = local_center * sigma_v_km_s / C_KM_S
        response_tail = ndtr((rw[0] - local_center) / local_sigma) + ndtr((local_center - rw[-1]) / local_sigma)
        joint_tail = (np.ones_like(local_center) if joint_lo >= joint_hi else
                      ndtr((joint_lo - local_center) / local_sigma) + ndtr((local_center - joint_hi) / local_sigma))
    response_tail_fraction = float(disk_weights @ response_tail)
    joint_tail_fraction = float(disk_weights @ joint_tail)
    if coverage_policy == "error" and joint_tail_fraction > coverage_tail_tolerance:
        raise ValueError("Analytic local Gaussian tail exceeds Response/geometry coverage tolerance")
    if sigma_v_km_s == 0:
        spectral_nodes, spectral_weights = np.array([0.]), np.array([1.])
    else:
        if line_order < 2:
            raise ValueError("Nonzero sigma_v requires line_order>=2")
        spectral_nodes, spectral_weights = hermgauss(line_order)
        spectral_nodes, spectral_weights = np.sqrt(2) * spectral_nodes, spectral_weights / np.sqrt(np.pi)
    wavelength = (local_center[:, None] * (1 + spectral_nodes[None, :] * sigma_v_km_s / C_KM_S)).ravel()
    if not np.isfinite(wavelength).all() or np.any(wavelength <= 0):
        raise ValueError("Local line quadrature produced nonpositive/nonfinite wavelengths")
    sx = np.repeat(source_x, len(spectral_nodes))
    sy = np.repeat(source_y, len(spectral_nodes))
    fractions = (disk_weights[:, None] * spectral_weights[None, :]).ravel()
    input_photons = float(photon_rate_cm2_s * area_cm2 * total_time_s)
    packets = fractions * input_photons
    in_response = (wavelength >= rw[0]) & (wavelength <= rw[-1])
    if coverage_policy == "error" and np.any(~in_response):
        raise ValueError("Local line nodes exceed Response coverage; no extrapolation")
    spectral_loss = float(packets[~in_response].sum())
    wave, packet, sx, sy = [value[in_response] for value in (wavelength, packets, sx, sy)]
    throughput = np.interp(wave, rw, efficiency)
    response_loss = float(np.sum(packet * (1 - throughput)))
    electrons = packet * throughput
    dx, dy, valid = geometry.offsets(wave)
    dx, dy, valid = np.asarray(dx), np.asarray(dy), np.asarray(valid, bool)
    if dx.shape != wave.shape or dy.shape != wave.shape or valid.shape != wave.shape or not np.isfinite(np.r_[dx, dy]).all():
        raise ValueError("Geometry returned invalid local offsets/mask")
    if coverage_policy == "error" and np.any(~valid):
        raise ValueError("Local line nodes exceed geometry coverage")
    geometry_loss = float(electrons[~valid].sum())
    wave, electron, cx, cy = wave[valid], electrons[valid], sx[valid] + dx[valid], sy[valid] + dy[valid]
    x, y = np.arange(shape[1]) + origin[0], np.arange(shape[0]) + origin[1]
    image = np.zeros(shape, dtype=float)
    detector_loss = 0.
    block = max(1, work_elements // max(shape))
    for first in range(0, len(wave), block):
        sl = slice(first, first + block)
        sigx, sigy = [np.asarray(value, float) for value in optics.sigma(wave[sl])]
        sigx, sigy = np.broadcast_arrays(sigx, wave[sl])[0], np.broadcast_arrays(sigy, wave[sl])[0]
        if not np.isfinite(np.r_[sigx, sigy]).all() or np.any(sigx <= 0) or np.any(sigy <= 0):
            raise ValueError("Optics sigma must be finite and positive at each local wavelength")
        px = _pixel_probability(x, cx[sl], sigx)
        py = _pixel_probability(y, cy[sl], sigy)
        captured_fraction = px.sum(axis=1) * py.sum(axis=1)
        detector_loss += float(np.sum(electron[sl] * (1 - captured_fraction)))
        image += (py * electron[sl, None]).T @ px
    tail_fraction = float((1 + rmax_rd) * np.exp(-rmax_rd))
    tail_loss = input_photons * tail_fraction
    quadrature_delta = input_photons * (1 - tail_fraction - disk_weights.sum())
    captured = float(image.sum())
    budget = {
        "status": "synthetic single-line source-plane toy; not calibrated CSST or BayeSED data",
        "model_origin": "docs/cess_plus_p4_20261025/line_generator.py",
        "units": "expected electrons over total_time_s; no detector noise",
        "input_photons_at_aperture": input_photons,
        "input_photon_rate_cm2_s": float(photon_rate_cm2_s), "area_cm2": float(area_cm2), "total_time_s": float(total_time_s),
        "disk_tail_loss_photons": tail_loss, "disk_tail_fraction": tail_fraction,
        "radial_quadrature_delta_photons": float(quadrature_delta),
        "spectral_coverage_loss_photons": spectral_loss,
        "analytic_response_tail_photons": input_photons * response_tail_fraction,
        "analytic_joint_domain_tail_photons": input_photons * joint_tail_fraction,
        "gh_response_tail_minus_analytic_photons": spectral_loss - input_photons * response_tail_fraction,
        "response_loss_photons": response_loss,
        "post_response_e": float(electrons.sum()),
        "geometry_loss_e": geometry_loss, "detector_loss_e": detector_loss, "captured_e": captured,
        "closure_error_photon_e_equivalent": float(input_photons - tail_loss - quadrature_delta - spectral_loss - response_loss - geometry_loss - detector_loss - captured),
        "closure_units": "photon counts before response and electron counts after response; response is dimensionless single-photon-to-electron efficiency <=1",
        "source_xy": source.tolist(), "origin_xy": [int(v) for v in origin], "shape_yx": list(shape),
        "lambda_systemic_A": float(lambda_systemic_A), "rd_pixel": float(rd_pixel), "rt_pixel": float(rt_pixel),
        "vmax_km_s": float(vmax_km_s), "inclination_deg": float(inclination_deg), "pa_deg": float(pa_deg),
        "sigma_v_km_s": float(sigma_v_km_s), "rmax_rd": float(rmax_rd), "projected_axis_ratio": float(q),
        "c_km_s": C_KM_S, "vlos_node_range_km_s": [float(velocity.min()), float(velocity.max())],
        "local_wavelength_node_range_A": [float(wavelength.min()), float(wavelength.max())],
        "radial_order": int(radial_order), "azimuthal_order": int(azimuthal_order),
        "work_elements": int(work_elements),
        "line_order_requested": int(line_order), "line_nodes_used": len(spectral_nodes),
        "source_node_count": len(disk_weights), "packet_count": len(packets), "detector_packet_count": len(wave),
        "coverage_policy": coverage_policy, "coverage_tail_tolerance": float(coverage_tail_tolerance),
        "analytic_tail_scope": "Gaussian tail exact at polar source nodes for hard response/affine beam support, before efficiency; radial/azimuth integration still requires convergence",
        "response": {"wave_A":rw.tolist(), "efficiency":efficiency.tolist(),
                     "provenance":_provenance(response)},
        "optics": _provenance(optics), "geometry": _provenance(geometry),
        "affine_geometry": dict(zip(("lambda0_A", "dlambda_dp", "slope", "intercept", "xoff", "yoff"), gvalues.tolist())) | {"dx_range": grange.tolist()},
        "model_conventions": {"source": "face-on exp(-R/Rd)/(2*pi*Rd^2), projected q=cos(i); no extra inclination flux factor",
                              "rotation": "(2/pi)*Vmax*atan(R/Rt); positive vlos receding; PA CCW from +x",
                              "line": "lambda_local=lambda_systemic*(1+vlos/c); Gaussian sigma_lambda=lambda_local*sigma_v/c",
                              "sequence": "disk position -> local Doppler/Gaussian line -> frozen affine detector geometry -> monochromatic Gaussian PSF -> one exact pixel integral",
                              "template_lsf": "not used; synthetic intrinsic single-line profile is explicitly specified"},
        "limitations": ["local geometry frozen at source centroid; no field Jacobian across the disk",
                        "finite quadrature requires convergence, especially at hard response/beam edges; GH nodes are not an exact physical Gaussian tail integral",
                        "PSF and geometry are declared toy inputs; no continuum, dust, spatial line-ratio gradients or real detector effects",
                        "nonrelativistic wavelengths and fixed morphology/rotation law do not establish scientific recoverability"],
    }
    return image, budget


__all__ = ["render_rotating_line", "C_KM_S"]
