"""Small synthetic controls; no catalogue, observed scene or recovery truth read."""
import numpy as np
import pytest
from scipy.special import ndtr
from cess.slitless2d import Response, LinearGeometry
from cess.slitless2d import GaussianOptics
from cess.slitless2d import render_rotating_line


def setup_model(**changes):
    values = dict(source_xy=(0., 0.), shape=(25, 25), origin_xy=(-12., -12.),
                  photon_rate_cm2_s=2., lambda_systemic_A=8000., rd_pixel=.8,
                  rt_pixel=1., vmax_km_s=150., inclination_deg=45., pa_deg=25.,
                  sigma_v_km_s=0., rmax_rd=6., area_cm2=10., total_time_s=5.,
                  radial_order=24, azimuthal_order=96, line_order=9)
    values.update(changes)
    return values


def render(**changes):
    response = changes.pop("response", Response([7900., 8100.], [1., 1.]))
    optics = changes.pop("optics", GaussianOptics(1., 1.))
    geometry = changes.pop("geometry", LinearGeometry(8000., 2.))
    return render_rotating_line(response, optics, geometry, **setup_model(**changes))


def test_zero_velocity_matches_independent_static_cartesian_disk():
    generated, budget = render(vmax_km_s=0., inclination_deg=42., pa_deg=31.)
    # Independent projected Cartesian midpoint integration of surface brightness.
    # Predeclared L1 tolerance 8e-4 accommodates only this control's grid/cutoff.
    step = .04
    coordinate = np.arange(-4.8 + step / 2, 4.8, step)
    xx, yy = np.meshgrid(coordinate, coordinate)
    pa, q = np.deg2rad(31.), np.cos(np.deg2rad(42.))
    major, minor = xx * np.cos(pa) + yy * np.sin(pa), -xx * np.sin(pa) + yy * np.cos(pa)
    radius = np.sqrt(major**2 + (minor / q)**2)
    chosen = radius <= 4.8
    weights = np.exp(-radius[chosen] / .8) / (2 * np.pi * .8**2 * q) * step**2 * 100.
    x, y = xx[chosen], yy[chosen]
    pixels = np.arange(-12., 13.)
    px = ndtr(pixels[None, :] + .5 - x[:, None]) - ndtr(pixels[None, :] - .5 - x[:, None])
    py = ndtr(pixels[None, :] + .5 - y[:, None]) - ndtr(pixels[None, :] - .5 - y[:, None])
    independent = (py * weights[:, None]).T @ px
    assert np.abs(generated - independent).sum() / generated.sum() < 8e-4
    assert abs(budget["closure_error_photon_e_equivalent"]) < 1e-10


def test_pointline_limit_centroid_and_pixel_integral():
    image, budget = render(rd_pixel=1e-7, vmax_km_s=0., source_xy=(.2, -.3),
                           geometry=LinearGeometry(7996., 2.))
    x, y = np.arange(-12., 13.), np.arange(-12., 13.)
    px = ndtr(x + .5 - 2.2) - ndtr(x - .5 - 2.2)
    py = ndtr(y + .5 + .3) - ndtr(y - .5 + .3)
    expected = np.outer(py, px) * 100. * (1 - budget["disk_tail_fraction"])
    np.testing.assert_allclose(image, expected, rtol=3e-11, atol=1e-12)
    assert abs((image.sum(axis=0) @ x) / image.sum() - 2.2) < 1e-7
    assert abs((image.sum(axis=1) @ y) / image.sum() + .3) < 1e-7


def test_faceon_has_no_rotation_doppler_effect():
    static, _ = render(inclination_deg=0., vmax_km_s=0.)
    moving, budget = render(inclination_deg=0., vmax_km_s=-250.)
    np.testing.assert_array_equal(static, moving)
    assert budget["vlos_node_range_km_s"] == [0., 0.]


def test_velocity_reversal_reverses_major_axis_spectral_tilt():
    positive, _ = render(pa_deg=90., vmax_km_s=220.)
    negative, _ = render(pa_deg=90., vmax_km_s=-220.)
    np.testing.assert_allclose(negative, positive[:, ::-1], rtol=1e-11, atol=1e-12)
    yy, xx = np.meshgrid(np.arange(-12., 13.), np.arange(-12., 13.), indexing="ij")
    assert np.sum(positive * xx * yy) > 0
    assert np.sum(negative * xx * yy) < 0


def test_tail_response_geometry_detector_losses_close_without_renormalizing():
    response = Response([7900., 8100.], [.6, .6])
    image, budget = render(response=response, rmax_rd=3., shape=(3, 3), origin_xy=(-1., -1.))
    assert budget["disk_tail_loss_photons"] == pytest.approx(100. * 4. * np.exp(-3.))
    assert budget["detector_loss_e"] > 0
    assert budget["response_loss_photons"] > 0
    assert image.sum() < 60. * (1 - budget["disk_tail_fraction"])
    assert abs(budget["closure_error_photon_e_equivalent"]) < 1e-10
    empty, b = render(geometry=LinearGeometry(8000., 2., dx_range=(100., 110.)))
    assert not empty.any() and b["geometry_loss_e"] == pytest.approx(b["post_response_e"])


def test_outside_response_nodes_loss_or_error():
    response = Response([8100., 8200.], [1., 1.])
    image, budget = render(response=response, coverage_policy="loss")
    assert not image.any()
    assert budget["spectral_coverage_loss_photons"] > 98.
    assert abs(budget["closure_error_photon_e_equivalent"]) < 1e-10
    with pytest.raises(ValueError, match="coverage"):
        render(response=response, coverage_policy="error")


def test_error_mode_checks_physical_gaussian_tail_beyond_hermite_nodes():
    response = Response([7999., 8001.], [1., 1.])
    _, budget = render(response=response, vmax_km_s=0., sigma_v_km_s=30., line_order=2)
    # Both 2-node Hermite locations fit within the response, but physical wings do not.
    assert budget["spectral_coverage_loss_photons"] == 0.
    assert budget["analytic_response_tail_photons"] > 20.
    with pytest.raises(ValueError, match="Analytic local Gaussian tail"):
        render(response=response, vmax_km_s=0., sigma_v_km_s=30., line_order=2, coverage_policy="error")


def test_intrinsic_dispersion_before_dispersion_and_chromatic_psf():
    narrow, _ = render(rd_pixel=1e-7, vmax_km_s=0., sigma_v_km_s=0.)
    broad, budget = render(rd_pixel=1e-7, vmax_km_s=0., sigma_v_km_s=100., line_order=17,
                           optics=GaussianOptics(1., 1., lambda_ref_A=8000., wavelength_power=1.))
    x = np.arange(-12., 13.)
    assert broad.sum() == pytest.approx(narrow.sum(), rel=1e-8)
    assert broad.sum(axis=0) @ x**2 > narrow.sum(axis=0) @ x**2
    assert budget["local_wavelength_node_range_A"][0] < 8000. < budget["local_wavelength_node_range_A"][1]


def test_quadrature_convergence_small_image():
    coarse, _ = render(sigma_v_km_s=40., radial_order=12, azimuthal_order=48, line_order=7)
    fine, budget = render(sigma_v_km_s=40., radial_order=24, azimuthal_order=96, line_order=15)
    assert np.abs(coarse - fine).sum() / fine.sum() < 1e-5
    assert abs(budget["radial_quadrature_delta_photons"]) < 1e-10


@pytest.mark.parametrize("changes", [{"rd_pixel": 0.}, {"inclination_deg": 91.},
                                     {"sigma_v_km_s": -1.}, {"azimuthal_order": 5},
                                     {"sigma_v_km_s": 10., "line_order": 1}])
def test_invalid_declarations_fail(changes):
    with pytest.raises(ValueError):
        render(**changes)
