"""Actual renderer outputs use the same detector grid as scene composition."""
import numpy as np
from cess.slitless2d import (Spectrum, Response, LinearGeometry, IntrinsicGaussian,
                             GaussianOptics, render_gaussian, render_rotating_line)
from cess.slitless2d.scene import Stamp, compose_scene


def test_single_source_models_compose_with_integer_valued_float_origins():
    response = Response([7900., 8100.], [.5, .5])
    geometry = LinearGeometry(8000., 2.)
    optics = GaussianOptics(1., 1.)
    common = dict(source_xy=(3., 2.), shape=(11, 13), origin_xy=(-3., -3.),
                  area_cm2=10., total_time_s=5.)
    static, static_budget = render_gaussian(
        Spectrum([7900., 8100.], [1., 1.]), response,
        IntrinsicGaussian(.8, 1.2), optics, geometry, **common)
    line, line_budget = render_rotating_line(
        response, optics, geometry, photon_rate_cm2_s=1., lambda_systemic_A=8000.,
        rd_pixel=.8, rt_pixel=1., vmax_km_s=200., inclination_deg=60.,
        pa_deg=90., **common)
    budgets = (static_budget, line_budget)
    assert all(all(type(v) is int for v in budget['origin_xy']) for budget in budgets)
    stamps = [Stamp(image, tuple(budget['origin_xy'])) for image, budget in
              zip((static, line), budgets)]
    scene = compose_scene(stamps, (11, 13), origin_xy=(-3, -3),
                          rng=np.random.default_rng(42))
    np.testing.assert_allclose(scene.source_electrons, static + line, rtol=0, atol=0)
    np.testing.assert_allclose(scene.captured_electrons, [static.sum(), line.sum()])
