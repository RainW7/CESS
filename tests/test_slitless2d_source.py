"""Physical oracles and invariants for the general source-plane model."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import gammaincinv

from cess.slitless2d import GaussianOptics, LinearGeometry, Response, Spectrum, render_gaussian, IntrinsicGaussian
from cess.slitless2d.line import render_rotating_line
from cess.slitless2d.source import (Component, EmissionLine, Rotation, Sampling, Sersic,
                                     render_component, spatial_samples, HC_ERG_A)
from cess.slitless2d.orders import InwardDispersion, SpectralOrder, reflected_geometry


def test_gaussian_sersic_matches_analytic_image_and_absolute_counts():
    # n=0.5 Sersic is a Gaussian; this is independent analytic spatial integration.
    re = np.sqrt(2*np.log(2))*1.3
    morph = Sersic(re, .5, .7, 0)
    comp = Component(morph, EmissionLine(8000., 1e-15))
    response, optics = Response([7900, 8100], [.4, .4]), GaussianOptics(.8, 1.1)
    geometry = LinearGeometry(8000, 10.)
    image, budget = render_component(comp, response, optics, geometry,
        source_xy=(.2, -.3), shape=(21, 23), origin_xy=(-11, -10),
        area_cm2=100, total_time_s=20, sampling=Sampling(64, 128))
    from cess.slitless2d.static import monochromatic_image
    exact = monochromatic_image((21, 23), (-11, -10), (.2, -.3),
                                  IntrinsicGaussian(1.3, .91), optics, 8000.)
    expected = 1e-15*8000/HC_ERG_A*100*20*.4
    np.testing.assert_allclose(image, exact*expected, atol=2e-9, rtol=1e-7)
    assert budget['captured_e'] == pytest.approx(expected, rel=1e-7)
    assert abs(budget['closure_error_photon_e_equivalent']) < 1e-12


def test_rotating_exponential_matches_separate_line_renderer():
    rd, rt = 1.7, 2.3
    b = gammaincinv(2., .5)
    comp = Component(Sersic(b*rd, 1., .5, 31.), EmissionLine(8000, 2e-15),
                     Rotation(180, rt, 60), 27)
    response, optics = Response([7800, 8200], [.3, .3]), GaussianOptics(.9, .9)
    geometry = LinearGeometry(8000, -9.6, slope=.01)
    sampling = Sampling(64, 192, 6/b, line_order=9)
    actual, _ = render_component(comp, response, optics, geometry,
        source_xy=(0, 0), shape=(33, 33), origin_xy=(-16, -16),
        area_cm2=1000, total_time_s=100, sampling=sampling)
    oracle, _ = render_rotating_line(response, optics, geometry, source_xy=(0, 0),
        shape=(33, 33), origin_xy=(-16, -16), photon_rate_cm2_s=2e-15*8000/HC_ERG_A,
        lambda_systemic_A=8000, rd_pixel=rd, rt_pixel=rt, vmax_km_s=180,
        inclination_deg=60, pa_deg=31, sigma_v_km_s=27, rmax_rd=6,
        area_cm2=1000, total_time_s=100, radial_order=80, azimuthal_order=256, line_order=11)
    np.testing.assert_allclose(actual, oracle, atol=2e-7, rtol=1e-6)


def test_flux_linearity_clipping_and_face_on_limit():
    response, optics, geometry = Response([7900, 8100], [.5, .5]), GaussianOptics(1, 1), LinearGeometry(8000, 10)
    comp = Component(Sersic(2, 1, 1, 40), EmissionLine(8000, 1e-15), Rotation(200, 1.2, 0))
    kwargs = dict(source_xy=(0, 0), shape=(25, 25), origin_xy=(-12, -12), area_cm2=500, total_time_s=50)
    a, _ = render_component(comp, response, optics, geometry, **kwargs)
    b, _ = render_component(replace(comp, rotation=None), response, optics, geometry, **kwargs)
    np.testing.assert_array_equal(a, b)
    c, budget = render_component(replace(comp, spectrum=EmissionLine(8000, 2e-15)), response, optics, geometry, **kwargs)
    np.testing.assert_allclose(c, 2*a, rtol=1e-14)
    small, losses = render_component(comp, response, optics, geometry, **(kwargs | dict(shape=(3,3),origin_xy=(-1,-1))))
    np.testing.assert_allclose(small, a[11:14,11:14], atol=1e-13)
    assert losses['detector_and_psf_tail_loss_e'] > budget['detector_and_psf_tail_loss_e']


def test_sed_coverage_and_finite_mass_guard():
    comp = Component(Sersic(2), Spectrum([7900,8100],[1,1]), Rotation(200, 1, 60))
    with pytest.raises(ValueError, match='cover'):
        render_component(comp, Response([7900,8100],[1,1]), GaussianOptics(1,1),
            LinearGeometry(8000,10), source_xy=(0,0), shape=(5,5), area_cm2=1,total_time_s=1)
    with pytest.raises(ValueError, match='quadrature'):
        spatial_samples(Sersic(2, 8), Sampling(radial_order=2))


def test_trace_reflection_changes_dispersion_not_source_shape():
    geometry = LinearGeometry(0,-10,.02,.3,1,2,(-1000,-500))
    wave=np.array([6000.,8000.])
    a,b,c=geometry.offsets(wave)
    x,y,valid=reflected_geometry(geometry).offsets(wave)
    np.testing.assert_allclose(x,-a)
    np.testing.assert_allclose(y,b)
    np.testing.assert_array_equal(valid,c)
    order=SpectralOrder(1,Response([6000,9000],[.4,.4]),geometry,GaussianOptics(1,1))
    inward=InwardDispersion(40,'test scenario')
    assert inward.orient([order],(39,0))[0].geometry.offsets(wave)[0][0]>0
    assert inward.orient([order],(40,0))[0].geometry.offsets(wave)[0][0]<0


def test_rt_is_independent_of_light_radius_and_pa():
    rotation=Rotation(200,3,60)
    expected=200*2/np.pi*np.arctan(np.array([1.,3.,6.])/3)
    np.testing.assert_allclose(rotation.circular_velocity([1,3,6]),expected)
    assert Component(Sersic(7,1,.7,80),EmissionLine(8000,1),rotation).rotation.rt_pixel==3
