import numpy as np
import pytest
from scipy.special import ndtr

from cess.slitless2d import (Spectrum, Response, LinearGeometry, IntrinsicGaussian,
                             GaussianOptics, render_gaussian)
from cess.slitless2d.selection import select_trace_candidates


def select(points, *, geom=None, response=None, optics=None, shape=(10, 10),
           origin=(0, 0), k=6.):
    return select_trace_candidates(
        points, shape, origin_xy=origin,
        geometry=geom or LinearGeometry(100., 1.),
        response=response or Response([110., 120.], [1., 1.]),
        intrinsic=IntrinsicGaussian(.2, .2),
        optics=optics or GaussianOptics(.8, .8), k_sigma=k)


def test_off_detector_trace_reaches_canvas_and_outside_tail_is_bounded():
    xy = np.array([[-10., 5.], [-100., 5.], [np.nan, 0.], [np.inf, 0.]])
    selected = select(xy)
    assert selected.status.tolist() == ['candidate', 'outside', 'unprojectable', 'unprojectable']
    assert selected.trace_dx_bounds == (10., 20.)
    assert selected.tail_fraction_bound == pytest.approx(4*ndtr(-6.))
    assert not selected.status.flags.writeable
    sed = Spectrum([110., 120.], [1., 1.])
    response = Response([110., 120.], [1., 1.])
    opts = dict(sed=sed, response=response, intrinsic=IntrinsicGaussian(.2, .2),
                optics=GaussianOptics(.8, .8), geometry=LinearGeometry(100., 1.),
                shape=(10, 10), origin_xy=(0, 0), area_cm2=10000., total_time_s=100.)
    image, budget = render_gaussian(source_xy=xy[0], **opts)
    assert image.sum() > 0
    image, budget = render_gaussian(source_xy=xy[1], **opts)
    assert image.sum() <= selected.tail_fraction_bound * budget['input_response_e']


def test_diagonal_box_is_conservative_and_can_return_false_positives():
    # Trace runs from (0,0) to (10,10), so source (0,-10) can place
    # opposite bounding-box corners on a 1x1 detector, although the narrow
    # diagonal line itself never crosses its centre.
    g = LinearGeometry(100., 1., slope=1.)
    r = Response([100., 100. + 10*np.sqrt(2)], [1., 1.])
    out = select([[0., -10.]], geom=g, response=r, shape=(1, 1), k=.01)
    assert out.status.tolist() == ['candidate']
    assert np.allclose(out.trace_dx_bounds, (0., 10.))
    assert np.allclose(out.trace_dy_bounds, (0., 10.))


def test_negative_dispersion_beam_clipping_and_chromatic_psf():
    g = LinearGeometry(110., -2., slope=.2, intercept=2., xoff=1., yoff=-1., dx_range=(-3., 5.))
    r = Response([90., 110., 130.], [0., 1., 0.])
    o = GaussianOptics(1., 2., lambda_ref_A=100., wavelength_power=1.)
    out = select([[40., -20.]], geom=g, response=r, optics=o, origin=(17, -8))
    assert out.trace_dx_bounds == (-3., 5.)
    assert out.wavelength_bounds_A == pytest.approx((110.-8*np.sqrt(1.04), 110.+8*np.sqrt(1.04)))
    wmax = out.wavelength_bounds_A[1]
    assert out.kernel_halfwidth_xy_pixel == pytest.approx(
        (6*np.hypot(.2, wmax/100.), 6*np.hypot(.2, 2*wmax/100.)))
    assert out.trace_dy_bounds == pytest.approx((.2, 1.8))


def test_disjoint_beam_and_all_zero_response_have_explicit_states():
    out = select([[2., 2.], [np.nan, 1.]], geom=LinearGeometry(100., 1., dx_range=(50., 60.)))
    assert out.status.tolist() == ['no_trace', 'unprojectable']
    assert out.trace_dx_bounds is None and not out.candidate.any()
    with pytest.raises(ValueError, match='no positive efficiency'):
        select([[1., 1.]], response=Response([110., 120.], [0., 0.]))


def test_nonzero_canvas_origin_boundary_is_included():
    # A mathematical bounding-box contact is retained even though exact
    # half-open beam endpoints and Gaussian tails make it a conservative case.
    g = LinearGeometry(100., 1.)
    r = Response([110., 120.], [1., 1.])
    h = 6*np.hypot(.2, .8)
    x = 100. - .5 - h - 20.
    out = select([[x, 201.], [x-1.e-4, 201.]], geom=g, response=r,
                 shape=(5, 5), origin=(100, 200))
    assert out.status.tolist() == ['candidate', 'outside']


def test_source_specific_anchor_must_not_be_reused():
    g = LinearGeometry(100., 1., provenance={'source_xy_detector': [2., 3.]})
    assert select([[2., 3.]], geom=g).status[0] == 'candidate'
    with pytest.raises(ValueError, match='field-anchored'):
        select([[2., 3.], [2., 4.]], geom=g)


@pytest.mark.parametrize('bad', [[[1, 2, 3]], [1, 2]])
def test_wrong_source_shape_rejected(bad):
    with pytest.raises(ValueError, match='shape'):
        select(bad)
