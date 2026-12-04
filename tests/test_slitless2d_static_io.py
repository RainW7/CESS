import json
import numpy as np
import pytest
from astropy.io import fits
from scipy.special import ndtr
from cess.slitless2d import (Spectrum, Response, LinearGeometry, IntrinsicGaussian,
                             GaussianOptics, render_gaussian, write_fits)


def render(**kwargs):
    options = dict(source_xy=(0., 0.), shape=(15, 31), origin_xy=(-15, -7),
                   area_cm2=1., total_time_s=1.)
    options.update(kwargs)
    return render_gaussian(Spectrum([7990., 8010.], [2., 2.]),
                           Response([7990., 8010.], [.7, .7]),
                           IntrinsicGaussian(.8, 1.2), GaussianOptics(.6, .9),
                           LinearGeometry(8000., 2.), **options)


def test_static_flux_budget_and_spectral_refinement():
    coarse, meta = render(max_step_A=2.)
    fine, _ = render(max_step_A=1.)
    assert abs(meta['closure_error_e']) < 1e-10 * meta['input_response_e']
    assert np.abs(coarse - fine).sum() / fine.sum() < 1e-5
    assert meta['detector_loss_e'] >= 0


def test_monochromatic_analytic_pixel_probabilities():
    from cess.slitless2d.static import monochromatic_image
    result = monochromatic_image((13, 13), (-6, -6), (.2, -.3),
                                 IntrinsicGaussian(.8, 1.2), GaussianOptics(.6, .9), 8000.)
    coords = np.arange(-6, 7)
    sx, sy = np.hypot(.8, .6), np.hypot(1.2, .9)
    px = ndtr((coords + .5 - .2) / sx) - ndtr((coords - .5 - .2) / sx)
    py = ndtr((coords + .5 + .3) / sy) - ndtr((coords - .5 + .3) / sy)
    np.testing.assert_allclose(result, np.outer(py, px), atol=2e-16)


def test_fits_roundtrip_provenance_and_no_overwrite(tmp_path):
    image, budget = render()
    path = tmp_path / 'image.fits'
    write_fits(path, image, budget)
    with fits.open(path, checksum=True) as hdus:
        np.testing.assert_array_equal(hdus['EXPECTED'].data, image)
        h = hdus['EXPECTED'].header
        assert (h['X0'], h['Y0'], h['BUNIT']) == (-15, -7, 'electron')
        metadata = json.loads(hdus['PROVENANCE'].data.tobytes().decode('utf-8'))
        assert metadata['spectrum']['fnu_ujy'] == [2., 2.]
        assert metadata['response']['efficiency'] == [.7, .7]
        assert metadata['geometry']['lambda0_A'] == 8000.
        assert metadata['geometry']['dlambda_dp'] == 2.
        assert metadata['geometry']['dx_range'] == ['-inf', '+inf']
        assert 'not calibrated CSST' in metadata['status']
        assert all(hdu.verify_checksum() == 1 for hdu in hdus)
    with pytest.raises(OSError):
        write_fits(path, image, budget)
    with pytest.raises(ValueError, match='total'):
        write_fits(tmp_path / 'invalid.fits', image * 2, budget)


def test_fractional_detector_origin_rejected():
    with pytest.raises(ValueError, match='origin_xy'):
        render(origin_xy=(-15.5, -7))
