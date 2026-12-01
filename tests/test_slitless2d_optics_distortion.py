"""Numerical contracts for the CSST v3 slitless optics and detector geometry."""

from dataclasses import replace
import json
from pathlib import Path
import pickle
import warnings

import numpy as np
import pytest
from astropy.constants import h
from astropy.io import fits
from astropy.wcs import WCS
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import gammainc, gammaincinv

from cess.slitless2d import (
    CSSTFieldDistortion, CSSTOpticalPSF, CSSTSLSPSFInterp, Component, EmissionLine,
    FITS2DPSFOptics, FastMultiLineRenderer, GaussianOptics, LinearGeometry,
    PSFKernel2D, PolynomialGeometry, Response, Rotation, Sampling, Sersic, Spectrum,
    adaptive_spatial_samples, fit_kinematics_2d, fit_multiroll_kinematics_2d,
    get_csst_preset, legacy_linear_geometry, load_chip_geometry,
    load_polynomial_geometry, make_line_complex_components, measure_psf_metrics,
    render_ccd_field, render_component, render_component_subset, render_static_separable_fft,
    simulate_parametric_galaxy, spatial_samples, write_ccd_field_fits,
)
from cess.slitless2d.observation import Galaxy


V3 = Path(__file__).resolve().parents[1] / 'src/cess/slitless2d/data/csst_msc_sim_v3'
MODEL = V3 / 'field_distortion/FieldDistModel_v2.0.pickle'
DEMO = Path('/Users/rain/emulator/sls_1d_spec-master/example/output')
CHIPS = (1, 2, 3, 4, 5, 10, 21, 26, 27, 28, 29, 30)
OPTICAL_MODE = dict(band='GI', chip_id=1, psf_mode='csst_optical_2d',
                    apply_field_distortion=True)


def relative_l2(image, reference):
    return np.linalg.norm(image - reference) / np.linalg.norm(reference)


def gaussian_stamp(size, sigma_x, sigma_y=None):
    y, x = np.indices((size, size)) - size // 2
    image = np.exp(-0.5 * ((x / sigma_x)**2 + (y / (sigma_y or sigma_x))**2))
    return image / image.sum()


@pytest.fixture(scope='module')
def gi_preset():
    return get_csst_preset(**OPTICAL_MODE)


def test_gauss_jacobi_sersic_and_adaptive_spatial_convergence():
    coarse = Sampling(radial_order=20, azimuthal_order=40, cutoff_re=5.)
    for n in (0.54, 0.77, 1.23, 2.71, 4.37, 7.85):
        mass = spatial_samples(Sersic(20., n), coarse)[2]
        enclosed = gammainc(2*n, gammaincinv(2*n, .5) * coarse.cutoff_re**(1/n))
        assert abs(mass.sum() - enclosed) < 1e-10
    with pytest.raises(ValueError, match='mass quadrature'):
        spatial_samples(Sersic(2., 8.), Sampling(radial_order=2))

    disk = Sersic(20., 1., .7, 33.)
    adaptive = replace(coarse, adaptive_spatial=True)
    _, _, weights, radii, _, enclosed = adaptive_spatial_samples(disk, adaptive)
    _, counts = np.unique(radii, return_counts=True)
    assert counts[-1] > counts[0]
    assert weights.sum() == pytest.approx(enclosed, abs=1e-10, rel=0)

    def render(sampling):
        image, _ = render_component(
            Component(disk, EmissionLine(8100., 1e-14)), Response([8000, 8200], [1, 1]),
            GaussianOptics(1.35, 1.35), LinearGeometry(8100., 9.),
            source_xy=(.3, -.2), origin_xy=(-104, -104), shape=(209, 209),
            area_cm2=1000., total_time_s=100., sampling=sampling,
        )
        return image

    reference = render(replace(coarse, radial_order=64, azimuthal_order=256))
    coarse_error = relative_l2(render(coarse), reference)
    adaptive_error = relative_l2(render(adaptive), reference)
    assert adaptive_error < .01
    assert adaptive_error < coarse_error / 10


@pytest.mark.parametrize('distorted', (False, True), ids=('undistorted', 'distorted'))
@pytest.mark.parametrize('model', ('gaussian', 'optical'))
def test_render_static_separable_fft_gaussian_and_nongaussian_and_distortion(
        gi_preset, model, distorted):
    optics = gi_preset.optics if model == 'optical' else GaussianOptics(1.4, 1.1)
    distortion = gi_preset.field_distortion if distorted else None
    # Constant f_nu and efficiency give an independent integral of d(lambda)/lambda.
    lo, hi = 8060., 8140.
    continuum = Component(Sersic(7., 1., .65, 34.), Spectrum([lo, hi], [80., 80.]))
    args = (continuum, Response([lo, hi], [.7, .7]), optics, LinearGeometry(8100., 5., .09))
    sampling = Sampling(radial_order=32, azimuthal_order=72, cutoff_re=4., max_wave_step_A=20.)
    kwargs = dict(source_xy=(3685.3, 850.7), origin_xy=(3628, 796), shape=(111, 115),
                  area_cm2=900., total_time_s=120., sampling=sampling, field_distortion=distortion)
    ref, _ = render_component(*args, **kwargs)
    image = render_static_separable_fft(*args, **kwargs)
    enclosed = gammainc(2., gammaincinv(2., .5) * sampling.cutoff_re)
    expected = 80e-29 * .7 * np.log(hi/lo) / h.cgs.value * 900. * 120. * enclosed
    for flux in (ref.sum(), image.sum()):
        assert flux == pytest.approx(expected, rel=.001)
    assert relative_l2(image, ref) < .01

    halves = [render_static_separable_fft(*args, **kwargs, split_x=3685., split_side=side)
              for side in ('left', 'right')]
    assert all(.3 < half.sum() / expected < .7 for half in halves)
    assert_allclose(halves[0] + halves[1], image, rtol=0, atol=1e-12 * image.max())
    x = np.arange(image.shape[1])
    centroids = [x @ half.sum(axis=0) / half.sum() for half in halves]
    assert centroids[0] < centroids[1]


def finite_jacobian(transform, xy, step=.05):
    return np.column_stack([
        (np.asarray(transform(*(xy + delta))) - transform(*(xy - delta))) / (2*step)
        for delta in step * np.eye(2)
    ])


@pytest.fixture(scope='module')
def official_planes():
    # The packaged MSC pickle uses historical NumPy/SciPy module names.
    with MODEL.open('rb') as stream, warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'numpy\.core\..* is deprecated', DeprecationWarning)
        warnings.filterwarnings('ignore', r'Please import .*scipy\.interpolate.*', DeprecationWarning)
        return pickle.load(stream)


@pytest.mark.parametrize('chip_id', CHIPS)
def test_official_field_distortion_all_12_spectroscopic_chips(chip_id, official_planes):
    model = CSSTFieldDistortion(chip_id=chip_id, strict_bounds=True)
    assert model.model_path == MODEL
    assert model.provenance()['residual_planes'] == [1, 2, 3, 4]
    xy = np.array([1570.25, 2610.75])
    fp = np.array(model.chip.local_to_fp(*xy))
    positions = xy[:, None] + np.array([[0., 2500., 6100.], [0., 1800., 4900.]])
    shifts = []
    for plane in range(1, 5):
        kw = dict(wave_index=plane)
        distorted = model.local_to_distorted_local(*positions, **kw)
        # Independent evaluation also detects swapped planes or residual chip labels.
        raw = official_planes[f'wave{plane}']
        global_xy = np.array([raw[k].ev(*fp) for k in ('xImagePos', 'yImagePos')])
        residual = raw['residual'][f'ccd{chip_id:02d}']
        correct_xy = global_xy + [residual[k].ev(*global_xy) for k in ('xResidual', 'yResidual')]
        assert_allclose(np.asarray(distorted)[:, 0], xy + (correct_xy - fp), rtol=0, atol=1e-8)
        assert_allclose(model.distorted_local_to_local(*distorted, **kw), positions,
                        rtol=0, atol=1e-6)
        j_fp = finite_jacobian(lambda x, y: model.undistorted_to_distorted_fp(x, y, **kw), fp)
        assert_allclose(model.jacobian_fp(*fp, **kw), j_fp, rtol=0, atol=1e-6)
        j = finite_jacobian(lambda x, y: model.local_to_distorted_local(x, y, **kw), xy)
        diag = model.jacobian_and_shear(*xy, **kw)
        assert_allclose(diag['jacobian'], j, rtol=0, atol=1e-6)
        g = np.array([j[1, 1] - j[0, 0], -j[0, 1] - j[1, 0]]) / j.trace()
        assert_allclose([diag['g1'], diag['g2']], g, rtol=0, atol=1e-6)
        assert diag['shear_amp'] == pytest.approx(np.linalg.norm(g), abs=1e-6)
        offset = np.asarray(distorted)[:, 0] - xy
        assert_allclose([diag['shift_dx_pix'], diag['shift_dy_pix']], offset, atol=1e-9)
        shifts.append(offset)
        if chip_id == 1:
            assert model.chip.chip_name == 'GI-1'
            assert np.linalg.norm(offset) > 1.
            assert np.linalg.norm(g) > 1e-4
    assert np.all(np.linalg.norm(np.diff(shifts, axis=0), axis=1) > 1e-6)


def test_distortion_morphology_offsets_and_tan_wcs(gi_preset):
    model = gi_preset.field_distortion
    xy = np.array([350., 650.])
    offsets = np.array([[0., 1.7, -2.1], [0., -2.4, 1.3]])
    kw = dict(anchor_xy_local=xy, wave_index=3)
    linear = model.warp_local_offsets(*offsets, **kw)
    warped = model.warp_local_offsets(*offsets, nonlinear=True, **kw)
    assert_allclose(linear, warped, rtol=0, atol=1e-5)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [150., 2.]
    wcs.wcs.crpix = xy + 1.
    wcs.wcs.cdelt = np.array([-.074, .074]) / 3600.
    positions = xy[:, None] + offsets
    sky = wcs.pixel_to_world_values(*positions)
    expected = model.local_to_distorted_local(*positions, wave_index=3)
    assert_allclose(model.distort_sky_to_local(*sky, wcs=wcs, wave_index=3), expected,
                    rtol=0, atol=1e-7)
    assert_allclose(np.asarray(expected) - np.asarray(expected)[:, :1], warped, atol=1e-9)


def test_distortion_chromatic_boundaries_and_out_of_domain(gi_preset):
    model = gi_preset.field_distortion
    waves = [6986.9, 6987., 7769.9, 7770., 8590.9, 8591.]
    xy = (1100., 900.)
    index = [1, 2, 2, 3, 3, 4]
    assert_allclose(model.local_to_distorted_local(*xy, wavelength_A=waves),
                    model.local_to_distorted_local(*xy, wave_index=index), rtol=0, atol=1e-9)
    assert not model.is_within_bounds(1e8, 1e8)
    with pytest.raises(ValueError, match='outside'):
        model.undistorted_to_distorted_fp(1e8, 1e8, strict_bounds=True)
    with pytest.raises(ValueError, match='inverse'):
        model.distorted_to_undistorted_fp(1e8, 1e8)


def test_render_component_warps_morphology_and_partitions_samples(gi_preset):
    # A constant, centered Gaussian adds the same covariance in both frames.
    xy = (3685.3, 850.7)
    disk = Sersic(6., 1., .55, 28.)
    args = (Component(disk, EmissionLine(8100., 1e-14)), Response([8000., 8200.], [1., 1.]),
            GaussianOptics(1.4, 1.4), LinearGeometry(8100., 5.))
    sampling = Sampling(radial_order=24, azimuthal_order=64, cutoff_re=4.)
    kwargs = dict(source_xy=xy, origin_xy=(3645, 811), shape=(81, 81), area_cm2=900.,
                  total_time_s=120., sampling=sampling)
    model = gi_preset.field_distortion
    native, _ = render_component(*args, **kwargs)
    warped, _ = render_component(*args, field_distortion=model, **kwargs)
    dx, dy, weights = spatial_samples(disk, sampling)[:3]
    offsets = np.stack([dx, dy])
    cov = (offsets * weights) @ offsets.T / weights.sum()
    jac = finite_jacobian(model.local_to_distorted_local, np.array(xy))
    def covariance(image):
        y, x = np.indices(image.shape)
        positions = np.stack([x.ravel(), y.ravel()])
        mass = image.ravel() / image.sum()
        centered = positions - (positions @ mass)[:, None]
        return (centered * mass) @ centered.T

    assert_allclose(covariance(warped) - covariance(native), jac @ cov @ jac.T - cov,
                    atol=1e-6, rtol=0)
    left = xy[0] + (jac @ offsets)[0] < 3685.
    parts = []
    for mask in (left, ~left):
        part, budget = render_component_subset(*args, sample_mask=mask,
                                               field_distortion=model, **kwargs)
        assert budget['selected_fraction'] == pytest.approx(weights[mask].sum())
        parts.append(part)
    assert_allclose(sum(parts), warped, rtol=0, atol=1e-12 * warped.max())


@pytest.mark.parametrize('cubic', (0., .0008), ids=('quadratic', 'cubic'))
def test_polynomial_geometry_curved_trace_nonlinear_dispersion_and_conf_parity(cubic):
    coeffs = (.6, -.12, .014, cubic) if cubic else (.6, -.12, .014)
    geom = PolynomialGeometry(coeffs, (8100., -8., .018), xoff=1.25, yoff=-.4,
                              dx_range=(-28., 35.))
    dx = np.array([-28., -15.8, -.4, 1.25, 18., 35.])
    u = dx - 1.25
    arc = np.array([quad(lambda t: np.hypot(1., -.12 + .028*t + 3*cubic*t*t),
                         0, upper, epsabs=1e-12, epsrel=1e-12)[0] for upper in u])
    wave = 8100. - 8*arc + .018*arc**2
    assert_allclose(geom.wavelength(dx), wave, rtol=0, atol=1e-10)
    # Use the actual forward values at exact edges to test the half-open support.
    native_wave = geom.wavelength(dx)
    x, y, valid = geom.offsets(native_wave)
    assert_allclose(x, dx, rtol=0, atol=1e-9)
    assert_allclose(y, -.4 + .6 - .12*u + .014*u**2 + cubic*u**3, rtol=0, atol=1e-9)
    assert_array_equal(valid, [True, True, True, True, True, False])
    mirrored = geom.reflected()
    mx, my, mv = mirrored.offsets(native_wave)
    assert_allclose(mx, -x, rtol=0, atol=1e-9)
    assert_allclose(my, y, rtol=0, atol=1e-9)
    assert_allclose(mirrored.wavelength(-dx), native_wave, rtol=0, atol=1e-10)
    assert_array_equal(mv, valid)


@pytest.mark.parametrize('grating', ('GU1', 'GU2', 'GV1', 'GV2', 'GI1', 'GI2'))
def test_packaged_polynomial_geometry_matches_every_affine_beam(grating):
    path = V3 / 'sls_conf' / f'CSST_{grating}.conf'
    for beam in 'ABCDE':
        args = (path, beam, (3722.4, 1456.8))
        kwargs = dict(detector_to_config_offset=(1., -.5), accept_zero_trace_typo=True)
        legacy = legacy_linear_geometry(*args, **kwargs)
        geom = load_polynomial_geometry(*args, **kwargs)
        assert geom.dx_range == legacy.dx_range
        lo, hi = legacy.dx_range
        dx = np.r_[lo-1, np.linspace(lo, hi, 7), hi+1]
        wave = legacy.wavelength(dx)
        assert_allclose(geom.wavelength(dx), wave, atol=1e-9, rtol=0)
        gx, gy, valid = geom.offsets(wave)
        lx, ly, allowed = legacy.offsets(wave)
        assert_allclose([gx, gy], [lx, ly], rtol=0, atol=1e-9)
        assert_array_equal(valid, allowed)


def test_polynomial_trace_warp_and_provenance(gi_preset):
    model = gi_preset.field_distortion
    xy = (720., 850.)
    args = (V3 / 'sls_conf/CSST_GI2.conf', 'A', xy)
    native = load_polynomial_geometry(*args)
    warped = load_polynomial_geometry(*args, field_distortion=model, apply_trace_warp=True)
    jac = finite_jacobian(model.local_to_distorted_local, np.array(xy))
    wave = np.array([7000., 8000., 9000.])
    dx, dy, valid = native.offsets(wave)
    assert valid.all()
    wx, wy, warped_valid = warped.offsets(wave)
    assert_allclose([wx, wy], jac @ [dx, dy], rtol=0, atol=1e-6)
    assert_array_equal(warped_valid, valid)
    assert_allclose(warped.wavelength(wx), wave, rtol=0, atol=1e-9)
    assert warped.provenance['apply_trace_warp'] is True
    assert warped.provenance['field_distortion'] == model.provenance()
    assert_allclose(warped.provenance['local_jacobian'], jac, rtol=0, atol=1e-6)


def test_psf_kernel_pixel_response_contract_and_metrics():
    n, sigma, scale = 4, 2., .074
    kernel = PSFKernel2D(gaussian_stamp(129, n*sigma), n, scale)
    m = measure_psf_metrics(kernel.image, scale/n)
    assert_allclose(m['centroid_xy_pix'], (64., 64.), rtol=0, atol=1e-12)
    assert_allclose([m['sigma_x_pix']/n, m['sigma_y_pix']/n], sigma, rtol=0, atol=1e-11)
    assert_allclose([m['e1'], m['e2']], 0., atol=1e-14)
    assert m['fwhm_arcsec']/scale == pytest.approx(2*np.sqrt(2*np.log(2))*sigma, rel=.004)
    assert m['ree80_arcsec']/scale == pytest.approx(np.sqrt(2*np.log(5))*sigma, rel=.004)
    effective = kernel.with_pixel_response()
    assert effective.with_pixel_response() is kernel.with_pixel_response()
    assert effective.includes_pixel_response and not kernel.includes_pixel_response
    assert effective.image.min() >= 0
    assert effective.image.sum() == pytest.approx(1., abs=2e-15)
    # At 4x sampling the two edge cells overlap half as much of the square
    # detector pixel as the three interior cells.
    box_variance = np.average((np.arange(-2, 3)/n)**2, weights=[.5, 1., 1., 1., .5])
    assert_allclose(np.square(effective.effective_sigma_pix()), sigma**2 + box_variance,
                    atol=1e-11, rtol=0)
    shift = (.3, -.4)
    detected = effective.resample_to_detector(shift_xy=shift)
    assert detected.min() >= 0
    assert_allclose(detected.sum(), 1., rtol=0, atol=2e-15)
    assert_allclose(detected, kernel.resample_to_detector(shift_xy=shift), rtol=0, atol=1e-15)
    center = (np.array(detected.shape[::-1])-1)/2
    m = measure_psf_metrics(detected, scale)
    assert_allclose(m['centroid_xy_pix'], center + shift, rtol=0, atol=1e-9)


@pytest.mark.parametrize('band,chip,wave,target', [
    ('GU', 3, 3370., .17), ('GV', 5, 5250., .19), ('GI', 1, 8100., .19),
    ('GI', 1, 8100., .30),
])
def test_csst_optical_psf_diffraction_aberrations_and_caching(band, chip, wave, target):
    optics = CSSTOpticalPSF(band=band, chip_id=chip,
                            target_ree80_arcsec=target if target == .30 else None)
    center = optics.kernel_2d(wave, oversamp=4)
    corner = optics.kernel_2d(wave, source_xy=(100., 100.), oversamp=4)
    # Both queries belong to the same 1 Å / 4 pixel cache cell.
    assert corner is optics.kernel_2d(wave+.2, source_xy=(101., 99.), oversamp=4)
    assert center is not corner
    scale = optics.detector_pixel_scale_arcsec/4
    ree = measure_psf_metrics(center.image, scale)['ree80_arcsec']
    assert ree == pytest.approx(target, abs=.005, rel=0)
    assert measure_psf_metrics(corner.image, scale)['ree80_arcsec'] > ree
    assert np.abs(corner.image - corner.image[::-1, ::-1]).sum() > .1
    assert_allclose(center.image, center.image[::-1, ::-1], atol=1e-12)


def test_fraunhofer_airy_rings_and_four_spider_spikes():
    # First two dark rings of a circular pupil are at 1.22 and 2.23 lambda/D.
    wave = 8100.
    airy = CSSTOpticalPSF(obscuration=0., spider_width_frac=0., jitter_sigma_arcsec=0.,
                          target_ree80_arcsec=.081)
    scale_lambda_d = wave * 1e-10 / airy.diameter_m * np.rad2deg(1.) * 3600.
    kernel = airy.kernel_2d(wave, oversamp=10)
    y, x = np.indices(kernel.image.shape) - kernel.image.shape[0]//2
    radius = np.hypot(x, y) * kernel.pixel_scale_arcsec/kernel.oversamp / scale_lambda_d
    def annulus(r):
        return kernel.image[abs(radius - r) < .05].mean()

    assert annulus(1.63) > 2 * max(annulus(1.22), annulus(2.23))
    assert annulus(2.68) > 2 * max(annulus(2.23), annulus(3.24))
    assert annulus(1.63) > annulus(2.68)

    for width in (0., .025):
        optics = replace(airy, target_ree80_arcsec=.19, spider_width_frac=width)
        kernel = optics.kernel_2d(wave, oversamp=6)
        image = kernel.image
        y, x = np.indices(image.shape) - image.shape[0]//2
        radius = np.hypot(x, y) * kernel.pixel_scale_arcsec/kernel.oversamp / scale_lambda_d
        wings = (radius > 8) & (radius < 11)
        diagonal = image[wings & (abs(abs(x) - abs(y)) < 2)].mean()
        for along, across in ((x, y), (-x, y), (y, x), (-y, x)):
            ratio = image[wings & (along > 0) & (abs(across) < 2)].mean() / diagonal
            if width:
                assert ratio > 3
            else:
                assert ratio == pytest.approx(1., abs=.1)


@pytest.mark.parametrize('filename,effective', [
    ('demo3_opticalpsf.fits', False), ('demo3_epsf.fits', True),
])
def test_fits_2d_psf_real_files_and_cube_interpolation(filename, effective):
    path = DEMO / filename
    if not path.exists():
        pytest.skip(f'Local PSF stamp absent: {path}')
    optics = FITS2DPSFOptics(path, includes_pixel_response=effective)
    kernel = optics.kernel_2d(8100., oversamp=2)
    m = measure_psf_metrics(kernel.image, kernel.pixel_scale_arcsec/kernel.oversamp)
    assert kernel.includes_pixel_response is effective
    assert kernel.provenance['includes_pixel_response'] is effective
    assert kernel.image.min() >= 0
    assert_allclose(m['flux_sum'], 1., rtol=0, atol=2e-15)
    assert_allclose(m['centroid_xy_pix'], (np.array(kernel.image.shape[::-1])-1)/2,
                    rtol=0, atol=1e-5)
    assert 0 < m['ree80_arcsec'] < np.inf


def test_fits_chromatic_cube_interpolates_normalized_planes_and_clamps(tmp_path):
    # Unequal plane fluxes distinguish interpolation before and after normalization.
    planes = np.stack([gaussian_stamp(31, s) for s in (1.5, 2.8, 4.1)])
    hdu = fits.PrimaryHDU(planes * np.array([1., 4., 2.])[:, None, None])
    hdu.header.update(PIXSCALE=.074, CTYPE3='WAVE', CUNIT3='nm', CRPIX3=1.,
                      CRVAL3=650., CDELT3=150.)
    path = tmp_path / 'chromatic.fits'
    hdu.writeto(path)
    optics = FITS2DPSFOptics(path, target_half_size_pix=15)
    assert_allclose(optics.provenance()['wavelength_grid_A'], [6500., 8000., 9500.])

    def stamp(wave):
        return optics.kernel_2d(wave, oversamp=1).image

    for wave, expected in ((6000., planes[0]), (6500., planes[0]), (8000., planes[1]),
                           (9500., planes[2]), (10000., planes[2])):
        assert_allclose(stamp(wave), expected, atol=1e-12, rtol=0)
    for wave in (6875., 7250., 7625., 8750.):
        index = int(wave >= 8000.)
        fraction = (wave - (6500. + 1500.*index))/1500.
        expected = (1-fraction)*planes[index] + fraction*planes[index+1]
        assert_allclose(stamp(wave), expected, atol=1e-12, rtol=0)


@pytest.fixture
def pca_library(tmp_path):
    root = tmp_path / 'SLS_PSF_PCA_fp'
    root.mkdir()
    waves = np.array([[.27, .43, .65], [.31, .49, .74], [.35, .55, .82], [.39, .61, .91]])
    np.savetxt(root / 'wavelist.dat', waves)
    # Native files store focal-plane (y,x) in mm. Include a fifth node far
    # enough away to distinguish nearest-four IDW from all-node averaging.
    nodes = np.array([[3685., 4100.], [3635., 4110.], [3674., 4150.],
                      [3730., 4070.], [3920., 4020.]])
    chip = load_chip_geometry(1)
    fp_x, fp_y = chip.local_to_fp(*nodes.T)
    pos = np.column_stack([fp_y, fp_x])*chip.pix_size_mm
    mix = np.array([.05, .85, .32, .66, 1.])
    coeff = np.stack([1-mix, mix])
    basis = {}
    for side_idx, grating in enumerate(('GI1', 'GI2')):
        for order in (0, 1):
            for subband in range(1, 5):
                folder = root / grating / f'PSF_Order_{order}' / str(subband)
                folder.mkdir(parents=True)
                sx = 1. + .5*side_idx + .3*order + .12*subband
                pcs = np.stack([gaussian_stamp(21, sx, 1.3), gaussian_stamp(21, 2.8, sx+.8)])
                basis[grating, order, subband] = pcs
                fits.HDUList([fits.PrimaryHDU(pcs.reshape(2, -1).T), fits.ImageHDU(pos),
                              fits.ImageHDU(coeff)]).writeto(folder / 'calibration_PCs.fits')
    # Match native and output cells so the expected reconstruction is a
    # rotated linear combination of the input PC images, without resampling.
    native_scale = np.rad2deg(.005e-3 / 28.) * 3600.
    optics = CSSTSLSPSFInterp(root, chip_id=1, band='GI', detector_pixel_scale_arcsec=native_scale,
                              stamp_half_pix=10)
    return optics, nodes, mix, basis


def test_csst_sls_psf_interp_official_3hdu_pca_fixture(pca_library):
    optics, nodes, mix, basis = pca_library
    for xy, grating in ((nodes[0], 'GI1'), ((3684.75, 4102.3), 'GI2')):
        dist = np.linalg.norm(nodes - xy, axis=1)
        nearest = np.argsort(dist)[:4]
        if dist[nearest[0]] == 0:
            weights = np.array([1., 0., 0., 0.])
        else:
            weights = 1./dist[nearest]
            weights /= weights.sum()
        local_mix = weights @ mix[nearest]
        for ori_order in (0, 1):
            for subband, wave in enumerate((6500., 7400., 8200., 9100.), 1):
                kernel = optics.kernel_2d(wave, source_xy=xy, order=ori_order, oversamp=1)
                p = kernel.provenance
                assert (p['grating'], p['pca_order'], p['subband']) == (grating, ori_order, subband)
                assert_array_equal(p['node_indices'], nearest)
                assert_allclose(p['node_weights'], weights, atol=1e-12)
                a, b = basis[grating, ori_order, subband]
                expected = np.rot90((1-local_mix)*a + local_mix*b)
                assert_allclose(kernel.image, expected, rtol=0, atol=1e-12)


def test_pca_contamination_orders_broaden_order_zero_in_quadrature(pca_library):
    optics, nodes, _, _ = pca_library
    def kernel(order):
        return optics.kernel_2d(8200., source_xy=nodes[0], order=order, oversamp=1)
    zero = kernel(0)
    var0 = np.square(zero.effective_sigma_pix())
    scale = zero.pixel_scale_arcsec
    for order, sigma in ((-1, .28032345), (2, .39900183), (-2, 1.19883098), (3, .39900183)):
        higher = kernel(order)
        assert higher.provenance['pca_file'] == zero.provenance['pca_file']
        assert_allclose(higher.image.sum(), 1., rtol=0, atol=2e-15)
        added_variance = (np.square(higher.effective_sigma_pix()) - var0)*scale**2
        assert_allclose(added_variance, sigma**2, rtol=3e-5)


# Redshifted H-alpha, flux in erg/cm²/s, velocities in km/s and radii in pixels.
RE, RT, VPROJ, VSYS, SIGMA_V = 5., 2.8, 205., 47., 35.
REDSHIFT, FLUX = .2, 2e-13
LINE_SAMPLING = Sampling(radial_order=16, azimuthal_order=24, cutoff_re=4.,
                         line_order=3, adaptive_spatial=True)


def disk_visit(inst, side, complex_name='Halpha', vproj=VPROJ, delta_pa=0.,
               reference_sampling=LINE_SAMPLING):
    xy, pa = ((720., 850.), 90.) if side == 'left' else ((8440., 850.), 270.)
    order, = inst.make_order_factory(orders=(1,), side=side)(xy)
    config = 'CSST_GI2.conf' if side == 'left' else 'CSST_GI1.conf'
    assert Path(order.geometry.provenance['path']).name == config
    morphology = Sersic(RE, 1., .5, pa)
    inclination = 60.
    rotation = Rotation(vproj/np.sin(np.deg2rad(inclination)), RT, inclination, VSYS)
    components = make_line_complex_components(
        replace(morphology, pa_deg=pa+delta_pa), complex_name=complex_name,
        redshift=REDSHIFT, primary_flux_erg_cm2_s=FLUX, rotation=rotation, sigma_v_km_s=SIGMA_V,
    )
    waves = tuple(comp.spectrum.wavelength_A for comp in components)
    dx, dy, valid = order.geometry.offsets(6562.8*(1+REDSHIFT))
    assert valid
    shape = (39, 43)
    origin = (round(xy[0]+dx)-shape[1]//2, round(xy[1]+dy)-shape[0]//2)
    exposure = dict(source_xy=xy, origin_xy=origin, area_cm2=inst.area_cm2,
                    total_time_s=inst.total_exposure_s, field_distortion=inst.field_distortion)
    fast = FastMultiLineRenderer(
        base_morphology=morphology, line_wavelengths_A=waves,
        line_relative_fluxes=tuple(c.spectrum.flux_erg_cm2_s/FLUX for c in components),
        reference_flux_erg_cm2_s=FLUX, order=order, shape_yx=shape,
        radial_order=LINE_SAMPLING.radial_order, azimuthal_order=LINE_SAMPLING.azimuthal_order,
        line_gh_order=LINE_SAMPLING.line_order, cutoff_re=LINE_SAMPLING.cutoff_re, **exposure,
    )
    reference = sum(render_component(c, order.response, order.optics, order.geometry,
                                     shape=shape, sampling=reference_sampling, **exposure)[0]
                    for c in components)
    return dict(renderer=fast, observed_minus_bkg=reference, continuum_template=np.zeros(shape),
                background_e=inst.total_background_e, read_noise_e=inst.total_read_noise_e)


@pytest.mark.parametrize('complex_name', ('Halpha', 'Halpha_NII'))
def test_fast_multiline_renderer_nongaussian_psf_and_distortion_parity(gi_preset, complex_name):
    # Independent, finer polar and velocity quadratures for the direct reference.
    ref_sampling = replace(LINE_SAMPLING, radial_order=48, azimuthal_order=128,
                           adaptive_spatial=False, line_order=9)
    visit = disk_visit(gi_preset, 'left', complex_name, reference_sampling=ref_sampling)
    reference = visit['observed_minus_bkg']
    fast = visit['renderer'].render(vproj_km_s=VPROJ, rt_pixel=RT, v_sys_km_s=VSYS,
                                    sigma_v_km_s=SIGMA_V)
    assert relative_l2(fast, reference) < .02
    assert fast.sum() == pytest.approx(reference.sum(), rel=.001)


def test_kinematics_recovery_under_nongaussian_psf_and_distortion(gi_preset):
    fit = fit_kinematics_2d(**disk_visit(gi_preset, 'left'), nuisance_mode='free_kinematics',
                            compute_covariance=False)
    assert fit['status'] == 'ok'
    projected_v2re = VPROJ * 2/np.pi * np.arctan(2*RE/RT)
    assert abs(fit['vproj_km_s'] - VPROJ) < 5.
    assert abs(fit['v2re_km_s'] - projected_v2re) < 5.
    assert abs(fit['v_sys_km_s'] - VSYS) < 5.


@pytest.mark.parametrize('vproj', (VPROJ, 0.), ids=('rotating', 'null'))
def test_multiroll_off_axis_gi2_gi1_with_free_gas_pa(gi_preset, vproj):
    # The same sky PA offset enters both the rotating and null hypotheses.
    visits = [disk_visit(gi_preset, side, vproj=vproj, delta_pa=4.) for side in ('left', 'right')]
    fit = fit_multiroll_kinematics_2d(visits, nuisance_mode='realistic',
                                      priors={'delta_pa_prior_sigma': np.inf})
    assert fit['status'] == 'ok'
    assert fit['n_visits'] == 2
    assert fit['gas_pa_offset_deg'] == pytest.approx(4., abs=.5)
    if vproj:
        assert fit['delta_chi2_rot'] > 25.
        assert fit['vproj_km_s'] == pytest.approx(vproj, abs=5.)
    else:
        assert fit['delta_chi2_rot'] < 1.


def test_presets_and_ccd_field_with_optical_psf_and_distortion(gi_preset, tmp_path):
    orders = (0, 1, 2, 3)
    assert isinstance(gi_preset.optics, CSSTOpticalPSF)
    assert isinstance(gi_preset.field_distortion, CSSTFieldDistortion)
    calibration = gi_preset.field_distortion.provenance()
    sampling = Sampling(radial_order=12, azimuthal_order=16, cutoff_re=4.,
                        line_order=3, max_wave_step_A=40.)
    scene, images, prov, _ = simulate_parametric_galaxy(
        **OPTICAL_MODE, orders=orders, re_arcsec=.22, line_complex='Halpha',
        sampling=sampling, pad_xy=(4, 4), seed=204,
    )
    assert set(images) == set(orders)
    assert all(img.sum() > 0 for img in images.values())
    assert_allclose(sum(images.values()), scene.source_electrons, atol=1e-10, rtol=1e-12)
    assert prov['preset']['field_distortion'] == calibration
    for record in prov['sources'][0]['orders']:
        for budget in record['components']:
            assert budget['captured_e'] > 0
            assert budget['field_distortion'] == calibration
            assert budget['optics']['model'] == 'CSSTOpticalPSF'
            assert budget['psf_order'] == record['order']

    wave = 6562.8 * (1+REDSHIFT)
    line = Component(Sersic(3., 1., .7, 33.), EmissionLine(wave, 3e-14))
    seam = Galaxy('seam', (3685., 4616.), (line,))
    neighbor = Galaxy('neighbor', (5900., 4680.), (line,))
    origin = (900, 4558)
    # Omitting the optional overlap map gives a ten-HDU product with four orders.
    result = render_ccd_field([seam, neighbor], **OPTICAL_MODE, orders=orders,
                              ccd_shape_yx=(150, 6000), origin_xy=origin, handle_split_seam=True,
                              track_contamination=False, sampling=sampling, seed=205)
    assert result['summary']['n_split_seam_sources'] == 1
    assert result['summary']['n_rendered_sources'] == 2
    assert result['summary']['instrument_provenance']['field_distortion'] == calibration
    assert [rec['side'] for rec in result['sources']] == ['split_seam', 'right']
    order_images = result['order_images']
    assert set(order_images) == set(orders)
    for m in orders:
        fluxes = [rec['captured_by_order'][str(m)] for rec in result['sources']]
        assert min(fluxes) > 0
        assert_allclose(order_images[m].sum(dtype=float), sum(fluxes), rtol=1e-6)
    assert_allclose(sum(order_images.values()), result['source'], rtol=1e-6)
    # Each grating receives half of a centrosymmetric line source at the seam.
    # Throughputs differ, so compare electrons against each grating separately.
    for side in ('left', 'right'):
        order, = gi_preset.make_order_factory(orders=(1,), side=side)(seam.source_xy)
        dx, dy, valid = order.geometry.offsets(wave)
        assert valid
        cx, cy = np.rint(np.array(seam.source_xy) + [dx, dy] - origin).astype(int)
        flux = order_images[1][cy-25:cy+26, cx-25:cx+26].sum(dtype=float)
        efficiency = np.interp(wave, order.response.wave_A, order.response.efficiency)
        photons = line.spectrum.flux_erg_cm2_s * wave / 1.9864458571489286e-8
        enclosed = gammainc(2., gammaincinv(2., .5)*sampling.cutoff_re)
        expected = .5 * enclosed * photons * gi_preset.area_cm2 * gi_preset.total_exposure_s * efficiency
        assert flux == pytest.approx(expected, rel=.001)

    path = write_ccd_field_fits(tmp_path / 'strip.fits', result)
    with fits.open(path, checksum=True) as hdus:
        hdus.verify('exception')
        assert [hdu.name for hdu in hdus] == [
            'PRIMARY', 'SCI', 'SOURCE', 'VARIANCE', 'ORDER_+0', 'ORDER_+1',
            'ORDER_+2', 'ORDER_+3', 'CATALOG', 'PROVENANCE',
        ]
        assert all(hdu.verify_checksum() == 1 and hdu.verify_datasum() == 1 for hdu in hdus)
        assert hdus[0].header['CHIPID'] == 1
        for name in ('sci', 'source', 'variance'):
            assert_array_equal(hdus[name].data, result[name])
        for m in orders:
            assert_array_equal(hdus[f'ORDER_{m:+d}'].data, order_images[m])
        assert list(hdus['CATALOG'].data['SOURCE_ID']) == ['seam', 'neighbor']
        assert_array_equal(hdus['CATALOG'].data['SEAM'], [True, False])
        saved = json.loads(hdus['PROVENANCE'].data.tobytes())
        assert saved['instrument_provenance']['field_distortion'] == json.loads(json.dumps(calibration))


def test_distortion_chip_rim_tangent_continuation_all_12_slitless_chips():
    """Outer CCD rims slightly past the spline knot box stay C^1 nonsingular without pixel pile-up."""
    from cess.slitless2d.psf2d import CHIP_CONF_PAIR
    for cid in sorted(CHIP_CONF_PAIR):
        fd = CSSTFieldDistortion(chip_id=cid)
        nx, ny = float(fd.chip.npix_x), float(fd.chip.npix_y)
        corners = np.array([[0., 0.], [nx, 0.], [0., ny], [nx, ny], [nx + 50., ny / 2.]])
        diag = fd.jacobian_and_shear(corners[:, 0], corners[:, 1], wave_index=1)
        assert np.all(diag['det_jacobian'] > 0.95)
        assert np.all(diag['det_jacobian'] < 1.10)
        assert np.all(diag['shear_amp'] < 0.02)
        # Adjacent pixels on the outer rim must remain strictly separated (no zero-order pile-up).
        x0, _ = fd.local_to_distorted_local(nx - 10., ny / 2.)
        x1, _ = fd.local_to_distorted_local(nx, ny / 2.)
        assert x1 - x0 > 9.5

