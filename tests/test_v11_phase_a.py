"""1D Phase A physics checks, using independent CPU quadrature and 2D rendering."""
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np
import pytest
from astropy.table import Table
from scipy.special import erf, gammaincinv, gammaln

from test_pipeline_smoke import make_input
from cess.cli.main import main
from cess.config.loader import load_config
from cess.engine import emulator
from cess.instrument.spectral import output_wavelengths
from cess.io.products import open_product
from cess.morphology.aperture import mge_strip_kernel
from cess.morphology.fast_mge import (
    BASIS_PATH, REE80_TO_SIGMA, fast_mge_decomposition, fast_mge_strip_kernel,
    mge_elliptical_aperture_fraction,
)
from cess.pipeline.context import SimulationContext
from cess.pipeline.standard import simulate_file
from cess.pipeline.support import load_sky_table, throughput_arrays
from cess.provenance import sha256_file
from cess.resources import preset_config_path
from cess.slitless2d.extraction import (
    _comparison_stamp, extract_1d_spectrum, measure_0th_order_snr,
)
from cess.slitless2d.models import LinearGeometry, Response, Spectrum
from cess.slitless2d.orders import SpectralOrder
from cess.slitless2d.presets import get_csst_preset
from cess.slitless2d.source import Component, Sersic
from cess.slitless2d.static import GaussianOptics

BANDS = ('GU', 'GV', 'GI')
GALAXY = (1., 8., 30., .6)  # n, major Re [pix], PA [deg], q


def preset():
    return load_config(preset='csst_1d_v11')


def test_presets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('CESS_CONFIG', raising=False)
    old = load_config()
    assert old == load_config(preset='legacy_v10')
    assert old['spectral_extraction'] == {'mode': 'legacy_full'}
    assert 'morphology_edge_padding' not in old
    monkeypatch.setenv('CESS_CONFIG', str(tmp_path / 'missing.json'))
    with pytest.raises(FileNotFoundError):
        load_config()
    assert load_config(old) == load_config(preset='legacy_v10')
    with pytest.raises(ValueError):
        load_config(old, preset='legacy_v10')
    with pytest.raises(ValueError):
        load_config(preset='unknown')
    c = preset()
    assert Path(c['input_path']) == tmp_path / 'CESS_input'
    assert Path(c['_config_path']) == preset_config_path('csst_1d_v11')
    assert c == load_config(c)
    for b, step in zip(('gu', 'gv', 'gi'), (4.145, 5.823, 9.216)):
        assert all(Path(p).is_absolute() and Path(p).is_file() for p in c[b + '_sky_order_paths'])
        lo, hi = c[b + '_min_wl'], c[b + '_max_wl']
        x = np.linspace(lo, hi, math.ceil((hi-lo)/step) + 1)
        np.testing.assert_allclose(output_wavelengths(c, b), (x[1:]+x[:-1])/2)
    for cmd in ('simulate', 'el-detect'):
        with pytest.raises(SystemExit):
            main([cmd, '--config', 'x', '--preset', 'legacy_v10'])


def test_imports_do_not_read_calibrations():
    code = """
import sys, pathlib, h5py, numpy as np
from astropy.io import fits
def guard(event, args):
    if event == 'open' and str(args[0]).lower().endswith(('.fits','.npz','.h5','.hdf5','.dat','.pkl',
                                                          'csst_1d_v11.json','emulator_parameters.json')):
        raise AssertionError(args[0])
sys.addaudithook(guard)
def forbidden(*args, **kwargs):
    raise AssertionError('calibration I/O')
np.load = fits.open = h5py.File = forbidden
import cess, cess.config.loader, cess.engine, cess.resources
import cess.morphology.fast_mge, cess.morphology.empirical, cess.morphology.sampling
import cess.instrument.spectral, cess.instrument.detector
"""
    subprocess.run([sys.executable, '-c', code], check=True,
                   env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1]/'src')})


@pytest.mark.parametrize('key,bad', [('lsf_convention', 'other'), ('re_kind', 'minor'),
    ('target_strip_fraction', 1), ('target_kernel_fraction', 0), ('min_spatial_pixels', 82),
    ('max_spatial_pixels', False), ('min_kernel_radius', -1), ('max_kernel_radius', 2.5)])
def test_invalid_adaptive_settings(key, bad):
    c = preset()
    c['spectral_extraction'][key] = bad
    with pytest.raises(ValueError):
        load_config(c)


def test_sersic_basis():
    assert BASIS_PATH.stat().st_size < 100000
    with np.load(BASIS_PATH) as data:
        grid = data['n']
    assert (grid[0], grid[-1]) == (.5, 8.)
    x = np.linspace(-24, 14, 4097)
    worst = 0.
    for n in np.r_[grid, (grid[1:]+grid[:-1])/2]:
        sigma, weights = fast_mge_decomposition(n)
        assert np.all(sigma > 0) and np.all(weights > 0)
        assert abs(weights.sum()-1) < 1.e-14
        b = gammaincinv(2*n, .5)
        target = np.exp(2*n*np.log(b) - np.log(n) - gammaln(2*n) + 2*x - b*np.exp(x/n))
        z = (np.exp(x[:, None])/sigma)**2
        approx = (z*np.exp(-.5*z)) @ weights
        worst = max(worst, np.trapezoid(abs(approx-target), x))
    print('radial L1 max', worst)
    assert worst < 1.e-4
    for n in [.49, 8.01, np.nan, np.inf, True]:
        with pytest.raises(ValueError):
            fast_mge_decomposition(n)
    for n in [.5, .73, 2.31, 5.37, 8]:
        assert mge_elliptical_aperture_fraction(n, 4, .4, 4, 1.6, 0) == pytest.approx(.5, abs=5.e-5)


def test_joint_quadrature_and_speed():
    cases = list(product((.5, 1., 2., 4., 6.), (2, 8, 20), (0, 30, 45, 90), (.25, .5, 1.)))
    worst = 0.
    for n, re, pa, q in cases:
        k = fast_mge_strip_kernel(n, re, pa, q, 1.43)
        sigma, w = fast_mge_decomposition(n)
        count, radius = k['spatial_pixels'], k['kernel_radius_pixels']
        exact = mge_strip_kernel(sigma, w, re*math.sqrt(q), pa, q, 1.43*math.sqrt(8*math.log(2)),
                                 1., count, radius, 'point_source')
        for key in ('height', 'width'):
            worst = max(worst, np.sum(abs(k[key]-exact[key])))
        assert abs(k['height'].sum()-k['source_fraction']) < 1.e-12
        assert count % 2 and 5 <= count <= 81 and 4 <= radius <= 64
        angle = np.deg2rad(pa)
        sx = sigma*re*np.hypot(np.cos(angle), q*np.sin(angle))
        sy = np.hypot(sigma*re*np.hypot(np.sin(angle), q*np.cos(angle)), 1.43)
        for a, s, low, high, target in [(count/2, sy, 2.5, 40.5, .95), (radius+.5, sx, 4.5, 64.5, .995)]:
            assert a == high or erf(a/(np.sqrt(2)*s)) @ w >= target
            assert a == low or erf((a-1)/(np.sqrt(2)*s)) @ w < target
    start = perf_counter()
    for args in cases * 4:
        fast_mge_strip_kernel(*args, 1.43)
    ms = 1000*(perf_counter()-start)/(4*len(cases))
    print('strip L1 max', worst, 'average ms', ms)
    assert worst < 5.e-4 and ms < 1.
    rng = np.random.default_rng(213)
    off_grid = list(zip(rng.uniform(.5, 5, 500), rng.uniform(2, 10, 500),
                        rng.uniform(-90, 90, 500), rng.uniform(.25, 1, 500)))
    start = perf_counter()
    for args in off_grid:
        fast_mge_strip_kernel(*args, 1.43)
    ms = 1000*(perf_counter()-start)/len(off_grid)
    print('interpolated average ms', ms)
    assert ms < 1.


def test_profile_sensitivity_and_psf():
    def width(n=1., pa=30., q=.5, **kwargs):
        return fast_mge_strip_kernel(n, 8., pa, q, 1.43, spatial_pixels=17,
                                     kernel_radius_pixels=40, **kwargs)['width']
    for alternate in (width(n=1.3), width(pa=75.), width(q=.85)):
        assert abs(alternate-width()).sum() > .01
    assert abs(width(n=1+1.e-8)-width()).sum() < 1.e-6
    k = fast_mge_strip_kernel(1.25, 8., 30., .5, 1.43, lsf_convention='pre_psf')
    ref = mge_strip_kernel(*fast_mge_decomposition(1.25), 8*np.sqrt(.5), 30., .5,
                           1.43*np.sqrt(8*np.log(2)), 1., k['spatial_pixels'],
                           k['kernel_radius_pixels'], 'pre_psf')
    np.testing.assert_allclose(k['width'], ref['width'], atol=1.e-8)
    assert not np.allclose(width(), width(lsf_convention='pre_psf'))
    circular = fast_mge_strip_kernel(1., 8.*np.sqrt(.5), 30., .5, 1.43, re_kind='circularized',
                                     spatial_pixels=17, kernel_radius_pixels=40)
    np.testing.assert_allclose(width(), circular['width'], atol=1.e-13)
    assert fast_mge_strip_kernel(*GALAXY, 1.43, apply_morphology=False)['width'].tolist() == [1.]


def test_horne_mc():
    engine = emulator(config=preset())
    k = fast_mge_strip_kernel(*GALAXY, 1.43)
    p, fraction = k['height'], k['source_fraction']
    wave = np.arange(40000.) + 4000
    src, sky, dark, rn = 100., .287*600, .02*600, 4.5**2*4
    v = src*p + sky + dark + rn
    var = 1/np.sum(p*p/v)
    boxvar = v.sum()/fraction**2
    gain = np.sqrt(boxvar/var)
    print('optimal/boxcar SNR', gain)
    assert 1.15 < gain < 1.35
    for mode, nsky, theory in [('optimal', None, var), ('boxcar', None, boxvar),
                              ('optimal', 32, var + (var*np.sum(p/v))**2*(sky+dark+rn)/32)]:
        result = engine._noise_realization(
            0, 0, wave, np.ones_like(wave), None, None, np.ones_like(wave), p, [1], False,
            rng=np.random.default_rng(912), source_rate_e_s_cm2=np.full_like(wave, src/engine.colarea/600),
            sky_rate_e_s_pixel=sky/600, source_fraction=fraction, extraction_weighting=mode,
            aperture_correct=mode == 'boxcar', sky_estimation_n_pixels=nsky)
        np.testing.assert_allclose(result['variance'], theory, rtol=1.e-13)
        np.testing.assert_allclose(result['model'], src)
        measured = result['observed']
        ratio = measured.std()/np.sqrt(theory)
        print(mode, nsky, 'mean, predicted variance, std/sigma', measured.mean(), theory, ratio)
        assert abs(measured.mean()-src) < 4*np.sqrt(theory/len(wave))
        assert abs(ratio-1) < .02


def test_edges_and_throughput_mask():
    c = preset()
    engine = emulator(config=c)
    x = np.linspace(1000., 12000., 1000)
    kwargs = dict(highres_wave=x, highres_flux=np.ones((1, len(x))), redshift=[.2], grism='GI', fwhm=.19)
    response = {'first': ([6200, 10000], [.4, .4])}
    with pytest.raises(ValueError, match='science band'):
        engine.kernels_convolve(**kwargs, responses={'first': ([6201, 10000], [.4, .4])}, pad_pixels=64)
    ext, _, valid, _, folded = engine.kernels_convolve(**kwargs, responses=response, pad_pixels=64)
    assert valid.all()
    rate = engine.response_electron_rate(ext, folded['first'][0]*1.e-29)
    wave = ext[64:-64]
    np.testing.assert_array_equal(wave, output_wavelengths(c, 'GI'))
    tp = np.full_like(wave, .4)
    tp[2] = .0001
    for re in (4., 20.):
        k = fast_mge_strip_kernel(1., re, 30., .6, 1.43)
        def draw(**extra):
            return engine.add_noise(0, 0, wave, np.ones_like(wave), None, None, tp,
                k['height'], k['width'], 'GI', True, False, rng=np.random.default_rng(4),
                source_rate_e_s_cm2=rate[64:-64], sky_rate_e_s_pixel=.3, return_covariance=True,
                extraction_weighting='optimal', source_fraction=k['source_fraction'],
                min_calibration_throughput=.001, normalize_morphology_kernel=False, **extra)
        missing = np.isnan(draw()[0]).mean()
        padded = draw(padded_source_rate_e_s_cm2=rate, pad_pixels=64)
        print('Re, unpadded, padded edge loss', re, missing, np.isnan(padded[0]).mean())
        assert .06 <= missing <= .37
        assert np.isfinite(padded[0]).all() and np.isnan(padded[2][2])
        assert np.isnan(padded[-1][1:3]).all() and padded[7].sum() == len(wave)-1


def test_sky_conversion_and_clipping(tmp_path):
    from cess.constants import h
    path = tmp_path/'sky.dat'
    np.savetxt(path, [[1000, 5], [2000, 6]])
    np.testing.assert_allclose(load_sky_table(path)['fnu'], h*1.e-4*np.array([5000, 12000]), atol=0.)
    t = Table(dict(WAVELENGTH=[1000, 2000], SENSITIVITY=[-.00099, .5]))
    with pytest.raises(ValueError):
        throughput_arrays(t)
    assert throughput_arrays(t, True)[1][0] == 0 and t['SENSITIVITY'][0] < 0
    t['SENSITIVITY'][0] = -.001
    with pytest.raises(ValueError):
        throughput_arrays(t, True)


def test_cli_products_resume_and_merge(tmp_path, capsys):
    source = tmp_path/'synthetic.hdf5'
    make_input(source, count=3, invalid=(0,))
    out, merged = tmp_path/'out', tmp_path/'merged.hdf5'
    args = ['simulate', '--preset', 'csst_1d_v11', '-i', str(source), '-o', str(out),
            '--chunk-size', '2', '--morphology', '--photometry']
    assert main(args + ['--dry-run']) == 0
    assert json.loads(capsys.readouterr().out)['task_count'] == 2 and not out.exists()
    manifest = tmp_path/'manifest.json'
    args.extend(['--manifest', str(manifest)])
    assert main(args) == 0
    assert main(args + ['--resume']) == 0
    state = json.loads(manifest.read_text())
    assert state['pending_jobs'] == 0
    assert main(['merge', '-i', str(out), '-o', str(merged), '--input-source', str(source)]) == 0
    with open_product(merged) as view:
        assert view.structured and view.schema_version == '3.0'
        np.testing.assert_array_equal(view.catalog['data_mask'][:], [2, 1, 1])
        extraction = view.catalog['spectral_extraction']
        assert extraction['source_fraction'].shape == (3, 3)
        for j, band in enumerate(BANDS):
            assert view.extraction(band, 1)['source_fraction'] == extraction['source_fraction'][1, j]
        assert np.isnan(extraction['source_fraction'][0]).all()
        np.testing.assert_allclose(extraction['source_fraction'][:], extraction['profile_height_sum'][:])
        hashes = json.loads(view.provenance.attrs['resource_sha256_json'])
        assert hashes == state['snapshot']['resource_sha256']
        assert hashes['sersic_mge_1d_v11']['sha256'] == sha256_file(BASIS_PATH)
        for b in BANDS:
            assert len(hashes[b.lower()+'_sky_order_paths']) == 5
            assert view.band(b)['detector_model_mask'][1:].all()
            assert view.handle['zero_order'][b]['valid'][1:].all()
            assert view.handle['photometry/r/valid'][1:].all()
    post = ['el-detect', '--preset', 'csst_1d_v11', '-i', str(merged), '-o', str(tmp_path/'el'),
            '--manifest', str(tmp_path/'el.json'), '--source-start', '1']
    assert main(post) == 0 and main(post + ['--resume']) == 0
    with open_product(next((tmp_path/'el').glob('*.hdf5'))) as view:
        assert view.catalog['spectral_extraction/source_fraction'].shape == (2, 3)


def test_paired_adaptive_boxcar(tmp_path):
    c = preset()
    c['spectral_extraction']['mode'] = 'mge_adaptive_boxcar'
    path, source = tmp_path/'config.json', tmp_path/'test.hdf5'
    path.write_text(json.dumps(c))
    make_input(source, count=1)
    args = ['simulate', '--config', str(path), '-i', str(source), '-o', str(tmp_path/'paired'),
            '--mode', 'paired-wce', '--all-effects', '--manifest', str(tmp_path/'paired.json')]
    assert main(args) == 0 and main(args + ['--resume']) == 0
    with open_product(next((tmp_path/'paired').glob('*.hdf5'))) as view:
        assert view.band('GI')['detector_model_mask'][0].all()
        assert np.isfinite(view.band('GI')['ferr_wce'][0, 5:-5]).all()


@pytest.fixture(scope='module')
def galaxy(tmp_path_factory):
    folder = tmp_path_factory.mktemp('galaxy')
    path = folder/'flat.hdf5'
    make_input(path, count=1)
    with h5py.File(path, 'r+') as handle:
        handle['best_fit/spec_synthetic'][:] = 10.
    c = preset()
    # The sky closure comparison explicitly uses the legacy order-0 proxy.
    c['simulate_zero_order_1d_spectra'] = True
    ctx = SimulationContext(c, options={'morph': True, 'photo': True})
    ctx.morphology.get_2d_param = lambda *args: GALAXY
    product_path = simulate_file(folder, path.name, folder, context=ctx, seed=4)
    n, re, pa, q = GALAXY
    comp = Component(Sersic(re, n, q, pa), Spectrum([900., 20000.], [10., 10.]))
    with h5py.File(product_path) as handle:
        yield handle, c, comp


def check_ellipse(group, component, inst, order, psf, reads, sky):
    """Compare continuous area with center-selected pixels on a rendered image."""
    _, re, pa, q = GALAXY
    a, b = 2.5*np.hypot(re, psf), 2.5*np.hypot(re*q, psf)
    data, var, kwargs = _comparison_stamp(component, order, inst, (6450., 4616.), reads*150,
                                          reads, sky, np.random.default_rng(221), aperture_radius=a)
    result = measure_0th_order_snr(data, var, order0=order, aperture_radius_pix=a,
                                   elliptical_params=(b/a, pa), **kwargs)
    print(group.name, '1D/2D fraction, SNR', group['aperture_fraction'][0]/result['aperture_fraction'],
          group['expected_snr'][0]/result['expected_snr'])
    for key in ('aperture_fraction', 'expected_snr', 'n_pixels'):
        assert group[key][0] == pytest.approx(result[key], rel=.015)


@pytest.mark.parametrize('band', BANDS)
def test_v3_sky_and_2d_closure(galaxy, band):
    handle, c, comp = galaxy
    xy = (6450., 4616.)
    inst = get_csst_preset(band, preset='csst_msc_v3')
    orders = {o.order: o for o in inst.make_order_factory(orders=(0, 1))(xy)}
    g, zero = handle['spectra/'+band], handle['zero_order/'+band]
    sky = g['sky_rate_e_s_pixel'][0]
    print(band, 'sky 1D, 2D', sky, inst.sky_rate_e_s_pix)
    assert sky == pytest.approx(inst.sky_rate_e_s_pix, rel=.01)
    assert zero['sky_counts_e'][0] == pytest.approx(sky*600*zero['n_pixels'][0], rel=1.e-12)
    assert sky > g['sky_rate_e_s_pixel_0th'][0]
    check_ellipse(zero, comp, inst, orders[0], inst.psf_sigma_y_pix, 4, inst.sky_rate_e_s_pix)
    data, var, kwargs = _comparison_stamp(comp, orders[1], inst, xy, 600, 4, inst.sky_rate_e_s_pix,
                                          np.random.default_rng(201))
    height = handle['catalog/spectral_extraction/spatial_pixels'][0, BANDS.index(band)]
    result = extract_1d_spectrum(data, var, order=orders[1], method='optimal', half_width_pix=height/2,
                                 spatial_profile_2d=kwargs['source_2d'], target_wave_A=g['wave'][:],
                                 **kwargs)['resampled']
    good = result['valid_mask'] & g['spec_mask'][0] & (g['response_at_pixel_center'][:] >= .01)
    assert good.sum() > .95*len(good)
    flux = g['flux_ujy_model'][0, :][good]
    snr = flux/g['ferr'][0, :][good]
    flux2 = result['expected_fnu_ujy'][good]
    snr2 = result['expected_snr'][good]
    print(band, good.sum(), '1D/2D mean flux, expected SNR', flux.mean()/flux2.mean(), snr.mean()/snr2.mean())
    assert np.mean(abs(flux-flux2))/flux2.mean() < .01
    assert np.mean(abs(snr-snr2))/snr2.mean() < .05


@pytest.mark.parametrize('band', ('nuv', 'u', 'g', 'r', 'i', 'z', 'y'))
def test_broadband_2d_closure(galaxy, band):
    handle, c, comp = galaxy
    psf = c['photometry_psf_ree80_arcsec'][band]*REE80_TO_SIGMA/c['arcsecperpix']
    curve = throughput_arrays(Table.read(c[band+'tp_path']))
    # Image the passband without dispersion (<1e-8 pixel over the whole filter).
    order = SpectralOrder(0, Response(*curve), LinearGeometry(6000., 1.e12), GaussianOptics(psf, psf))
    inst = get_csst_preset('GV', preset='csst_msc_v3')
    sky = load_sky_table(c['bkg_spec_path'])
    rate = emulator(config=c).native_sky_rate(0., 0., sky['wavelength'], sky['fnu'], *curve)
    check_ellipse(handle['photometry/'+band], comp, inst, order, psf, c['photometry_exposures'][band], rate)
