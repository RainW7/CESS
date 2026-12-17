"""Controlled injection, detector and product checks for the opt-in 1D preset."""
import json

import h5py
import numpy as np
import pytest
from scipy.special import ndtr

from cess.config.loader import load_config
from test_pipeline_smoke import make_input


def preset():
    return load_config(preset='csst_1d_v11')


def test_sky_read_noise():
    from cess.engine import emulator
    engine = emulator(config=preset())
    w = np.arange(5000., 5100.)
    result = engine._noise_realization(
        0, 0, w, w*0, None, None, np.ones_like(w), [.5, .5], [1], False,
        rng=np.random.default_rng(123), sky_rate_e_s_pixel=0., sky_estimation_n_pixels=4)
    # 2 object pixels plus (2**2 / 4) sky pixels, each with 12 dark + 81 read.
    np.testing.assert_allclose(result['variance'], 279.)


def test_preset_options():
    assert load_config() == load_config(preset='legacy_v10')
    c = preset()
    assert c['line_detection_model'] == 'matched_filter_snr'
    assert c['line_bands'] == ['GU', 'GV', 'GI']
    for key, bad in [('band_mask_policy', 'any'), ('line_bands', ['GU', 'GU']),
                     ('line_detection', {'clip_iterations': -1}), ('cosmology', {'Om0': -1}),
                     ('wce_model', {'mode': 'wavelength_shift', 'scale_error_sigma': -1}),
                     ('use_catalog_morphology', 1), ('morphology_sampling_model', 'dwarf')]:
        with pytest.raises(ValueError):
            load_config(dict(c, **{key: bad}))


@pytest.mark.parametrize('weighting', ['boxcar', 'optimal'])
def test_shift_noise(weighting):
    from cess.engine import emulator
    engine = emulator(config=preset())
    rng = np.random.default_rng(55)
    x = np.arange(401.) - 200
    counts = np.exp(-.5*((x-26)/2)**2)
    shifted = engine.shift_expected_counts(counts, .34, .001)
    assert shifted.min() >= 0
    assert abs(shifted.sum()/counts.sum()-1) < 1e-12
    delta = shifted @ x/shifted.sum()-26
    assert abs(delta-.366) < .02
    wave = 5200 + x*5
    rate = np.full(x.size+20, 125/engine.colarea/600)
    samples = []
    for _ in range(200):
        pair = engine.add_noise_zouhu(
            0, 0, wave, wave*0, None, None, np.ones_like(x), [.2, .6, .2], [1],
            'GV', True, True, rng=rng, source_rate_e_s_cm2=rate[10:-10],
            padded_source_rate_e_s_cm2=rate, pad_pixels=10, sky_rate_e_s_pixel=.2,
            extraction_weighting=weighting, return_covariance=True)
        assert np.isfinite(pair[4]).all() and np.all(pair[-1] == 0)
        samples.append([(pair[j]-pair[k]*pair[0]/pair[2])/pair[j+2]
                        for j, k in ((3, 1), (4, 2))])
    u, v = np.array(samples).transpose(1, 0, 2)
    rho = np.corrcoef(v[:, :-1].ravel(), v[:, 1:].ravel())[0, 1]
    print(weighting, 'shift, variance ratio, lag1', delta, v.var()/u.var(), rho)
    assert abs(v.var()/u.var()-1) < .03 and abs(rho) < .03
    assert abs(v.var()-1) < .03


@pytest.mark.parametrize('late', [True, False])
def test_physical_population(late):
    from astropy.cosmology import FlatLambdaCDM
    from cess.morphology.physical import sample_physical_morphology
    before = np.random.get_state()
    rng = np.random.default_rng(912)
    z = np.linspace(.1, 2.5, 3000)
    n, r, pa, q = np.array([sample_physical_morphology(
        np.log10(5e10), zi, rng=rng, sfr=30 if late else 0) for zi in z]).T
    np.testing.assert_array_equal(before[1], np.random.get_state()[1])
    assert before[2:] == np.random.get_state()[2:]
    assert (r > 0).all() and not np.any(r == 4.) and np.max(abs(pa)) <= 90
    kpc = r*.074*FlatLambdaCDM(67.4, .315).kpc_proper_per_arcmin(z).value/60
    expected = 6.9*(1+z)**(-.75) if late else 4.3*(1+z)**(-1.48)
    residual = np.log10(kpc/expected)
    print('LT' if late else 'ET', 'median dex, scatter, median q',
          np.median(residual), residual.std(), np.median(q))
    assert abs(np.median(residual)) < .012
    assert abs(residual.std()-(.16 if late else .12)) < .01
    if late:
        assert .5 <= n.min() and n.max() <= 2.5
        assert abs(np.mean(q*q)-(1+2*.0425)/3) < .02
    else:
        assert 2 <= n.min() and n.max() <= 7.5 and q.min() >= .35


def test_tractor():
    from cess.morphology.physical import sample_physical_morphology
    def draw(kind, seed=10):
        return sample_physical_morphology(10., 1., rng=np.random.default_rng(seed),
            catalog_row=dict(TYPE=kind, SHAPE_R=.74, SHAPE_E1=0, SHAPE_E2=.25, SERSIC=3.3),
            use_catalog_morphology=True)
    assert draw('EXP') == pytest.approx((1, 10, 45, .6))
    assert draw(b'DEV ')[0] == 4 and draw('SER')[0] == 3.3
    assert draw('REX') == draw('REX')
    for typ in ['REX', 'PSF']:
        rows = np.array([draw(typ, j) for j in range(100)])
        assert np.allclose(rows[:, 1], 10) and rows[:, 3].std() > .12


@pytest.mark.parametrize('layout', ['structured', 'legacy'])
def test_lyman_limit(tmp_path, layout):
    from cess.io.products import open_product
    from cess.io.merge import merge_products
    from cess.pipeline.standard import simulate_file
    path = tmp_path/'lyman.hdf5'
    make_input(path, count=3, invalid=(2,))
    with h5py.File(path, 'r+') as h:
        h['best_fit/z'][:] = 2.
        h['best_fit/wavelength_rest'][:] = np.geomspace(.0912, 1., 2079)
        h['best_fit/spec_synthetic'][:2] = 5.
        h['parameters'][:, -1] = 2.
        h['TYPE'] = [b'EXP', b'REX', b'PSF']
        h['SHAPE_R'] = [.37, .74, 0.]
        h['SHAPE_E1'] = [.2, 0., 0.]
        h['SHAPE_E2'] = [0., 0., 0.]
    c = preset()
    common = dict(seed=99, output_layout=layout, options=dict(morph=True, el_detect=True, wave_cal=True))
    if layout == 'structured':
        full = simulate_file(tmp_path, path.name, tmp_path, config=dict(c, band_mask_policy='all_bands'),
                             **common)
        with open_product(full) as view:
            assert (view.catalog['data_mask'][:] == 2).all()
            for b in c['line_bands']:
                assert np.isnan(view.band(b)['flux_ujy'][:]).all()
    parts = [simulate_file(tmp_path, path.name, tmp_path, config=c, source_start=i,
                           source_stop=j, **common) for i, j in [(0, 1), (1, 3)]]
    merged = tmp_path/'merged.hdf5'
    merge_products(parts, merged, expected_input=path)
    with open_product(merged) as view:
        np.testing.assert_array_equal(view.catalog['data_mask'][:], [1, 1, 2])
        np.testing.assert_allclose(view.catalog['parameters_desi'][:2, 7], [5., 10.])
        for b in c['line_bands']:
            band = view.band(b)
            ok = np.array([b != 'GU', b != 'GU', False])
            np.testing.assert_array_equal(band['band_valid_mask'][:], ok)
            assert np.isfinite(band['flux_ujy'][:][ok]).all()
            assert np.isnan(band['flux_ujy_with_noise'][:][~ok]).all()
            assert not band['spec_mask'][:][~ok].any()
            assert np.isfinite(band['ferr'][:][ok, 10:-10]).all()
            forced = view.line_group(b)['forced_lines'][:]
            assert set(forced['source_row']) == ({0, 1} if b != 'GU' else set())


def injection(center, step, width, pixels=360):
    wave = center + (np.arange(pixels)-pixels//2+.27)*step
    cdf = ndtr((np.r_[wave-step/2, wave[-1]+step/2]-center)*2.3548200450309493/width)
    return wave, np.diff(cdf)/step, 2.99792458e-11/wave**2


def test_gu_noise_and_low_ew():
    from cess.lines.matched_filter import detect_lines_matched_filter, fit_weighted_continuum
    rng = np.random.default_rng(332)
    wave, g, factor = injection(3333., 4., 40.)
    err = 1.e-19/factor
    cont, keep = fit_weighted_continuum(wave, (-3+5000*g)*err, err)
    assert not keep[np.argmax(g)] and abs(cont.mean()/1.e-19+3) < .05
    false = negative = recovered = 0
    for i in range(500):
        noise = rng.normal(size=len(wave))
        false += bool(len(detect_lines_matched_filter(wave, noise*err, err, fwhm_eff_aa=40.)))
        negative += bool(len(detect_lines_matched_filter(
            wave, (noise-3)*err, err, fwhm_eff_aa=40.)))
        if i < 100:
            detections = detect_lines_matched_filter(
                wave, (noise+30*(1+25*g))*err, err, fwhm_eff_aa=40.)
            recovered += np.any(abs(detections['line_center'].value-3333.) < 5)
    print('zero and negative false /500, recovered /100', false, negative, recovered)
    assert max(false, negative) < 5 and recovered > 95


@pytest.mark.parametrize('center,step,width', [(3400, 4., 14.), (5100, 5.8, 27.), (8200, 9.2, 45.)])
def test_covariance(center, step, width):
    from cess.lines.matched_filter import measure_matched_filter_at
    wave, g, factor = injection(center, step, width)
    rng = np.random.default_rng(223)
    errors = 1.e-19/factor
    model = (10 + 200*g)*errors
    pulls = []
    for _ in range(500):
        eps = rng.normal(size=len(wave)+1)
        m = measure_matched_filter_at(wave, model+errors*(.8*eps[:-1]+.6*eps[1:]),
            errors, center, width, covariance_lag1=.48*errors[:-1]*errors[1:], model_ujy=model)
        assert m['valid'] and m['model_flux'] == pytest.approx(2.e-17, rel=1.e-9, abs=0)
        pulls.append((m['flux']-2.e-17)/m['flux_error'])
    print(center, 'pull mean, std', np.mean(pulls), np.std(pulls))
    assert abs(np.mean(pulls)) < .15 and abs(np.std(pulls)-1) < .09


@pytest.mark.parametrize('name,rest,z', [('Halpha+[NII]', 6562.82, .05),
    ('[OIII]5007', 5006.84, .5), ('[OII]', 3727.42, .35), ('Lyalpha', 1215.67, 2.)])
def test_forced(name, rest, z):
    from cess.lines.matched_filter import measure_forced_atomic_lines
    wave, g, factor = injection(rest*(1+z), 4., 18.)
    model = (1+25*(1+z)*g)*1.e-18/factor
    table = measure_forced_atomic_lines(wave, model, model*0+.01, z, fwhm_eff_aa=18.,
                                        model_ujy=model)
    row, = table[table['line_name'] == name.encode()]
    assert row['valid']
    assert row['flux'] == pytest.approx(25.e-18*(1+z), rel=1.e-9, abs=0)
    assert row['ew_rest_aa'] == pytest.approx(25.)
    assert row['model_ew_rest_aa'] == pytest.approx(25.)


def test_edge_mask_and_template_moment():
    from cess.lines.matched_filter import (measure_matched_filter_at, effective_line_fwhm_aa,
                                           detect_lines_matched_filter)
    assert effective_line_fwhm_aa(12., [0., 1., 0.], 4.) == 12.
    assert effective_line_fwhm_aa(12., [0., 1., 1.], 4.) == pytest.approx(np.hypot(12, 2.35482*2))
    w, g, factor = injection(3400., 4., 16.)
    m = w > 3390
    s = np.where(m, (10+300*g)*1.e-19/factor, np.nan)
    error = 1.e-19/factor
    res = measure_matched_filter_at(w, s, error, 3400., 16., mask=m, model_ujy=s)
    assert res['valid'] and res['flux'] == pytest.approx(3.e-17, rel=1.e-8, abs=0)
    lines = detect_lines_matched_filter(w, s, error, fwhm_eff_aa=16.)
    assert len(lines) and abs(lines['line_center'].value[0]-3400.) < 4.
    assert not len(detect_lines_matched_filter(w, -s, error, fwhm_eff_aa=16.))


def test_weak_line_vs_ratio():
    from cess.engine import emulator
    from cess.lines.matched_filter import detect_lines_matched_filter
    w, g, factor = injection(3400., 4., 60.)
    error = 1.e-19/factor
    y = 30*(1+25*g)*error
    engine = emulator(config=load_config())
    old = engine.el_detect(w, y, 0, len(w), 1.5)
    assert not np.any(np.asarray(old['line_type']) == 'emission')
    new = detect_lines_matched_filter(w, y, error, fwhm_eff_aa=60.)
    assert len(new) == 1 and abs(new['line_center'].value[0]-3400.) < 1.


def test_paired_postprocess_and_truth(tmp_path):
    from cess.io.products import open_product
    from cess.pipeline import paired, emission
    from cess.lines.matched_filter import detect_lines_matched_filter
    path = tmp_path/'sources.hdf5'
    make_input(path, count=2)
    c = preset()
    out = paired.simulate_file(tmp_path, path.name, tmp_path, config=c,
                               options=dict(morph=True, wave_cal=True, el_detect=True), seed=21)
    from pathlib import Path
    target = emission.simulate_file(tmp_path, Path(out).name, tmp_path, config=c, source_start=1)
    with open_product(out) as view, open_product(target) as post:
        assert json.loads(view.provenance.attrs['wce_model']) == c['wce_model']
        count = 0
        for band in c['line_bands']:
            spec, lines = view.band(band), view.line_group(band)
            for suffix in ('', '_wce'):
                truth = lines['line_measurements'+suffix]['truth'][:]
                truth = truth[truth['source_row'] == 1]
                count += len(truth)
                found = detect_lines_matched_filter(
                    spec['wave'][:], spec['flux_ujy_model'+suffix][1], spec['ferr'+suffix][1],
                    mask=spec['spec_mask'][1], snr_threshold=3., fwhm_eff_aa=spec['line_fwhm_aa'][1])
                np.testing.assert_array_equal(truth['center_wave'], found['line_center'].value)
                forced = lines['forced_lines'+suffix][:]
                selected = post.line_group(band)['forced_lines'+suffix][:]
                assert np.all(selected['source_row'] == 0)
                np.testing.assert_allclose(selected['flux'], forced['flux'][forced['source_row'] == 1])
        assert count > 0


def test_very_bright_broad_line_does_not_tilt_continuum():
    from cess.lines.matched_filter import fit_weighted_continuum
    w = np.linspace(2550, 4100, 375)
    e = 1.e-19*w**2/2.99792458e-11
    baseline = 3 + (w-3300.)/250.
    line = 50000*np.exp(-.5*((w-3300.)*2.35482/80.)**2)
    continuum, keep = fit_weighted_continuum(w, (baseline+line)*e, e)
    assert keep.sum() > 270 and not keep[np.argmax(line)]
    assert np.max(abs(continuum/1.e-19-baseline)) < .2


def test_paired_invalid_band_and_subset(tmp_path):
    from cess.io.products import open_product
    from cess.pipeline.paired import simulate_file
    make_input(tmp_path/'one.hdf5', count=1)
    with h5py.File(tmp_path/'one.hdf5', 'r+') as h:
        h['best_fit/z'][:] = 2.
        h['best_fit/wavelength_rest'][:] = np.geomspace(.0912, 1., 2079)
    c = preset()
    c['line_bands'] = ['GU', 'GV']
    c['line_detection']['forced_catalog'] = False
    path = simulate_file(tmp_path, 'one.hdf5', tmp_path, config=c,
                         options=dict(wave_cal=True, el_detect=True), seed=88)
    with open_product(path) as view:
        row = view.read_row(0, fields=('flux_ujy_model_wce', 'spec_mask', 'ferr_wce'))
        assert row['spectral_redshift'] == 2.
        assert set(view.handle['lines']) == {'GU', 'GV'}
        assert 'forced_lines' not in view.line_group('GV')
        assert not row['spectra']['GU']['band_valid_mask']
        assert not row['spectra']['GU']['spec_mask'].any()
        assert np.isnan(row['spectra']['GU']['flux_ujy_model_wce']).all()
        for b in ('GV', 'GI'):
            assert row['spectra'][b]['band_valid_mask']
            assert np.isfinite(row['spectra'][b]['ferr_wce'][10:-10]).all()


def test_color_prior_and_sfr_units():
    from cess.morphology.physical import sample_physical_morphology
    def draw(**kw):
        return sample_physical_morphology(10.8, .7, rng=np.random.default_rng(1521), **kw)
    assert draw(sfr=10.) == draw(catalog_row={'log_sfr': 1.})
    assert draw(sfr=.01) == draw(catalog_row={'log_sfr': -2.})
    assert draw(sfr=.01) != draw(sfr=10.)
    assert draw(color_gr=.1, color_rz=.1) != draw(color_gr=1.6, color_rz=1.5)
    assert draw(sfr=10.) == draw(sfr=10., use_catalog_morphology=True, catalog_row={'TYPE': 'EXP'})
