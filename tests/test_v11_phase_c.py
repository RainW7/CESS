"""Phase C integration, catalog, detector and publication regression tests."""
import json
from pathlib import Path
from time import perf_counter
import warnings

import h5py
import numpy as np
import pytest

from cess.cli.main import main
from cess.config.loader import load_config
from cess.constants import C_AA_S, H_ERG_S, h
from cess.engine import emulator
from cess.instrument.detector import equatorial_to_ecliptic
from cess.io.catalog_adapter import ModernCatalogAdapter, catalog_adapter
from cess.io.merge import merge_products
from cess.io.products import open_product
from cess.morphology.physical import sample_physical_morphology
from cess.pipeline import paired, standard
from cess.pipeline.context import SimulationContext
from cess.pipeline.support import load_sky_table
from cess.spectra.integration import bin_edges, convolve_to_bins, convolve_to_bins_multi
from cess.spectra.numerics import trapezoid
from test_pipeline_smoke import make_input


def preset(**kwargs):
    return dict(load_config(preset='csst_1d_v11'), **kwargs)


def test_defaults():
    cfg = load_config()
    assert cfg == load_config(preset='legacy_v10')
    assert cfg['constants_standard'] == 'legacy' and cfg['simulate_zero_order_1d_spectra']
    assert cfg['input_schema'] == 'auto' and cfg['background_solar_elongation_deg'] == 90.
    assert preset()['background_mode'] == 'fixed_template'
    for key, bad in [('input_schema', 'dr0'), ('input_schema', {'columns': {'z': 1}}),
                     ('background_solar_elongation_deg', 54.99), ('background_solar_elongation_deg', 181),
                     ('simulate_zero_order_1d_spectra', 0), ('constants_standard', 'wrong')]:
        with pytest.raises(ValueError, match=key):
            load_config({**cfg, key: bad})


@pytest.mark.parametrize('mode', ['zero', 'fixed', 'variable'])
def test_multi_response(mode):
    x = np.linspace(3000, 9000, 3000)
    f = 1+.7*np.sin(x/50) + 8*np.exp(-.5*((x-5566)/3)**2)
    y = np.linspace(4000, 7000, 600)
    curves = {k: (z, .45+.25*np.cos(z/100)) for k, z in
              zip(('first', 'other'), (x[::4]+.06, x[::5]+.77))}
    sigma = {'zero': 0., 'fixed': 8., 'variable': lambda w: 3.+.0008*w}[mode]

    def fused():
        return convolve_to_bins_multi(x, f, y, sigma, responses=curves)

    def separate():
        return (convolve_to_bins(x, f, y, sigma)[0],
                {k: convolve_to_bins(x, f, y, sigma, response_wave=z, response=t)[0]
                 for k, (z, t) in curves.items()})

    a, b = fused()
    c, d = separate()
    error = max(np.max(abs(a/c-1)), *(np.max(abs(b[k]/d[k]-1)) for k in curves))
    print(mode, 'max relative error', error)
    assert error < 1.e-12
    if mode == 'fixed':
        times = {fun: [] for fun in (fused, separate)}
        for _ in range(7):
            for fun, samples in times.items():
                start = perf_counter()
                fun()
                samples.append(perf_counter()-start)
        speed = np.median(times[separate])/np.median(times[fused])
        print('median seconds and speedup', *(np.median(t) for t in times.values()), speed)
        assert speed >= 1.4
    with pytest.raises(ValueError, match='response coverage'):
        convolve_to_bins_multi(x, f, y, sigma, responses={'short': (y, y*0)})


def test_sfr_and_radius():
    def draw(**kwargs):
        return sample_physical_morphology(11.5, .2, rng=np.random.default_rng(8), **kwargs)
    assert draw(log_sfr=1.5) == draw(sfr=10**1.5) != draw(sfr=1.5)
    for key in ('log_sfr', 'logSFR', 'log(SFR)[0,1]_{MAL}'):
        assert draw(catalog_row={key: 1.5}) == draw(log_sfr=1.5)
    for bad in ({'sfr': -1}, {'sfr': 0, 'log_sfr': 1}):
        with pytest.raises(ValueError):
            draw(**bad)
    for kind, radius, expected in [('REX', 1.e-6, .05), ('PSF', 300., 500.)]:
        assert draw(catalog_row={'TYPE': kind, 'SHAPE_R': radius}, use_catalog_morphology=True)[1] == expected


def test_sky_constants_and_geometry(tmp_path):
    pole = (270., 66.5607089)
    assert equatorial_to_ecliptic(270., 66.5607)[1] == pytest.approx(90., abs=1.e-5)
    assert equatorial_to_ecliptic(0., 0.) == (0., 0.)
    cfg = preset(background_mode='ecliptic_zodiacal', background_scale=1.7)
    engine = emulator(config=cfg)
    wave = np.array([2500., 3000., 3500.2, 3550.4])
    f = np.full(4, 1.e-29)
    r = np.ones(4)
    assert cfg['constants_standard'] == 'codata2018'
    np.testing.assert_array_equal(engine.response_electron_rate(wave, f), f*np.diff(bin_edges(wave))/(H_ERG_S*wave))
    np.testing.assert_array_equal(emulator.response_electron_rate(wave, f), f*np.diff(bin_edges(wave))/(h*wave))
    path = tmp_path/'sky.dat'
    np.savetxt(path, np.column_stack((wave, r)))
    for name, constant in [('legacy', h), ('codata2018', H_ERG_S)]:
        np.testing.assert_allclose(load_sky_table(path, constants_standard=name)['fnu'],
                                   1.e-4*constant*wave, rtol=1.e-15, atol=0.)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert engine.match_bkg_mag(0, 0) == 22.
        assert engine.match_bkg_mag(*pole) == pytest.approx(23.3)
        for method, args in [('native_sky_rate', (wave, f, wave, r)), ('bkg_per_pix_time', (wave, f, r))]:
            rate = getattr(engine, method)
            assert rate(*pole, *args)/rate(0, 0, *args) == pytest.approx(10**(-.4*1.3))
            brighter = emulator(config=dict(cfg, background_v_mag=22.41))
            assert getattr(brighter, method)(0, 0, *args)/rate(0, 0, *args) == pytest.approx(10**.04)
        for angle, expected in [(55, 21.3), (82.5, 21.85), (180, 22.1)]:
            engine.config['background_solar_elongation_deg'] = angle
            assert engine.match_bkg_mag(0, 0) == pytest.approx(expected)


def test_buffered_wce_and_proxy(tmp_path, monkeypatch):
    p = tmp_path/'source.hdf5'
    make_input(p, count=2)
    with h5py.File(p, 'r+') as f:
        f['parameters'][:, :2] = [[0., 0.], [270., 66.5607089]]
    monkeypatch.setattr(emulator, '_draw_shift', lambda *args: (.6, .0015))
    outputs = []
    for proxy in (False, True):
        c = preset(background_mode='ecliptic_zodiacal', background_scale=1.7)
        if proxy:
            c['simulate_zero_order_1d_spectra'] = True
        ctx = SimulationContext(c, dict(morph=True, wave_cal=True, el_detect=True))
        ctx.morphology.get_2d_param = lambda *args: (1., 20., 0., .6)
        outputs.append(Path(standard.simulate_file(tmp_path, p.name, tmp_path/str(proxy), context=ctx, seed=4)))
    print('HDF5 bytes off/on', *(p.stat().st_size for p in outputs))
    assert outputs[0].stat().st_size < outputs[1].stat().st_size
    with open_product(outputs[0]) as a, open_product(outputs[1]) as b:
        assert not any('0_' in name for name in a.catalog['parameters_grism'].attrs['name'])
        np.testing.assert_array_equal(a.catalog['zero_order_phot'][:], b.catalog['zero_order_phot'][:])
        for band in c['line_bands']:
            g = a.band(band)
            assert g['spec_mask'][:].all() and g['detector_model_mask'][:].all()
            assert not any(k.endswith('_0th') for k in g)
            assert 'flux_elec_0th' in b.band(band)
            sky = g['sky_rate_e_s_pixel']
            assert sky[0]/sky.attrs['reference_rate_e_s_pixel'] == pytest.approx(10**(.4*.31))
            assert sky[1]/sky[0] == pytest.approx(10**(-.4*1.3))
            zero = a.handle['zero_order/'+band]
            assert zero['valid'][:].all()
            np.testing.assert_allclose(zero['sky_counts_e'][:], sky[:]*600*zero['n_pixels'][:])


def compact(path, compound):
    with h5py.File(path, 'w') as f:
        meta = dict(TARGETID=[21, 33], ra=[10., 90.], DEC=[2., 4.], z_best=[.15, .15],
                    Mstar=[1.e10, 2.e10], log_sfr=[1.5, 1.5], mag_g=[22., 22.],
                    mag_r=[21., 21.], mag_z=[20., 20.], TYPE=[b'EXP', b'REX'],
                    SHAPE_R=[.074, .074], SHAPE_E1=[.2, 0.], SHAPE_E2=[0., 0.])
        lines = dict(source_row=[0, 1, 0, 1], wave_rest_aa=[5006.84, 6562.82, 6562.82, 5006.84],
                     flux_cgs=[1.e-14, 2.e-14, 2.e-14, 1.e-14], sigma_kms=[45.]*4)
        for name, table in [('catalog', meta), ('sed/emission_lines', lines)]:
            if compound:
                f[name] = np.rec.fromarrays(list(table.values()), names=list(table))
            else:
                for k, v in table.items():
                    f[name+'/'+k] = v
        x = np.linspace(800., 16000., 300)
        f['sed/continuum_wavelength_rest_aa'] = x
        f['sed/continuum_basis'] = [np.ones_like(x), x/10000]
        f['sed/continuum_coeffs'] = [[1., .5], [2., .2]]


@pytest.mark.parametrize('compound', [True, False])
def test_compact_and_merge(tmp_path, compound):
    p = tmp_path/'compact.hdf5'
    compact(p, compound)
    with h5py.File(p) as h5:
        adapter = catalog_adapter(h5, preset())
        assert isinstance(adapter, ModernCatalogAdapter)
        data = adapter.read(slice(None), preset())
        np.testing.assert_allclose(data.flux[0], 1+.5*data.wave/10000)
        for i in (0, 1):
            x, line = data.lines[i]
            obs = x*1.15
            assert trapezoid(line*1.e-29*C_AA_S/obs**2, obs) == pytest.approx(3.e-14, rel=1.e-5, abs=0)
    out = tmp_path/'out'
    args = ['simulate', '--preset', 'csst_1d_v11', '-i', str(p), '-o', str(out),
            '--chunk-size', '1', '--morphology', '--emission-lines', '--manifest', str(tmp_path/'run.json')]
    assert main(args) == main(args+['--resume']) == 0
    assert json.loads((tmp_path/'run.json').read_text())['pending_jobs'] == 0
    product = tmp_path/'merged.hdf5'
    merge_products(sorted(out.glob('*.hdf5')), product, expected_input=p)
    with open_product(product) as view:
        assert view.schema_version == '3.0'
        np.testing.assert_array_equal(view.catalog['ID'][:], [21, 33])
        params = view.parameter_table()
        assert params['n'][0] == 1. and params['baratio'][0] == pytest.approx(2/3)
        assert params['baratio'][1] != 1.
        np.testing.assert_allclose(params['Re'], 1.)
        for band, name, flux in [('GV', b'[OIII]5007', 1.e-14), ('GI', b'Halpha+[NII]', 2.e-14)]:
            assert not any(k.endswith('_0th') for k in view.band(band))
            rows = view.line_group(band)['forced_lines'][:]
            found = rows[rows['line_name'] == name]
            np.testing.assert_array_equal(found['source_row'], [0, 1])
            print(name, 'model and measured/injected', found['model_flux']/flux, found['flux']/flux)
            assert found['valid'].all()
            np.testing.assert_allclose(found['model_flux']/flux, 1., rtol=.05)
            np.testing.assert_allclose(found['flux']/flux, 1., rtol=.10)


def test_custom_direct_and_legacy_mismatch(tmp_path):
    p = tmp_path/'direct.hdf5'
    make_input(p, 2)
    with h5py.File(p, 'r+') as f:
        f['best_fit/z'][0] += .01
    parts = [standard.simulate_file(tmp_path, p.name, tmp_path/'legacy', config=preset(),
                                    source_start=i, source_stop=i+1, seed=0) for i in range(2)]
    merged = tmp_path/'merge.hdf5'
    merge_products(parts, merged, expected_input=p)
    with open_product(merged) as view:
        assert view.provenance.attrs['redshift_mismatch_count'] == 1
    with h5py.File(p, 'r+') as f:
        f.move('best_fit/wavelength_rest', 'rest')
        f.move('best_fit/spec_synthetic', 'flux')
        f['parameters_name'][0] = b'ALPHA'
    cfg = preset(input_schema={'datasets': {'wavelength_rest_um': 'rest', 'fnu_ujy': 'flux'},
                               'columns': {'ra': 'ALPHA'}})
    path = paired.simulate_file(tmp_path, p.name, tmp_path/'pair', config=cfg,
                                seed=4, source_start=1, options={'photo': True})
    with open_product(path) as view:
        assert view.catalog['data_mask'][0] == 1 and view.band('GI')['spec_mask'][:].all()


@pytest.mark.parametrize('unit', ['aa', 'um'])
def test_auto_full_grid_without_optional_columns(tmp_path, unit):
    path = tmp_path/'modern.hdf5'
    with h5py.File(path, 'w') as f:
        for key, values in dict(RA=[0., 270.], dec=[0., 66.56], redshift=[.15, .2],
                                logMstar=[10., 10.5]).items():
            f['catalog/'+key] = values
        wave = np.linspace(800., 16000., 200)
        f['sed/wavelength_rest_'+unit] = wave if unit == 'aa' else wave/1.e4
        f['sed/fnu_ujy'] = np.ones((2, 200))
    product = standard.simulate_file(tmp_path, path.name, tmp_path/'out', config=preset(),
                                     seed=32, source_start=1)
    with open_product(product) as view:
        assert view.catalog['ID'][0] == 1 and view.catalog['data_mask'][0] == 1
        assert np.isnan(view.parameter_table()['MAG_Z'][0])
        assert view.band('GV')['spec_mask'][:].all()


def test_invalid_line_preserves_other_rows(tmp_path):
    path = tmp_path/'bad.hdf5'
    compact(path, False)
    with h5py.File(path, 'r+') as f:
        f['sed/emission_lines/sigma_kms'][1] = -1.
    product = standard.simulate_file(tmp_path, path.name, tmp_path/'out', config=preset(), seed=32)
    with open_product(product) as view:
        np.testing.assert_array_equal(view.catalog['input_quality_flags'][:], [0, 64])
        np.testing.assert_array_equal(view.catalog['data_mask'][:], [1, 2])
        assert np.isnan(view.band('GI')['flux_ujy'][1]).all()
    with h5py.File(path) as f:
        assert f['sed/emission_lines/sigma_kms'][1] == -1.
