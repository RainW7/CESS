"""Masks, dispersion direction and aperture normalization in detector coordinates."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import h5py
import numpy as np
from astropy.io import fits
from scipy.special import erf
import pytest

from cess.slitless2d import (
    CSSTDetectorEffects, DQ_BAD_COLUMN, DQ_SATURATED, DQ_SPLIT_SEAM,
    Component, DQ_BAD_PIXEL, DQ_COSMIC_RAY, FocalPlanePointingSpec, Sampling, Sersic, Spectrum,
    CSST_SPECTROSCOPIC_CHIPS, compare_2d_extraction_to_cess1d, get_csst_preset,
    load_chip_geometry, project_sky_to_12chips, render_ccd_field, simulate_12chip_pointing,
    write_ccd_field_fits, GaussianOptics, LinearGeometry, PolynomialGeometry, Response, SpectralOrder,
    apply_csst_detector_effects, extract_1d_spectrum, measure_0th_order_snr,
)
from cess.photometry.measurement import PLANCK_ERG_S, UJY_CGS, measure_photometry
from cess.slitless2d.observation import Galaxy, make_tan_wcs


@pytest.mark.parametrize('sign', [-1, 1])
def test_curved_trace_masked_optimal_flat_fnu(sign):
    geometry = PolynomialGeometry((0., .03, .002), (7000., sign*7., .015), dx_range=(-11., 11.))
    order = SpectralOrder(1, Response([6800, 7200], [.3, .3]), geometry, GaussianOptics(1, 1))
    dx = np.arange(-10., 11.)
    wave = geometry.wavelength(dx)
    width = np.abs(geometry.wavelength(dx+.5)-geometry.wavelength(dx-.5))
    ty = geometry.offsets(wave)[1] + 8.2
    profile = np.exp(-.5*((np.arange(18)[:, None]-ty)/1.5)**2)
    profile /= profile.sum(axis=0)
    expected = 13. * UJY_CGS * 3e4 * 600 * width * .3 / (PLANCK_ERG_S * wave)
    image = profile * expected
    mask = np.zeros_like(image, dtype=np.uint16)
    mask[8, :] = DQ_SATURATED
    mask[:, 3] = DQ_BAD_COLUMN
    extra_var = np.full_like(image, 4.)
    args = dict(order=order, source_xy=(110., 108.2), origin_xy=(100, 100), area_cm2=3e4,
                total_time_s=600, half_width_pix=3., source_2d=image, spatial_profile_2d=profile,
                dq_mask=mask, contamination_2d=extra_var, contamination_variance_2d=extra_var)
    res = extract_1d_spectrum(image+4., np.ones_like(image), **args, target_wave_A=np.sort(wave))
    ix = res['ix']
    valid = ix != 3
    assert np.all(np.diff(res['wave_A']) > 0)
    np.testing.assert_array_equal(res['valid_mask'], valid)
    np.testing.assert_allclose(res['dlambda_A'], width[ix])
    np.testing.assert_allclose(res['flux_e'][valid], expected[ix[valid]])
    np.testing.assert_allclose(res['expected_fnu_ujy'][valid], 13.)
    m = (np.abs(np.arange(18)[:, None]-ty) <= 3) & (mask == 0)
    np.testing.assert_allclose(res['var_e'][valid], 5/(profile**2*m).sum(axis=0)[ix[valid]])
    assert np.isnan(res['resampled']['fnu_ujy'][~valid]).all()
    box = extract_1d_spectrum(image+4., np.ones_like(image), method='boxcar', **args)
    np.testing.assert_allclose(box['flux_e'][valid], (image*m).sum(axis=0)[ix[valid]])
    np.testing.assert_allclose(box['var_e'][valid], 5*m.sum(axis=0)[ix[valid]])


@pytest.mark.parametrize('method', ['aperture', 'optimal'])
def test_zero_order_ab_magnitude_with_missing_core(method):
    order = SpectralOrder(0, Response([6900., 7100.], [.2, .2]), LinearGeometry(7000., 1000.),
                          GaussianOptics(1, 1))
    y, x = np.mgrid[-5:6, -5:6]
    p = np.exp(-.5*(x*x + y*y))
    p /= p.sum()
    fnu = 7.
    total = fnu * 3e4*300*UJY_CGS / PLANCK_ERG_S * .2*np.log(7100./6900.)
    model = p*total
    good = np.ones(model.shape, bool)
    good[5, 5] = False
    res = measure_0th_order_snr(model, np.ones_like(model)*3., order0=order, source_xy=(5, 5),
                                area_cm2=3e4, total_time_s=300, aperture_radius_pix=4,
                                elliptical_params=(.75, 30.), method=method, source_2d=model,
                                dq_mask=good, return_trace=True)
    fraction = res['aperture_fraction']
    assert 0 < fraction < 1
    np.testing.assert_allclose(res['observed_counts_e'], total*(fraction if method == 'aperture' else 1))
    np.testing.assert_allclose(res['expected_counts_e'], res['observed_counts_e'])
    np.testing.assert_allclose(res['observed_flux_ujy'], fnu)
    np.testing.assert_allclose(res['observed_mag'], -2.5*np.log10(fnu*UJY_CGS)-48.6)
    np.testing.assert_allclose(res['snr'], res['observed_counts_e']/np.sqrt(res['variance_e2']))
    assert np.isfinite(res['trace']['expected_snr']).all()


def test_bloom_conserves_charge_within_global_amplifier():
    inst = SimpleNamespace(ccd_shape_yx=(32, 80), total_read_noise_e=0, full_well_e=150,
                           n_exposures=1)
    expected = np.zeros((10, 6))
    expected[4, 2] = 450.
    effects = CSSTDetectorEffects(enable_16ch_readout=False, enable_cosmic_rays=False,
                                  enable_bad_pixels=False, flag_split_seam_width_pix=1)
    kwargs = dict(inst=inst, origin_xy=(20, 11), split_x=23, dtype=float)
    raw = apply_csst_detector_effects(expected, effects=replace(effects, enable_saturation=False), **kwargs)
    result = apply_csst_detector_effects(expected, effects=replace(effects, bloom_bleed=True), **kwargs)
    np.testing.assert_allclose(result['sci'].sum(), raw['sci'].sum())
    assert result['sci'].max() == inst.full_well_e
    assert not result['sci'][5:].any()  # global y=16 starts the next amplifier
    assert np.array_equal((result['dq'] & DQ_SATURATED) != 0, result['sci'] > 0)
    assert np.all(result['dq'][:, 2:5] & DQ_SPLIT_SEAM)
    assert result['detector_summary']['n_seam_pixels'] == 30


def test_amplifier_variance_uses_global_coordinates():
    inst = SimpleNamespace(ccd_shape_yx=(32, 80), total_read_noise_e=8, full_well_e=90000,
                           n_exposures=4)
    expected = np.full((7, 5), 30.)
    effects = CSSTDetectorEffects(enable_cosmic_rays=False, enable_bad_pixels=False)
    result = apply_csst_detector_effects(expected, inst=inst, origin_xy=(29, 13), effects=effects)
    summary = result['detector_summary']
    channels = ((np.arange(13, 20)//16)[:, None], np.arange(29, 34)//10)
    g = np.asarray(summary['channel_gain'])[channels]
    rn = 8*np.asarray(summary['channel_read_noise_scale'])[channels]
    np.testing.assert_allclose(result['variance'], (expected+rn**2)*g**2, rtol=1e-6)


@pytest.mark.parametrize('workers', [0, -1, True])
def test_worker_count_requires_positive_integer(workers):
    with pytest.raises(ValueError, match='n_workers'):
        render_ccd_field([], n_workers=workers)


def test_multigrating_parallel_matches_serial():
    comp = Component(Sersic(1.4), Spectrum([1000., 25000.], [18., 18.]))
    galaxies = [Galaxy(str(i), (x, 4616.+i), (comp,)) for i, x in enumerate((3685.,4600.,4602.,3400.))]
    kwargs = dict(ccd_shape_yx=(88, 6300), origin_xy=(520, 4560), psf_mode='csst_optical_2d',
                  apply_field_distortion=True, sampling=Sampling(cutoff_re=4., max_wave_step_A=80.))
    reference = render_ccd_field(galaxies, **kwargs)
    assert reference['summary']['n_split_seam_sources'] == 1
    assert all(np.any(img) for img in reference['order_images'].values())
    fractions = [r['order1_contam_fraction'] for r in reference['sources']]
    assert any(f > 0 for f in fractions)
    for workers in (2, 4):
        result = render_ccd_field(galaxies, n_workers=workers, **kwargs)
        for key in ('sci', 'source', 'n_overlap', 'variance'):
            np.testing.assert_array_equal(reference[key], result[key])
        for order, img in reference['order_images'].items():
            np.testing.assert_array_equal(img, result['order_images'][order])
        assert [r['order1_contam_fraction'] for r in result['sources']] == fractions


@pytest.mark.parametrize('invalid', [dict(n_amp_x=0), dict(enable_saturation=1),
                                     dict(cr_coadd_rejection_eff=1.1), dict(gain_scatter_frac=np.nan)])
def test_detector_configuration_errors(invalid):
    with pytest.raises(ValueError):
        CSSTDetectorEffects(**invalid)


def test_cr_rejection_scales_coadded_event_rate():
    effects = CSSTDetectorEffects(cr_rate_per_pix_per_exp=.01, cr_coadd_rejection_eff=.9,
                                  enable_saturation=False, enable_bad_pixels=False, enable_16ch_readout=False)
    expected = np.zeros((256,256))
    counts = []
    for n in (1,4):
        inst = SimpleNamespace(ccd_shape_yx=expected.shape, total_read_noise_e=0., n_exposures=n)
        res = apply_csst_detector_effects(expected, inst=inst, effects=effects, seed=101)
        mask = (res['dq'] & DQ_COSMIC_RAY) != 0
        assert np.array_equal(res['sci'] > 0, mask)
        counts.append(mask.sum())
    assert counts[1]/counts[0] == pytest.approx(.4, abs=.08)


def test_detector_dq_fits_roundtrip(tmp_path):
    effects = CSSTDetectorEffects(bad_pixel_fraction=.02, n_bad_columns=2)
    res = render_ccd_field([], ccd_shape_yx=(32,64), origin_xy=(3660,4600), detector_effects=effects)
    summary = res['summary']['detector_effects']
    for key in ('channel_gain', 'channel_bias_e', 'channel_read_noise_scale'):
        assert np.shape(summary[key]) == (2,8) and np.std(summary[key]) > 0
    dq = res['dq']
    assert np.any(dq & DQ_BAD_PIXEL)
    assert np.sum(np.all((dq & DQ_BAD_COLUMN) != 0, axis=0)) == 2
    assert np.sum((dq & DQ_SPLIT_SEAM) != 0) == 5*32
    with fits.open(write_ccd_field_fits(tmp_path/'ccd.fits', res), checksum=True) as h:
        np.testing.assert_array_equal(h['DQ'].data, dq)
        assert 'CATALOG' in h and len(h['CATALOG'].data) == 0


AXIS = FocalPlanePointingSpec(120., 20., 17.)


def sky_at(chip, x, y):
    wcs = make_tan_wcs(reference_pixel_xy=(0,0), **asdict(AXIS))
    return wcs.pixel_to_world_values(*load_chip_geometry(chip).local_to_fp(x,y))


def test_12chip_projection_and_inflow():
    sky = [sky_at(chip, x, 3000.) for chip in CSST_SPECTROSCOPIC_CHIPS for x in (4600., -12., -.25, 9215.75)]
    ra, dec = np.asarray(sky).T
    fp = make_tan_wcs(reference_pixel_xy=(0,0), **asdict(AXIS))
    chips = project_sky_to_12chips(ra, dec, pointing=AXIS, margin_pix=50., apply_field_distortion=False)
    bands = [p['band'] for p in chips.values()]
    assert [bands.count(b) for b in ('GU','GV','GI')] == [4,4,4]
    for k, (chip, p) in enumerate(chips.items()):
        idx = p['indices']
        np.testing.assert_array_equal(idx, np.arange(4*k,4*k+4))
        np.testing.assert_array_equal(p['in_chip_mask'], [True,False,True,False])
        xy = p['wcs'].world_to_pixel_values(ra[idx], dec[idx])
        ref = load_chip_geometry(chip).fp_to_local(*fp.world_to_pixel_values(ra[idx],dec[idx]))
        np.testing.assert_allclose(xy, ref, atol=1e-9, rtol=0)
        # TAN maps straight detector boundaries to straight lines in its tangent plane.
        corners = np.asarray(p['wcs'].world_to_pixel_values(*p['corners_radec'].T))
        inside = np.asarray(xy)[:, p['in_chip_mask']]
        assert np.all((corners.min(axis=1)[:,None] < inside) & (inside < corners.max(axis=1)[:,None]))
        assert xy[0][1] < corners[0].min()


def make_cess(path, chips=(1,)):
    n = len(chips)
    with h5py.File(path, 'w') as h:
        cat = h.create_group('catalog')
        cat['ID'] = np.arange(n)
        ds = cat.create_dataset('parameters_desi', data=[[*sky_at(c,4800.,4616.), .2, .5, 6., 0., 1.]
                                                          for c in chips])
        ds.attrs['columns'] = np.array(['RA','Dec','z_best','n','Re','PA','baratio'], dtype='S12')
        grism = cat.create_dataset('parameters_grism', data=np.full((n,1), -.5))
        grism.attrs['columns'] = [b'gi_wave_off']
        width, fnu = 12., .1
        cat['spectral_extraction/spatial_pixels'] = np.full(n,width)
        for band in ('GI','GV','GU'):
            inst = get_csst_preset(band, preset='cess_v09')
            order, = inst.make_order_factory(orders=(1,))((6000.,4616.))
            response = order.response
            wave = np.arange(response.wave_A.min(), response.wave_A.max(), 8.)
            counts = inst.area_cm2*600*fnu*UJY_CGS/PLANCK_ERG_S * 8/wave * np.interp(
                wave,response.wave_A,response.efficiency)
            # Flat-fnu full source in an unweighted, background-dominated aperture.
            dx, _, valid = order.geometry.offsets(wave)
            native_width = np.where(valid, np.abs(order.geometry.wavelength(dx+.5) -
                                                   order.geometry.wavelength(dx-.5)), 8.)
            # Eight-A bins integrate 8/native_width independent detector columns.
            sigma_e = np.sqrt(width*(inst.total_background_e + inst.total_read_noise_e**2)*8/native_width)
            grp = h.create_group(f'spectra/{band}')
            grp['wave'] = wave
            grp['flux_ujy'] = np.full((n,len(wave)), fnu)
            grp['flux_ujy'].attrs['definition'] = 'incident'
            grp['flux_ujy_model'] = grp['flux_ujy'][:]
            grp['ferr'] = np.tile(fnu*sigma_e*np.sqrt(.5)/np.maximum(counts,1e-20),(n,1))
            grp['snr'] = np.full((n,len(wave)), 42.)  # deliberately distinct from expected SNR
            support = np.interp(wave,response.wave_A,response.efficiency) > .5*max(response.efficiency)
            grp['spec_mask'] = np.tile(support,(n,1))
            h[f'zero_order/{band}/n_pixels'] = np.full(n,np.pi*90**2)
            h[f'zero_order/{band}/expected_snr'] = np.full(n, 3.)
    return path


def test_simulate_three_chip_pointing(tmp_path):
    chips = (1,2,3)
    path = make_cess(tmp_path/'product.h5', chips=(1,1,2,2,3,3))
    dest = tmp_path/'pointing'
    simulate_12chip_pointing(path, pointing=AXIS, chip_ids=chips, orders=(0,),
                             subarray_shape_yx=(90,130), subarray_origin_xy=(4740,4570),
                             output_dir=dest, write_fits=True, n_workers=2, apply_field_distortion=False,
                             psf_mode='cess_ree80')
    manifest = json.loads((dest/'pointing_manifest.json').read_text())
    assert manifest['summary']['n_rendered_sources'] == 6
    for chip in chips:
        with fits.open(manifest['chips'][str(chip)]['fits_path']) as h:
            assert h[0].header['CHIPID'] == chip and len(h['CATALOG'].data) == 2


@pytest.fixture
def extended():
    # n=0.5 circular Sersic is a Gaussian with sigma = Re / sqrt(2 ln 2).
    y, x = np.mgrid[-24:25, -20:20]
    p = np.exp(-np.log(2)*(y/6.)**2)
    p /= p.sum(axis=0)
    order = SpectralOrder(1,Response([6800.,7200.],[.3,.3]),LinearGeometry(7000.,5.),GaussianOptics(1,1))
    wave = order.geometry.wavelength(x[0])
    image = p * (7.*UJY_CGS*3e4*600*5*.3/(PLANCK_ERG_S*wave))
    kwargs = dict(order=order, source_xy=(20,24), area_cm2=3e4, total_time_s=600,
                  half_width_pix=17., source_2d=image, spatial_profile_2d=p)
    return image, np.full_like(image, 1e5), kwargs


@pytest.mark.parametrize('sign', [-1,1])
def test_linear_masked_extended_flux(extended, sign):
    img, var, kw = extended
    kw['order'].geometry.dlambda_dp *= sign
    if sign < 0:
        wave = kw['order'].geometry.wavelength(np.arange(40)-20)
        img = img*(14000-wave)/wave
        kw['source_2d'] = img
    dq = np.zeros_like(img, dtype=np.uint16)
    dq[:, ::4] = DQ_BAD_PIXEL
    dq = np.array([np.roll(row,i) for i,row in enumerate(dq)])
    res = extract_1d_spectrum(img,var,dq_mask=dq,**kw)
    assert np.all(np.diff(res['wave_A']) > 0) and res['valid_mask'].all()
    np.testing.assert_allclose(res['fnu_ujy'], 7., rtol=5e-3)


def test_extended_optimal_gain(extended):
    img,var,kw = extended
    opt = extract_1d_spectrum(img,var,**kw)
    box = extract_1d_spectrum(img,var,method='boxcar',**kw)
    assert np.min(opt['expected_snr']/box['expected_snr']) > 1.15


def test_overlapping_continuum_subtraction(extended):
    img,var,kw = extended
    neighbor = 10*np.roll(img, 3, axis=0)
    res = extract_1d_spectrum(img+neighbor,var,contamination_2d=neighbor,**kw)
    np.testing.assert_allclose(res['fnu_ujy'],7.,rtol=1e-3)


def test_target_bin_width_scaling(extended):
    img,var,kw = extended
    target = 6900. + 10*np.arange(20)
    res = extract_1d_spectrum(img,var,target_wave_A=target,**kw)
    for src,dst,scale in [('flux_e','flux_e_per_target_bin',2.),('expected_snr','expected_snr',np.sqrt(2))]:
        np.testing.assert_allclose(res['resampled'][dst],res[src][::2]*scale)
    np.testing.assert_allclose(res['resampled']['fnu_ujy'], 7.)


@pytest.mark.parametrize('ellipse', [None,(.64,35.)])
def test_aperture_matches_synthetic_photometry(ellipse):
    wave = np.array([6000.,6100.])
    order = SpectralOrder(0,Response(wave,[.3,.3]), LinearGeometry(6050.,1000.),GaussianOptics(1,1))
    y,x = np.mgrid[-18:19,-18:19]
    p = np.exp(-np.log(2)*(x*x+y*y)/16)
    p /= p.sum()
    phot_kw = dict(area_cm2=3e4,exposure_s=300.,n_exposures=1,aperture_fraction=1.,n_pixels=1,
                   sky_rate_e_s_pixel=.2,dark_current_e_s_pixel=.02,read_noise_e_pixel=4.,
                   rng=np.random.default_rng(1))
    expected = measure_photometry(wave,np.full(2,4.*UJY_CGS),wave,order.response.efficiency,**phot_kw)
    img = expected['source_counts_e']*p
    dq = np.zeros(p.shape,np.uint16)
    dq[18,18] = DQ_COSMIC_RAY
    opts = dict(order0=order,source_xy=(18,18),area_cm2=3e4,total_time_s=300.,
                aperture_radius_pix=17.,elliptical_params=ellipse,source_2d=img,dq_mask=dq)
    ap,opt = [measure_0th_order_snr(img,img+82.,method=m,return_trace=True,**opts)
              for m in ('aperture','optimal')]
    np.testing.assert_allclose(ap['observed_flux_ujy'],expected['model_flux_ujy'],rtol=.01)
    np.testing.assert_allclose(ap['observed_mag'],expected['model_mag'],atol=.01)
    np.testing.assert_allclose(opt['observed_counts_e'],img.sum())
    assert opt['expected_snr'] > ap['expected_snr']
    np.testing.assert_allclose(ap['trace']['expected_counts_e'].sum(),ap['expected_counts_e'])


def test_comparison_expected_wce_and_apertures(tmp_path):
    path = make_cess(tmp_path/'reference.h5')
    res = compare_2d_extraction_to_cess1d(path,0,return_arrays=True)
    assert res['wave_off_pix'] == -.5 and res['wce_variance_factor'] == .5
    assert res['snr1_cess1d_mean'] == 42.
    assert res['snr1_cess1d_unresampled_expected_mean'] == pytest.approx(res['snr1_cess1d_expected_mean']/np.sqrt(2))
    sig = np.hypot(6./np.sqrt(2*np.log(2)), get_csst_preset().psf_sigma_y_pix)
    # Independent circular Gaussian aperture fraction, with small trace-tilt/pixelization corrections.
    assert res['snr1_boxcar_over_cess1d_unresampled'] == pytest.approx(erf(6/(np.sqrt(2)*sig)),abs=.04)
    assert res['snr1_optimal_over_boxcar_expected'] > 1
    assert res['order1_flux_closure_ratio'] == pytest.approx(1., abs=.025)
    assert res['aperture_radius_pix'] == pytest.approx(90.) and res['kron_aperture_radius_pix'] == 15.
    for m in ('aperture','kron_aperture','optimal'):
        assert res['zero_order'][m]['expected_snr'] > 0
    assert res['snr0_optimal_over_kron'] > 1


def test_comparison_legacy_snr_fallback(tmp_path):
    path = make_cess(tmp_path/'legacy.h5')
    with h5py.File(path,'r+') as h:
        del h['catalog/parameters_grism'], h['spectra/GI/ferr']
    res = compare_2d_extraction_to_cess1d(path,0,custom_aperture_radius_pix=10)
    assert res['wce_variance_factor'] == 1 and res['wave_off_pix'] == 0.
    assert res['snr1_cess1d_unresampled_expected_mean'] == res['snr1_cess1d_mean']
    assert res['kron_aperture_radius_pix'] == 10.


GRAVITY = Path(__file__).resolve().parents[1]/'scripts'/'gravity'


@pytest.fixture
def raw_file(tmp_path):
    from test_slitless2d_bayesed import make_input
    path = make_input(tmp_path, wave=np.linspace(.05,2.,40), flux=np.full((3,40), 4.))
    with h5py.File(path,'r+') as h:
        ds = h.create_dataset('parameters_desi',data=np.tile([1.,2.,30.,.64],(3,1)))
        ds.attrs['columns'] = [b'n',b'Re',b'PA',b'baratio']
    return path


def runner(raw, *args, check=True):
    return subprocess.run([sys.executable,str(GRAVITY/'slitless2d_bayesed_batch.py'),'--bayesed-input',str(raw),
                           '--max-sources','1',*map(str,args)], text=True, capture_output=True,check=check)


def test_batch_preflight(raw_file,tmp_path):
    subprocess.run(['bash','-n',str(GRAVITY/'slitless2d_bayesed.pbs')], check=True)
    out = tmp_path/'preflight'
    plan = json.loads(runner(raw_file.parent,'--dry-run','--output-dir',out).stdout)
    assert plan['plan']['files'][0]['dataset'] == '/best_fit/spec_total'
    assert plan['estimate']['approximate_seconds'] > 0
    assert not out.exists()


def test_batch_stamps_and_resume(raw_file,tmp_path):
    out = tmp_path/'out'
    options = ('--output-dir',out,'--save-fits','--mode','stamps')
    runner(raw_file,*options)
    summary, = out.glob('*/snr.json')
    snr, = json.loads(summary.read_text())['measurements']
    assert snr['re_pix'] == 2.5 and snr['row'] == 0
    assert 0 < snr['snr1_boxcar_expected'] < snr['snr1_optimal_expected']
    assert 0 < snr['snr0_aperture_expected'] < snr['snr0_optimal_expected']
    assert list(out.glob('*/*.fits')) and list(out.glob('*/snr.csv'))
    before = summary.stat().st_mtime_ns
    assert 'skipped_completed' in runner(raw_file,*options,'--resume').stdout
    assert summary.stat().st_mtime_ns == before
    assert runner(raw_file,*options,'--resume','--seed','81',check=False).returncode != 0
    assert runner(raw_file,*options,check=False).returncode != 0


def test_batch_pointing_fits_and_extraction(raw_file,tmp_path):
    out = tmp_path/'field'
    runner(raw_file,'--output-dir',out,'--mode','pointing','--chips','1','--subarray','256','512','--detector-effects')
    manifest, = out.glob('*/pointing_manifest.json')
    chip, = json.loads(manifest.read_text())['chips']
    assert chip['n_rendered'] == 1
    with fits.open(manifest.parent/chip['fits'],checksum=True) as h:
        assert {'SCI','VARIANCE','SOURCE','N_OVERLAP','CATALOG','PROVENANCE','DQ',
                'ORDER_+0','ORDER_+1','ORDER_+2','ORDER_+3'} <= set(x.name for x in h)
        assert h['SCI'].data.shape == (256,512) and len(h['CATALOG'].data) == 1
        np.testing.assert_allclose([h['CATALOG'].data[k][0] for k in ('X_PIX','Y_PIX')],
                                   [4608.,4616.], rtol=0, atol=1e-4)
    with (manifest.parent/chip['csv']).open() as f:
        row, = csv.DictReader(f)
    assert float(row['snr0_aperture_expected']) > 0
    assert row['order1_on_detector'] == 'False' and row['snr1_optimal'] == ''


def test_batch_preflight_tolerates_invalid_row0_and_space_bands(raw_file, tmp_path):
    with h5py.File(raw_file, 'r+') as h:
        h['best_fit/z'][0] = 0.0  # fails CESS safety bound z >= 1e-8
    out = tmp_path / 'skip_r0'
    res = subprocess.run(
        [sys.executable, str(GRAVITY / 'slitless2d_bayesed_batch.py'),
         '--bayesed-input', str(raw_file), '--output-dir', str(out),
         '--bands', 'GV GI', '--max-sources', '2', '--mode', 'stamps'],
        text=True, capture_output=True, check=True,
    )
    first_line = json.loads(res.stdout.splitlines()[0])
    assert first_line['plan']['config']['bands'] == ['GV', 'GI']
    assert first_line['plan']['files'][0]['dataset'] == '/best_fit/spec_total'
    summary, = out.glob('*/snr.json')
    payload = json.loads(summary.read_text())
    assert {m['row'] for m in payload['measurements']} == {1}
    assert {m['band'] for m in payload['measurements']} == {'GV', 'GI'}
    assert any(s['row'] == 0 for s in payload['skipped'])
