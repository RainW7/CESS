from copy import deepcopy
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from cess.slitless2d import GaussianOptics, LinearGeometry, Response
from cess.slitless2d.source import Component, EmissionLine, Sersic, Sampling
from cess.slitless2d.orders import SpectralOrder, InwardDispersion
from cess.slitless2d.observation import Galaxy, make_tan_wcs, render_observation, write_observation
from cess.slitless2d.configuration import component_from_dict, render_config, run_render


def factory(xy):
    return [SpectralOrder(k,Response([7900,8100],[.2,.2]),
        LinearGeometry(8000,10/(k or .001),xoff=k*8),GaussianOptics(.6,.6)) for k in [0,1,2]]


def test_off_detector_flux_multiorder_and_one_noise_draw(tmp_path):
    comp=Component(Sersic(1,.5),EmissionLine(8000,1e-14))
    galaxies=[Galaxy('outside',(-8,5),(comp,)),Galaxy('inside',(5,5),(comp,))]
    kwargs=dict(shape_yx=(11,16),area_cm2=100,total_time_s=20,background_electrons=3,
                read_noise_electrons=2,seed=73,sampling=Sampling(32,64))
    scene,images,record=render_observation(galaxies,factory,**kwargs)
    np.testing.assert_allclose(sum(images.values()),scene.source_electrons,rtol=1e-15)
    assert record['sources'][0]['orders'][1]['components'][0]['captured_e']>0
    # Replay the exact exposure RNG; per-source noise would fail this oracle.
    rng=np.random.default_rng(73)
    expected=rng.poisson(scene.source_electrons+3).astype(float)+rng.normal(0,2,(11,16))
    np.testing.assert_array_equal(scene.observed_electrons,expected)
    np.testing.assert_allclose(scene.variance_electrons2,scene.source_electrons+7,rtol=2e-16)
    p=tmp_path/'obs.fits'
    write_observation(p,scene,images,record)
    with fits.open(p,checksum=True) as h:
        assert len(h)==10
        assert h['SCI'].header['BUNIT']=='electron'
        np.testing.assert_array_equal(h['ORDER_+1'].data,images[1])
        assert json.loads(h['PROVENANCE'].data.tobytes())['seed']==73
    with pytest.raises(FileExistsError):
        write_observation(p,scene,images,record)


def test_pointing_roundtrip_and_fits_origin(tmp_path):
    wcs=make_tan_wcs(ra_deg=359.999,dec_deg=23,pixel_scale_arcsec=.074,
                    reference_pixel_xy=(31.2,29.7),roll_deg=38)
    x,y=np.array([-14.,31.2,2000.]),np.array([0.,29.7,-3000.])
    ra,dec=wcs.pixel_to_world_values(x,y)
    xx,yy=wcs.world_to_pixel_values(ra,dec)
    np.testing.assert_allclose(xx,x,atol=4e-8)
    np.testing.assert_allclose(yy,y,atol=4e-8)
    scene,images,record=render_observation([],factory,shape_yx=(5,6),origin_xy=(30,28),
        area_cm2=1,total_time_s=1,background_electrons=0,read_noise_electrons=0,seed=1)
    p=tmp_path/'pointing.fits'
    write_observation(p,scene,images,record,wcs=wcs)
    with fits.open(p) as h:
        local=WCS(h['SCI'].header)
        np.testing.assert_allclose(local.pixel_to_world_values(0.,0.),wcs.pixel_to_world_values(30.,28.),atol=1e-10)


def test_memory_guard_precedes_allocation():
    with pytest.raises(ValueError,match='memory'):
        render_observation([],factory,shape_yx=(9000,9000),area_cm2=1,total_time_s=1,
            background_electrons=0,read_noise_electrons=0,seed=1,max_memory_mb=200)


def test_explicit_third_order_and_component_units():
    component=component_from_dict({'morphology':{'re_arcsec':.148},
        'spectrum':{'type':'line','rest_wavelength_A':5000,'redshift':.6,'flux_erg_cm2_s':1e-15}},pixel_scale_arcsec=.074)
    assert component.morphology.re_pixel==2
    assert component.spectrum.wavelength_A==8000
    third=SpectralOrder(3,Response([7900,8100],[.1,.1]),LinearGeometry(8000,3),GaussianOptics(1,1))
    scene,images,_=render_observation([Galaxy('g',(5,5),(component,))],lambda xy:[third],shape_yx=(11,11),
        area_cm2=100,total_time_s=20,background_electrons=0,read_noise_electrons=0,seed=3)
    assert list(images)==[3] and images[3].sum()>0
