"""Public configuration contracts: named units, row preservation and resources."""
import hashlib

import h5py
import numpy as np
import pytest
from astropy.io import fits

from cess.slitless2d import GaussianOptics, LinearGeometry, Response
from cess.slitless2d.configuration import galaxies_from_linked_catalog
from cess.slitless2d.observation import make_tan_wcs
from cess.slitless2d.orders import SpectralOrder, load_legacy_orders
from cess.slitless2d.source import Sampling
from test_slitless2d_catalog_link import pair


def test_catalog_selection_preserves_original_rows_and_requires_named_units(tmp_path):
    raw, product = pair(tmp_path)
    with h5py.File(product, 'r+') as f:
        ds=f.create_dataset('parameters_desi',data=np.tile([10,20,1,2,30,.25],(3,1)))
        ds.attrs['columns']=['RA','Dec','n','Re','PA','baratio']
        ds.attrs['units']=['deg','deg','1','pixel','deg','1']
    before=hashlib.sha256(product.read_bytes()).hexdigest()
    order=SpectralOrder(1,Response([7000,9000],[.1,.1]),LinearGeometry(8000,10),GaussianOptics(1,1))
    args=dict(base=tmp_path,wcs=make_tan_wcs(ra_deg=10,dec_deg=20,pixel_scale_arcsec=.074,reference_pixel_xy=(50,50)),
        factory=lambda xy:[order],detector={'shape_yx':[101,101],'source_domain_xy':[-100,-100,200,200]},
        sampling=Sampling(),inward=None)
    data={'input_path':str(raw),'product_path':str(product),'re_definition':'circularized',
          'pa_frame':'detector_ccw_from_x','product_rows':[2,0,1]}
    galaxies,record=galaxies_from_linked_catalog(data,**args)
    assert [r['product_row'] for r in record['rows']]==[2,0,1]
    assert [r['input_row'] for r in record['rows']]==[1,2,0]
    assert [r['status'] for r in record['rows']]==['preserved_invalid_input','selected','preserved_invalid_input']
    assert galaxies[0].components[0].morphology.re_pixel==4  # circularized / sqrt(q)
    assert hashlib.sha256(product.read_bytes()).hexdigest()==before
    with h5py.File(product, 'r+') as f:
        del f['parameters_desi'].attrs['units']
    with pytest.raises(ValueError,match='units are required'):
        galaxies_from_linked_catalog(data,**args)


def test_legacy_declared_units_are_converted_or_rejected(tmp_path,monkeypatch):
    import cess.slitless2d.orders as module
    config=tmp_path/'test.conf';config.write_text('SENSITIVITY_A response.fits\n')
    monkeypatch.setattr(module,'legacy_linear_geometry',lambda *a,**kw:LinearGeometry(8000,10))
    response=tmp_path/'response.fits'
    def write(unit):
        fits.BinTableHDU.from_columns([
            fits.Column(name='WAVELENGTH',format='D',unit='nm',array=[700.,800.,900.]),
            fits.Column(name='SENSITIVITY',format='D',unit=unit,array=[.1,.2,.1])
        ]).writeto(response,overwrite=True)
    write('1')
    args=dict(source_xy=(0,0),detector_to_config_offset=(0,0),optics=GaussianOptics(1,1),orders=[1])
    orders=load_legacy_orders(config,tmp_path,**args)
    np.testing.assert_allclose(orders[0].response.wave_A,[7000,8000,9000])
    write('erg / s')
    with pytest.raises(ValueError,match='efficiency'):
        load_legacy_orders(config,tmp_path,**args)
