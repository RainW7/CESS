"""Reviewable JSON entry point for isolated 2D source and CCD simulations."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .bayesed import load_bayesed_spectrum
from .catalog_link import link_product
from .models import LinearGeometry, Response, Spectrum, sha256
from .observation import Galaxy, make_tan_wcs, render_observation, write_observation, _json_safe
from .orders import InwardDispersion, SpectralOrder, load_legacy_orders
from .source import Component, EmissionLine, Rotation, Sampling, Sersic, component_bounds
from .static import GaussianOptics

SCHEMA = 'cess.slitless2d.v1'


def read_config(path):
    path = Path(path).expanduser().resolve(strict=True)
    data = json.loads(path.read_text())
    if data.get('schema') != SCHEMA:
        raise ValueError(f'Expected schema {SCHEMA}')
    return data, path.parent


def _path(base, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base/path).resolve(strict=True)


def component_from_dict(data, *, base=Path('.'), pixel_scale_arcsec=None):
    morph = dict(data['morphology'])
    if 're_arcsec' in morph:
        if 're_pixel' in morph or pixel_scale_arcsec is None or pixel_scale_arcsec <= 0:
            raise ValueError('re_arcsec needs explicit pixel_scale_arcsec and no re_pixel')
        morph['re_pixel'] = morph.pop('re_arcsec')/pixel_scale_arcsec
    spectral = dict(data['spectrum'])
    kind = spectral.pop('type')
    if kind == 'line':
        if 'rest_wavelength_A' in spectral:
            if 'wavelength_A' in spectral or 'redshift' not in spectral:
                raise ValueError('rest_wavelength_A requires redshift and no observed wavelength')
            z = spectral.pop('redshift')
            if not np.isfinite(z) or z < 0:
                raise ValueError('redshift must be finite and nonnegative')
            spectral['wavelength_A'] = spectral.pop('rest_wavelength_A')*(1+z)
        spectrum = EmissionLine(**spectral)
    elif kind == 'flat_fnu':
        limits = spectral['range_A']
        if ('ab_mag' in spectral) == ('fnu_ujy' in spectral):
            raise ValueError('flat_fnu needs exactly one of ab_mag and fnu_ujy')
        fnu = 10**((23.9-spectral['ab_mag'])/2.5) if 'ab_mag' in spectral else spectral['fnu_ujy']
        spectrum = Spectrum(limits, [fnu,fnu], {'kind': 'user flat fnu', **spectral,
            'AB_convention': 'fnu microJy=10**((23.9-AB)/2.5); approximation to AB zero point'})
    elif kind == 'array':
        spectrum = Spectrum(spectral['wave_A'], spectral['fnu_ujy'], spectral.get('provenance', {'kind':'user arrays'}))
    elif kind == 'bayesed':
        spectral['path'] = _path(base, spectral['path'])
        spectrum = load_bayesed_spectrum(**spectral)
    elif kind == 'cess_linked':
        linked = link_product(_path(base, spectral['input_path']), _path(base, spectral['product_path']))
        spectrum = linked.spectrum(spectral['product_row'], sed_dataset=spectral.get('sed_dataset'))
        if spectrum is None:
            raise ValueError('Requested CESS row is flagged invalid; raw bytes preserved')
    else:
        raise ValueError(f'Unknown spectrum type {kind!r}')
    return Component(Sersic(**morph), spectrum,
        Rotation(**data['rotation']) if data.get('rotation') is not None else None,
        data.get('sigma_v_km_s',0.), data.get('name','source'))


def order_factory_from_dict(instrument, *, base=Path('.')):
    optics = GaussianOptics(**instrument['psf'])
    if instrument['type'] == 'legacy':
        config = _path(base,instrument['config_path'])
        root = _path(base,instrument['response_directory'])
        @lru_cache(maxsize=128)
        def factory(source_xy):
            return load_legacy_orders(config,root,source_xy=source_xy,
                detector_to_config_offset=instrument['detector_to_config_offset'], optics=optics,
                orders=tuple(instrument.get('orders',[0,1,2])),
                accept_zero_trace_typo=instrument.get('accept_zero_trace_typo',False),
                clip_negative_response=instrument.get('clip_negative_response',False))
        return factory
    if instrument['type'] != 'explicit':
        raise ValueError('Instrument type must be explicit or legacy')
    orders = []
    for item in instrument['orders']:
        response = item['response']
        orders.append(SpectralOrder(item['order'],
            Response(response['wave_A'],response['efficiency'],response.get('provenance',{'status':'explicit conditional response'})),
            LinearGeometry(**item['geometry']),
            GaussianOptics(**item['psf']) if 'psf' in item else optics,
            item.get('label','explicit conditional order')))
    return lambda source_xy: orders


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def galaxies_from_linked_catalog(data, *, base, wcs, factory, detector, sampling, inward):
    """Read named catalogue fields and original SEDs, preserving row selection.

    Requires an explicit radius convention and PA interpretation. Positions are
    catalogue ICRS degrees; SEDs come from the verified original file, not the
    noisy/morphology-broadened 1D flux. Invalid/unprojectable rows remain records.
    """
    import h5py
    from .bayesed import _json_id
    if wcs is None:
        raise ValueError('Linked sky catalogue requires explicit pointing')
    if data.get('re_definition') not in ('circularized','semi_major'):
        raise ValueError('Declare re_definition circularized or semi_major for catalogue Re')
    if data.get('pa_frame') != 'detector_ccw_from_x':
        raise ValueError('Only explicitly declared detector_ccw_from_x catalogue PA currently supported')
    domain=detector.get('source_domain_xy')
    if (domain is None or np.shape(domain)!=(4,) or not np.isfinite(domain).all()
            or domain[0]>=domain[2] or domain[1]>=domain[3]):
        raise ValueError('Linked catalogue requires explicit finite source_domain_xy to bound geometry extrapolation')
    linked = link_product(_path(base,data['input_path']),_path(base,data['product_path']))
    with h5py.File(linked.product_path,'r') as h:
        ds = h['catalog/parameters_desi'] if 'catalog/parameters_desi' in h else h['parameters_desi']
        names = [_text(v) for v in ds.attrs.get('columns', ds.attrs.get('name',[]))]
        units = [_text(v) for v in ds.attrs.get('units',[])]
        expected = {'RA':'deg','Dec':'deg','n':'1','Re':'pixel','PA':'deg','baratio':'1'}
        if len(set(names)) != len(names) or len(names) != ds.shape[1] or len(units) != len(names):
            raise ValueError('Named catalogue columns and units are required')
        for name,unit in expected.items():
            if name not in names or units[names.index(name)] != unit:
                raise ValueError(f'Catalogue needs {name} in {unit}')
        rows = data.get('product_rows',list(range(len(linked.ids))))
        if any(isinstance(r,bool) or not isinstance(r,int) or r<0 or r>=len(linked.ids) for r in rows) or len(set(rows))!=len(rows):
            raise ValueError('Unique valid product row indices required')
        # Keep caller order; h5py fancy indexing requires sorted indices.
        params = np.array([ds[r] for r in rows])
    records, galaxies = [], []
    ox,oy = detector.get('origin_xy',[0,0])
    ny,nx = detector['shape_yx']
    maximum = data.get('max_sources',200)
    if isinstance(maximum,bool) or not isinstance(maximum,int) or maximum<1:
        raise ValueError('max_sources must be positive integer; it is a hard guard, never a truncation')
    for row,values in zip(rows,params):
        fields = dict(zip(names,values))
        record = {'product_row': row, 'input_row': int(linked.source_rows[row]),
                  'id': _json_id(linked.ids[row]),'data_mask': int(linked.data_mask[row]),
                  'quality_flags': int(linked.quality_flags[row])}
        records.append(record)
        if linked.data_mask[row] == 2:
            record['status'] = 'preserved_invalid_input'
            continue
        xy = tuple(float(v) for v in wcs.world_to_pixel_values(fields['RA'],fields['Dec']))
        if not np.isfinite(xy).all():
            record.update(status='unprojectable_position',reason='Nonfinite WCS projection')
            continue
        if not (domain[0]<=xy[0]<domain[2] and domain[1]<=xy[1]<domain[3]):
            record['status']='outside_declared_source_domain'
            continue
        q = fields['baratio']
        re = fields['Re']/np.sqrt(q) if data['re_definition']=='circularized' and q>0 else fields['Re']
        try:
            morphology = Sersic(re,fields['n'],q,fields['PA'])
            if not np.isfinite(xy).all():
                raise ValueError('Nonfinite WCS projection')
        except ValueError as exc:
            record.update(status='unrenderable_morphology_or_position',reason=str(exc))
            continue
        orders = factory(xy)
        if inward is not None:
            orders=inward.orient(orders,xy)
        # A harmless line placeholder is used only to evaluate morphology bounds.
        probe=Component(morphology,EmissionLine(8000,0))
        boxes=[component_bounds(probe,o.response,o.optics,o.geometry,xy,sampling) for o in orders]
        record['source_xy']=list(xy)
        if not any(a<ox+nx and c>ox and b<oy+ny and d>oy for a,b,c,d in boxes):
            record['status']='outside_all_finite_order_footprints'
            continue
        if len(galaxies)>=maximum:
            raise ValueError(f'Candidate count exceeds max_sources={maximum}; increase explicit guard or narrow footprint')
        spectrum=linked.spectrum(row,sed_dataset=data.get('sed_dataset'))
        component=Component(morphology,spectrum,None,0,'linked original SED; static')
        identifier=f'product_row_{row}'
        galaxies.append(Galaxy(identifier,xy,(component,)))
        record.update(status='selected',render_source_id=identifier)
    linked._check_unchanged()
    return galaxies, {'rows':records,'input_sha256':linked.input_sha256,
        'input_path':str(linked.input_path),'product_path':str(linked.product_path),
        'product_stat':list(linked.product_signature),'schema_version':linked.schema_version,
        'scientific_revision':linked.scientific_revision,'re_definition':data['re_definition'],
        'pa_frame':data['pa_frame'],'source_domain_xy':domain,'catalogue_size':len(linked.ids),
        'rows_considered':len(rows),'sources_selected':len(galaxies),
        'completeness':'only supplied catalogue/rows and finite source/PSF/trace footprints; not established'}


def render_config(data, *, base=Path('.')):
    detector = data['detector']
    observation = data['observation']
    sampling = Sampling(**data.get('sampling',{}))
    factory = order_factory_from_dict(data['instrument'],base=base)
    wcs = make_tan_wcs(**data['pointing']) if 'pointing' in data else None
    inward = InwardDispersion(**detector['inward_dispersion']) if 'inward_dispersion' in detector else None
    scale = data.get('pointing',{}).get('pixel_scale_arcsec',detector.get('pixel_scale_arcsec'))
    galaxies=[]
    for source in data.get('sources',[]):
        position=source['position']
        if 'xy' in position:
            xy=tuple(position['xy'])
        elif wcs is not None and 'ra_deg' in position and 'dec_deg' in position:
            xy=tuple(float(v) for v in wcs.world_to_pixel_values(position['ra_deg'],position['dec_deg']))
        else:
            raise ValueError('Source position needs xy or RA/Dec with pointing')
        galaxies.append(Galaxy(str(source['id']),xy,tuple(component_from_dict(c,base=base,pixel_scale_arcsec=scale)
            for c in source['components'])))
    catalogue={}
    if 'catalog' in data:
        linked,catalogue=galaxies_from_linked_catalog(data['catalog'],base=base,wcs=wcs,
            factory=factory,detector=detector,sampling=sampling,inward=inward)
        galaxies.extend(linked)
    scene,images,record=render_observation(galaxies,factory,shape_yx=tuple(detector['shape_yx']),
        origin_xy=tuple(detector.get('origin_xy',[0,0])),area_cm2=observation['area_cm2'],
        total_time_s=observation['exposure_s'],background_electrons=observation['background_e_per_pixel'],
        read_noise_electrons=observation['read_noise_e'],seed=observation['seed'],
        sampling=sampling,inward=inward,max_memory_mb=detector.get('max_memory_mb',2048),
        save_order_images=detector.get('save_order_images',True))
    record.update(configuration=data,linked_catalogue=catalogue)
    return scene,images,record,wcs


def run_render(config_path, output_directory):
    data,base=read_config(config_path)
    out=Path(output_directory).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(data,indent=2)+'\n')
    try:
        scene,images,record,wcs=render_config(data,base=base)
        record['config_path']=str(Path(config_path).resolve())
        record['config_sha256']=sha256(config_path)
        write_observation(out/'observation.fits',scene,images,record,wcs=wcs)
        summary={'status':'complete','evidence_level':'conditional simulation',
                 'source_electrons':float(scene.source_electrons.sum()),
                 'order_electrons':{str(k):float(v.sum()) for k,v in images.items()},
                 'sources':len(record['sources']),'shape_yx':list(scene.source_electrons.shape),
                 'fits_sha256':sha256(out/'observation.fits')}
        (out/'provenance.json').write_text(json.dumps(_json_safe(record),indent=2,allow_nan=False)+'\n')
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        return summary
    except Exception as exc:
        (out/'FAILED.json').write_text(json.dumps({'error_type':type(exc).__name__,'error':str(exc)},indent=2)+'\n')
        raise
