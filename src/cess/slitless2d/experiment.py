"""File-separated generation, truth-free recovery, and independent scoring.

The built-in experiment family is an explicitly conditional Sersic + Halpha
disk with flat fnu continuum and declared rest EW. Apparent magnitude and
angular size are independently controlled; changing z does NOT silently apply
cosmological dimming, a luminosity function, or a selection function.
"""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

from .configuration import component_from_dict, order_factory_from_dict
from .models import sha256
from .observation import _json_safe
from .recovery import TemplateGrid, build_template_grid, fit_profile, score_recovery, wilson_interval
from .source import Sampling, render_component

EXPERIMENT_SCHEMA='cess.slitless2d.experiment.v1'


def _dump(path,data):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(_json_safe(data),indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def _code_identity():
    return {p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def _case_models(case,settings,instrument,base):
    re=case['re_arcsec']/settings['pixel_scale_arcsec']
    inc=case.get('inclination_deg',60.)
    if not 0<inc<90:
        raise ValueError('Experiment requires 0<inclination<90')
    q=case.get('axis_ratio',float(np.cos(np.deg2rad(inc))))
    wave=settings.get('rest_wavelength_A',6562.8)*(1+case['redshift'])
    if case['redshift']<0 or not np.isfinite(list(case[k] for k in ['re_arcsec','redshift','ab_mag','pa_deg','vmax_km_s'])).all():
        raise ValueError('Case values must be finite; redshift nonnegative')
    morphology={'re_pixel':re,'n':case.get('sersic_n',1.),'axis_ratio':q,'pa_deg':case['pa_deg']}
    # Public amplitudes are arbitrary normalization; they carry no injected velocity or flux.
    public_line={'name':'gas','morphology':morphology,
        'spectrum':{'type':'line','wavelength_A':wave,'flux_erg_cm2_s':1e-14},
        'rotation':{'vmax_km_s':0.,'rt_pixel':re,'inclination_deg':inc},
        'sigma_v_km_s':settings.get('sigma_v_km_s',30.)}
    factory=order_factory_from_dict(instrument,base=base)
    xy=tuple(settings.get('source_xy',[4608.,4608.]))
    orders=factory(xy)
    if len(orders)!=1 or orders[0].order!=1:
        raise ValueError('Recovery experiment requires only the +1 order')
    order=orders[0]
    offset=order.geometry.offsets(np.array([wave]))
    # Finite ROI centred on the known systemic line; continuum remains modelled.
    half=max(settings.get('minimum_half_size_pixel',16),int(math.ceil(4*re+8)))
    origin=[int(round(xy[0]+offset[0][0]))-half,int(round(xy[1]+offset[1][0]))-half]
    shape=[2*half+1,2*half+1]
    lower,upper=order.response.wave_A[[0,-1]]
    continuum={'name':'continuum','morphology':morphology,
        'spectrum':{'type':'flat_fnu','ab_mag':20.,'range_A':[float(lower*.8),float(upper*1.2)]}}
    rt_values=(re*np.array(settings['rt_grid_over_re'],float)).tolist()
    public={'line':public_line,'continuum':continuum,'instrument':instrument,
        'source_xy':list(xy),'shape_yx':shape,'origin_xy':origin,
        'area_cm2':settings['area_cm2'],'exposure_s':settings['exposure_s'],
        'background_e_per_pixel':settings['background_e_per_pixel'],'read_noise_e':settings['read_noise_e'],
        'vproj_grid_km_s':settings['vproj_grid_km_s'],'rt_grid_pixel':rt_values,
        'curve_radii_pixel':(re*np.array(settings.get('curve_radii_over_re',[.5,1.,1.5,2.]))).tolist(),
        'fit_sampling':settings['fit_sampling'],
        'variance_policy':'max(SCI-background,0)+background+read_noise^2; fixed observed-data diagonal proxy',
        'fixed_prior_scope':'known morphology, inclination, PSF, width and systemic line wavelength; fit projected Vmax and Rt'}
    flux_density=10**((23.9-case['ab_mag'])/2.5)
    line_flux=flux_density*1e-29*2.99792458e18/wave**2*settings['rest_ew_A']*(1+case['redshift'])
    truth_v=case['vmax_km_s']*np.sin(np.deg2rad(inc))
    truth_rt=re*case.get('rt_over_re',settings.get('truth_rt_over_re',.6))
    line=component_from_dict(public_line)
    # Gas-size mismatch does NOT change Rt; its effect is separately identifiable.
    line=replace(line,morphology=replace(line.morphology,
        re_pixel=re*case.get('gas_re_scale',1.),pa_deg=case['pa_deg']+case.get('gas_pa_offset_deg',0.)),
        spectrum=replace(line.spectrum,flux_erg_cm2_s=line_flux),
        rotation=replace(line.rotation,vmax_km_s=case['vmax_km_s'],rt_pixel=truth_rt))
    cont=component_from_dict(continuum)
    cont=replace(cont,spectrum=replace(cont.spectrum,fnu_ujy=cont.spectrum.fnu_ujy*10**((20-case['ab_mag'])/2.5)))
    true_order=replace(order,optics=replace(order.optics,
        sigma_x_ref_pixel=order.optics.sigma_x_ref_pixel*case.get('psf_x_scale',1.),
        sigma_y_ref_pixel=order.optics.sigma_y_ref_pixel*case.get('psf_y_scale',1.)))
    truth={'case':case,'vproj_km_s':float(truth_v),'rt_pixel':truth_rt,
        'line_flux_erg_cm2_s':line_flux,'continuum_fnu_ujy':flux_density,
        'rest_ew_A':settings['rest_ew_A'],'observed_line_wavelength_A':wave,
        'magnitude_definition':'apparent AB of flat fnu continuum; input EW determines line flux',
        'redshift_experiment':'fixed apparent AB and angular size; shifts wavelength and observed EW, no luminosity/dimming model'}
    return public,line,cont,true_order,truth


def _render(component,order,public,sampling):
    return render_component(component,order.response,order.optics,order.geometry,
        source_xy=tuple(public['source_xy']),shape=tuple(public['shape_yx']),origin_xy=tuple(public['origin_xy']),
        area_cm2=public['area_cm2'],total_time_s=public['exposure_s'],sampling=sampling)[0]


def _library(public,base):
    order=order_factory_from_dict(public['instrument'],base=base)(tuple(public['source_xy']))[0]
    return build_template_grid(component_from_dict(public['line']),[component_from_dict(public['continuum'])],order,
        vproj_grid=public['vproj_grid_km_s'],rt_grid=public['rt_grid_pixel'],
        source_xy=tuple(public['source_xy']),shape=tuple(public['shape_yx']),origin_xy=tuple(public['origin_xy']),
        area_cm2=public['area_cm2'],total_time_s=public['exposure_s'],sampling=Sampling(**public['fit_sampling']))


def save_grid(path,grid):
    np.savez_compressed(path,vproj=grid.vproj_km_s,rt=grid.rt_pixel,line=grid.line_images,
                        continuum=grid.continuum_image,metadata=json.dumps(grid.metadata))


def load_grid(path):
    with np.load(path,allow_pickle=False) as data:
        return TemplateGrid(data['vproj'],data['rt'],data['line'],data['continuum'],json.loads(str(data['metadata'])))


def generate_experiment(config_path,output_directory):
    """Prepare public libraries and independent SCI arrays; seal truth separately.

    Only the public/ directory is needed by recover_experiment. This is file
    and process separation, not an OS permission sandbox, and the two stages
    still share a physical forward model. Numerical refinement is checked
    before any noise is drawn for each case.
    """
    config_path=Path(config_path).resolve(strict=True)
    config=json.loads(config_path.read_text())
    if config.get('schema')!=EXPERIMENT_SCHEMA:
        raise ValueError(f'Expected {EXPERIMENT_SCHEMA}')
    settings=config['settings']
    for key in ['trials','calibration_trials','validation_null_trials']:
        if isinstance(settings[key],bool) or not isinstance(settings[key],int) or settings[key]<1:
            raise ValueError(f'{key} must be positive integer')
    out=Path(output_directory).resolve()
    out.mkdir(parents=True,exist_ok=False)
    public_root=out/'public';private=out/'private';libraries=public_root/'libraries'
    libraries.mkdir(parents=True);private.mkdir()
    _dump(private/'injection_config.json',config)
    identity={'code_sha256':_code_identity(),'config_sha256':sha256(config_path),
        'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'created_from':str(config_path)}
    _dump(out/'IDENTITY.json',identity)
    truth_records=[];index=[]
    low=Sampling(**settings['fit_sampling']);high=Sampling(**settings['truth_sampling'])
    master=settings['seed']
    if isinstance(master,bool) or not isinstance(master,int) or master<0:
        raise ValueError('Nonnegative integer seed required')
    cache={};convergence_cache={}
    for case_index,case in enumerate(config['cases']):
        started=time.monotonic()
        case_id=f'case_{case_index:03d}'
        print(f'{case_id}: preparing source and quadrature gate',flush=True)
        model,line,cont,order,truth=_case_models(case,settings,config['instrument'],config_path.parent)
        # Freeze resolved paths: public recovery must not depend on cwd.
        if model['instrument']['type']=='legacy':
            model['instrument']=dict(model['instrument'])
            for field in ('config_path','response_directory'):
                p=Path(model['instrument'][field]).expanduser()
                model['instrument'][field]=str((p if p.is_absolute() else config_path.parent/p).resolve(strict=True))
        static=replace(line,rotation=replace(line.rotation,vmax_km_s=0))
        gate=[];truth_images=[]
        # Check the injected gas, static control and continuum separately.
        variance_floor=model['background_e_per_pixel']+model['read_noise_e']**2
        if variance_floor<=0:
            raise ValueError('Experiment variance floor must be positive')
        for component in (line,static,cont):
            hi=_render(component,order,model,high)
            lo=_render(component,order,model,low)
            norm=float(np.sqrt(np.sum((hi-lo)**2/variance_floor)))
            gate.append({'component':component.name,'vmax':component.rotation.vmax_km_s if component.rotation else None,
                'weighted_l2':norm,'max_abs_e':float(np.max(np.abs(hi-lo)))})
            truth_images.append(hi)
        truth.update(case_id=case_id,gate=gate)
        if max(g['weighted_l2'] for g in gate)>settings['gate_weighted_l2_max']:
            truth['status']='numerical_gate_failed'
            truth_records.append(truth)
            index.append({'case_id':case_id,'status':'numerical_gate_failed'})
            _dump(private/'truth.json',{'settings':settings,'records':truth_records})
            _dump(public_root/'index.json',{'cases':index,'identity':identity})
            print(f'{case_id}: gate FAILED, no noise drawn: {max(g["weighted_l2"] for g in gate):.4g}',flush=True)
            continue
        key=hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest()
        path=libraries/f'{key}.npz'
        if key not in cache:
            print(f'{case_id}: building public Vproj/Rt library',flush=True)
            grid=_library(model,config_path.parent)
            save_grid(path,grid)
            _dump(libraries/f'{key}.json',model)
            cache[key]=grid
            # Optional full-grid check compares every nonzero-velocity template
            # and one zero template against independently refined quadrature.
            # It tests numerical implementation, not physical model realism.
            probe_component=component_from_dict(model['line'])
            fit_order=order_factory_from_dict(model['instrument'],base=config_path.parent)(tuple(model['source_xy']))[0]
            sin_i=np.sin(np.deg2rad(probe_component.rotation.inclination_deg))
            probes=[];zero_norm=None
            if settings.get('validate_full_grid',False):
                for j,(v,r) in enumerate(zip(grid.vproj_km_s,grid.rt_pixel)):
                    if v==0 and zero_norm is not None:
                        norm=zero_norm
                    else:
                        probe=replace(probe_component,rotation=replace(probe_component.rotation,
                            vmax_km_s=float(v/sin_i),rt_pixel=float(r)))
                        hi=_render(probe,fit_order,model,high)
                        norm=float(np.sqrt(np.sum((hi-grid.line_images[j])**2/variance_floor)))
                        if v==0:zero_norm=norm
                    probes.append({'vproj_km_s':float(v),'rt_pixel':float(r),'weighted_l2_at_reference_flux':norm})
                    if j and j%80==0:
                        print(f'{case_id}: refined grid check {j}/{len(grid.vproj_km_s)}',flush=True)
            convergence_cache[key]={'full_grid_checked':bool(settings.get('validate_full_grid',False)),
                'reference_line_flux':1e-14,'probes':probes,
                'max_weighted_l2_at_reference_flux':max((p['weighted_l2_at_reference_flux'] for p in probes),default=0.)}
            _dump(libraries/f'{key}_convergence.json',convergence_cache[key])
        grid=cache[key]
        # Calibration null follows the public fitted model, with case flux scales.
        # Validation null follows the injected model (including mismatch). It is
        # never used to set the threshold and can expose elevated false positives.
        line_scale=truth['line_flux_erg_cm2_s']/1e-14
        cont_scale=10**((20-case['ab_mag'])/2.5)
        grid_gate=convergence_cache[key]['max_weighted_l2_at_reference_flux']*line_scale
        truth['full_grid_convergence']={'checked':convergence_cache[key]['full_grid_checked'],
            'max_weighted_l2_at_case_flux':grid_gate,'template_count':len(grid.vproj_km_s)}
        if grid_gate>settings['gate_weighted_l2_max']:
            truth['status']='library_gate_failed'
            truth_records.append(truth);index.append({'case_id':case_id,'status':'library_gate_failed'})
            _dump(private/'truth.json',{'settings':settings,'records':truth_records})
            _dump(public_root/'index.json',{'cases':index,'identity':identity})
            print(f'{case_id}: full library gate FAILED, no noise drawn: {grid_gate:.4g}',flush=True)
            continue
        calibrated_null=(grid.line_images[np.flatnonzero(grid.vproj_km_s==0)[0]]*line_scale+
                         grid.continuum_image*cont_scale)
        target=truth_images[0]+truth_images[2]
        validation_null=truth_images[1]+truth_images[2]
        expected_list=[(calibrated_null,settings['calibration_trials'],'calibration_null'),
                       (validation_null,settings['validation_null_trials'],'validation_null'),
                       (target,settings['trials'],'target')]
        sciences=[];roles=[]
        for stream,(expected,count,role) in enumerate(expected_list):
            rng=np.random.default_rng(np.random.SeedSequence([master,case_index,stream]))
            for i in range(count):
                science=rng.poisson(expected+model['background_e_per_pixel']).astype(float)
                science+=rng.normal(0,model['read_noise_e'],science.shape)
                sciences.append(science);roles.append(role)
        directory=public_root/case_id;directory.mkdir()
        science=np.asarray(sciences)
        # This proxy can be reconstructed without truth or the expectation image.
        variance=np.maximum(science-model['background_e_per_pixel'],0)+variance_floor
        np.savez_compressed(directory/'observations.npz',science=science,variance=variance)
        _dump(directory/'model.json',model)
        entry={'case_id':case_id,'status':'generated','library':f'libraries/{key}.npz',
            'library_sha256':sha256(path),'data_sha256':sha256(directory/'observations.npz'),
            'model_sha256':sha256(directory/'model.json'),'observation_count':len(science)}
        index.append(entry)
        truth.update(status='generated',roles=roles,seed_sequence=[master,case_index],
                     gate_scope='injected velocity/zero/continuum plus full public grid' if settings.get('validate_full_grid',False)
                                else 'injected velocity, zero velocity and continuum; not all fitted grid points')
        truth_records.append(truth)
        np.savez_compressed(private/f'{case_id}_expectations.npz',target=target,validation_null=validation_null,
                            calibration_null=calibrated_null)
        _dump(private/'truth.json',{'settings':settings,'records':truth_records})
        _dump(public_root/'index.json',{'cases':index,'identity':identity})
        print(f'{case_id}: {len(science)} SCI, {time.monotonic()-started:.1f}s',flush=True)
    manifest={'phase':'generation','status':'complete','cases':len(index),
        'generated':sum(r['status']=='generated' for r in index),
        'gate_failed':sum(r['status']!='generated' for r in index),
        'truth_sha256':sha256(private/'truth.json'),'public_index_sha256':sha256(public_root/'index.json')}
    _dump(out/'GENERATION.json',manifest)
    return manifest


def recover_experiment(public_directory,output_directory):
    """Read ONLY public/index, public models, public grids and public SCI.

    No injection config, truth, case labels, expected counts or private products
    are read. Private directory may be absent. Fixed public priors can still be
    idealized and must not be mistaken for general blind inference.
    """
    public=Path(public_directory).resolve(strict=True)
    out=Path(output_directory).resolve();out.mkdir(parents=True,exist_ok=False)
    index=json.loads((public/'index.json').read_text())
    results=[];cache={}
    for entry in index['cases']:
        case_id=entry['case_id']
        if entry['status']!='generated':
            results.append({'case_id':case_id,'status':entry['status']});continue
        model_path=(public/case_id/'model.json').resolve(strict=True)
        data_path=(public/case_id/'observations.npz').resolve(strict=True)
        library_path=(public/entry['library']).resolve(strict=True)
        for path in (model_path,data_path,library_path):
            if not path.is_relative_to(public):
                raise ValueError('Public input path escapes public directory')
        for path,key in ((model_path,'model_sha256'),(data_path,'data_sha256'),(library_path,'library_sha256')):
            if sha256(path)!=entry[key]:
                raise ValueError(f'Public input hash mismatch: {path.name}')
        model=json.loads(model_path.read_text())
        if entry['library'] not in cache:
            cache[entry['library']]=load_grid(library_path)
        grid=cache[entry['library']]
        with np.load(data_path,allow_pickle=False) as data:
            sciences,variances=data['science'],data['variance']
        fits=[];chi2=[]
        for i,(science,variance) in enumerate(zip(sciences,variances)):
            try:
                result=fit_profile(science-model['background_e_per_pixel'],variance,grid,
                    curve_radii_pixel=model['curve_radii_pixel'])
                result.pop('model')
                chi2.append(result.pop('chi2_grid'))
                for field in ('velocity_grid','velocity_profile_chi2','rt_grid','rt_profile_chi2'):
                    result.pop(field)
                result['observation_index']=i
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                result={'status':'fit_failed','reason':str(exc),'observation_index':i}
                chi2.append(np.full(len(grid.vproj_km_s),np.nan))
            fits.append(result)
        directory=out/case_id;directory.mkdir()
        _dump(directory/'fits.json',fits)
        np.savez_compressed(directory/'profiles.npz',chi2=np.asarray(chi2),vproj=grid.vproj_km_s,rt=grid.rt_pixel)
        result={'case_id':case_id,'status':'recovered','fit_count':len(fits),
            'failed_count':sum(f['status']=='fit_failed' for f in fits),
            'fits_sha256':sha256(directory/'fits.json'),'profiles_sha256':sha256(directory/'profiles.npz')}
        results.append(result)
        _dump(out/'index.json',{'cases':results,'public_index_sha256':sha256(public/'index.json'),
            'code_sha256':_code_identity(),'truth_read':False,'variance_policy':'public observed-data proxy'})
        print(f'{case_id}: recovered {len(fits)}, failures {result["failed_count"]}',flush=True)
    return {'phase':'recovery','cases':len(results),'truth_read':False}


def score_experiment(truth_path,recovery_directory,output_directory):
    """Calibrate thresholds on disjoint null images; count all trial outcomes."""
    truth_path=Path(truth_path).resolve(strict=True)
    truth=json.loads(truth_path.read_text())
    recovery=Path(recovery_directory).resolve(strict=True)
    recovered=json.loads((recovery/'index.json').read_text())
    by_id={r['case_id']:r for r in recovered['cases']}
    settings=truth['settings'];alpha=settings.get('false_positive_alpha',.01)
    if not 0<alpha<1:
        raise ValueError('false_positive_alpha must lie in (0,1)')
    out=Path(output_directory).resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];trial_records=[]
    for record in truth['records']:
        case_id=record['case_id'];item=by_id.get(case_id)
        summary={'case_id':case_id,**record['case'],'line_flux_erg_cm2_s':record['line_flux_erg_cm2_s'],
                 'truth_vproj_km_s':record['vproj_km_s'],'truth_rt_pixel':record['rt_pixel']}
        if item is None or item['status']!='recovered':
            rows.append(summary|{'status':record['status'],'planned_target_trials':settings['trials'],
                                'generated_target_trials':0,'numerical_gate_failed':True})
            continue
        path=recovery/case_id/'fits.json'
        if sha256(path)!=item['fits_sha256']:
            raise ValueError('Recovery file changed before scoring')
        fits=json.loads(path.read_text())
        if len(fits)!=len(record['roles']):
            raise ValueError('Truth roles and recovered counts differ')
        calibration=[f['delta_chi2_null'] for f,role in zip(fits,record['roles'])
                     if role=='calibration_null' and f['status']!='fit_failed']
        if len(calibration)!=settings['calibration_trials']:
            raise ValueError('Null calibration fits incomplete; refusing biased threshold')
        rank=int(math.ceil((len(calibration)+1)*(1-alpha)))
        threshold=float(np.sort(calibration)[rank-1]) if rank<=len(calibration) else float('inf')
        # Infinite threshold means too few calibration trials; cannot evaluate detection.
        if not np.isfinite(threshold):
            raise ValueError('Too few null trials for requested false_positive_alpha')
        scores=[];null_scores=[]
        boundary_v=boundary_r=unconstrained=0
        for f,role in zip(fits,record['roles']):
            if role=='calibration_null':
                continue
            v=record['vproj_km_s'] if role=='target' else 0.
            if f['status']=='fit_failed':
                score={key:False for key in ('numerical_fit_ok','detected_rotation','velocity_recovered',
                    'curve_recovered','joint_velocity_success','joint_curve_success','false_positive',
                    'velocity_interval_covers_truth','rt_interval_covers_truth')}
            else:
                score=score_recovery(f,truth_vproj_km_s=v,truth_rt_pixel=record['rt_pixel'],
                    detection_threshold=threshold,velocity_tolerance_km_s=settings.get('velocity_tolerance_km_s',50),
                    curve_rms_tolerance_km_s=settings.get('curve_rms_tolerance_km_s',50))
                if role=='target':
                    boundary_v+=f['velocity_boundary'];boundary_r+=f['rt_boundary']
                    unconstrained+=f['rt_interval_spans_domain']
            (scores if role=='target' else null_scores).append(score)
            trial_records.append({'case_id':case_id,'role':role,'observation_index':f['observation_index'],**score})
        summary.update(status='scored',planned_target_trials=settings['trials'],generated_target_trials=len(scores),
            calibration_trials=len(calibration),null_validation_trials=len(null_scores),
            detection_threshold=threshold,threshold_rule=f'null order statistic rank {rank}/{len(calibration)}, strict exceedance',
            alpha=alpha,velocity_boundary_count=boundary_v,rt_boundary_count=boundary_r,
            rt_unconstrained_count=unconstrained)
        for key in ('numerical_fit_ok','detected_rotation','velocity_recovered','curve_recovered',
                    'joint_velocity_success','joint_curve_success','velocity_interval_covers_truth','rt_interval_covers_truth'):
            count=sum(s[key] for s in scores)
            summary[key]={'count':count,'denominator':len(scores),'fraction':count/len(scores),
                          'wilson_95':wilson_interval(count,len(scores))}
        count=sum(s['false_positive'] for s in null_scores)
        summary['validation_false_positive']={'count':count,'denominator':len(null_scores),
            'fraction':count/len(null_scores),'wilson_95':wilson_interval(count,len(null_scores))}
        for key in ('velocity_error_km_s','curve_rms_error_km_s'):
            values=[s[key] for s in scores if s.get(key) is not None and s['numerical_fit_ok']]
            summary[key+'_median']=float(np.median(values)) if values else None
            summary[key+'_denominator']=len(values)
        rows.append(summary)
    _dump(out/'summary.json',{'cases':rows,'truth_sha256':sha256(truth_path),
        'recovery_index_sha256':sha256(recovery/'index.json'),'code_sha256':_code_identity(),
        'evidence_level':'conditional finite-model injection recovery; not CSST-calibrated population probability',
        'intervals':'Wilson noise-trial intervals; fixed galaxy cases are not a population sample',
        'success_contract':{'velocity':'detected, numerical fit, velocity not at grid edge, error<=declared tolerance',
            'curve':'detected, numerical fit, V/Rt not at grid edge, Rt profile set avoids either edge, curve RMS<=declared tolerance',
            'zero_rotation':'reported as controls, never joint kinematic success'},
        'numerical_gate_scope':'full public grid plus injection/control/continuum' if settings.get('validate_full_grid',False)
                                else 'injected velocity, zero and continuum; full fit-grid convergence still needs separate audit'})
    _dump(out/'trials.json',trial_records)
    return {'phase':'scoring','cases':len(rows),'scored':sum(r['status']=='scored' for r in rows)}
