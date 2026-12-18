"""Truth-free discrete profile recovery of projected rotation curves.

The fitter receives observed sky-subtracted pixels, public variances and a
template grid. It never reads injection truth. Profile minima are NOT a
marginalized posterior. Delta-chi2 cutoffs are diagnostic until calibrated
against independent null injections under the declared observing scenario.
"""
from dataclasses import dataclass, replace

import numpy as np

from .diagnostics import detect_multimodal_profile, sign_aligned_velocity_error
from .source import Component, Rotation, Sampling, render_component


@dataclass(frozen=True)
class TemplateGrid:
    """One gas-line image per (projected Vmax, Rt) plus continuum nuisance."""
    vproj_km_s: np.ndarray
    rt_pixel: np.ndarray
    line_images: np.ndarray
    continuum_image: np.ndarray
    metadata: dict

    def __post_init__(self):
        v,r,l,c = [np.asarray(x,float) for x in (self.vproj_km_s,self.rt_pixel,
                                                self.line_images,self.continuum_image)]
        if (v.ndim != 1 or r.shape != v.shape or l.ndim != 3 or l.shape[0] != len(v)
                or c.shape != l.shape[1:] or not len(v) or not np.isfinite(v).all()
                or not np.isfinite(r).all() or np.any(r<=0) or not np.isfinite(l).all()
                or not np.isfinite(c).all() or np.any(l<0) or np.any(c<0)):
            raise ValueError('Invalid aligned finite template grid')
        if len(set(zip(v,r))) != len(v):
            raise ValueError('Duplicate (velocity,Rt) grid points')
        if not np.any(v==0):
            raise ValueError('Template grid must include zero velocity for null comparison')
        for key,value in zip(('vproj_km_s','rt_pixel','line_images','continuum_image'),(v,r,l,c)):
            object.__setattr__(self,key,value)


def build_template_grid(line_component, continuum_components, order, *,
                        vproj_grid, rt_grid, source_xy, shape, origin_xy,
                        area_cm2, total_time_s, sampling=Sampling()):
    """Build public templates with free gas amplitude and continuum amplitude.

    Non-kinematic morphology, inclination, PSF, wavelength zero point and
    intrinsic line width are fixed declared priors in this implementation.
    Rt remains independent of Re. Projected Vmax is the fitted velocity.
    """
    if line_component.rotation is None or line_component.rotation.inclination_deg==0:
        raise ValueError('Positive explicit inclination is required to parameterize projected velocity')
    velocity=np.asarray(vproj_grid,float)
    radius=np.asarray(rt_grid,float)
    if (velocity.ndim!=1 or radius.ndim!=1 or len(velocity)<3 or len(radius)<2
            or np.any(~np.isfinite(velocity)) or np.any(~np.isfinite(radius))
            or np.any(np.diff(velocity)<=0) or np.any(np.diff(radius)<=0) or radius[0]<=0
            or not np.any(velocity==0)):
        raise ValueError('Increasing finite velocity/Rt grids including velocity zero are required')
    kwargs=dict(source_xy=source_xy,shape=shape,origin_xy=origin_xy,
                area_cm2=area_cm2,total_time_s=total_time_s,sampling=sampling)
    continuum=np.zeros(shape,float)
    for component in continuum_components:
        image,_=render_component(component,order.response,order.optics,order.geometry,**kwargs)
        continuum+=image
    vv,rr=np.meshgrid(velocity,radius,indexing='ij')
    images=[]
    zero_image=None
    sin_i=np.sin(np.deg2rad(line_component.rotation.inclination_deg))
    for v,r in zip(vv.ravel(),rr.ravel()):
        if v==0 and zero_image is not None:
            images.append(zero_image.copy())
            continue
        rotation=replace(line_component.rotation,vmax_km_s=float(v/sin_i),rt_pixel=float(r))
        component=replace(line_component,rotation=rotation)
        image,_=render_component(component,order.response,order.optics,order.geometry,**kwargs)
        if v==0:
            zero_image=image
        images.append(image)
    return TemplateGrid(vv.ravel(),rr.ravel(),np.asarray(images),continuum,{
        'method':'discrete profile least squares; not posterior marginalization',
        'shape_yx':list(shape),'origin_xy':list(origin_xy),'source_xy':list(source_xy),
        'inclination_deg':line_component.rotation.inclination_deg,
        'fixed_nuisance':['gas/continuum morphology','inclination','PSF','wavelength zero point','intrinsic line width'],
        'free_linear_nuisance':['nonnegative line amplitude','nonnegative continuum amplitude','optional background offset'],
        'parameterization':'signed projected Vmax and independent disk-plane Rt',
        'physical_independence':'injection and recovery may share a renderer; does not validate model realism'})


def fit_profile(observed_minus_background, variance, grid, *, mask=None,
                fit_background_offset=True, interval_delta=3.841459,
                curve_radii_pixel=None):
    """Profile two nonnegative amplitudes with optional free additive offset.

    Pixels have fixed supplied diagonal variance. A caller must document its
    public variance construction; simulated EXPECTED/VARIANCE is not required.
    Enumerates both-active, either-active and zero-amplitude solutions of the
    two-variable NNLS normal equations. All candidates retain every valid pixel.
    Returned intervals are ranges of grid points, not interpolated or calibrated
    confidence intervals; edge/full-domain flags must accompany them.
    """
    data=np.asarray(observed_minus_background,float)
    var=np.asarray(variance,float)
    if data.shape!=grid.continuum_image.shape or var.shape!=data.shape:
        raise ValueError('Data/variance/template shapes differ')
    valid=np.ones(data.shape,bool) if mask is None else ~np.asarray(mask,bool)
    if valid.shape!=data.shape or valid.sum()<4:
        raise ValueError('Mask shape mismatch or fewer than four valid pixels')
    if not np.isfinite(data[valid]).all() or not np.isfinite(var[valid]).all() or np.any(var[valid]<=0):
        raise ValueError('Unmasked pixels require finite data and positive finite variance')
    if not np.isfinite(interval_delta) or interval_delta<=0:
        raise ValueError('interval_delta must be positive')
    y,c,l=data[valid],grid.continuum_image[valid],grid.line_images[:,valid]
    w=1/var[valid]
    wsum=w.sum()
    if fit_background_offset:
        ym=float(y@w/wsum)
        cm=float(c@w/wsum)
        lm=l@w/wsum
        yc,cc,lc=y-ym,c-cm,l-lm[:,None]
    else:
        ym=cm=0.
        lm=np.zeros(len(l))
        yc,cc,lc=y,c,l
    yy=float(yc@(w*yc))
    cc2=float(cc@(w*cc))
    cy=float(cc@(w*yc))
    ll=np.einsum('ij,ij,j->i',lc,lc,w)
    ly=lc@(w*yc)
    cross=lc@(w*cc)
    count=len(l)
    a=np.zeros((4,count));b=np.zeros((4,count))
    good_l=ll>np.finfo(float).tiny
    a[1]=np.maximum(np.divide(ly,ll,out=np.zeros(count),where=good_l),0)
    if cc2>np.finfo(float).tiny:
        b[2]=max(cy/cc2,0)
    determinant=ll*cc2-cross**2
    nonsingular=determinant>np.maximum(ll*cc2,1e-300)*1e-12
    a[3]=np.divide(ly*cc2-cy*cross,determinant,out=np.zeros(count),where=nonsingular)
    b[3]=np.divide(cy*ll-ly*cross,determinant,out=np.zeros(count),where=nonsingular)
    feasible=nonsingular&(a[3]>=0)&(b[3]>=0)
    chi=yy+a*a*ll+b*b*cc2+2*a*b*cross-2*a*ly-2*b*cy
    chi[3,~feasible]=np.inf
    active=np.argmin(chi,axis=0)
    idx=np.arange(count)
    chi2=np.maximum(chi[active,idx],0)
    amp,cont=a[active,idx],b[active,idx]
    offset=ym-amp*lm-cont*cm
    best=int(np.argmin(chi2))
    minimum=float(chi2[best])
    # Explicit residual evaluation avoids cancellation for the reported minimum.
    model=amp[best]*grid.line_images[best]+cont[best]*grid.continuum_image+offset[best]
    direct=float(np.sum((data[valid]-model[valid])**2/var[valid]))
    if abs(direct-minimum)>1e-7*max(1.,direct):
        raise FloatingPointError('Profile normal equations and direct residual disagree')
    velocity=np.unique(grid.vproj_km_s);radius=np.unique(grid.rt_pixel)
    vp=np.array([chi2[grid.vproj_km_s==v].min() for v in velocity])
    rp=np.array([chi2[grid.rt_pixel==r].min() for r in radius])
    vset=velocity[vp-minimum<=interval_delta]
    rset=radius[rp-minimum<=interval_delta]
    flat_v=bool(np.ptp(vp)<1e-8)
    flat_r=bool(np.ptp(rp)<1e-8)
    vbest,rbest=float(grid.vproj_km_s[best]),float(grid.rt_pixel[best])
    vboundary=not flat_v and vbest in (velocity[0],velocity[-1])
    rboundary=not flat_r and rbest in (radius[0],radius[-1])
    radii=np.asarray(curve_radii_pixel if curve_radii_pixel is not None else radius,float)
    if radii.ndim!=1 or not len(radii) or not np.isfinite(radii).all() or np.any(radii<0):
        raise ValueError('Curve radii must be finite nonnegative array')
    curves=grid.vproj_km_s[:,None]*2/np.pi*np.arctan(radii[None,:]/grid.rt_pixel[:,None])
    joint=chi2-minimum<=5.991465
    return {'status':'flat_velocity' if flat_v else 'ok','best_index':best,
        'vproj_km_s':vbest,'rt_pixel':rbest,'line_amplitude':float(amp[best]),
        'continuum_amplitude':float(cont[best]),'background_offset_e':float(offset[best]),
        'chi2_min':direct,'null_chi2':float(chi2[grid.vproj_km_s==0].min()),
        'delta_chi2_null':max(0.,float(chi2[grid.vproj_km_s==0].min()-minimum)),
        'pixels_used':int(valid.sum()),'velocity_boundary':bool(vboundary),'rt_boundary':bool(rboundary),
        'velocity_profile_flat':flat_v,'rt_profile_flat':flat_r,
        'vproj_interval_grid':[float(vset.min()),float(vset.max())],
        'rt_interval_grid':[float(rset.min()),float(rset.max())],
        'velocity_interval_touches_edge':bool(vset.min()==velocity[0] or vset.max()==velocity[-1]),
        'rt_interval_touches_edge':bool(rset.min()==radius[0] or rset.max()==radius[-1]),
        'rt_interval_spans_domain':bool(rset.min()==radius[0] and rset.max()==radius[-1]),
        'interval_delta':float(interval_delta),'interval_kind':'discrete profile diagnostic; not marginalized or coverage-calibrated',
        'velocity_grid':velocity.tolist(),'velocity_profile_chi2':vp.tolist(),
        'rt_grid':radius.tolist(),'rt_profile_chi2':rp.tolist(),
        'curve_radii_pixel':radii.tolist(),'projected_curve_km_s':curves[best].tolist(),
        'curve_envelope_low':curves[joint].min(axis=0).tolist(),
        'curve_envelope_high':curves[joint].max(axis=0).tolist(),
        'curve_envelope_kind':'joint delta chi2 <=5.991465 grid envelope; diagnostic only',
        'chi2_grid':chi2.tolist(),'model':model}


def wilson_interval(successes, trials, z=1.959963984540054):
    """Binomial Wilson interval, conditional on independent noise trials."""
    if (isinstance(successes,bool) or isinstance(trials,bool) or
            not isinstance(successes,(int,np.integer)) or not isinstance(trials,(int,np.integer)) or
            trials<0 or not 0<=successes<=trials):
        raise ValueError('Require integer 0<=successes<=trials')
    if trials==0:
        return None
    p=successes/trials
    d=1+z*z/trials
    center=(p+z*z/(2*trials))/d
    half=z*np.sqrt(p*(1-p)/trials+z*z/(4*trials*trials))/d
    return [0. if successes==0 else max(0.,float(center-half)),
            1. if successes==trials else min(1.,float(center+half))]


def score_recovery(result, *, truth_vproj_km_s, truth_rt_pixel,
                   detection_threshold, velocity_tolerance_km_s=50.,
                   curve_rms_tolerance_km_s=50.):
    """Truth is used ONLY here, after fitting, to define separate outcomes."""
    if (not np.isfinite([truth_vproj_km_s,truth_rt_pixel,detection_threshold,
                         velocity_tolerance_km_s,curve_rms_tolerance_km_s]).all()
            or truth_rt_pixel<=0 or min(detection_threshold,velocity_tolerance_km_s,curve_rms_tolerance_km_s)<0):
        raise ValueError('Invalid scoring contract')
    radii=np.asarray(result['curve_radii_pixel'])
    truth=truth_vproj_km_s*2/np.pi*np.arctan(radii/truth_rt_pixel)
    rms=float(np.sqrt(np.mean((np.asarray(result['projected_curve_km_s'])-truth)**2)))
    numerical=result['status']=='ok'
    detected=numerical and result['delta_chi2_null']>detection_threshold
    velocity_ok=(numerical and not result['velocity_boundary'] and
                 abs(result['vproj_km_s']-truth_vproj_km_s)<=velocity_tolerance_km_s)
    shape_ok=(numerical and not result['velocity_boundary'] and not result['rt_boundary']
              and not result['rt_interval_touches_edge'] and rms<=curve_rms_tolerance_km_s)
    multi = detect_multimodal_profile(
        result['velocity_grid'], result['velocity_profile_chi2'],
        interval_delta=result.get('interval_delta', 3.841459)) if 'velocity_grid' in result else None
    return {'numerical_fit_ok':numerical,'detected_rotation':bool(detected),
        'multimodal': multi,
        'sign_aligned_velocity_error_km_s': float(sign_aligned_velocity_error(
            result['vproj_km_s'], truth_vproj_km_s)) if numerical and truth_vproj_km_s != 0 else None,
        'velocity_recovered':bool(velocity_ok),'curve_recovered':bool(shape_ok),
        'joint_velocity_success':bool(detected and velocity_ok and truth_vproj_km_s!=0),
        'joint_curve_success':bool(detected and shape_ok and truth_vproj_km_s!=0),
        'false_positive':bool(detected and truth_vproj_km_s==0),
        # A flat profile has an arbitrary argmin, not a measured velocity/curve.
        'velocity_error_km_s':float(result['vproj_km_s']-truth_vproj_km_s) if numerical else None,
        'curve_rms_error_km_s':rms if numerical else None,
        'velocity_interval_covers_truth':bool(numerical and result['vproj_interval_grid'][0]<=truth_vproj_km_s<=result['vproj_interval_grid'][1]),
        'rt_interval_covers_truth':bool(numerical and result['rt_interval_grid'][0]<=truth_rt_pixel<=result['rt_interval_grid'][1])}
