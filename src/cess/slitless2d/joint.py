"""Conditional joint kinematic/shape inference, separate from the v1 fitter.

Only public images and public prior centres enter inference. Libraries are
validated numerical surrogates, not instrument calibrations. The likelihood
uses a fixed observed-data diagonal variance and profiles nonnegative line and
continuum amplitudes plus an additive background. Gaussian penalties are
explicit external assumptions, not measured morphology or a posterior.
"""
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dctn
from scipy.linalg import svd
from scipy.optimize import minimize
from scipy.special import ndtr

from .configuration import component_from_dict, order_factory_from_dict
from .source import Sampling, EmissionLine, spatial_samples, render_component, C_KMS, HC_ERG_A

PARAMETERS = ('vproj_km_s', 'log_gas_re_ratio', 'gas_pa_offset_deg', 'log_psf_x_ratio')
# Prior centres and widths are common across cases; they never read injections.
SCALES = np.array([400., np.log(1.5), 30., np.log(1.5)])
PRIOR_SIGMAS = np.array([np.inf, .30, 20., .20])


class NarrowLine:
    """Fast polar-quadrature line renderer for an affine, near-horizontal trace.

    Marginalizes Gaussian intrinsic width into diagonal optical variances.
    The small resulting xy covariance and response variation within the width
    are approximated; comparison to render_component is REQUIRED before use.
    Constant optical width, |trace slope| <=0.005, sigma_v <=50 km/s only.
    Images are electrons for the public component's flux, before noise.
    """
    def __init__(self, public, *, radial_order=48, azimuthal_order=128):
        self.public = public
        self.line = component_from_dict(public['line'])
        if (not isinstance(self.line.spectrum,EmissionLine) or self.line.rotation is None
                or self.line.rotation.inclination_deg<=0):
            raise ValueError('An emission line with explicit positive inclination is required')
        self.order = order_factory_from_dict(public['instrument'], base=Path('.'))(tuple(public['source_xy']))[0]
        o = self.order
        if (o.optics.wavelength_power != 0 or abs(o.geometry.slope) > .005 or
                self.line.sigma_v_km_s > 50):
            raise ValueError('Narrow-line approximation outside its supported domain')
        sampling = Sampling(radial_order=radial_order, azimuthal_order=azimuthal_order)
        # Dimensionless elliptical coordinates: only Re and PA vary below.
        base = replace(self.line.morphology, re_pixel=1., pa_deg=0.)
        dx, dy, w, r, cp, _ = spatial_samples(base, sampling)
        self.u, self.v, self.w, self.r, self.cp = dx, dy, w, r, cp
        self.xx = np.arange(public['shape_yx'][1],dtype=np.float32)
        self.yy = np.arange(public['shape_yx'][0],dtype=np.float32)
        self.factor = (self.line.spectrum.flux_erg_cm2_s*self.line.spectrum.wavelength_A/HC_ERG_A
                       *public['area_cm2']*public['exposure_s'])

    def image(self, theta, rt_pixel):
        """theta is physical (projected Vmax, ln(Re/Re0), deltaPA deg, ln(sx/sx0))."""
        theta = np.asarray(theta, float)
        if theta.shape != (4,) or not np.isfinite(theta).all() or not np.isfinite(rt_pixel) or rt_pixel <= 0:
            raise ValueError('Finite four-parameter vector and positive Rt required')
        vel, lr, pa, lp = theta
        re = self.line.morphology.re_pixel*np.exp(lr)
        phi = np.deg2rad(self.line.morphology.pa_deg+pa)
        dx = re*(self.u*np.cos(phi)-self.v*np.sin(phi))
        dy = re*(self.u*np.sin(phi)+self.v*np.cos(phi))
        vlos = (vel*2/np.pi*np.arctan(self.r*re/rt_pixel)*self.cp
                +self.line.rotation.systemic_velocity_km_s)
        wave = self.line.spectrum.wavelength_A*(1+vlos/C_KMS)
        o = self.order
        tx, ty, valid = o.geometry.offsets(wave)
        inside = (wave >= o.response.wave_A[0]) & (wave <= o.response.wave_A[-1]) & valid
        if not inside.all():
            raise ValueError('Narrow-line domain intersects response or trace edge')
        d = wave*self.line.sigma_v_km_s/C_KMS/o.geometry.dlambda_dp/np.sqrt(1+o.geometry.slope**2)
        sx = np.sqrt((o.optics.sigma_x_ref_pixel*np.exp(lp))**2+d*d)
        sy = np.sqrt(o.optics.sigma_y_ref_pixel**2+(d*o.geometry.slope)**2)
        # Subtract the large detector anchor BEFORE float32 conversion.
        # This keeps local pixel precision while speeding the dense products;
        # the mandatory reference gate includes this numerical approximation.
        cx = np.asarray((self.public['source_xy'][0]-self.public['origin_xy'][0])+dx+tx,np.float32)
        cy = np.asarray((self.public['source_xy'][1]-self.public['origin_xy'][1])+dy+ty,np.float32)
        sx=sx.astype(np.float32);sy=sy.astype(np.float32)
        px = ndtr((self.xx[None,:]+.5-cx[:,None])/sx[:,None])-ndtr((self.xx[None,:]-.5-cx[:,None])/sx[:,None])
        py = ndtr((self.yy[None,:]+.5-cy[:,None])/sy[:,None])-ndtr((self.yy[None,:]-.5-cy[:,None])/sy[:,None])
        a = (self.w*self.factor*np.interp(wave,o.response.wave_A,o.response.efficiency)).astype(np.float32)
        # Accumulate in float64: float32 BLAS loses several ppm of integrated
        # flux when summing thousands of positive source quadrature packets.
        return py.astype(float).T@(a.astype(float)[:,None]*px.astype(float))

    def reference(self, theta, rt_pixel, *, continuum=False, refine=False):
        """Original source-plane renderer for validation or continuum libraries."""
        v, lr, pa, lp = np.asarray(theta,float)
        o = replace(self.order,optics=replace(self.order.optics,
                    sigma_x_ref_pixel=self.order.optics.sigma_x_ref_pixel*np.exp(lp)))
        if continuum:
            c = component_from_dict(self.public['continuum'])
        else:
            c = replace(self.line,
                morphology=replace(self.line.morphology,re_pixel=self.line.morphology.re_pixel*np.exp(lr),
                                   pa_deg=self.line.morphology.pa_deg+pa),
                rotation=replace(self.line.rotation,rt_pixel=rt_pixel,
                                 vmax_km_s=v/np.sin(np.deg2rad(self.line.rotation.inclination_deg))))
        sampling=Sampling(**self.public['fit_sampling'])
        if refine:
            sampling=replace(sampling,radial_order=max(96,sampling.radial_order),
                azimuthal_order=max(256,sampling.azimuthal_order),line_order=max(11,sampling.line_order))
        return render_component(c,o.response,o.optics,o.geometry,
            source_xy=self.public['source_xy'],shape=self.public['shape_yx'],origin_xy=self.public['origin_xy'],
            area_cm2=self.public['area_cm2'],total_time_s=self.public['exposure_s'],
            sampling=sampling)[0]


def _cheb_coeff(values, axes):
    result = dctn(values,type=2,axes=axes)
    for axis in axes:
        result /= values.shape[axis]
        sl = [slice(None)]*result.ndim; sl[axis]=0
        result[tuple(sl)] *= .5
    return result


def build_library(public, *, nodes=(7,7,9,7), basis_size=128, seed=119031,
                  radial_order=48, azimuthal_order=128):
    """Build from public priors only. Caller MUST validate before fitting SCI.

    Tensor Chebyshev interpolation in Vmax, ln Re, PA and ln PSF, at each of
    the original independent Rt grid values. Deterministic low-rank compression
    uses a random range finder; errors are measured outside training nodes.
    """
    start = time.perf_counter()
    if (len(nodes)!=4 or any(isinstance(n,bool) or not isinstance(n,int) or n<3 for n in nodes)
            or not isinstance(basis_size,int) or basis_size<4):
        raise ValueError('Four integer node counts >=3 and basis_size >=4 required')
    renderer = NarrowLine(public,radial_order=radial_order,azimuthal_order=azimuthal_order)
    rt = np.asarray(public['rt_grid_pixel'],float)
    if rt.ndim!=1 or len(rt)<2 or not np.isfinite(rt).all() or rt[0]<=0 or np.any(np.diff(rt)<=0):
        raise ValueError('Increasing finite positive Rt grid required')
    grids = [np.cos(np.pi*(np.arange(n)+.5)/n) for n in nodes]
    coords = np.stack(np.meshgrid(*grids,indexing='ij'),axis=-1).reshape(-1,4)
    images = np.empty((len(rt),len(coords),np.prod(public['shape_yx'])),np.float32)
    for j,r in enumerate(rt):
        for k,x in enumerate(coords):
            images[j,k] = renderer.image(x*SCALES,r).ravel()
    continuum = np.array([renderer.reference([0,0,0,x*SCALES[3]],rt[0],continuum=True).ravel()
                          for x in grids[3]])
    a = images.reshape(-1,images.shape[-1])
    # Build the image-space basis from representative rows, plus continuum.
    rng = np.random.default_rng(seed)
    sample = a[rng.choice(len(a),min(800,len(a)),replace=False)].astype(float)
    sample = np.concatenate([sample,continuum*(np.linalg.norm(sample,axis=1).mean()/max(np.linalg.norm(continuum,axis=1).mean(),1e-30))])
    _,s,b = svd(sample,full_matrices=False,check_finite=False)
    basis = b[:min(basis_size,len(b))].copy()
    projection = a@basis.T
    compression_error = float(np.max(np.linalg.norm(a-projection@basis,axis=1)))
    values = projection.reshape((len(rt),*nodes,len(basis)))
    coefs = _cheb_coeff(values,(1,2,3,4))
    # V=0 is physically independent of Rt. Enforce that invariant in the
    # interpolant instead of letting independent interpolation errors bias
    # the nested null comparison.
    at_zero = sum(coefs[:,j]*((-1.)**(j//2)) for j in range(0,nodes[0],2))
    coefs[:,0] = at_zero[len(rt)//2][None]
    ccoefs = _cheb_coeff(continuum@basis.T,(0,))
    # Sparse polynomial: discard only terms with a small rigorous L2 tail bound.
    powers = np.stack(np.meshgrid(*(np.arange(n) for n in nodes),indexing='ij'),axis=-1).reshape(-1,4)
    coefficients = coefs.reshape(len(rt),-1,len(basis))
    strength = np.linalg.norm(coefficients,axis=2).max(axis=0)
    strength *= np.where((powers[:,0]>0)&(powers[:,0]%2==0),2.,1.)
    order = np.argsort(strength)
    remove = order[np.cumsum(strength[order]) <= .002]
    keep = np.ones(len(powers),bool); keep[remove]=False
    meta = {'schema':'cess.slitless2d.joint-library.v1','polynomial_basis':'shifted-even-velocity-Chebyshev',
        'public':public,'nodes':list(nodes),
        'basis_size':len(basis),'seed':seed,'radial_order':radial_order,'azimuthal_order':azimuthal_order,
        'scales':SCALES.tolist(),'parameters':list(PARAMETERS),'prior_sigmas':[None,.30,20.,.20],
        'compression_max_l2_e':compression_error,'polynomial_pruned_l2_bound_e':float(strength[~keep].sum()),
        'terms':int(keep.sum()),'build_seconds':time.perf_counter()-start,
        'numerical_gate_passed':False,'physical_scope':'conditional narrow-line approximation; validation required'}
    return JointLibrary(rt,basis,coefficients[:,keep],powers[keep],ccoefs,meta)


class JointLibrary:
    def __init__(self, rt, basis, coefficients, powers, continuum_coefficients, metadata):
        self.rt=np.asarray(rt,float);self.basis=np.asarray(basis,float)
        self.coefficients=np.asarray(coefficients,float);self.powers=np.asarray(powers,int)
        self.continuum_coefficients=np.asarray(continuum_coefficients,float);self.metadata=metadata
        self.degree=np.max(self.powers,axis=0)

    def save(self,path):
        np.savez_compressed(path,rt=self.rt,basis=self.basis,coefficients=self.coefficients,
            powers=self.powers,continuum_coefficients=self.continuum_coefficients,metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            metadata=json.loads(str(d['metadata']))
            if (metadata.get('schema')!='cess.slitless2d.joint-library.v1' or
                    metadata.get('polynomial_basis')!='shifted-even-velocity-Chebyshev' or
                    metadata.get('scales')!=SCALES.tolist()):
                raise ValueError('Incompatible joint-library polynomial contract')
            return cls(d['rt'],d['basis'],d['coefficients'],d['powers'],d['continuum_coefficients'],metadata)

    def evaluate(self,x,rt_index,*,derivative=False):
        """Image-basis coordinates and derivatives w.r.t. normalized parameters."""
        x=np.asarray(x,float)
        if x.shape!=(4,) or not np.isfinite(x).all() or np.any(abs(x)>1+1e-10):
            raise ValueError('No extrapolation outside the library domain')
        tabs=[];dtabs=[]
        for j,n in enumerate(self.degree):
            t=np.empty(n+1);dt=np.zeros(n+1);t[0]=1
            if n:t[1]=x[j];dt[1]=1
            for k in range(2,n+1):
                t[k]=2*x[j]*t[k-1]-t[k-2]
                dt[k]=2*t[k-1]+2*x[j]*dt[k-1]-dt[k-2]
            if j==0:
                # Shift nonconstant even T_k by T_k(0); c0 is the common null.
                for k in range(2,n+1,2):t[k]-=(-1.)**(k//2)
            tabs.append(t[self.powers[:,j]]);dtabs.append(dt[self.powers[:,j]])
        product=np.prod(tabs,axis=0)
        line=product@self.coefficients[rt_index]
        ct=np.polynomial.chebyshev.chebvander(x[3],len(self.continuum_coefficients)-1).ravel()
        continuum=ct@self.continuum_coefficients
        if not derivative:return line,continuum
        jac=[]
        for j in range(4):
            factors=[dtabs[k] if k==j else tabs[k] for k in range(4)]
            jac.append(np.prod(factors,axis=0)@self.coefficients[rt_index])
        cd=np.polynomial.chebyshev.chebval(x[3],np.polynomial.chebyshev.chebder(self.continuum_coefficients,axis=0))
        cjac=np.zeros((4,len(line)));cjac[3]=cd
        return line,continuum,np.array(jac),cjac

    def validate(self, *, count=48, seed=104729, amplitude_max=3., weighted_l2_limit=.1):
        """Independent public parameter draws; no SCI or injection truth is read."""
        p=self.metadata['public'];r=NarrowLine(p,radial_order=self.metadata['radial_order'],azimuthal_order=self.metadata['azimuthal_order'])
        rng=np.random.default_rng(seed)
        xs=rng.uniform(-1,1,(count,4));xs=np.concatenate([np.zeros((1,4)),xs,
            np.array(np.meshgrid(*[[-1,1]]*4,indexing='ij')).reshape(4,-1).T])
        floor=p['background_e_per_pixel']+p['read_noise_e']**2
        rows=[]
        for i,x in enumerate(xs):
            j=i%len(self.rt); line,cont=self.evaluate(x,j)
            fast=r.image(x*SCALES,self.rt[j]).ravel()
            exact=r.reference(x*SCALES,self.rt[j],refine=True).ravel()
            delta=line@self.basis-exact
            rows.append({'x':x.tolist(),'rt_index':j,
                'emulator_fast_weighted_l2':float(np.linalg.norm(line@self.basis-fast)*amplitude_max/np.sqrt(floor)),
                'total_reference_weighted_l2':float(np.linalg.norm(delta)*amplitude_max/np.sqrt(floor))})
        cont_errors=[]
        for x in np.linspace(-1,1,11):
            _,c=self.evaluate([0,0,0,x],0)
            ref=r.reference([0,0,0,x*SCALES[3]],self.rt[0],continuum=True).ravel()
            cont_errors.append(float(np.linalg.norm(c@self.basis-ref)*7/np.sqrt(floor)))
        maximum=max([x['total_reference_weighted_l2'] for x in rows]+cont_errors)
        gate={'samples':rows,'continuum_errors':cont_errors,'amplitude_max':amplitude_max,
            'refined_source_reference':True,
            'continuum_amplitude_max':7.,'weighted_l2_limit':weighted_l2_limit,'max_weighted_l2':maximum,
            'passed':bool(maximum<=weighted_l2_limit),'scope':'random public-domain points plus all normalized corners; not exhaustive'}
        self.metadata['numerical_gate_passed']=gate['passed'];self.metadata['validation']=gate
        return gate


class JointObjective:
    """Fixed-data compressed weighted least squares with analytic profiled gradient."""
    def __init__(self,data,variance,library,*,prior_sigmas=PRIOR_SIGMAS):
        if not library.metadata.get('numerical_gate_passed'):
            raise ValueError('Library numerical gate has not passed')
        shape=tuple(library.metadata['public']['shape_yx'])
        data=np.asarray(data,float);variance=np.asarray(variance,float)
        if data.shape!=shape or variance.shape!=shape or not np.isfinite(data).all() or not np.isfinite(variance).all() or np.any(variance<=0):
            raise ValueError('Finite data and positive finite variance matching library shape required')
        self.lib=library;self.sigma=np.asarray(prior_sigmas,float)
        if self.sigma.shape!=(4,) or np.any(self.sigma<=0) or np.isnan(self.sigma).any():
            raise ValueError('Four positive prior widths required; infinity permits a flat prior')
        w=1/variance.ravel();y=data.ravel();b=library.basis
        self.ym=float(y@w/w.sum());self.bm=b@w/w.sum()
        bc=b-self.bm[:,None];yc=y-self.ym
        self.gram=(bc*w)@bc.T;self.h=bc@(w*yc);self.yy=float(yc@(w*yc))

    def value(self,x,ri):
        line,cont,jl,jc=self.lib.evaluate(x,ri,derivative=True)
        g=self.gram
        gl=g@line;gc=g@cont
        ll=float(line@gl);cc=float(cont@gc);lc=float(line@gc)
        ly=float(line@self.h);cy=float(cont@self.h)
        candidates=[(0.,0.),(max(ly/ll,0) if ll>0 else 0.,0.),(0.,max(cy/cc,0) if cc>0 else 0.)]
        det=ll*cc-lc*lc
        if det>max(ll*cc,1e-300)*1e-12:
            a=(ly*cc-cy*lc)/det;b=(cy*ll-ly*lc)/det
            if a>=0 and b>=0:candidates.append((a,b))
        vals=[self.yy+a*a*ll+b*b*cc+2*a*b*lc-2*a*ly-2*b*cy for a,b in candidates]
        k=int(np.argmin(vals));a,b=candidates[k]
        model=a*line+b*cont
        penalty=(SCALES/self.sigma)**2
        grad=2*(a*jl+b*jc)@(g@model-self.h)+2*x*penalty
        val=vals[k]+np.dot(x*x,penalty)
        return float(val),grad,(a,b,float(self.ym-model@self.bm),float(vals[k]))

    def optimize(self,ri,start,*,null=False,fallback=False):
        start=np.asarray(start,float).copy()
        free=np.arange(1,4) if null else np.arange(4)
        if null:start[0]=0
        def fun(z):
            x=start.copy();x[free]=z
            val,grad,_=self.value(x,ri)
            return val,grad[free]
        result=minimize(fun,start[free],jac=True,bounds=[(-1,1)]*len(free),method='L-BFGS-B',
                        options={'ftol':1e-10,'gtol':2e-4,'maxiter':100,'maxls':30})
        solver='L-BFGS-B'
        initial_failure=None
        if fallback and not result.success:
            # A line-search failure near a shallow minimum is not evidence of
            # convergence. Independently finish with a constrained SQP solver;
            # retain failure if it cannot certify an equally good solution.
            initial_failure=str(result.message)
            fallback=minimize(fun,result.x,jac=True,bounds=[(-1,1)]*len(free),method='SLSQP',
                              options={'ftol':1e-9,'maxiter':200})
            if fallback.success and fallback.fun<=result.fun+1e-5:
                result=fallback
                solver='SLSQP fallback'
        x=start.copy();x[free]=result.x
        val,grad,amps=self.value(x,ri)
        return {'x':x,'objective':val,'amplitudes':amps,'success':bool(result.success),
                'nfev':int(result.nfev),'message':str(result.message),'gradient':grad,
                'solver':solver,'initial_failure':initial_failure}


def fit_joint_profiles(data,variance,library,*,prior_sigmas=PRIOR_SIGMAS):
    """Profile nuisance parameters at each original Rt node, with shared null.

    Two signed starts at each Rt and a null start mitigate local minima.
    Outputs permit changing an explicit Rt prior WITHOUT refitting the SCI.
    No injection truth, expectation image or noiseless variance is accepted.
    """
    start=time.perf_counter();objective=JointObjective(data,variance,library,prior_sigmas=prior_sigmas)
    nulls=[objective.optimize(len(library.rt)//2,np.array([0.,0.,0.,0.]),null=True)]
    null=min(nulls,key=lambda a:a['objective'])
    if not null['success']:
        null=objective.optimize(len(library.rt)//2,null['x'],null=True,fallback=True)
        nulls=[null]
    rows=[]
    for ri in range(len(library.rt)):
        starts=[null['x'].copy(),null['x'].copy()]
        starts[0][0]=-.45;starts[1][0]=.45
        trials=[objective.optimize(ri,x) for x in starts]
        # Exact inclusion of the fitted null protects the nested test.
        nullvalue,_,amps=objective.value(null['x'],ri)
        trials.append(dict(x=null['x'].copy(),objective=nullvalue,amplitudes=amps,
                           success=null['success'],nfev=0,message='nested null candidate'))
        best=min(trials,key=lambda a:a['objective'])
        if not best['success']:
            # Repair only a failed selected solution. Already-converged profile
            # points are unchanged, making targeted failure replay reproducible.
            best=objective.optimize(ri,best['x'],fallback=True)
        rows.append({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in best.items() if k!='gradient'})
    return {'profiles':rows,'null_objective':float(min(r['objective'] for r in nulls)),
            'null_x':null['x'].tolist(),'null_success':null['success'],
            'rt_grid_pixel':library.rt.tolist(),'fit_seconds':time.perf_counter()-start,
            'method':'discrete Rt; continuous penalized nuisance profile; not a posterior',
            'prior_sigmas':[None if np.isinf(s) else float(s) for s in prior_sigmas]}


def summarize_joint(profile,public,*,rt_log_prior_sigma=None,rt_prior_center_over_re=1.):
    """Rt prior is added once to each profile point, equally to null/rotation.

    Returns original strict Rt-edge success inputs. Prior-conditioned intervals
    must never be labelled as data-only Rt measurements. The no-Rt-prior result
    is retained separately to expose prior-dominated apparent improvements.
    """
    rt=np.asarray(profile['rt_grid_pixel']);re=public['line']['morphology']['re_pixel']
    rows=profile['profiles'];raw=np.array([r['objective'] for r in rows])
    if rt_log_prior_sigma is None:penalty=np.zeros(len(rt))
    else:
        if not np.isfinite(rt_log_prior_sigma) or rt_log_prior_sigma<=0 or rt_prior_center_over_re<=0:
            raise ValueError('Positive finite log Rt prior width and centre required')
        penalty=(np.log(rt/(re*rt_prior_center_over_re))/rt_log_prior_sigma)**2
    val=raw+penalty;best=int(np.argmin(val));r=rows[best];x=np.asarray(r['x'])
    v=float(x[0]*SCALES[0]);rset=rt[val-val.min()<=3.841459]
    radii=np.asarray(public['curve_radii_pixel']);curve=v*2/np.pi*np.arctan(radii/rt[best])
    prior_null=profile['null_objective']+float(penalty.min())
    status='ok' if r['success'] and profile['null_success'] else 'fit_failed'
    if status=='ok' and r['amplitudes'][0]<=1e-10:status='flat_velocity'
    return {'status':status,
        'vproj_km_s':v,'rt_pixel':float(rt[best]),'gas_re_ratio':float(np.exp(x[1]*SCALES[1])),
        'gas_pa_offset_deg':float(x[2]*SCALES[2]),'psf_x_ratio':float(np.exp(x[3]*SCALES[3])),
        'line_amplitude':r['amplitudes'][0],'continuum_amplitude':r['amplitudes'][1],
        'background_offset_e':r['amplitudes'][2],'chi2_min':r['amplitudes'][3],
        'penalized_min':float(val.min()),'null_objective':float(prior_null),
        'delta_chi2_null':max(0.,float(prior_null-val.min())),
        'velocity_boundary':bool(abs(x[0])>1-1e-5),'rt_boundary':bool(best in (0,len(rt)-1)),
        'nuisance_boundary':bool(np.any(abs(x[1:])>1-1e-5)),
        'rt_interval_grid':[float(rset.min()),float(rset.max())],
        'rt_interval_touches_edge':bool(rset.min()==rt[0] or rset.max()==rt[-1]),
        'rt_interval_spans_domain':bool(rset.min()==rt[0] and rset.max()==rt[-1]),
        'vproj_interval_grid':[-400.,400.],
        'velocity_interval_note':'not computed; full allowed domain is a conservative placeholder, not a confidence interval',
        'curve_radii_pixel':radii.tolist(),'projected_curve_km_s':curve.tolist(),
        'rt_profile_objective':val.tolist(),'rt_prior_sigma':rt_log_prior_sigma,
        'rt_prior_center_over_re':rt_prior_center_over_re,
        'interval_kind':'penalized discrete profile diagnostic; not posterior or calibrated confidence',
        'fit_seconds':profile['fit_seconds']}
