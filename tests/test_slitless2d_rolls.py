"""Sky PA, shared flux, per-read backgrounds and the repeated-roll limit."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import lsq_linear
from cess.slitless2d.joint import JointLibrary, JointObjective, SCALES, fit_joint_profiles
from cess.slitless2d.rolls import RollExposure, _RollStack, fit_roll_profiles, summarize_roll


def model(angle):
    y, x = np.mgrid[-3:4, -3:4]
    gas = np.exp(-(x*x + 2*y*y)/5)
    continuum = .3 + .012*x + .006*y*y
    phi = np.deg2rad(angle)
    basis = np.stack([gas, continuum, gas*(x*np.cos(phi)+y*np.sin(phi)), gas*(x*x-y*y), gas*x*y]).reshape(5,-1)
    powers = np.array([[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    coeff = np.zeros((3,5,5)); coeff[:,0,0]=4; coeff[:,1,2]=[1.,.7,.4]
    coeff[:,2,3]=.3; coeff[:,3,4]=.2; coeff[:,4,3]=.18
    cont = np.array([[0.,1.,0.,0.,0.],[0.,0.,0.,.01,0.]])
    shape={'re_pixel':2.,'n':1.,'axis_ratio':.5,'pa_deg':angle}
    public={'shape_yx':[7,7],'exposure_s':600.,'curve_radii_pixel':[1.,2.,3.,4.],
            'line':{'morphology':shape,'spectrum':{'norm':1.}},'continuum':{'morphology':shape}}
    meta={'public':public,'numerical_gate_passed':True,'validation':{'refined_source_reference':True}}
    return JointLibrary([.5,1.2,3.],basis,coeff,powers,cont,meta)


def exposure(lib, index, roll, time):
    rng = np.random.default_rng(215+index)
    line, cont = lib.evaluate([.4,.1,-.2,.15],1)
    image = ((1.7*line+2.3*cont)@lib.basis).reshape(7,7)*(time/600)
    return RollExposure(exposure_id=str(index),library=lib,roll_deg=roll,exposure_s=time,
                        science_e=image+65+3*index+rng.normal(0,.03,(7,7)),
                        variance_e2=rng.uniform(.1,.3,(7,7)),background_e=65,pixel_scale_arcsec=.074)


def test_independent_pixel_solver_shared_flux_and_single_prior():
    views=[exposure(model(0),0,0,300),exposure(model(90),1,-90,450)]
    stack=_RollStack(views); obj=JointObjective(stack.data,stack.variance,stack)
    x=np.array([.26,.1,-.07,.09]); val,grad,amps=obj.value(x,1)
    columns=[]; y=[]
    for j,v in enumerate(views):
        line,cont=v.library.evaluate(x,1); factor=v.exposure_s/600; sig=np.sqrt(v.variance_e2.ravel())
        columns.append(np.column_stack([factor*(line@v.library.basis),factor*(cont@v.library.basis),
                         np.full(sig.shape,int(j==0)),np.full(sig.shape,int(j==1))])/sig[:,None])
        y.extend((v.science_e.ravel()-v.background_e)/sig)
    oracle=lsq_linear(np.vstack(columns),np.asarray(y),bounds=([0,0,-np.inf,-np.inf],np.inf),tol=1e-12)
    offsets=stack.backgrounds({'x':x,'amplitudes':amps},1)
    np.testing.assert_allclose([*amps[:2],*offsets],oracle.x,atol=1e-9)
    np.testing.assert_allclose(val,2*oracle.cost + np.sum((x*SCALES/obj.sigma)**2),atol=1e-9)
    for i,h in enumerate(np.eye(4)*1e-6):
        np.testing.assert_allclose(grad[i],(obj.value(x+h,1)[0]-obj.value(x-h,1)[0])/2e-6,atol=2e-6)


def test_repeat_visits_reduce_to_equal_variance_mean_profile():
    lib=model(0); a=exposure(lib,0,0,600); b=exposure(lib,1,0,600)
    b=replace(b,variance_e2=a.variance_e2)
    joint=fit_roll_profiles([a,b]); ref=fit_joint_profiles((a.science_e+b.science_e)/2-65,a.variance_e2/2,lib)
    col=lambda p: np.array([row['objective']-p['null_objective'] for row in p['profiles']])
    np.testing.assert_allclose(col(joint),col(ref),atol=2e-6)
    summary=summarize_roll(joint); assert summary['status']=='ok' and set(summary['background_offsets_e'])=={'0','1'}


def test_incompatible_roll_sign_or_duplicate_read_is_rejected():
    a=exposure(model(0),0,0,300); b=exposure(model(90),1,90,300)
    with pytest.raises(ValueError,match='directed sky PA'): fit_roll_profiles([a,b])
    with pytest.raises(ValueError,match='separately identified'): fit_roll_profiles([a,a])
    with pytest.raises(ValueError,match='spatial scale'): fit_roll_profiles([a,replace(b,roll_deg=-90,pixel_scale_arcsec=.1)])
