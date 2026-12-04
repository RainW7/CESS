"""Joint fitter contracts: independent solver/gradient and nested-null invariants."""
import numpy as np
import pytest
from scipy.optimize import lsq_linear
from cess.slitless2d.joint import JointLibrary,JointObjective,SCALES,summarize_joint


def small_library():
    # An image basis independent of the implementation, with positive line and
    # continuum and distinct shape/velocity directions.
    ny,nx=9,11;y,x=np.mgrid[-4:5,-5:6]
    images=np.array([np.exp(-((x/2)**2+(y/1.5)**2)/2),np.ones_like(x)*.1,
                    x*np.exp(-(x*x+y*y)/7)*.02,y*np.exp(-(x*x+y*y)/7)*.02,
                    (x*x-2)*np.exp(-(x*x+y*y)/7)*.01])
    basis=images.reshape(5,-1)
    powers=np.array([[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[2,0,0,0]])
    coef=np.zeros((3,6,5));coef[:,0,0]=10;coef[:,1,2]=[3,2,1];coef[:,2,4]=2;coef[:,3,3]=2;coef[:,4,4]=1;coef[:,5,2]=.2
    cont=np.array([[0,1,0,0,0],[0,0,0,0,.02]])
    return JointLibrary([1,2,4],basis,coef,powers,cont,{'numerical_gate_passed':True,'public':{'shape_yx':[ny,nx]}})


def test_shared_null_at_every_rt():
    lib=small_library();x=[0,.22,-.31,.18]
    l0,_=lib.evaluate(x,0)
    for i in (1,2):np.testing.assert_allclose(lib.evaluate(x,i)[0],l0,rtol=0,atol=1e-14)


def test_interpolant_derivatives():
    lib=small_library();x=np.array([.23,.14,-.28,.19]);l,c,jl,jc=lib.evaluate(x,1,derivative=True)
    for j in range(4):
        h=np.eye(4)[j]*1e-6;lp,cp=lib.evaluate(x+h,1);lm,cm=lib.evaluate(x-h,1)
        np.testing.assert_allclose(jl[j],(lp-lm)/2e-6,atol=1e-9)
        np.testing.assert_allclose(jc[j],(cp-cm)/2e-6,atol=1e-9)


def test_profile_matches_independent_bounded_linear_solver_and_gradient():
    lib=small_library();rng=np.random.default_rng(13);shape=(9,11)
    data=rng.normal(0,.3,shape)+2*(lib.evaluate([.4,.2,.1,-.2],1)[0]@lib.basis).reshape(shape)+5
    var=rng.uniform(.7,1.4,shape);obj=JointObjective(data,var,lib)
    x=np.array([-.2,.1,-.1,.25]);value,grad,amps=obj.value(x,1)
    l,c=lib.evaluate(x,1);design=np.stack([l@lib.basis,c@lib.basis,np.ones(data.size)],axis=-1)
    oracle=lsq_linear(design/np.sqrt(var.ravel())[:,None],data.ravel()/np.sqrt(var.ravel()),bounds=([0,0,-np.inf],[np.inf]*3),tol=1e-13)
    np.testing.assert_allclose(amps[:3],oracle.x,atol=1e-8)
    penalty=np.sum((x*SCALES/obj.sigma)**2)
    np.testing.assert_allclose(value,2*oracle.cost+penalty,atol=1e-9)
    for j in range(4):
        h=np.eye(4)[j]*1e-5
        np.testing.assert_allclose(grad[j],(obj.value(x+h,1)[0]-obj.value(x-h,1)[0])/2e-5,rtol=1e-5,atol=1e-5)


def test_reject_unvalidated_or_outside_domain():
    lib=small_library()
    with pytest.raises(ValueError,match='extrapolation'):lib.evaluate([1.1,0,0,0],0)
    lib.metadata['numerical_gate_passed']=False
    with pytest.raises(ValueError,match='gate'):JointObjective(np.zeros((9,11)),np.ones((9,11)),lib)


def test_prior_is_not_claimed_to_measure_rt_and_null_has_same_penalty():
    public={'line':{'morphology':{'re_pixel':2}},'curve_radii_pixel':[1,2,3,4]}
    rows=[{'objective':100.,'x':[.3,0,0,0],'success':True,'amplitudes':[1,1,0,100.]} for _ in range(3)]
    p={'profiles':rows,'rt_grid_pixel':[.5,2,7],'null_objective':110.,'null_success':True,'fit_seconds':1.}
    a=summarize_joint(p,public);b=summarize_joint(p,public,rt_log_prior_sigma=.7)
    assert a['rt_interval_spans_domain'] and b['rt_prior_sigma']==.7
    assert b['delta_chi2_null']==pytest.approx(10.)
    assert 'not posterior' in b['interval_kind']


def test_narrow_line_matches_source_plane_reference_and_flux():
    from cess.slitless2d.joint import NarrowLine
    public={'line':{'morphology':{'re_pixel':2.,'n':1.,'axis_ratio':.5,'pa_deg':30.},
        'spectrum':{'type':'line','wavelength_A':8000.,'flux_erg_cm2_s':1e-14},
        'rotation':{'vmax_km_s':0.,'rt_pixel':1.,'inclination_deg':60.,'systemic_velocity_km_s':80.},'sigma_v_km_s':30.},
        'instrument':{'type':'explicit','psf':{'sigma_x_ref_pixel':1.7,'sigma_y_ref_pixel':1.},
        'orders':[{'order':1,'response':{'wave_A':[7000,9000],'efficiency':[.5,.5]},
                   'geometry':{'lambda0_A':8000.,'dlambda_dp':10.}}]},
        'source_xy':[0.,0.],'origin_xy':[-20,-20],'shape_yx':[41,41],
        'area_cm2':30000.,'exposure_s':600.,'fit_sampling':{}}
    renderer=NarrowLine(public)
    for theta in ([0,0,0,0],[200,np.log(1.3),15,np.log(1.15)],[-300,0,-20,-.2]):
        approximate=renderer.image(theta,1.2)
        exact=renderer.reference(theta,1.2,refine=True)
        assert np.linalg.norm(approximate-exact)/np.sqrt(232)<.002
        assert approximate.sum()==pytest.approx(exact.sum(),rel=2e-6)


def test_failed_optimizer_is_recovered_without_changing_profile(monkeypatch):
    import cess.slitless2d.joint as module
    lib=small_library();shape=(9,11);x=np.array([.4,.1,.05,.1]);l,c=lib.evaluate(x,1)
    data=(2*l@lib.basis+3*c@lib.basis).reshape(shape)+.4
    data+=np.random.default_rng(119).normal(0,.03,shape)
    variance=np.ones(shape)*.04
    original=module.fit_joint_profiles(data,variance,lib)
    real_minimize=module.minimize;used=[]
    def fail_primary(*args,**kwargs):
        result=real_minimize(*args,**kwargs)
        if kwargs['method']=='L-BFGS-B':
            result.success=False;result.message='Injected line-search failure after primary solve'
        else:used.append(kwargs['method'])
        return result
    monkeypatch.setattr(module,'minimize',fail_primary)
    recovered=module.fit_joint_profiles(data,variance,lib)
    assert used and recovered['null_success']
    assert all(row['success'] for row in recovered['profiles'])
    np.testing.assert_allclose([x['objective'] for x in recovered['profiles']],
                               [x['objective'] for x in original['profiles']],atol=1e-6)
