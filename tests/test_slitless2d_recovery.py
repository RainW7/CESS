import numpy as np
import pytest
from scipy.optimize import lsq_linear

from cess.slitless2d.recovery import TemplateGrid, fit_profile, score_recovery, wilson_interval


def small_grid():
    y,x=np.indices((5,7))
    velocity=np.repeat([-100.,0.,100.],3)
    radius=np.tile([1.,2.,4.],3)
    images=np.array([np.exp(-((x-3-v/100*y/6)**2+(y-2)**2)/(1+r/4)) for v,r in zip(velocity,radius)])
    return TemplateGrid(velocity,radius,images,np.exp(-((x-2)**2+(y-1)**2)/8),{})


def test_profile_matches_independent_constrained_solver_every_grid_point():
    grid=small_grid()
    rng=np.random.default_rng(98)
    data=3*grid.line_images[7]+2*grid.continuum_image-.5+rng.normal(0,.07,(5,7))
    variance=np.linspace(.04,.1,35).reshape(5,7)
    result=fit_profile(data,variance,grid,curve_radii_pixel=[.5,1,2,4])
    expected=[]
    for line in grid.line_images:
        a=np.stack([line.ravel(),grid.continuum_image.ravel(),np.ones(35)],axis=1)/np.sqrt(variance.ravel())[:,None]
        b=data.ravel()/np.sqrt(variance.ravel())
        fit=lsq_linear(a,b,bounds=([0,0,-np.inf],[np.inf,np.inf,np.inf]),tol=1e-12)
        expected.append(float(np.sum((a@fit.x-b)**2)))
    np.testing.assert_allclose(result['chi2_grid'],expected,atol=1e-10)
    assert result['best_index']==7
    score=score_recovery(result,truth_vproj_km_s=100,truth_rt_pixel=2,detection_threshold=9)
    assert result['velocity_boundary']
    assert not score['velocity_recovered']  # exact truth on search edge still fails the recovery contract


def test_flat_likelihood_not_arbitrary_boundary_or_rotation_detection():
    grid=small_grid()
    grid=TemplateGrid(grid.vproj_km_s,grid.rt_pixel,np.zeros_like(grid.line_images),grid.continuum_image,{})
    result=fit_profile(np.ones((5,7)),np.ones((5,7)),grid)
    assert result['velocity_profile_flat'] and result['rt_profile_flat']
    assert result['rt_interval_spans_domain']
    assert not result['velocity_boundary'] and not result['rt_boundary']
    score=score_recovery(result,truth_vproj_km_s=0,truth_rt_pixel=2,detection_threshold=0)
    assert not score['detected_rotation']
    assert score['velocity_error_km_s'] is None and score['curve_rms_error_km_s'] is None
    assert not score['velocity_interval_covers_truth']


def test_zero_success_does_not_mean_zero_probability():
    low,high=wilson_interval(0,100)
    assert low==0 and .036<high<.038
    assert wilson_interval(0,0) is None
    with pytest.raises(ValueError):wilson_interval(2,1)


def test_invalid_pixels_are_not_silently_dropped():
    grid=small_grid()
    data=np.zeros((5,7));data[0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):
        fit_profile(data,np.ones((5,7)),grid)
    mask=np.zeros((5,7),bool);mask[0,0]=True
    assert fit_profile(data,np.ones((5,7)),grid,mask=mask)['pixels_used']==34
