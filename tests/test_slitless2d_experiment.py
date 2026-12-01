import json

from cess.slitless2d.experiment import generate_experiment,recover_experiment,score_experiment


def test_three_stages_recover_with_truth_directory_absent(tmp_path):
    config={'schema':'cess.slitless2d.experiment.v1',
        'instrument':{'type':'explicit','psf':{'sigma_x_ref_pixel':1,'sigma_y_ref_pixel':1},
            'orders':[{'order':1,'response':{'wave_A':[7800,8000],'efficiency':[.3,.3]},
                       'geometry':{'lambda0_A':7900,'dlambda_dp':10}}]},
        'settings':{'pixel_scale_arcsec':.074,'area_cm2':100,'exposure_s':10,
            'background_e_per_pixel':10,'read_noise_e':2,'source_xy':[0,0],'rest_ew_A':100,
            'vproj_grid_km_s':[-300,0,300],'rt_grid_over_re':[.3,.6,2.],
            'fit_sampling':{'radial_order':24,'azimuthal_order':48,'cutoff_re':6},
            'truth_sampling':{'radial_order':32,'azimuthal_order':64,'cutoff_re':6},
            'gate_weighted_l2_max':.1,'trials':2,'calibration_trials':3,'validation_null_trials':2,
            'false_positive_alpha':.25,'seed':84},
        'cases':[{'ab_mag':21,'redshift':.2,'re_arcsec':.074,'pa_deg':30,'vmax_km_s':200}]}
    path=tmp_path/'experiment.json';path.write_text(json.dumps(config))
    generated=tmp_path/'generated'
    result=generate_experiment(path,generated)
    assert result['generated']==1
    # A fresh recovery call has no access through the documented truth location.
    (generated/'private').rename(tmp_path/'withheld_truth')
    result=recover_experiment(generated/'public',tmp_path/'recovered')
    assert not result['truth_read']
    result=score_experiment(tmp_path/'withheld_truth/truth.json',tmp_path/'recovered',tmp_path/'scores')
    assert result['scored']==1
    summary=json.loads((tmp_path/'scores/summary.json').read_text())['cases'][0]
    assert summary['generated_target_trials']==2
    assert summary['calibration_trials']==3
    assert summary['validation_false_positive']['denominator']==2
