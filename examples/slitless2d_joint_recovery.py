"""Fit one public SCI with a validated joint library; never read injection truth.

Run from any directory with CESS importable. See the joint recovery guide.
The NPZ must contain science and variance arrays with shape (N, ny, nx).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cess.slitless2d.joint import JointLibrary, fit_joint_profiles, summarize_joint
from cess.slitless2d.models import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',required=True,type=Path)
    parser.add_argument('--observations',required=True,type=Path)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--rt-log-prior-sigma',type=float)
    parser.add_argument('--rt-prior-center-over-re',type=float,default=1.)
    parser.add_argument('--gas-log-re-prior-sigma',type=float,default=.30)
    parser.add_argument('--gas-pa-prior-sigma-deg',type=float,default=20.)
    parser.add_argument('--psf-log-x-prior-sigma',type=float,default=.20)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    library=JointLibrary.load(args.library)
    model=library.metadata['public']
    with np.load(args.observations,allow_pickle=False) as data:
        if data['science'].ndim!=3 or data['variance'].shape!=data['science'].shape:
            raise ValueError('Expected aligned (N, ny, nx) science and variance')
        if not 0<=args.index<len(data['science']):raise ValueError('Observation index out of range')
        science=data['science'][args.index];variance=data['variance'][args.index]
    priors=[np.inf,args.gas_log_re_prior_sigma,args.gas_pa_prior_sigma_deg,args.psf_log_x_prior_sigma]
    profile=fit_joint_profiles(science-model['background_e_per_pixel'],variance,library,prior_sigmas=priors)
    summary=summarize_joint(profile,model,rt_log_prior_sigma=args.rt_log_prior_sigma,
                            rt_prior_center_over_re=args.rt_prior_center_over_re)
    result={'summary':summary,'profile':profile,'observation_index':args.index,
            'library_sha256':sha256(args.library),'observations_sha256':sha256(args.observations),
            'truth_read':False,'detection_warning':'No rotation detection decision without a separately calibrated null threshold.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(args.output.resolve())


if __name__=='__main__':main()
