"""Fit a set of NPZ exposures described by a JSON visit manifest."""
import argparse
import json
from pathlib import Path
import numpy as np
from cess.slitless2d.joint import JointLibrary
from cess.slitless2d.models import sha256
from cess.slitless2d.rolls import RollExposure, fit_roll_profiles, summarize_roll


def plane(array, index):
    if array.ndim == 2 and index == 0:
        return array
    if array.ndim == 3 and 0 <= index < len(array):
        return array[index]
    raise ValueError('Expected one 2D image or an in-range index in a 3D image stack')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--rt-log-prior-sigma',type=float)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    config = json.loads(args.manifest.read_text())
    views, identities, libraries = [], [], {}
    for entry in config['visits']:
        data_path = args.manifest.parent / entry['npz']
        lib_path = (args.manifest.parent / entry['library']).resolve()
        if lib_path not in libraries: libraries[lib_path] = JointLibrary.load(lib_path)
        with np.load(data_path,allow_pickle=False) as data:
            science = plane(data[entry['science_key']],args.index)
            bg = entry['background_e']
            if 'variance_key' in entry:
                variance = plane(data[entry['variance_key']],args.index)
            else:
                noise = float(entry['read_noise_e'])
                if not np.isfinite(noise) or noise<0: raise ValueError('Invalid read noise')
                variance = np.maximum(science-bg,0)+bg+noise**2
        views.append(RollExposure(exposure_id=entry['id'], library=libraries[lib_path], science_e=science,
            variance_e2=variance, background_e=bg, exposure_s=entry['exposure_s'],
            roll_deg=entry['roll_deg'], pixel_scale_arcsec=entry['pixel_scale_arcsec']))
        identities.append({'id':entry['id'],'library_sha256':sha256(lib_path),'npz_sha256':sha256(data_path)})
    profile = fit_roll_profiles(views)
    summary = summarize_roll(profile,rt_log_prior_sigma=args.rt_log_prior_sigma)
    result = {'profile':profile, 'summary':summary, 'index':args.index, 'inputs':identities,
              'manifest_sha256':sha256(args.manifest), 'detection':'requires separate matched-null calibration'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    encoded = json.dumps(result,indent=2,allow_nan=False)
    with args.output.open('x') as stream: stream.write(encoded+'\n')
    print(args.output.resolve())


if __name__ == '__main__': main()
