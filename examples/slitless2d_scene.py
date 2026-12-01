"""Compose two synthetic sources into a small, uncalibrated detector scene.

From the CESS repository, set PYTHONPATH to src and pass a new FITS path.
All numerical inputs are toy values, not CSST calibration.
"""
import argparse
import numpy as np

from cess.slitless2d import (GaussianOptics, IntrinsicGaussian, LinearGeometry,
                             Response, Spectrum, render_gaussian)
from cess.slitless2d.scene import Stamp, compose_scene, write_scene_fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', help='new output FITS path')
    args = parser.parse_args()
    response = Response([7900., 8100.], [0.3, 0.3], {'status': 'toy'})
    geometry = LinearGeometry(8000., 20., dx_range=(-100., 100.))
    budgets, stamps = [], []
    for center, flux in [((10., 10.), 1.), ((-2., 14.), 0.5)]:
        image, budget = render_gaussian(
            Spectrum([7900., 8100.], [flux, flux], {'source': 'synthetic'}),
            response, IntrinsicGaussian(1., 1.), GaussianOptics(0.8, 0.8),
            geometry, source_xy=center, shape=(29, 31), origin_xy=(-10, 0),
            area_cm2=1000., total_time_s=100.)
        budgets.append(budget)
        stamps.append(Stamp(image, tuple(budget['origin_xy'])))
    scene = compose_scene(stamps, (25, 25), background_electrons=2.,
                          read_noise_electrons=1., rng=np.random.default_rng(42))
    write_scene_fits(args.output, scene, metadata={
        'exposure_seconds': 100., 'source_provenance': 'two synthetic spectra',
        'instrument_scenario': 'toy Gaussian PSF and affine dispersion',
        'rng_provenance': 'numpy default_rng seed 42', 'render_budgets': budgets,
    })
    print(f'Wrote synthetic single-exposure scene to {args.output}')


if __name__ == '__main__':
    main()
