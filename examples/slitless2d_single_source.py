"""Generate two small, synthetic, noiseless research images; see README.

Usage from repository root (with CESS installed or PYTHONPATH=src):
    python examples/slitless2d_single_source.py /path/to/empty/output-directory
"""
import argparse
from pathlib import Path

from cess.slitless2d import (Spectrum, Response, LinearGeometry, IntrinsicGaussian,
                             GaussianOptics, render_gaussian, render_rotating_line,
                             write_fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="existing directory for FITS files")
    out = parser.parse_args().output
    if not out.is_dir():
        parser.error("output must be an existing directory")
    response = Response([7900., 8100.], [.7, .7], {"source": "synthetic constant response"})
    geometry = LinearGeometry(8000., 2., provenance={"status": "synthetic affine geometry"})
    optics = GaussianOptics(1., 1.)
    common = dict(source_xy=(20., 20.), shape=(41, 141), origin_xy=(-50, 0),
                  area_cm2=10000., total_time_s=600.)
    static, static_meta = render_gaussian(
        Spectrum([7900., 8000., 8100.], [1., 2., 1.], {"source": "synthetic fnu"}),
        response, IntrinsicGaussian(.8, 1.2), optics, geometry, **common)
    line, line_meta = render_rotating_line(
        response, optics, geometry, photon_rate_cm2_s=1e-3,
        lambda_systemic_A=8000., rd_pixel=2., rt_pixel=2., vmax_km_s=200.,
        inclination_deg=60., pa_deg=90., sigma_v_km_s=30., **common)
    write_fits(out / "static.fits", static, static_meta)
    write_fits(out / "rotating_line.fits", line, line_meta)
    print("Wrote synthetic static and rotating-line FITS in", out)


if __name__ == "__main__":
    main()
