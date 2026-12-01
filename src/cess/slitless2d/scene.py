"""Explicit detector-plane composition for one exposure.

This module does not derive a WCS, a spectral image, or a detector calibration.
Inputs are already pixel-integrated, noiseless expected electron counts for the
same exposure. Arrays use [y, x]; origins give global (x, y) integer pixel
centres. Flux outside the destination is discarded, never renormalized.
"""

from dataclasses import dataclass
import json
import numbers
import operator
import os
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Stamp:
    """A noiseless expected-electron image and its [0, 0] pixel centre."""

    image: np.ndarray
    origin_xy: tuple[int, int]


@dataclass(frozen=True)
class Scene:
    """Expected counts, measurement and independent-pixel variance in electrons.

    ``stamp_electrons`` and ``captured_electrons`` are per input stamp; these
    measure only supplied-image clipping, not flux already omitted upstream.
    """

    source_electrons: np.ndarray
    background_electrons: np.ndarray
    expected_electrons: np.ndarray
    observed_electrons: np.ndarray
    variance_electrons2: np.ndarray
    stamp_electrons: tuple[float, ...]
    captured_electrons: tuple[float, ...]
    origin_xy: tuple[int, int]
    read_noise_electrons: float


def _pair(value, name, *, positive=False):
    try:
        if len(value) != 2:
            raise ValueError
        if any(isinstance(v, (bool, np.bool_)) for v in value):
            raise ValueError
        result = tuple(operator.index(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must contain two integers') from None
    if positive and any(v <= 0 for v in result):
        raise ValueError(f'{name} must contain positive integers')
    return result


def _nonnegative_array(value, name):
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f'{name} must contain finite nonnegative values')
    return array


def compose_scene(stamps, shape_yx, *, origin_xy=(0, 0),
                  background_electrons=0.0, read_noise_electrons=0.0, rng):
    """Sum stamps and draw one detector exposure with Poisson and read noise.

    Parameters
    ----------
    stamps : iterable of Stamp
        Finite nonnegative 2-D electron expectations, including throughput and
        exposure. Every stamp must describe the same exposure and pixel grid.
    shape_yx : (ny, nx)
        Positive integer detector shape; origin_xy is its [0, 0] pixel centre.
    background_electrons : float or array of shape_yx
        Expected sky plus dark electrons per pixel for this exposure; it is
        added exactly once, is not subtracted, and is not per-source noise.
    read_noise_electrons : float
        One-read independent Gaussian RMS in electrons per pixel. For multiple
        reads or coadds, supply a separately justified effective RMS.
    rng : numpy.random.Generator
        Explicit caller-owned generator; caller records seed and environment.

    Returns
    -------
    Scene
        ``observed_electrons`` includes background and can be negative because
        of read noise. Variance is expectation + read_noise_electrons**2 in
        electron squared. Saturation, bias, correlated noise and detector
        defects are not modeled. No CSST instrument values are inferred.
    """
    ny, nx = _pair(shape_yx, 'shape_yx', positive=True)
    x0, y0 = _pair(origin_xy, 'origin_xy')
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be an explicit numpy.random.Generator')
    read = np.asarray(read_noise_electrons, dtype=float)
    if read.ndim != 0 or not np.isfinite(read) or read < 0:
        raise ValueError('read_noise_electrons must be a finite nonnegative scalar')
    background = _nonnegative_array(background_electrons, 'background_electrons')
    if background.ndim != 0 and background.shape != (ny, nx):
        raise ValueError('background_electrons must be scalar or match shape_yx')

    sources = np.zeros((ny, nx), dtype=float)
    totals, captured = [], []
    for stamp in stamps:
        if not isinstance(stamp, Stamp):
            raise TypeError('each input must be a Stamp')
        image = _nonnegative_array(stamp.image, 'stamp image')
        if image.ndim != 2 or not all(image.shape):
            raise ValueError('stamp image must be a nonempty 2-D array')
        sx, sy = _pair(stamp.origin_xy, 'stamp origin_xy')
        height, width = image.shape
        xa, xb = max(x0, sx), min(x0 + nx, sx + width)
        ya, yb = max(y0, sy), min(y0 + ny, sy + height)
        totals.append(float(image.sum()))
        if xa < xb and ya < yb:
            portion = image[ya - sy:yb - sy, xa - sx:xb - sx]
            sources[ya - y0:yb - y0, xa - x0:xb - x0] += portion
            captured.append(float(portion.sum()))
        else:
            captured.append(0.0)

    background = np.broadcast_to(background, (ny, nx)).copy()
    with np.errstate(over='ignore'):
        expected = sources + background
        variance = expected + np.square(read)
    if (not np.isfinite(sources).all() or not np.isfinite(expected).all() or
            not np.isfinite(variance).all() or not np.isfinite(totals).all()):
        raise ValueError('electron sums and variance must be finite')
    observed = rng.poisson(expected).astype(float)
    if read > 0:
        observed += rng.normal(0.0, float(read), size=(ny, nx))
    return Scene(sources, background, expected, observed, variance, tuple(totals),
                 tuple(captured), (x0, y0), float(read))


def write_scene_fits(path, scene, *, metadata):
    """Write a new FITS scene with explicit, caller-supplied provenance.

    ``metadata`` is a JSON-serializable dictionary containing positive
    ``exposure_seconds`` and nonempty ``source_provenance``,
    ``instrument_scenario`` and ``rng_provenance``. The latter must identify
    the random generator state or seed actually used, and its software context
    where reproducibility matters. The function records these assertions but
    cannot verify them. Observed, expected, source and background arrays are
    in electrons; variance is in electron squared. A file already at ``path``
    is never overwritten.
    """
    from astropy.io import fits

    if not isinstance(scene, Scene):
        raise TypeError('scene must be a Scene')
    if not isinstance(metadata, dict):
        raise TypeError('metadata must be a dictionary')
    exposure = metadata.get('exposure_seconds')
    if (isinstance(exposure, bool) or not isinstance(exposure, numbers.Real) or
            not np.isfinite(exposure) or exposure <= 0):
        raise ValueError('metadata exposure_seconds must be finite and positive')
    for key in ('source_provenance', 'instrument_scenario', 'rng_provenance'):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f'metadata {key} must be a nonempty string')
    record = dict(metadata)
    record.update(scene_origin_xy=scene.origin_xy,
                  read_noise_electrons=scene.read_noise_electrons,
                  noise_model='Poisson(source+background) + independent Gaussian read',
                  stamp_electrons=scene.stamp_electrons,
                  captured_electrons=scene.captured_electrons)
    encoded = json.dumps(record, sort_keys=True, allow_nan=False, ensure_ascii=True)
    header = fits.Header()
    header['BUNIT'] = ('electron', 'observed counts, including background')
    header['ORIGINX'] = (scene.origin_xy[0], 'global x pixel centre of [0,0]')
    header['ORIGINY'] = (scene.origin_xy[1], 'global y pixel centre of [0,0]')
    header['EXPTIME'] = (float(exposure), 'seconds')
    header['RDNOISE'] = (scene.read_noise_electrons, 'electron RMS per pixel')
    hdus = [fits.PrimaryHDU(scene.observed_electrons, header=header)]
    for name, image, unit in (
        ('EXPECTED', scene.expected_electrons, 'electron'),
        ('SOURCE', scene.source_electrons, 'electron'),
        ('BACKGROUND', scene.background_electrons, 'electron'),
        ('VARIANCE', scene.variance_electrons2, 'electron2'),
    ):
        hdu = fits.ImageHDU(image, name=name)
        hdu.header['BUNIT'] = unit
        hdus.append(hdu)
    column = fits.Column(name='JSON', format=f'{len(encoded)}A', array=[encoded])
    hdus.append(fits.BinTableHDU.from_columns([column], name='PROVENANCE'))
    # Exclusive creation also guards against the existence-check/write race.
    path = Path(path)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    with os.fdopen(descriptor, 'wb') as stream:
        fits.HDUList(hdus).writeto(stream)
