"""Fit independent slitless visits with one rotating sky model at known rolls.

Roll is the CCW angle of detector +x in the chosen sky frame. The directed
receding-axis PA on the sky equals the template PA on the detector plus roll.
Vmax, Rt, gas size, PA offset, fractional PSF-x correction and the two flux
normalizations are shared. Each visit has its own additive background offset.
"""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag

from .joint import JointLibrary, PRIOR_SIGMAS, fit_joint_profiles, summarize_joint


@dataclass(frozen=True, kw_only=True)
class RollExposure:
    """A separate read. SCI includes the known background, in electrons/pixel.

    Variance is in electrons squared per pixel and must come from the public
    data or an independent error model. Reference library images scale linearly
    with exposure time. All visits must share the same angular pixel scale.
    """
    exposure_id: str
    library: JointLibrary
    science_e: np.ndarray
    variance_e2: np.ndarray
    exposure_s: float
    background_e: float
    roll_deg: float
    pixel_scale_arcsec: float


def _signature(visit):
    public = visit.library.metadata['public']
    components = [deepcopy(public[name]) for name in ('line', 'continuum')]
    sky_angles = [obj['morphology'].pop('pa_deg') + visit.roll_deg for obj in components]
    return components, np.asarray(sky_angles)


def _validate_views(views):
    if len(views) < 2 or any(not v.exposure_id for v in views) or len({v.exposure_id for v in views}) != len(views):
        raise ValueError('Two or more separately identified exposures are required')
    first = views[0]
    source, sky_angles = _signature(first)
    for view in views:
        public = view.library.metadata['public']
        if not view.library.metadata.get('numerical_gate_passed') or not view.library.metadata.get('validation', {}).get('refined_source_reference'):
            raise ValueError('Each view requires a validated library with a refined source reference')
        scalars = [view.roll_deg, view.exposure_s, view.background_e, view.pixel_scale_arcsec, public['exposure_s']]
        if not np.isfinite(scalars).all() or min(view.exposure_s, view.pixel_scale_arcsec, public['exposure_s']) <= 0 or view.background_e < 0:
            raise ValueError('Invalid exposure, known background, pixel scale or roll')
        other, angles = _signature(view)
        # The rotation axis is directed. A silent PA wrap by 180 degrees would
        # flip the signed velocity in one exposure. Continuum light is axial.
        period = np.array([360., 180.])
        difference = (angles - sky_angles + period/2) % period - period/2
        if other != source or not np.allclose(difference, 0, atol=1e-8, rtol=0):
            raise ValueError('Templates must represent the same source and directed sky PA')
        if (view.pixel_scale_arcsec != first.pixel_scale_arcsec or
                not np.array_equal(view.library.rt, first.library.rt) or
                not np.array_equal(public['curve_radii_pixel'], first.library.metadata['public']['curve_radii_pixel'])):
            raise ValueError('Incompatible spatial scale, Rt grid or curve scoring radii')


class _RollStack:
    """Translate the exact multi-visit objective into the single profile solver.

    Subtract the weighted mean of each image and each of its model basis rows.
    This eliminates one free constant per visit exactly. Concatenation then
    gives the sum of independent pixel chi-squares with common line/continuum
    amplitudes. The existing solver adds the single physical prior once.
    """
    def __init__(self, views):
        self.libraries = [v.library for v in views]
        self.rt = views[0].library.rt
        blocks, data, variances = [], [], []
        self.data_means, self.basis_means = [], []
        for view in views:
            public = view.library.metadata['public']
            shape = tuple(public['shape_yx'])
            science = np.asarray(view.science_e, float)
            variance = np.asarray(view.variance_e2, float)
            if (science.shape != shape or variance.shape != shape or not np.isfinite(science).all()
                    or not np.isfinite(variance).all() or np.any(variance <= 0)):
                raise ValueError(f'Invalid SCI or diagonal variance for {view.exposure_id}')
            y = science.ravel() - view.background_e
            weights = 1. / variance.ravel()
            weights /= weights.sum()
            basis = view.library.basis * (view.exposure_s / public['exposure_s'])
            data_mean, basis_mean = y @ weights, basis @ weights
            data.append(y - data_mean)
            variances.append(variance.ravel())
            blocks.append(basis - basis_mean[:, None])
            self.data_means.append(data_mean)
            self.basis_means.append(basis_mean)
        self.data = np.concatenate(data)[None, :]
        self.variance = np.concatenate(variances)[None, :]
        self.basis = block_diag(*blocks)
        self.metadata = {'numerical_gate_passed': True, 'public': {'shape_yx': self.data.shape}}

    def evaluate(self, x, rt_index, *, derivative=False):
        # A repeated roll evaluates its interpolation polynomial only once.
        values = {lib: lib.evaluate(x, rt_index, derivative=derivative) for lib in dict.fromkeys(self.libraries)}
        return tuple(np.concatenate(parts, axis=-1) for parts in zip(*(values[lib] for lib in self.libraries)))

    def backgrounds(self, row, rt_index):
        a, b = row['amplitudes'][:2]
        offsets = []
        for lib, data_mean, basis_mean in zip(self.libraries, self.data_means, self.basis_means):
            line, continuum = lib.evaluate(row['x'], rt_index)
            offsets.append(float(data_mean - (a*line + b*continuum) @ basis_mean))
        return offsets


def fit_roll_profiles(views, *, prior_sigmas=PRIOR_SIGMAS):
    """Return joint Rt profiles using public SCI from two or more distinct reads.

    Each ROI retains its detector coordinates, trace, pixel integration and
    validated template. The relative wavelength zero points, registration and
    plate scale are assumed known. All four nonlinear priors use the same
    normalized coordinates as ``fit_joint_profiles``. Times include preparation.
    """
    started = perf_counter()
    views = tuple(views)
    _validate_views(views)
    stack = _RollStack(views)
    profile = fit_joint_profiles(stack.data, stack.variance, stack, prior_sigmas=prior_sigmas)
    for ri, row in enumerate(profile['profiles']):
        row['background_offsets_e'] = stack.backgrounds(row, ri)
        amp = list(row['amplitudes'])
        amp[2] = None  # Separate physical offsets are in background_offsets_e.
        row['amplitudes'] = amp
    public = views[0].library.metadata['public']
    profile.update(exposure_ids=[v.exposure_id for v in views],
                   roll_deg=[float(v.roll_deg) for v in views],
                   exposure_s=[float(v.exposure_s) for v in views],
                   score_model={'line': public['line'], 'curve_radii_pixel': public['curve_radii_pixel']},
                   method='shared signed sky rotation, flux and shape; per-visit background; discrete Rt profile',
                   fit_seconds=perf_counter()-started)
    return profile


def summarize_roll(profile, *, rt_log_prior_sigma=None, rt_prior_center_over_re=1.):
    """Summarize the shared solution and separate background offsets in electrons."""
    result = summarize_joint(profile, profile['score_model'], rt_log_prior_sigma=rt_log_prior_sigma,
                             rt_prior_center_over_re=rt_prior_center_over_re)
    index = int(np.argmin(result['rt_profile_objective']))
    result.pop('background_offset_e')
    result['background_offsets_e'] = dict(zip(profile['exposure_ids'], profile['profiles'][index]['background_offsets_e']))
    if not all(row['success'] for row in profile['profiles']):
        result['status'] = 'fit_failed'
    return result
