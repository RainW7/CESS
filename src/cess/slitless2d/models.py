"""Conditional 2D model inputs derived from the P0 research reference.

Coordinates: integer detector pixel centers, arrays [y,x], wave in observed
Angstrom, input fnu in microJy, collecting area cm^2, time s, output electrons.
Geometry is frozen at the source centroid; none of these inputs implies a
calibrated CSST response. Photon packets include the supplied efficiency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import math
import numpy as np
from scipy.special import ndtr

H_ERG_S = 6.62607015e-27
VERSION = '0.1.0-p0'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid(values, name):
    a = np.asarray(values, dtype=float)
    if (a.ndim != 1 or a.size < 2 or np.any(~np.isfinite(a)) or
            np.any(a <= 0) or np.any(np.diff(a) <= 0)):
        raise ValueError(f'{name}: require finite positive strictly increasing grid')
    return a


@dataclass
class Spectrum:
    wave_A: np.ndarray
    fnu_ujy: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.wave_A = grid(self.wave_A, 'wave_A')
        self.fnu_ujy = np.asarray(self.fnu_ujy, dtype=float)
        if (self.fnu_ujy.shape != self.wave_A.shape or
                np.any(~np.isfinite(self.fnu_ujy)) or np.any(self.fnu_ujy < 0)):
            raise ValueError('fnu must be finite, nonnegative and match wave_A')


@dataclass
class Response:
    wave_A: np.ndarray
    efficiency: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.wave_A = grid(self.wave_A, 'response_wave_A')
        self.efficiency = np.asarray(self.efficiency, dtype=float)
        if (self.efficiency.shape != self.wave_A.shape or
                np.any(~np.isfinite(self.efficiency)) or
                np.any((self.efficiency < 0) | (self.efficiency > 1))):
            raise ValueError('response must match grid and lie in [0,1]')

    @classmethod
    def from_cess_fits(cls, path):
        from astropy.table import Table
        p = Path(path).resolve()
        table = Table.read(p)
        return cls(table['Wavelength'], table['Efficiency'], {
            'path': str(p), 'sha256': sha256(p),
            'units_source': 'CESS contract: Angstrom, dimensionless photon-to-electron',
            'calibration_version': 'unknown', 'field_dependence': 'unknown'})


def photon_packets(sed, response, *, max_step_A=5., quadrature_order=4,
                   additional_knots_A=()):
    """Gauss quadrature of separately linear fnu*T / lambda on merged knots.

    Returns wavelengths and photons / s / cm^2 in each quadrature packet.
    No redshift scaling, extrapolation, hidden flux boost or response clipping.
    Full native response coverage is required, including zero endpoint samples.
    """
    if not np.isfinite(max_step_A) or max_step_A <= 0:
        raise ValueError('max_step_A must be finite and positive')
    if quadrature_order not in (2, 4, 8):
        raise ValueError('quadrature_order must be 2, 4 or 8')
    lo, hi = response.wave_A[[0, -1]]
    if sed.wave_A[0] > lo or sed.wave_A[-1] < hi:
        raise ValueError('SED must cover full native response; no extrapolation')
    extra = np.asarray(additional_knots_A,dtype=float)
    if np.any(~np.isfinite(extra)):
        raise ValueError('additional integration knots must be finite')
    knots = np.unique(np.r_[response.wave_A,
        sed.wave_A[(sed.wave_A > lo) & (sed.wave_A < hi)],
        extra[(extra>lo)&(extra<hi)]])
    # Native response and SED knots already resolve most intervals. Subdivide
    # only the remaining gaps, retaining every original knot exactly.
    wide = np.flatnonzero(np.diff(knots) > max_step_A)
    edges = knots
    if wide.size:
        interior = [np.linspace(knots[i], knots[i+1],
                    int(np.ceil((knots[i+1]-knots[i])/max_step_A))+1)[1:-1] for i in wide]
        edges = np.unique(np.concatenate([knots, *interior]))
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    half = np.diff(edges)/2
    wave = ((edges[:-1]+half)[:, None]+half[:, None]*nodes).ravel()
    dw = (half[:, None]*weights).ravel()
    fnu = np.interp(wave, sed.wave_A, sed.fnu_ujy)
    transmission = np.interp(wave, response.wave_A, response.efficiency)
    packets = dw*fnu*transmission*1e-29/(H_ERG_S*wave)
    if np.any(~np.isfinite(packets)):
        raise ValueError('photon packet overflow/nonfinite')
    return wave, packets


@dataclass
class SpatialSamples:
    dx: np.ndarray
    dy: np.ndarray
    weights: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.dx, self.dy, self.weights = [np.asarray(a, dtype=float).ravel()
                                         for a in (self.dx, self.dy, self.weights)]
        if (not self.weights.size or self.dx.shape != self.weights.shape or
                self.dy.shape != self.weights.shape or
                any(np.any(~np.isfinite(a)) for a in (self.dx,self.dy,self.weights)) or
                np.any(self.weights < 0) or self.weights.sum() > 1+1e-12):
            raise ValueError('finite matched source samples, weights>=0 and sum<=1 required')

    @classmethod
    def gaussian(cls, sigma_x, sigma_y, *, half_width=10., step=.5):
        """Quadrature packets with exact rectangular Gaussian cell weights.

        The continuous Gaussian has integral one; finite tail loss is retained.
        Each cell is represented by its center; refine step to check shapes.
        These are *source-plane quadrature cells*, not detector pixel integrals.
        """
        if any(not np.isfinite(v) or v <= 0 for v in
               (sigma_x, sigma_y, half_width, step)):
            raise ValueError('Gaussian scales must be finite and positive')
        x = np.arange(-int(np.ceil(half_width/step)),
                       int(np.ceil(half_width/step))+1)*step
        xx, yy = np.meshgrid(x, x)
        wx = ndtr((x+step/2)/sigma_x)-ndtr((x-step/2)/sigma_x)
        wy = ndtr((x+step/2)/sigma_y)-ndtr((x-step/2)/sigma_y)
        return cls(xx, yy, wy[:,None]*wx[None,:], {
            'kind': 'static_effective_gaussian', 'sigma_x_pixel': sigma_x,
            'sigma_y_pixel': sigma_y, 'source_cell_step_pixel': step,
            'requested_center_half_width_pixel': half_width,
            'actual_cell_outer_extent_pixel': float(x[-1]+step/2),
            'PSF_LSF_mode': 'supplied_weights_only',
            'PSF': 'no additional PSF; physical source/PSF separation unspecified'})

    @classmethod
    def point(cls):
        return cls([0.], [0.], [1.], {'kind':'mathematical_delta; no physical PSF'})


@dataclass
class LinearGeometry:
    lambda0_A: float
    dlambda_dp: float
    slope: float = 0.
    intercept: float = 0.
    xoff: float = 0.
    yoff: float = 0.
    dx_range: tuple = (-np.inf, np.inf)
    provenance: dict = field(default_factory=lambda: {'status':'analytic toy geometry'})

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in [self.lambda0_A,self.dlambda_dp,
                self.slope,self.intercept,self.xoff,self.yoff]) or
                self.dlambda_dp == 0 or len(self.dx_range) != 2 or
                not self.dx_range[0] < self.dx_range[1]):
            raise ValueError('require finite invertible linear geometry and ordered dx range')

    def offsets(self, wave_A):
        dx = self.xoff + (np.asarray(wave_A)-self.lambda0_A)/(
            self.dlambda_dp*math.sqrt(1+self.slope**2))
        dy = self.yoff+self.intercept+self.slope*(dx-self.xoff)
        return dx, dy, (dx >= self.dx_range[0]) & (dx < self.dx_range[1])

    def wavelength(self, dx):
        return self.lambda0_A+self.dlambda_dp*math.sqrt(1+self.slope**2)*(
            np.asarray(dx)-self.xoff)


def _field(coefficients, x, y):
    c = np.asarray(coefficients, dtype=float)
    terms = np.array([1.,x,y,x*x,x*y,y*y])
    if len(c) not in (1,3,6) or np.any(~np.isfinite(c)):
        raise ValueError('only finite constant/linear/quadratic field coefficients supported')
    return float(c @ terms[:len(c)])


def legacy_linear_geometry(path, beam, source_xy, *, detector_to_config_offset,
                           accept_zero_trace_typo=False):
    """Read legacy numerical configuration only; no third-party code import.

    Only affine trace/dispersion are implemented; higher orders fail explicitly.
    detector_to_config_offset is mandatory: the historical origin is unverified.
    BEAM range follows legacy arange(min,max): half-pixel exterior boundaries.
    WAVELENGTH label is retained, not silently used to truncate native response.
    """
    p = Path(path).resolve()
    values = {}
    for line in p.read_text().splitlines():
        parts = line.split('#')[0].split(';')[0].split()
        if len(parts) > 1:
            values[parts[0]] = parts[1:]
    def numbers(key):
        if key not in values:
            raise ValueError(f'missing mandatory configuration {key}')
        return [float(v) for v in values[key]]
    if numbers('DYDX_ORDER_'+beam)[0] not in (0,1) or numbers('DISP_ORDER_'+beam) != [1.]:
        raise ValueError('only order 0/1 trace and order 1 dispersion are supported')
    repairs = []
    key = 'DYDX_'+beam+'_0'
    if key not in values:
        bad = 'DYDX_'+beam+'_00.0'
        if (accept_zero_trace_typo and numbers('DYDX_ORDER_'+beam) == [0.] and
                bad in values and all(float(v)==0 for v in values[bad])):
            values[key] = ['0.']
            repairs.append('explicit in-memory all-zero trace interpretation of '+bad)
        else:
            raise ValueError('missing '+key+'; malformed legacy trace requires explicit opt-in')
    anchor = np.asarray(source_xy, dtype=float)+np.asarray(detector_to_config_offset,dtype=float)
    if anchor.shape != (2,) or np.any(~np.isfinite(anchor)):
        raise ValueError('source/anchor offset must each be finite (x,y) pairs')
    anchor -= [float(values.get('XOFF',['0'])[0]),float(values.get('YOFF',['0'])[0])]
    ev = lambda key: _field(numbers(key), *anchor)
    slope = ev('DYDX_'+beam+'_1') if numbers('DYDX_ORDER_'+beam)==[1.] else 0.
    lo, hi = numbers('BEAM'+beam)
    return LinearGeometry(ev('DLDP_'+beam+'_0'),ev('DLDP_'+beam+'_1'),slope,
        ev('DYDX_'+beam+'_0'),ev('XOFF_'+beam),ev('YOFF_'+beam),(lo-.5,hi-.5),{
            'status':'uncalibrated legacy geometry + separately selected response',
            'path':str(p),'sha256':sha256(p),'beam':beam,
            'source_xy_detector':list(source_xy),
            'detector_to_config_offset':list(detector_to_config_offset),
            'coordinate_anchor_status':'unverified; offset is an explicit experiment choice',
            'declared_WAVELENGTH_A':numbers('WAVELENGTH'),
            'validity_region':'unknown; numerical BEAM bounds only',
            'trace_evaluation':'frozen at source centroid', 'interpretations':repairs})

