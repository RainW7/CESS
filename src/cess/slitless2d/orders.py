"""Explicit order resources, grating-order extension, and inward-dispersion transforms."""
from dataclasses import dataclass, replace
from pathlib import Path
import re

import numpy as np

from .models import LinearGeometry, Response, legacy_linear_geometry, sha256
from .distortion import PolynomialGeometry, load_polynomial_geometry
from .psf2d import Kernel2DOptics
from .static import GaussianOptics

# Legacy 2021 sls_1d_spec fallback mapping when sensitivity filenames do not
# explicitly encode the order. Official csst_msc_sim v3.0 uses C=-1, D=+2!
LEGACY_BEAMS = {0: 'B', 1: 'A', 2: 'C', -1: 'D', -2: 'E'}
_ORDER_PATTERN = re.compile(r'(?:^|[._-])([+-]?\d+)(?:st|nd|rd|th)(?:$|[._-])', re.IGNORECASE)


def detect_beam_mapping(fields):
    """Infer integer spectral-order -> aXe beam letter mapping from SENSITIVITY_*.

    Official ``csst_msc_sim`` v3.0 assigns A=+1, B=0, C=-1, D=+2, E=-2, whereas
    historical 2021 ``sls_1d_spec`` assigns A=+1, B=0, C=+2, D=-1, E=-2. Reading
    the order tag embedded in each ``SENSITIVITY_<beam>`` filename handles both
    conventions unambiguously without silent beam swaps.
    """
    mapping = {}
    for key, values in fields.items():
        if not key.startswith('SENSITIVITY_') or not values:
            continue
        beam = key.split('SENSITIVITY_', 1)[1]
        match = _ORDER_PATTERN.search(values[0])
        if match:
            mapping[int(match.group(1))] = beam
    return mapping if mapping else dict(LEGACY_BEAMS)


@dataclass(frozen=True)
class SpectralOrder:
    order: int
    response: Response
    geometry: LinearGeometry | PolynomialGeometry
    optics: GaussianOptics | Kernel2DOptics
    label: str = ''

    def __post_init__(self):
        if isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer)):
            raise ValueError('spectral order must be an integer')
        if not isinstance(self.response, Response) or not isinstance(self.geometry, (LinearGeometry, PolynomialGeometry)):
            raise TypeError('SpectralOrder requires a Response and linear or polynomial geometry')
        if not isinstance(self.optics, (GaussianOptics, Kernel2DOptics)):
            raise TypeError('SpectralOrder requires GaussianOptics or Kernel2DOptics')


def synthesize_higher_order(order_plus1, *, target_order=3, reference_order=None,
                            efficiency_scale=0.25, response_override=None,
                            optics_override=None, label=None):
    """Derive a grating-equation higher diffraction order (e.g. +3 or -3).

    In a transmission grism / grating, diffraction angle scales linearly with
    order m, so the dispersion rate scales as dlambda/dp_m = (dlambda/dp_1) / m
    around the shared zero-wavelength reference lambda0_A. When no measured
    3rd-order throughput FITS is supplied, the efficiency curve is scaled from
    ``reference_order`` (typically order +2) or ``order_plus1`` with explicit
    provenance tagging it as a parametric high-order extension.
    """
    if (isinstance(target_order, bool) or not isinstance(target_order, (int, np.integer))
            or target_order == 0):
        raise ValueError('target_order must be a nonzero integer')
    if order_plus1.order != 1:
        raise ValueError('order_plus1 must be spectral order +1')
    m = int(target_order)
    g1 = order_plus1.geometry
    dldp_m = g1.dlambda_dp / m
    slope_m = g1.slope if m > 0 else -g1.slope
    if response_override is not None:
        response = response_override
    else:
        if not np.isfinite(efficiency_scale) or efficiency_scale < 0:
            raise ValueError('efficiency_scale must be finite and nonnegative')
        ref = reference_order if reference_order is not None else order_plus1
        eff = np.clip(ref.response.efficiency * float(efficiency_scale), 0.0, 1.0)
        response = Response(
            ref.response.wave_A,
            eff,
            {
                'status': f'parametric order {m:+d} efficiency scaled from order {ref.order:+d}',
                'reference_order': int(ref.order),
                'efficiency_scale': float(efficiency_scale),
                'reference_provenance': ref.response.provenance,
            },
        )
    provenance = {
        'status': f'grating-equation extension to order {m:+d} from order +1',
        'source_order_provenance': g1.provenance,
        'order': m,
    }
    if isinstance(g1, PolynomialGeometry):
        # Dilate native path length by |m| and reverse detector x for m < 0.
        # A wavelength at signed path p in +1 therefore occurs at m*p.
        lo, hi = g1._native_range
        bounds = sorted(g1.xoff + m*(x-g1.xoff) for x in (lo, hi))
        trace = (g1.intercept,) + tuple(abs(m)*c/m**k for k, c in enumerate(g1.dydx_coeffs) if k)
        dispersion = tuple(c/m**k for k, c in enumerate(g1.dldp_coeffs))
        geom = replace(g1, dydx_coeffs=trace, dldp_coeffs=dispersion, dx_range=tuple(bounds),
                       _upper_closed=g1._upper_closed ^ (m < 0), provenance=provenance)
    else:
        # Compute beam dx_range that brackets the full response band (with 10% margin)
        w_lo, w_hi = float(response.wave_A[0]), float(response.wave_A[-1])
        inv_scale = dldp_m * np.sqrt(1.0 + slope_m * slope_m)
        dx_a = g1.xoff + (w_lo - g1.lambda0_A) / inv_scale
        dx_b = g1.xoff + (w_hi - g1.lambda0_A) / inv_scale
        span = abs(dx_b - dx_a)
        dx_min = min(dx_a, dx_b) - 0.05 * span - 20.0
        dx_max = max(dx_a, dx_b) + 0.05 * span + 20.0
        geom = LinearGeometry(
            lambda0_A=g1.lambda0_A,
            dlambda_dp=float(dldp_m),
            slope=float(slope_m),
            intercept=g1.intercept,
            xoff=g1.xoff,
            yoff=g1.yoff,
            dx_range=(float(dx_min), float(dx_max)),
            provenance=provenance,
        )
    optics = optics_override if optics_override is not None else order_plus1.optics
    return SpectralOrder(
        order=m,
        response=response,
        geometry=geom,
        optics=optics,
        label=label or f'{order_plus1.label.split("/")[0]}/order_{m:+d}_parametric',
    )


def reflected_geometry(geometry):
    """Reflect trace x offsets, leaving source morphology and y offsets fixed.

    The physical galaxy/velocity field is never mirrored. Wavelength ordering,
    signed beam limits, offset and trace slope are transformed together.
    """
    if isinstance(geometry, PolynomialGeometry):
        return geometry.reflected()
    lo, hi = geometry.dx_range
    return replace(geometry, dlambda_dp=-geometry.dlambda_dp,
                   slope=-geometry.slope, xoff=-geometry.xoff,
                   dx_range=(-hi, -lo), provenance={**geometry.provenance,
                       'transform': 'x trace offsets reflected about source; morphology unchanged'})


@dataclass(frozen=True)
class InwardDispersion:
    """User-specified detector divider; reflects trace offsets across split_x.

    Sources x < split_x disperse their +1 order toward +x; x >= split_x
    disperse toward -x. All orders of a source get the same trace reflection.
    At exactly the divider the right branch is selected.
    """
    split_x: float
    provenance: str

    def __post_init__(self):
        if not np.isfinite(self.split_x) or not isinstance(self.provenance, str) or not self.provenance:
            raise ValueError('Explicit finite split_x and provenance required')

    def orient(self, orders, source_xy):
        reference = [o for o in orders if o.order == 1]
        if len(reference) != 1:
            raise ValueError('Inward geometry needs exactly one +1 reference order')
        first = reference[0]
        wave = .5*(first.response.wave_A[0]+first.response.wave_A[-1])
        offset = float(first.geometry.offsets(np.array([wave]))[0][0])
        if offset == 0:
            raise ValueError('Cannot determine +1 order side from zero reference offset')
        target = 1 if source_xy[0] < self.split_x else -1
        reflect = np.sign(offset) != target
        return [replace(o, geometry=reflected_geometry(o.geometry)) if reflect else o for o in orders]


@dataclass(frozen=True)
class DualGratingInwardDispersion:
    """CSST dual-grating CCD divider supporting paired left/right order factories.

    In CSST's physical focal plane (``csst-sims/csst_msc_sim`` v3.0), each
    9216 x 9232 spectroscopic CCD sits beneath two side-by-side gratings joined
    at ``split_x = 3685`` (default, configurable e.g. to 4608 for 50% split):
      - Left domain  (``x < split_x``):  even grating (e.g. GI2), +1 disperses ``+x``.
      - Right domain (``x >= split_x``): odd grating  (e.g. GI1), +1 disperses ``-x``.
    Extended galaxies straddling ``split_x`` can partition their source-plane
    samples so pixels on each side pass through the physical grating above them.
    """
    split_x: float
    left_factory: object
    right_factory: object
    provenance: str = 'csst_msc_sim v3.0 dual-grating inward dispersion (split_x=3685)'

    def __post_init__(self):
        if not np.isfinite(self.split_x) or not isinstance(self.provenance, str) or not self.provenance:
            raise ValueError('Explicit finite split_x and provenance required')

    def orders_for_side(self, side, source_xy):
        if side == 'left':
            return list(self.left_factory(source_xy))
        if side == 'right':
            return list(self.right_factory(source_xy))
        raise ValueError(f'Unknown grating side {side!r}')

    def orient(self, orders, source_xy):
        side = 'left' if source_xy[0] < self.split_x else 'right'
        return self.orders_for_side(side, source_xy)


def load_legacy_orders(config_path, response_directory, *, source_xy,
                       detector_to_config_offset, optics, orders=(0, 1, 2),
                       accept_zero_trace_typo=False, clip_negative_response=False,
                       third_order_scale=0.25, response_overrides=None,
                       use_polynomial_geometry: bool = False, field_distortion=None):
    """Load declared aXe beams (both csst_msc_sim v3.0 and legacy 2021 confs).

    Automatically infers beam-to-order mapping from ``SENSITIVITY_<beam>``
    filenames (handling both v3.0 ``C=-1, D=+2`` and legacy ``C=+2, D=-1``).
    When order ``+3`` or ``-3`` is requested and absent from the conf file,
    synthesizes it via the grating equation from order ``+1`` (scaling
    efficiency from order ``+2`` by ``third_order_scale`` unless overridden in
    ``response_overrides``).
    """
    from astropy.io import fits
    from astropy import units as u

    config = Path(config_path).expanduser().resolve(strict=True)
    root = Path(response_directory).expanduser().resolve(strict=True)
    fields = {}
    for line in config.read_text().splitlines():
        parts = line.split('#')[0].split(';')[0].split()
        if len(parts) > 1:
            fields[parts[0]] = parts[1:]
    if len(set(orders)) != len(orders):
        raise ValueError('Repeated spectral orders')
    beam_map = detect_beam_mapping(fields)
    overrides = dict(response_overrides or {})

    def _load_one_beam(number):
        if number not in beam_map:
            return None
        beam = beam_map[number]
        polynomial = use_polynomial_geometry or any(
            float(fields.get(f'{prefix}_ORDER_{beam}', ['0'])[0]) > 1 for prefix in ('DYDX', 'DISP'))
        loader = load_polynomial_geometry if polynomial else legacy_linear_geometry
        options = {'field_distortion': field_distortion} if polynomial else {}
        geometry = loader(
            config, beam, source_xy,
            detector_to_config_offset=detector_to_config_offset,
            accept_zero_trace_typo=accept_zero_trace_typo, **options,
        )
        if number in overrides:
            response = overrides[number]
        else:
            name = fields.get('SENSITIVITY_' + beam)
            if not name or len(name) != 1:
                raise ValueError(f'Missing unambiguous SENSITIVITY_{beam}')
            path = (root / name[0]).resolve(strict=True)
            with fits.open(path, memmap=False) as hdul:
                data = hdul[1].data
                columns = {col_name.casefold(): col_name for col_name in data.names}
                wave_key = columns.get('wavelength')
                response_key = columns.get('efficiency', columns.get('sensitivity'))
                if wave_key is None or response_key is None:
                    raise ValueError('Response FITS needs WAVELENGTH and SENSITIVITY/Efficiency columns')
                wave = np.array(data[wave_key], float)
                efficiency = np.array(data[response_key], float)
                declared_units = {col.name: col.unit for col in hdul[1].columns}
            wave_unit = declared_units[wave_key]
            efficiency_unit = declared_units[response_key]
            if wave_unit:
                wave = (wave * u.Unit(wave_unit)).to_value(u.AA)
            if efficiency_unit:
                unit = u.Unit(efficiency_unit)
                if unit.is_equivalent(u.dimensionless_unscaled):
                    efficiency = (efficiency * unit).to_value(u.dimensionless_unscaled)
                elif unit.is_equivalent(u.electron / u.photon):
                    efficiency = (efficiency * unit).to_value(u.electron / u.photon)
                else:
                    raise ValueError('Response must be efficiency, not flux-calibration sensitivity')
            bad = efficiency < 0
            if bad.any() and not clip_negative_response:
                raise ValueError(f'{path.name}: negative efficiency; explicit clipping opt-in required')
            before_min = float(efficiency.min())
            efficiency = np.maximum(efficiency, 0.0) if clip_negative_response else efficiency
            response = Response(wave, efficiency, {
                'path': str(path), 'sha256': sha256(path), 'declared_fits_units': declared_units,
                'wavelength_column': wave_key, 'response_column': response_key,
                'units_assumption': 'missing units use Angstrom/photon-to-electron convention; declared units converted',
                'composition': 'total photon-to-electron efficiency (mirrors+grating+QE)',
                'negative_policy': 'clip to zero' if clip_negative_response else 'error',
                'negative_values_count': int(bad.sum()), 'original_minimum': before_min,
            })
        return SpectralOrder(int(number), response, geometry, optics, f'{config.stem}/{beam}')

    loaded = {}
    need_synthesis = [int(n) for n in orders if int(n) not in beam_map]
    if need_synthesis:
        for n in need_synthesis:
            if abs(n) != 3:
                raise ValueError(f'No verified beam mapping for order {n}; supply explicit geometry/response')
        if 1 not in beam_map:
            raise ValueError('Synthesizing order +/-3 requires order +1 in the configuration')
        loaded[1] = _load_one_beam(1)
        if 2 in beam_map:
            loaded[2] = _load_one_beam(2)

    result = []
    for number in orders:
        n = int(number)
        if n in loaded:
            result.append(loaded[n])
        elif n in beam_map:
            order_obj = _load_one_beam(n)
            loaded[n] = order_obj
            result.append(order_obj)
        else:
            ref_ord = loaded.get(2, loaded[1])
            result.append(synthesize_higher_order(
                loaded[1],
                target_order=n,
                reference_order=ref_ord,
                efficiency_scale=third_order_scale,
                response_override=overrides.get(n),
            ))
    return result
