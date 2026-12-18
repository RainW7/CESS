"""Official CSST instrument presets (csst-sims/csst_msc_sim v3.0 & CESS 1D parity) and high-level 2D builders.

Attribution: The packaged ``csst_msc_v3`` grating configurations, multi-order
throughput curves, focal-plane chip definitions, field-distortion models, and
sky background template are adapted from the official CSST Main Survey Camera
Simulator ``csst-sims/csst_msc_sim`` (``release_v3.0``, commit ``e1da914c``;
https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim), developed by the CSST
Simulation Team (NAOC). See ``src/cess/slitless2d/data/csst_msc_sim_v3/NOTICE.md``
and ``RESOURCE_NOTICE.md`` for full provenance and acknowledgments.

Provides:
1. ``CSSTInstrumentPreset`` aligned with ``csst-sims/csst_msc_sim`` ``release_v3.0``
   (9216 x 9232 CCD, 0.074"/pix, diameter 2.0 m, grating_split_pos=3685, paired
   left/right grating configs, per-grating total efficiencies, official sky
   background integration, read_noise=4.5 e-/exp, dark=0.02 e-/s/pix) as well as
   ``cess_v09`` (CESS 1D parity throughput/sky) and ``sls_legacy`` presets.
2. ``simulate_parametric_galaxy``: one-call multi-order (0, +1, +2, +3, ...) 2D
   spectrum synthesis from physical galaxy morphology, SED/emission lines, and
   rotation curve parameters.
3. ``load_cess_1d_source`` & ``simulate_from_cess_1d``: direct bridge from CESS
   1D simulation HDF5 products (standalone or paired with raw BayeSED inputs)
   into multi-order 2D slitless spectra, with optional kinematic emission-line
   injection.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path

import numpy as np

from .catalog_link import link_product, parse_tractor_morphology
from .models import Response, Spectrum, sha256
from .observation import Galaxy, render_observation
from .orders import DualGratingInwardDispersion, InwardDispersion, load_legacy_orders
from .source import (
    C_KMS,
    Component,
    EmissionLine,
    Rotation,
    Sampling,
    Sersic,
    component_bounds,
    make_line_complex_components,
)
from .distortion import CSSTFieldDistortion
from .psf2d import (BAND_PSF_REFERENCE, CHIP_CONF_PAIR, CSST_V3_ROOT, CSSTOpticalPSF,
                    CSSTSLSPSFInterp, FITS2DPSFOptics)
from .static import GaussianOptics

DATA_ROOT = Path(__file__).resolve().parents[1] / 'data'
CSST_V3_CONF_DIR = CSST_V3_ROOT / 'sls_conf'
CESS_TP_DIR = DATA_ROOT / 'csst_sls_tp'
CESS_BKG_PATH = DATA_ROOT / 'basic_file' / 'updated_bkg.fits'
CESS_PARAMS_PATH = DATA_ROOT / 'emulator_parameters.json'

DEFAULT_CHIP_BY_BAND = {'GU': 3, 'GV': 5, 'GI': 1}

# Bandpass design parameters from CESS emulator_parameters.json (arXiv:2511.06917v2)
# and csst_msc_sim v3.0 (2m aperture, 0.074"/pix, 9216x9232 CCD).
BAND_SPECS = {
    'GU': {
        'band_range_A': BAND_PSF_REFERENCE['GU'][2],
        'central_wl_A': BAND_PSF_REFERENCE['GU'][0],
        'resolving_power': 287.0,
        'ree80_arcsec': BAND_PSF_REFERENCE['GU'][1],
        'nominal_dldp_A_pix': 4.15,
        'cess_tp_1st': 'GU_throughput_1st.fits',
        'cess_tp_0th': 'GU_throughput_0th.fits',
        'legacy_sky_rate': 0.019,
    },
    'GV': {
        'band_range_A': BAND_PSF_REFERENCE['GV'][2],
        'central_wl_A': BAND_PSF_REFERENCE['GV'][0],
        'resolving_power': 232.0,
        'ree80_arcsec': BAND_PSF_REFERENCE['GV'][1],
        'nominal_dldp_A_pix': 5.95,
        'cess_tp_1st': 'GV_throughput_1st_no1567.fits',
        'cess_tp_0th': 'GV_throughput_0th_no56.fits',
        'legacy_sky_rate': 0.214,
    },
    'GI': {
        'band_range_A': BAND_PSF_REFERENCE['GI'][2],
        'central_wl_A': BAND_PSF_REFERENCE['GI'][0],
        'resolving_power': 207.0,
        'ree80_arcsec': BAND_PSF_REFERENCE['GI'][1],
        'nominal_dldp_A_pix': 9.25,
        'cess_tp_1st': 'GI_throughput_1st.fits',
        'cess_tp_0th': 'GI_throughput_0th.fits',
        'legacy_sky_rate': 0.329,
    },
}

# Conversion between 2D circular Gaussian 80% encircled energy radius (REE80)
# and Gaussian sigma: 1 - exp(-REE80^2 / (2 sigma^2)) = 0.8 => REE80 = sqrt(2 ln 5) sigma
REE80_TO_SIGMA = 1.0 / math.sqrt(2.0 * math.log(5.0))  # ~0.5574
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))  # ~0.42466


@dataclass(frozen=True)
class CSSTInstrumentPreset:
    """Self-consistent CSST slitless spectroscopic instrument preset."""
    name: str
    band: str
    chip_id: int
    ccd_shape_yx: tuple[int, int]
    pixel_scale_arcsec: float
    area_cm2: float
    exposure_time_s: float
    n_exposures: int
    read_noise_per_exp_e: float
    dark_current_e_s_pix: float
    full_well_e: float
    split_x: float
    psf_sigma_x_pix: float
    psf_sigma_y_pix: float
    sky_rate_e_s_pix: float
    left_conf_path: Path
    right_conf_path: Path
    response_directory: Path
    response_overrides: dict
    third_order_scale: float
    provenance: dict
    optics_override: object | None = None
    field_distortion: object | None = None

    @property
    def total_exposure_s(self) -> float:
        return self.exposure_time_s * self.n_exposures

    @property
    def total_read_noise_e(self) -> float:
        return self.read_noise_per_exp_e * math.sqrt(self.n_exposures)

    @property
    def total_background_e(self) -> float:
        return (self.sky_rate_e_s_pix + self.dark_current_e_s_pix) * self.total_exposure_s

    @property
    def optics(self):
        if self.optics_override is not None:
            return self.optics_override
        return GaussianOptics(self.psf_sigma_x_pix, self.psf_sigma_y_pix)

    def make_order_factory(self, *, orders=(0, 1, 2, 3), side='right'):
        """Return a per-source order factory for either grating half ('left' or 'right')."""
        conf_path = self.left_conf_path if side == 'left' else self.right_conf_path
        optics = self.optics
        if isinstance(optics, CSSTSLSPSFInterp):
            optics = replace(optics, grating_side=side)
        orders_tuple = tuple(int(o) for o in orders)
        overrides = self.response_overrides
        third_scale = self.third_order_scale
        resp_dir = self.response_directory

        @lru_cache(maxsize=256)
        def factory(source_xy):
            return load_legacy_orders(
                conf_path,
                resp_dir,
                source_xy=tuple(float(v) for v in source_xy),
                detector_to_config_offset=(0.0, 0.0),
                optics=optics,
                orders=orders_tuple,
                accept_zero_trace_typo=True,
                clip_negative_response=True,
                third_order_scale=third_scale,
                response_overrides=overrides, field_distortion=self.field_distortion,
            )

        return factory

    def make_dual_inward_dispersion(self, *, orders=(0, 1, 2, 3), split_x=None, mode='paired'):
        """Return an inward-dispersion rule for a CSST CCD.

        ``mode='paired'`` uses the official paired CSST grating configurations
        (``left_conf_path`` dispersing +x for x < split_x; ``right_conf_path``
        dispersing -x for x >= split_x).
        ``mode='reflected'`` reflects a single configuration across ``split_x``.
        """
        sx = float(self.split_x if split_x is None else split_x)
        if mode == 'paired':
            return DualGratingInwardDispersion(
                split_x=sx,
                left_factory=self.make_order_factory(orders=orders, side='left'),
                right_factory=self.make_order_factory(orders=orders, side='right'),
                provenance=f'{self.name} paired dual-grating ({self.left_conf_path.name}/{self.right_conf_path.name}), split_x={sx}',
            )
        if mode == 'reflected':
            return InwardDispersion(
                split_x=sx,
                provenance=f'{self.name} reflected trace inward dispersion, split_x={sx}',
            )
        raise ValueError(f'Unknown inward dispersion mode {mode!r}; expected paired or reflected')


def _compute_sky_rate_from_v3(conf_path, resp_dir, orders_for_sky, area_cm2, pixel_scale_arcsec,
                              response_overrides=None):
    """Integrate official csst_msc_sim v3.0 sky spectrum across illuminated orders."""
    sky_file = CSST_V3_ROOT / 'sky_emiss_hubble_50_50_A.dat'
    sky = np.loadtxt(sky_file)
    w_sky, f_phot_m2 = sky[:, 0], sky[:, 1]  # phot / s / m^2 / A / arcsec^2
    area_m2 = area_cm2 * 1e-4
    pix_area = pixel_scale_arcsec ** 2
    sample_orders = load_legacy_orders(
        conf_path,
        resp_dir,
        source_xy=(4608.0, 4616.0),
        detector_to_config_offset=(0.0, 0.0),
        optics=GaussianOptics(1.5, 1.5),
        orders=orders_for_sky,
        accept_zero_trace_typo=True,
        clip_negative_response=True,
        response_overrides=response_overrides,
    )
    total = 0.0
    for o in sample_orders:
        w = o.response.wave_A
        t = o.response.efficiency
        wgrid = np.linspace(max(w_sky[0], w[0]), min(w_sky[-1], w[-1]), 4000)
        rate = float(np.trapezoid(np.interp(wgrid, w_sky, f_phot_m2) * np.interp(wgrid, w, t), wgrid) * area_m2 * pix_area)
        total += rate
    return total


def _compute_sky_rate_from_cess_bkg(responses, area_cm2, pixel_scale_arcsec):
    """Integrate CESS updated_bkg.fits (fnu in erg/s/cm^2/Hz/arcsec^2) over supplied responses."""
    from astropy.io import fits
    h_erg_s = 6.62607015e-27
    d = fits.getdata(CESS_BKG_PATH, 1)
    bw = np.asarray(d['wavelength'], float)
    bf = np.asarray(d['fnu'], float)
    pix_area = pixel_scale_arcsec ** 2
    total = 0.0
    for resp in responses:
        w, t = resp.wave_A, resp.efficiency
        wgrid = np.linspace(max(bw[0], w[0]), min(bw[-1], w[-1]), 4000)
        fnu_i = np.interp(wgrid, bw, bf)
        t_i = np.interp(wgrid, w, t)
        total += float(np.trapezoid(fnu_i * t_i / (h_erg_s * wgrid), wgrid) * area_cm2 * pix_area)
    return total


def get_csst_preset(
    band='GI',
    *,
    preset='csst_msc_v3',
    n_exposures=4,
    exposure_time_s=150.0,
    split_x=None,
    psf_mode='cess_ree80',
    third_order_scale=0.25,
    legacy_conf_dir=None,
    chip_id: int | None = None,
    psf_fits_path=None,
    psf_pca_dir=None,
    apply_field_distortion: bool = False,
    field_aberration_strength: float = 1.0,
    zernike_delta_nm: tuple[float, ...] | None = None,
    calibration_source_xy: tuple[float, float] | None = None,
):
    """Build a self-consistent CSST slitless preset for GU, GV, or GI.

    Parameters
    ----------
    band : {'GU', 'GV', 'GI'}
    preset : {'csst_msc_v3', 'cess_v09', 'sls_legacy'}
        - ``csst_msc_v3`` (default): Official ``csst-sims/csst_msc_sim`` v3.0
          configs, per-grating efficiencies, 9216x9232 CCD, ``split_x=3685``,
          ``read_noise=4.5 e-/exp``, ``dark=0.02 e-/s/pix``, official multi-order
          Hubble sky spectrum.
        - ``cess_v09``: CESS 1D parity preset using ``src/cess/data/csst_sls_tp``
          0th/1st-order throughputs and ``updated_bkg.fits`` sky integration, paired
          with ``csst_msc_sim`` v3.0 trace polynomials and higher-order efficiencies.
        - ``sls_legacy``: Historical 2021 ``sls_1d_spec-master`` configuration and
          README sky rates for direct comparison with legacy studies.
    psf_mode : {'cess_ree80', 'csst_spec_ree80', 'v1_compat'}
        - ``cess_ree80`` (default): dispersion sigma_x from R (287/232/207) and
          spatial sigma_y from CESS REE80 (0.17"/0.19"/0.19" -> 1.28/1.43/1.43 pix).
        - ``csst_spec_ree80``: CSST grism technical spec REE80 = 0.30" (sigma_y = 2.26 pix).
        - ``csst_optical_2d`` and ``csst_spec_optical_2d``: chromatic optical
          kernels with the band REE80 or the 0.30" specification target.
        - ``fits_2d`` loads a stamp or wavelength cube from psf_fits_path.
        - ``sls_pca`` interpolates the grating-specific data in psf_pca_dir.
        - ``v1_compat``: Legacy v1 compatibility PSF widths (sigma_x=1.7, sigma_y=1.0 pix).
    """
    b = band.upper()
    if b not in BAND_SPECS:
        raise ValueError(f'Unknown CSST band {band!r}; expected GU, GV, or GI')
    spec = BAND_SPECS[b]
    if chip_id is None:
        chip_id = DEFAULT_CHIP_BY_BAND[b]
    if (isinstance(chip_id, bool) or not isinstance(chip_id, (int, np.integer))
            or chip_id not in CHIP_CONF_PAIR or CHIP_CONF_PAIR[chip_id][0] != b):
        raise ValueError(f'chip {chip_id!r} has no {b} grating pair')
    _, left_name, right_name = CHIP_CONF_PAIR[chip_id]
    pixel_scale = 0.074
    area_cm2 = math.pi * 100.0 ** 2  # 2.0 m primary mirror

    # Compute PSF widths
    if psf_mode in ('cess_ree80', 'csst_optical_2d', 'fits_2d', 'sls_pca'):
        fwhm_A = spec['central_wl_A'] / spec['resolving_power']
        sigma_x = (fwhm_A / spec['nominal_dldp_A_pix']) * FWHM_TO_SIGMA
        sigma_y = (spec['ree80_arcsec'] * REE80_TO_SIGMA) / pixel_scale
    elif psf_mode in ('csst_spec_ree80', 'csst_spec_optical_2d'):
        fwhm_A = spec['central_wl_A'] / spec['resolving_power']
        sigma_x = max((fwhm_A / spec['nominal_dldp_A_pix']) * FWHM_TO_SIGMA, 0.30 * REE80_TO_SIGMA / pixel_scale)
        sigma_y = (0.30 * REE80_TO_SIGMA) / pixel_scale
    elif psf_mode == 'v1_compat':
        sigma_x, sigma_y = 1.7, 1.0
    else:
        raise ValueError(f'Unknown psf_mode {psf_mode!r}')

    if preset == 'csst_msc_v3':
        left_conf = CSST_V3_CONF_DIR / left_name
        right_conf = CSST_V3_CONF_DIR / right_name
        resp_dir = CSST_V3_CONF_DIR
        overrides = {}
        sky_rate = _compute_sky_rate_from_v3(
            right_conf, resp_dir, (0, 1, 2, -1, -2), area_cm2, pixel_scale
        )
        rn_per_exp = 4.5
        default_split = 3685.0
        prov = {
            'preset': 'csst_msc_v3',
            'source': 'https://csst-tb.bao.ac.cn/code/csst-sims/csst_msc_sim (release_v3.0, commit e1da914c)',
            'psf_mode': psf_mode,
            'sky_model': 'official sky_emiss_hubble_50_50_A.dat integrated across orders 0,+1,+2,-1,-2',
        }
    elif preset == 'cess_v09':
        left_conf = CSST_V3_CONF_DIR / left_name
        right_conf = CSST_V3_CONF_DIR / right_name
        resp_dir = CSST_V3_CONF_DIR
        tp1 = Response.from_cess_fits(CESS_TP_DIR / spec['cess_tp_1st'])
        tp0 = Response.from_cess_fits(CESS_TP_DIR / spec['cess_tp_0th'])
        overrides = {0: tp0, 1: tp1}
        # Compute sky rate from CESS updated_bkg.fits across orders 0,+1,+2,-1,-2
        sample_ords = load_legacy_orders(
            right_conf, resp_dir, source_xy=(4608.0, 4616.0),
            detector_to_config_offset=(0.0, 0.0), optics=GaussianOptics(sigma_x, sigma_y),
            orders=(0, 1, 2, -1, -2), accept_zero_trace_typo=True,
            clip_negative_response=True, response_overrides=overrides,
        )
        sky_rate = _compute_sky_rate_from_cess_bkg([o.response for o in sample_ords], area_cm2, pixel_scale)
        rn_per_exp = 5.0
        default_split = 3685.0
        prov = {
            'preset': 'cess_v09',
            'source': 'CESS 1D throughput/sky + csst-sims/csst_msc_sim v3.0 trace geometry',
            'psf_mode': psf_mode,
            'sky_model': 'CESS updated_bkg.fits integrated across orders 0,+1,+2,-1,-2',
        }
    elif preset == 'sls_legacy':
        conf_source = legacy_conf_dir or os.environ.get('CESS_LEGACY_SLS_CONF_DIR')
        if not conf_source:
            raise ValueError(
                "preset='sls_legacy' requires explicit legacy_conf_dir or CESS_LEGACY_SLS_CONF_DIR"
            )
        root = Path(conf_source).expanduser().resolve()
        left_conf = root / left_name
        right_conf = root / right_name
        resp_dir = root
        overrides = {}
        sky_rate = spec['legacy_sky_rate']
        rn_per_exp = 5.0
        default_split = 3685.0
        prov = {
            'preset': 'sls_legacy',
            'source': 'historical sls_1d_spec-master/data/conf (2021)',
            'psf_mode': psf_mode,
            'sky_model': 'sls_1d_spec README mean band sky rate',
        }
    else:
        raise ValueError(f'Unknown preset {preset!r}; expected csst_msc_v3, cess_v09, or sls_legacy')

    split = float(default_split if split_x is None else split_x)
    optics = None
    if psf_mode in ('csst_optical_2d', 'csst_spec_optical_2d'):
        target = spec['ree80_arcsec'] if psf_mode == 'csst_optical_2d' else .30
        optics = CSSTOpticalPSF(band=b, chip_id=chip_id, target_ree80_arcsec=target,
                                field_aberration_strength=field_aberration_strength,
                                zernike_delta_nm=zernike_delta_nm, calibration_source_xy=calibration_source_xy)
    elif psf_mode == 'fits_2d':
        if psf_fits_path is None:
            raise ValueError('fits_2d requires psf_fits_path')
        optics = FITS2DPSFOptics(psf_fits_path, detector_pixel_scale_arcsec=pixel_scale)
    elif psf_mode == 'sls_pca':
        if psf_pca_dir is None:
            raise ValueError('sls_pca requires psf_pca_dir')
        optics = CSSTSLSPSFInterp(psf_pca_dir, band=b, chip_id=chip_id, split_x=split)
    distortion = CSSTFieldDistortion(chip_id=chip_id) if apply_field_distortion else None
    if distortion is not None:
        prov['field_distortion'] = distortion.provenance()
    if optics is not None:
        prov['optics'] = optics.provenance()

    return CSSTInstrumentPreset(
        name=preset,
        band=b,
        chip_id=chip_id,
        ccd_shape_yx=(9232, 9216),
        pixel_scale_arcsec=pixel_scale,
        area_cm2=area_cm2,
        exposure_time_s=float(exposure_time_s),
        n_exposures=int(n_exposures),
        read_noise_per_exp_e=rn_per_exp,
        dark_current_e_s_pix=0.02,
        full_well_e=90000.0,
        split_x=split,
        psf_sigma_x_pix=float(sigma_x),
        psf_sigma_y_pix=float(sigma_y),
        sky_rate_e_s_pix=float(sky_rate),
        left_conf_path=left_conf,
        right_conf_path=right_conf,
        response_directory=resp_dir,
        response_overrides=overrides,
        third_order_scale=float(third_order_scale),
        provenance=prov, optics_override=optics, field_distortion=distortion,
    )


def _simulation_window(components, orders, source_xy, sampling, distortion, padding):
    boxes = [component_bounds(component, order.response, order.optics, order.geometry, source_xy,
                              sampling, field_distortion=distortion, order_num=order.order)
             for order in orders for component in components]
    left, bottom, right, top = zip(*boxes)
    px, py = map(int, padding)
    origin = (min(left)-px, min(bottom)-py)
    return origin, (max(top)+py-origin[1], max(right)+px-origin[0])


def simulate_parametric_galaxy(
    *,
    band='GI',
    preset='csst_msc_v3',
    orders=(0, 1, 2, 3),
    side='right',
    source_xy=(6450.0, 4616.0),
    re_arcsec=0.6,
    sersic_n=1.0,
    axis_ratio=None,
    pa_deg=90.0,
    inclination_deg=60.0,
    vmax_km_s=200.0,
    rt_over_re=0.6,
    rt_pixel: float | None = None,
    rt_reference: str = 'star',
    rotation_profile='arctan',
    v_sys_km_s=0.0,
    sigma_v_km_s=35.0,
    redshift=0.20,
    ab_mag=19.0,
    line_complex='Halpha_NII',
    line_flux_erg_cm2_s=None,
    rest_ew_A=80.0,
    nii_to_ha=0.35,
    sii_to_ha=0.30,
    sii_doublet_ratio=1.2,
    balmer_absorption_ew_rest_A: float = 0.0,
    balmer_absorption_sigma_v_km_s: float = 120.0,
    oiii_to_hb=3.0,
    gas_re_scale=1.0,
    gas_pa_offset_deg=0.0,
    continuum_spectrum=None,
    n_exposures=4,
    exposure_time_s=150.0,
    psf_mode='cess_ree80',
    chip_id: int | None = None,
    psf_fits_path=None,
    psf_pca_dir=None,
    apply_field_distortion: bool = False,
    field_aberration_strength: float = 1.0,
    adaptive_spatial: bool = False,
    seed=20261127,
    sampling=Sampling(),
    pad_xy=(60, 40),
):
    """High-level one-call multi-order 2D slitless spectrum simulator for a galaxy.

    Generates orders 0 through +2/+3 (and optionally -1/-2) on an automatically
    sized canvas bracketing all requested orders, returning ``(scene, order_images,
    provenance, preset_obj)``.
    """
    if rt_reference not in ('star', 'gas'):
        raise ValueError("rt_reference must be 'star' or 'gas'")
    if not np.isfinite(balmer_absorption_ew_rest_A) or balmer_absorption_ew_rest_A < 0:
        raise ValueError('Balmer absorption EW must be finite and nonnegative')
    if adaptive_spatial:
        sampling = replace(sampling, adaptive_spatial=True)
    inst = get_csst_preset(
        band=band, preset=preset, n_exposures=n_exposures,
        exposure_time_s=exposure_time_s, psf_mode=psf_mode,
        chip_id=chip_id, psf_fits_path=psf_fits_path, psf_pca_dir=psf_pca_dir,
        apply_field_distortion=apply_field_distortion, field_aberration_strength=field_aberration_strength,
    )
    re_pix = float(re_arcsec) / inst.pixel_scale_arcsec
    q = float(math.cos(math.radians(inclination_deg))) if axis_ratio is None else float(axis_ratio)
    q = max(0.08, min(1.0, q))

    morph_star = Sersic(re_pixel=re_pix, n=float(sersic_n), axis_ratio=q, pa_deg=float(pa_deg))
    morph_gas = Sersic(
        re_pixel=re_pix * float(gas_re_scale),
        n=float(sersic_n),
        axis_ratio=q,
        pa_deg=float(pa_deg) + float(gas_pa_offset_deg),
    )

    # Continuum component
    if continuum_spectrum is None:
        fnu_ujy = 10.0 ** ((23.9 - float(ab_mag)) / 2.5)
        cont_spec = Spectrum(
            [1500.0, 20000.0],
            [fnu_ujy, fnu_ujy],
            {'kind': 'flat_fnu', 'ab_mag': float(ab_mag)},
        )
    else:
        cont_spec = continuum_spectrum
        fnu_ujy = None

    unabsorbed = cont_spec
    if balmer_absorption_ew_rest_A > 0:
        rest = {'Halpha': 6562.80, 'Halpha_NII': 6562.80, 'Halpha_NII_SII': 6562.80,
                'OIII_Hbeta': 4861.33}.get(line_complex)
        if rest is None:
            raise ValueError('Balmer absorption requires an Halpha or Hbeta complex')
        sigma = balmer_absorption_sigma_v_km_s
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError('Balmer absorption velocity width must be positive and finite')
        stretch = (1.+redshift)*(1.+v_sys_km_s/C_KMS)
        center = rest*stretch
        width = center*sigma/C_KMS
        # A Gaussian absorption cannot remove more than the local continuum.
        max_ew = math.sqrt(2.*math.pi)*width/stretch
        depth = min(1., balmer_absorption_ew_rest_A/max_ew)
        knots = center + np.linspace(-8., 8., 129)*width
        lo, hi = cont_spec.wave_A[[0, -1]]
        wave = np.unique(np.r_[cont_spec.wave_A, knots[(knots > lo) & (knots < hi)]])
        flux = np.interp(wave, cont_spec.wave_A, cont_spec.fnu_ujy)
        flux *= 1.-depth*np.exp(-.5*((wave-center)/width)**2)
        cont_spec = Spectrum(wave, flux, dict(cont_spec.provenance,
            balmer_absorption_center_A=center, balmer_absorption_ew_rest_A=depth*max_ew,
            balmer_absorption_sigma_v_km_s=sigma))

    components = [Component(morphology=morph_star, spectrum=cont_spec, rotation=None, sigma_v_km_s=0.0, name='continuum')]

    # Emission line complex with rotation
    if line_complex is not None:
        primary_rest = {'Halpha': 6562.80, 'Halpha_NII': 6562.80, 'Halpha_NII_SII': 6562.80, 'OIII_Hbeta': 5006.84, 'OII': 3727.4}[line_complex]
        wave_obs = primary_rest * (1.0 + float(redshift))
        if line_flux_erg_cm2_s is None:
            # F_line = f_lambda * EW_obs = (c / lambda^2) * f_nu * EW_rest * (1 + z)
            fnu_line = fnu_ujy if fnu_ujy is not None else float(np.interp(wave_obs, unabsorbed.wave_A, unabsorbed.fnu_ujy))
            f_line = fnu_line * 1e-29 * (2.99792458e18 / wave_obs ** 2) * float(rest_ew_A) * (1.0 + float(redshift))
        else:
            f_line = float(line_flux_erg_cm2_s)
        if rt_pixel is None:
            reference = morph_star if rt_reference == 'star' else morph_gas
            rt_pixel = max(0.25, reference.re_pixel * float(rt_over_re))
        rot = Rotation(
            vmax_km_s=float(vmax_km_s),
            rt_pixel=float(rt_pixel),
            inclination_deg=float(inclination_deg),
            systemic_velocity_km_s=float(v_sys_km_s),
            profile=rotation_profile,
        )
        components.extend(make_line_complex_components(
            morph_gas,
            redshift=redshift,
            primary_flux_erg_cm2_s=f_line,
            complex_name=line_complex,
            nii_to_ha=nii_to_ha,
            sii_to_ha=sii_to_ha,
            sii_doublet_ratio=sii_doublet_ratio,
            oiii_to_hb=oiii_to_hb,
            rotation=rot,
            sigma_v_km_s=sigma_v_km_s,
        ))

    factory = inst.make_order_factory(orders=orders, side=side)
    order_list = factory(source_xy)
    origin, shape_yx = _simulation_window(components, order_list, source_xy, sampling,
                                          inst.field_distortion, pad_xy)
    galaxy = Galaxy('parametric_galaxy', tuple(float(v) for v in source_xy), tuple(components))
    scene, order_images, prov = render_observation(
        [galaxy],
        factory,
        shape_yx=shape_yx,
        origin_xy=origin,
        area_cm2=inst.area_cm2,
        total_time_s=inst.total_exposure_s,
        background_electrons=inst.total_background_e,
        read_noise_electrons=inst.total_read_noise_e,
        seed=seed,
        sampling=sampling,
        save_order_images=True, field_distortion=inst.field_distortion,
    )
    prov['preset'] = inst.provenance
    prov['band'] = inst.band
    if balmer_absorption_ew_rest_A > 0:
        prov['balmer_absorption'] = {k: v for k, v in cont_spec.provenance.items()
                                     if k.startswith('balmer_absorption_')}
    return scene, order_images, prov, inst


def load_cess_1d_source(
    product_path,
    row,
    *,
    band='GI',
    input_path=None,
    sed_dataset=None,
    re_definition='circularized',
    use_model_flux=True,
    pad_wave_range_A=(1500.0, 20000.0),
    linked_rows=None,
    use_tractor_morphology=False,
    tractor_row=None,
    pixel_scale_arcsec=.074,
    rng=None,
    numeric_type_map=None,
):
    """Load one galaxy (SED + morphology + redshift + sky coords) from a CESS 1D HDF5 product.

    Two modes:
    - If ``input_path`` (the original BayeSED HDF5) is supplied, verifies SHA256/ID
      lineage via ``link_product`` and returns the pristine pre-convolved intrinsic SED.
    - If ``input_path`` is omitted, reads the standalone CESS 1D noiseless spectrum
      (``spectra/{band}/flux_ujy_model`` or ``flux_ujy``) directly, padding out-of-band
      wavelengths with zeros and recording an explicit provenance note that 1D LSF
      broadening was already applied upstream.
    """
    import h5py

    product = Path(product_path).expanduser().resolve(strict=True)
    if linked_rows is not None and (input_path is None or linked_rows.product_path != product
                                    or linked_rows.input_path != Path(input_path).expanduser().resolve()):
        raise ValueError('linked_rows must refer to the requested raw input and CESS product')
    with h5py.File(product, 'r') as h:
        # Support both schema 3.0 ('catalog/parameters_desi') and legacy flat layout
        cat = h['catalog'] if 'catalog' in h else h
        ds = cat['parameters_desi']
        raw_cols = ds.attrs.get('columns', ds.attrs.get('name', []))
        cols = [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in raw_cols]
        if not cols:
            cols = ['RA', 'Dec', 'z_best', 'MAG_G', 'MAG_R', 'MAG_Z', 'n', 'Re', 'PA', 'baratio', 'str_mass']
        vals = dict(zip(cols, ds[int(row)].astype(float)))
        raw_id = cat['ID'][int(row)]
        source_id = raw_id.decode('utf-8').strip() if isinstance(raw_id, (bytes, np.bytes_)) else str(raw_id)

        if input_path is None:
            spec_grp = h[f'spectra/{band}'] if f'spectra/{band}' in h else h[band]
            wave = np.asarray(spec_grp['wave'][:], float)
            flux_key = 'flux_ujy_model' if (use_model_flux and 'flux_ujy_model' in spec_grp) else 'flux_ujy'
            flux = np.asarray(spec_grp[flux_key][int(row)], float)
            flux = np.where(np.isfinite(flux) & (flux > 0), flux, 0.0)
            # Pad endpoints with zero so multi-order response tables never raise out-of-range errors
            if pad_wave_range_A is not None:
                lo_pad, hi_pad = pad_wave_range_A
                if wave[0] > lo_pad + 1.0:
                    wave = np.concatenate([[lo_pad, wave[0] - 0.5], wave])
                    flux = np.concatenate([[0.0, 0.0], flux])
                if wave[-1] < hi_pad - 1.0:
                    wave = np.concatenate([wave, [wave[-1] + 0.5, hi_pad]])
                    flux = np.concatenate([flux, [0.0, 0.0]])
            spectrum = Spectrum(wave, flux, {
                'source': 'standalone_cess_1d_product',
                'product_path': str(product),
                'product_row': int(row),
                'source_id': source_id,
                'band': band,
                'dataset': flux_key,
                'lsf_warning': '1D CESS product already includes upstream LSF/morphology smoothing; provide input_path for intrinsic BayeSED SED',
            })
        else:
            linked = linked_rows if linked_rows is not None else link_product(input_path, product)
            spectrum = linked.spectrum(int(row), sed_dataset=sed_dataset)
            if spectrum is None:
                raise ValueError(f'CESS product row {row} is flagged invalid (data_mask==2)')

    extra = {}
    if use_tractor_morphology:
        tractor = parse_tractor_morphology(
            vals if tractor_row is None else tractor_row, pixel_scale_arcsec=pixel_scale_arcsec,
            rng=rng, numeric_type_map=numeric_type_map)
        morphology = tractor.morphology
        extra['tractor_morphology'] = tractor
    else:
        q = float(np.clip(vals.get('baratio', 0.6), 0.1, 1.0))
        n_sersic = float(np.clip(vals.get('n', 1.0), 0.2, 8.0))
        re_raw = float(vals.get('Re', 5.0))
        re_pix = re_raw / math.sqrt(q) if re_definition == 'circularized' else re_raw
        re_pix = max(0.5, re_pix)
        pa_deg = float(vals.get('PA', 0.0))
        morphology = Sersic(re_pixel=re_pix, n=n_sersic, axis_ratio=q, pa_deg=pa_deg)
    return {
        **extra,
        'source_id': source_id,
        'row': int(row),
        'ra_deg': float(vals.get('RA', 0.0)),
        'dec_deg': float(vals.get('Dec', 0.0)),
        'redshift': float(vals.get('z_best', 0.2)),
        'mag_g': float(vals.get('MAG_G', np.nan)),
        'mag_r': float(vals.get('MAG_R', np.nan)),
        'mag_z': float(vals.get('MAG_Z', np.nan)),
        'morphology': morphology,
        'spectrum': spectrum,
    }


def simulate_from_cess_1d(
    product_path,
    row,
    *,
    band='GI',
    preset='csst_msc_v3',
    input_path=None,
    orders=(0, 1, 2, 3),
    side='right',
    source_xy=(6450.0, 4616.0),
    inject_rotation=None,
    inject_line_complex=None,
    inject_line_flux_erg_cm2_s=None,
    sigma_v_km_s=35.0,
    n_exposures=4,
    exposure_time_s=150.0,
    psf_mode='cess_ree80',
    chip_id: int | None = None,
    psf_fits_path=None,
    psf_pca_dir=None,
    apply_field_distortion: bool = False,
    field_aberration_strength: float = 1.0,
    adaptive_spatial: bool = False,
    seed=20261127,
    sampling=Sampling(),
):
    """Generate a multi-order 2D slitless spectrum directly from a CESS 1D catalog row.

    Optionally overlays a rotating emission-line complex (e.g. ``Halpha_NII``)
    at the catalog galaxy's redshift and morphology.
    """
    src = load_cess_1d_source(product_path, row, band=band, input_path=input_path)
    if adaptive_spatial:
        sampling = replace(sampling, adaptive_spatial=True)
    inst = get_csst_preset(
        band=band, preset=preset, n_exposures=n_exposures, exposure_time_s=exposure_time_s,
        psf_mode=psf_mode,
        chip_id=chip_id, psf_fits_path=psf_fits_path, psf_pca_dir=psf_pca_dir,
        apply_field_distortion=apply_field_distortion, field_aberration_strength=field_aberration_strength,
    )
    components = [Component(
        morphology=src['morphology'],
        spectrum=src['spectrum'],
        rotation=None,
        sigma_v_km_s=0.0,
        name='cess_1d_sed',
    )]
    if inject_line_complex is not None and inject_line_flux_erg_cm2_s is not None:
        components.extend(make_line_complex_components(
            src['morphology'],
            redshift=src['redshift'],
            primary_flux_erg_cm2_s=inject_line_flux_erg_cm2_s,
            complex_name=inject_line_complex,
            rotation=inject_rotation,
            sigma_v_km_s=sigma_v_km_s,
        ))
    factory = inst.make_order_factory(orders=orders, side=side)
    order_list = factory(source_xy)
    origin, shape_yx = _simulation_window(components, order_list, source_xy, sampling,
                                          inst.field_distortion, (40, 30))
    galaxy = Galaxy(src['source_id'], tuple(float(v) for v in source_xy), tuple(components))
    scene, order_images, prov = render_observation(
        [galaxy], factory, shape_yx=shape_yx, origin_xy=origin,
        area_cm2=inst.area_cm2, total_time_s=inst.total_exposure_s,
        background_electrons=inst.total_background_e,
        read_noise_electrons=inst.total_read_noise_e,
        seed=seed, sampling=sampling, save_order_images=True, field_distortion=inst.field_distortion,
    )
    prov['cess_source'] = {k: v for k, v in src.items() if k not in ('morphology', 'spectrum')}
    prov['preset'] = inst.provenance
    return scene, order_images, prov, inst
