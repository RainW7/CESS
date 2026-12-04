"""CSST 2D slitless multi-order modeling, rotation-curve recovery, and CCD simulation.

Arrays use [y, x], coordinates are (x, y) in detector pixels, and integer
coordinates denote pixel centers. Renderers return noiseless expected electrons
for the declared area and total exposure plus a model/loss provenance dictionary.
"""
from .models import Spectrum, Response, LinearGeometry, legacy_linear_geometry
from .distortion import (
    CSSTChipGeometry, CSSTFieldDistortion, PolynomialGeometry, load_chip_geometry, load_polynomial_geometry,
)
from .psf2d import (
    PSFKernel2D, Kernel2DOptics, FITS2DPSFOptics, CSSTOpticalPSF, CSSTSLSPSFInterp, measure_psf_metrics,
    psf_wavefront_mismatch_metrics,
)
from .static import IntrinsicGaussian, GaussianOptics, render_gaussian
from .line import render_rotating_line
from .products import write_fits
from .source import (
    Sersic, Rotation, EmissionLine, Component, Sampling, adaptive_spatial_samples,
    spatial_samples, component_bounds, render_static_separable_fft,
    make_line_complex_components, render_component, render_component_subset,
)
from .orders import (
    SpectralOrder, InwardDispersion, DualGratingInwardDispersion,
    detect_beam_mapping, synthesize_higher_order, load_legacy_orders, reflected_geometry,
)
from .presets import (
    CSSTInstrumentPreset, get_csst_preset, simulate_parametric_galaxy,
    load_cess_1d_source, simulate_from_cess_1d,
)
from .kinematics import (
    FastMultiLineRenderer, extract_pv_curve,
    fit_kinematics_2d, fit_multiroll_kinematics_2d, score_kinematics_fit,
)
from .morphology import (
    ClumpSpec, ClumpyDiskSpec, generate_random_clumps, render_clumpy_emission_line,
    BulgeDiskSpec, effective_single_sersic, render_bulge_disk_continuum, build_bulge_disk_fit_templates,
    RadialNIIGradientSpec, effective_radial_nii_metrics, render_radial_nii_halpha,
)
from .extraction import extract_1d_spectrum, measure_0th_order_snr, compare_2d_extraction_to_cess1d
from .ccd_field import (
    DQ_OK, DQ_SATURATED, DQ_COSMIC_RAY, DQ_BAD_PIXEL, DQ_BAD_COLUMN, DQ_SPLIT_SEAM,
    CSSTDetectorEffects, apply_csst_detector_effects, CSST_SPECTROSCOPIC_CHIPS,
    FocalPlanePointingSpec, project_sky_to_12chips, simulate_12chip_pointing,
    PointingSpec, build_sky_catalog_from_cess,
    build_dense_pointing_catalog_from_cess, render_ccd_field, write_ccd_field_fits,
)
from .crowding import (
    build_contamination_mask, build_contaminant_slope_basis, extract_target_cutout_and_contaminants,
    fit_crowded_kinematics_2d, fit_crowded_multiroll_kinematics_2d,
)
from .forecast import (
    LINE_BAND_SPECS, cosmo_distances_mpc, assign_tully_fisher_kinematics,
    extract_cess_catalog_emission_population, fit_tully_fisher_relation,
    compare_tully_fisher_bias, compute_survey_yield_forecast,
)

__all__ = [
    "DQ_OK", "DQ_SATURATED", "DQ_COSMIC_RAY", "DQ_BAD_PIXEL", "DQ_BAD_COLUMN", "DQ_SPLIT_SEAM",
    "CSSTDetectorEffects", "apply_csst_detector_effects", "CSST_SPECTROSCOPIC_CHIPS",
    "FocalPlanePointingSpec", "project_sky_to_12chips", "simulate_12chip_pointing",
    "extract_1d_spectrum", "measure_0th_order_snr", "compare_2d_extraction_to_cess1d",
    "ClumpSpec", "ClumpyDiskSpec", "generate_random_clumps", "render_clumpy_emission_line",
    "BulgeDiskSpec", "effective_single_sersic", "render_bulge_disk_continuum", "build_bulge_disk_fit_templates",
    "RadialNIIGradientSpec", "effective_radial_nii_metrics", "render_radial_nii_halpha",
    "CSSTChipGeometry", "CSSTFieldDistortion", "PolynomialGeometry", "load_chip_geometry",
    "load_polynomial_geometry", "PSFKernel2D", "Kernel2DOptics", "FITS2DPSFOptics",
    "CSSTOpticalPSF", "CSSTSLSPSFInterp", "measure_psf_metrics", "adaptive_spatial_samples",
    "psf_wavefront_mismatch_metrics", "build_contamination_mask", "build_contaminant_slope_basis",
    "extract_target_cutout_and_contaminants", "fit_crowded_kinematics_2d", "fit_crowded_multiroll_kinematics_2d",
    "spatial_samples", "component_bounds", "render_static_separable_fft", "reflected_geometry",
    "Spectrum", "Response", "LinearGeometry", "legacy_linear_geometry",
    "IntrinsicGaussian", "GaussianOptics", "render_gaussian",
    "render_rotating_line", "write_fits",
    "Sersic", "Rotation", "EmissionLine", "Component", "Sampling",
    "make_line_complex_components", "render_component", "render_component_subset",
    "SpectralOrder", "InwardDispersion", "DualGratingInwardDispersion",
    "detect_beam_mapping", "synthesize_higher_order", "load_legacy_orders",
    "CSSTInstrumentPreset", "get_csst_preset", "simulate_parametric_galaxy",
    "load_cess_1d_source", "simulate_from_cess_1d",
    "FastMultiLineRenderer", "extract_pv_curve",
    "fit_kinematics_2d", "fit_multiroll_kinematics_2d", "score_kinematics_fit",
    "PointingSpec", "build_sky_catalog_from_cess",
    "build_dense_pointing_catalog_from_cess", "render_ccd_field", "write_ccd_field_fits",
    "LINE_BAND_SPECS", "cosmo_distances_mpc", "assign_tully_fisher_kinematics",
    "extract_cess_catalog_emission_population", "fit_tully_fisher_relation",
    "compare_tully_fisher_bias", "compute_survey_yield_forecast",
]
