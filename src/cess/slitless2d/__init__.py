"""CSST 2D slitless multi-order modeling, rotation-curve recovery, and CCD simulation.

Arrays use [y, x], coordinates are (x, y) in detector pixels, and integer
coordinates denote pixel centers. Renderers return noiseless expected electrons
for the declared area and total exposure plus a model/loss provenance dictionary.
"""
from .models import Spectrum, Response, LinearGeometry, legacy_linear_geometry
from .distortion import (
    DistortionResidualSpec, measure_nominal_distortion_residuals,
    nominal_distortion_perturbation, stress_test_distortion_perturbation,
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
    line_complex_specs, validate_morphology_kinematics_consistency,
    make_line_complex_components, render_component, render_component_subset,
)
from .catalog_link import SEEDCAT2_TRACTOR_TYPE_MAP, TractorMorphology, parse_tractor_morphology
from .orders import (
    SpectralOrder, InwardDispersion, DualGratingInwardDispersion,
    detect_beam_mapping, synthesize_higher_order, load_legacy_orders, reflected_geometry,
)
from .presets import (
    CSSTInstrumentPreset, get_csst_preset, simulate_parametric_galaxy,
    load_cess_1d_source, simulate_from_cess_1d,
)
from .recentering import (
    dispersion_velocity_vector_pix_per_kms, shift_image_cubic,
    solve_blind_recentering, fit_blind_recentered_profile,
)
from .kinematics import (
    FastMultiLineRenderer, extract_pv_curve,
    fit_kinematics_2d, fit_multiroll_kinematics_2d, score_kinematics_fit,
)
from .diagnostics import (
    normalize_rng_key, deterministic_rng, detect_multimodal_profile,
    compute_soft_residual_z, SelectionRule, evaluate_selection_rule, calibrate_selection_rule,
    sign_aligned_velocity_error, summarize_kinematics_population, compare_methods_common_q,
)
from .emission_map import EmissionMapBasis, build_emission_map_basis, fit_shared_emission_map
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
from .multiband import select_valid_band_exposures, fit_multiband_kinematics_2d, calibrate_multiband_fpr
from .crowding import (
    galaxy_surface_density_per_deg2, stellar_surface_density_per_deg2, generate_realistic_crowding_field,
    build_contamination_mask, build_contaminant_slope_basis, extract_target_cutout_and_contaminants,
    fit_crowded_kinematics_2d, fit_crowded_multiroll_kinematics_2d,
)
from .forecast import (
    LINE_BAND_SPECS, cosmo_distances_mpc, assign_tully_fisher_kinematics,
    extract_cess_catalog_emission_population, fit_tully_fisher_relation,
    compare_tully_fisher_bias, compute_survey_yield_forecast,
)

__all__ = [
    "select_valid_band_exposures", "fit_multiband_kinematics_2d", "calibrate_multiband_fpr",
    "galaxy_surface_density_per_deg2", "stellar_surface_density_per_deg2", "generate_realistic_crowding_field",
    "DistortionResidualSpec", "measure_nominal_distortion_residuals",
    "nominal_distortion_perturbation", "stress_test_distortion_perturbation",
    "normalize_rng_key", "deterministic_rng", "detect_multimodal_profile",
    "compute_soft_residual_z", "SelectionRule", "evaluate_selection_rule", "calibrate_selection_rule",
    "sign_aligned_velocity_error", "summarize_kinematics_population", "compare_methods_common_q",
    "EmissionMapBasis", "build_emission_map_basis", "fit_shared_emission_map",
    "dispersion_velocity_vector_pix_per_kms", "shift_image_cubic",
    "solve_blind_recentering", "fit_blind_recentered_profile",
    "SEEDCAT2_TRACTOR_TYPE_MAP", "TractorMorphology", "parse_tractor_morphology",
    "line_complex_specs", "validate_morphology_kinematics_consistency",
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
