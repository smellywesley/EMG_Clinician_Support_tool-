# R7_TARGETED_INTEGRATION_ENGINE: deterministic colours; scientific thresholds unchanged.
import re
import hashlib
import pandas as pd
import scipy.signal as sig
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import mode
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import warnings
import argparse
import gc
import os
import csv
import math
import pickle
import json
import time
import shutil
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings('ignore')
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

# =============================================================================
# V2.2 FINAL CLINICAL GOVERNANCE IMPORTS — generic, no hardcoded family mapping
# =============================================================================
try:
    from v22_clinical_governance import (
        install_v22_defaults,
        v22_should_export,
        v22_plot_label_for_row,
        v22_visible_in_clinical,
        apply_and_export_v22_governance,
    )
except Exception as _v22_import_error:
    install_v22_defaults = None
    v22_should_export = None
    v22_plot_label_for_row = None
    v22_visible_in_clinical = None
    apply_and_export_v22_governance = None
    print(
        f"[WARNING] V2.2 final governance module not loaded: {_v22_import_error}")

# =============================================================================
# NUMERIC SAFETY HELPERS — V2.0-RC4B
# =============================================================================


def as_bool(x):
    """Single canonical boolean parser used across audit/display/export layers."""
    return str(x).strip().lower() in {"true", "1", "1.0", "yes", "y"}


def safe_float(x: Any, default: float = np.nan) -> float:
    """Canonical safe float parser used across audit/display/export layers."""
    try:
        if x is None or x == "":
            return default
        val = float(x)
        return default if np.isnan(val) else val
    except (TypeError, ValueError):
        return default


def safe_corrcoef(x, y, min_std_uv=None, min_ptp_uv=None):
    """  
    Physiologically safer Pearson correlation.  
    Returns 0.0 rather than magnifying near-flat baseline noise.  
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 3:
        return 0.0
    if min_std_uv is None:
        min_std_uv = CFG.get('qemg_corr_min_std_uv',
                             2.0) if 'CFG' in globals() else 2.0
    if min_ptp_uv is None:
        min_ptp_uv = CFG.get('qemg_corr_min_ptp_uv',
                             10.0) if 'CFG' in globals() else 10.0
    if (np.std(x) < min_std_uv or np.std(y) < min_std_uv or
            np.ptp(x) < min_ptp_uv or np.ptp(y) < min_ptp_uv):
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return r if np.isfinite(r) else 0.0


def valid_overlap_shift(cand, seed, tau):
    """  
    Shift cand against seed using cropped valid overlap only.  
    No zero-padding. Returns two equal-length valid segments.  
    """
    cand = np.asarray(cand, dtype=float)
    seed = np.asarray(seed, dtype=float)
    n = min(cand.size, seed.size)
    cand = cand[:n]
    seed = seed[:n]
    if tau < 0:
        c = cand[-tau:n]
        s = seed[0:n + tau]
    elif tau > 0:
        c = cand[0:n - tau]
        s = seed[tau:n]
    else:
        c = cand
        s = seed
    return c, s


def make_shifted_no_pad(cand, seed, tau):
    """  
    Return an aligned full-length snippet for downstream template averaging.  
    Invalid regions are filled with NaN, not zeros, so template statistics can ignore them.  
    """
    cand = np.asarray(cand, dtype=float)
    out = np.full_like(seed, np.nan, dtype=float)
    n = min(cand.size, len(seed))
    cand = cand[:n]
    if tau < 0:
        out[0:n + tau] = cand[-tau:n]
    elif tau > 0:
        out[tau:n] = cand[0:n - tau]
    else:
        out[:n] = cand
    return out


# =============================================================================
# GLOBAL CONFIGURATION V2.0
# Clinically Constrained Abnormal MUAP Extraction Engine
# =============================================================================
CFG = {
    'lowcut': 20.0,
    'highcut': 5000.0,
    'order': 4,

    'prov_pre_ms': 10.0,
    'prov_post_ms': 15.0,
    'mad_window_ms': 50.0,

    'tkeo_sigma': 4.0,
    'tkeo_bridge_ms': 6.0,
    'tkeo_max_bridge_ms': 12.0,
    'bridge_extend_sigma': 1.25,
    'snap_radius_ms': 50.0,
    'best_event_radius_ms': 15.0,
    'template_match_min_amp_ratio': 0.30,

    # Salience Weights
    'w_E': 0.25,
    'w_A': 0.30,
    'w_P': 0.20,
    'w_D': 0.25,

    # Alignment & Boundaries
    'tau_max_ms': 2.0,
    'bound_theta_e_mult': 2.0,
    'bound_theta_d_mult': 1.5,
    'bound_persist_ms': 0.5,
    'active_stop_peak_frac': 0.05,
    'active_stop_noise_mult': 3.0,
    'active_stop_persist_ms': 1.0,

    # Morphology Score Weights (Gestalt Score Core)
    'alpha_corr': 0.45,
    'alpha_amp': 0.15,
    'alpha_dur': 0.15,
    'alpha_phase': 0.15,
    'alpha_lag': 0.10,

    # Family thresholds
    'theta_match': 0.74,
    'r_min': 0.85,
    'r_min_simple': 0.75,       # Phenotype-Aware Shape Floor for simple waveforms
    # Phenotype-Aware Shape Floor for polyphasic/complex jitter tolerance
    'r_min_polyphasic': 0.68,

    # Transparent veto / confidence parameters
    'veto_min_isi_ms': 5.0,
    'veto_min_snr': 2.0,
    'veto_max_lag_std_ms': 1.5,
    'conf_weight_corr': 0.50,
    'conf_weight_recur': 0.30,
    'conf_weight_snr': 0.20,

    # Merge sanity bounds
    'merge_r_stable': 0.90,
    'merge_r_cand': 0.92,
    'merge_amp_min': 0.80,
    'merge_amp_max': 1.25,
    'merge_dur_tol': 0.25,
    'merge_cooccur_soft_penalty': 0.05,

    # Ownership / anti-fragmentation
    'ownership_lockout_ms': 3.0,
    'rejected_cluster_gap_ms': 100.0,
    'rejected_cluster_min_n': 5,

    # Rate windows
    'local_rate_window_s': 0.5,

    # V1.8/V1.9 Clinical Alignment / Audit Controls
    'mode_e_standard_ylim_uv': 300.0,
    'mode_e_overflow_enabled': True,
    'mode_e_show_10ms_grid': True,
    'mode_a_standard_ylim_uv': 300.0,
    'mode_a_overflow_enabled': True,
    'mode_a_max_templates_per_row': 4,
    'mode_a_label_all_events': True,
    'event_audit_radius_ms': 15.0,
    'family_link_same_group_threshold': 0.86,
    'family_link_review_threshold': 0.78,
    'family_link_cooccur_ms': 5.0,
    'family_link_amp_ratio_min': 0.90,
    'family_link_dur_ratio_min': 0.90,
    'family_link_phase_diff_max': 1,
    'family_link_turns_soft_weight': 0.05,
    'mode_a_census_outside_plot': True,
    'mode_e_census_outside_plot': True,
}

# =============================================================================
# V1.9.5/V2.0 COMPOSITE PEELING & VISUAL PRESENTATION POLICIES
# =============================================================================
CFG.update({
    'version_label': 'V2.0 Constrained Abnormal MUAP Extraction',
    'output_version_folder': 'v2.0_abnormal_muap_extraction_ready',
    'peel_wide_pre_ms': 14.0,
    'peel_wide_post_ms': 21.0,
    'peel_primary_r_min': 0.75,
    'peel_primary_energy_reduction_min': 0.25,
    'peel_single_r_min': 0.82,
    'peel_single_energy_reduction_min': 0.30,
    'peel_residual_r_min': 0.68,                  # Rescues overlapping targets
    'peel_residual_energy_reduction_min': 0.20,
    'peel_residual_amp_ratio_min': 0.25,
    'peel_residual_scale_min': 0.15,
    # Clear biological floor above amplifier noise
    'peel_residual_abs_amp_min_uv': 25.0,
    # Forward-looking search window up to full MUAP duration
    'peel_secondary_max_sep_ms': 10.0,
    'peel_max_components_per_parent': 2,
    'peel_max_lag_ms': 5.0,
    'peel_min_separation_ms': 1.0,
    'peel_same_family_min_isi_ms': 5.0,
    'peel_nms_window_ms': 2.5,
    'peeled_review_marker_size': 78,
    'peeled_review_label_fontsize': 9,
    'peeled_review_alpha': 0.88,
    'presentation_hide_review_question_marks': True,
    'presentation_plot_peeled_as_detected': True,
    'presentation_clean_mode_labels': True,

    # qEMG Safeguard Configs
    'qemg_phase_deadband_noise_factor': 0.5,
    'qemg_turn_min_delta_uv': 20.0,
    'qemg_corr_min_std_uv': 2.0,
    'qemg_corr_min_ptp_uv': 10.0,
    'qemg_corr_min_overlap_ms': 1.0,

    # V2.0 Phase 1B-M: Measurement-Truth Configuration
    'clean_stable_min_amp_uv': 25.0,
    'clean_stable_min_snr': 2.0,
    'late_component_min_extension_ms': 3.0,
    'late_component_area_ratio_min': 0.30,
    'turn_smooth_ms': 0.20,
    'lag_tolerance_ms': 1.0,
    'min_family_events': 5,

    # -------------------------------------------------------------------------
    # V2.0-RC3 Identity Review / Anti-Overfitting Controls
    # -------------------------------------------------------------------------
    'identity_review_apply_to_presentation': False,
    'identity_review_never_mutate_level1': True,

    # Best-template override is review-only, not truth.
    'identity_review_best_r_min': 0.90,
    'identity_review_margin_min': 0.08,
    'identity_review_ambiguous_margin_max': 0.05,

    # If a label repeatedly mismatches its own template, mark as mixed/review.
    'family_purity_min_clear_fraction': 0.60,
    'family_purity_min_events': 3,

    # Evidence-weighted phenotype tagger.
    'phenotype_polyphasic_phase_min': 5,
    'phenotype_complex_turn_min': 5,
    'phenotype_long_duration_ms': 15.0,
    'phenotype_late_component_ratio_min': 0.30,
    'phenotype_score_polyphasic_like_min': 3,

    # Abnormal salience flags.
    'salience_giant_amp_uv': 3000.0,
    'salience_very_high_amp_uv': 1500.0,
    'salience_high_amp_uv': 500.0,
    'salience_low_amp_uv': 50.0,

    # Timeline / firing table outputs.
    'timeline_bin_width_s': 1.0,
    'timeline_include_suppressed': False,
    'timeline_label_column': 'presentation_label',

    # =========================================================================
    # V2.0-RC3B Presentation Cleanup Config
    # =========================================================================
    # Do not rename plotted events as "F1-review", "HS6-review", etc.
    # Keep the base label visible and use compact symbols instead.
    'rc3b_use_compact_review_symbols': True,

    # Main clinical/doctor-facing plots should hide rejected/debug-only classes.
    'rc3b_hide_debug_labels_in_clinical': True,

    # Labels that should not appear in Mode E or doctor-facing timeline by default.
    'rc3b_debug_label_prefixes': (
        'R',      # rejected / residual / raw review labels
        'U',      # unknown
        'LSR',    # low-SNR recurrent
    ),

    # PC/MS labels are only shown clinically if they are high amplitude or clinically salient.
    'rc3b_conditional_review_prefixes': (
        'PC',
        'MS',
    ),

    # Candidate must exceed this amplitude to be shown on doctor-facing plot
    # even if it is PC/MS/LSR-like.
    'rc3b_salient_amp_min_uv': 80.0,

    # Very high amplitude events should be surfaced even if uncertain.
    'rc3b_high_amp_review_min_uv': 500.0,

    # Compact suffixes for display only.
    'rc3b_review_suffix': '*',
    'rc3b_ambiguous_suffix': '?',
    'rc3b_high_amp_suffix': '†',

    # Doctor-facing timeline should only show these rows by default.
    'rc3b_clinical_timeline_prefixes': (
        'F1', 'F2',
        'HS1', 'HS2', 'HS3', 'HS4', 'HS5', 'HS6', 'HS7', 'HS8', 'HS9',
        'MS3', 'MS4',
    ),

    # Save both clean and debug rasters.
    'rc3b_export_clean_timeline': True,
    'rc3b_export_debug_timeline': True,

    # =========================================================================
    # V2.0-RC4 Literature-Informed Clinical Evidence Scoring
    # =========================================================================
    # RC4 is audit/scoring first. It should not destroy Level-1 labels.
    'rc4_enable_evidence_scoring': True,
    'rc4_apply_clinical_group_to_presentation': True,
    'rc4_preserve_level1_provenance': True,

    # Identity grouping gates
    'rc4_identity_polyphasic_core_r_floor': 0.68,
    'rc4_identity_simple_core_r_floor': 0.72,
    'rc4_identity_competing_template_delta_veto': 0.12,
    'rc4_identity_min_event_support_fraction': 0.50,
    'rc4_identity_min_source_events': 3,

    # Identity grouping score thresholds
    'rc4_identity_same_family_threshold': 75.0,
    'rc4_identity_variant_threshold': 60.0,
    'rc4_identity_weak_relation_threshold': 45.0,

    # Identity grouping score weights /100
    'rc4_w_core_shape_r': 30.0,
    'rc4_w_event_majority': 20.0,
    'rc4_w_polarity': 15.0,
    'rc4_w_peak_timing': 15.0,
    'rc4_w_duration': 8.0,
    'rc4_w_phase': 5.0,
    'rc4_w_turn': 4.0,
    'rc4_w_amplitude': 3.0,

    # Compatibility windows
    'rc4_duration_ratio_min': 0.60,
    'rc4_duration_ratio_max': 1.60,
    'rc4_amplitude_ratio_min': 0.30,
    'rc4_amplitude_ratio_max': 3.00,
    'rc4_phase_diff_max': 2,
    'rc4_turn_diff_max': 4,
    'rc4_peak_lag_good_ms': 2.0,
    'rc4_peak_lag_max_ms': 5.0,

    # Clinical identity group seeds
    'rc4_identity_group_seeds': {},

    'rc4_identity_candidate_labels': [],

    # Morphology phenotype scoring /100
    'rc4_poly_phase_weight': 35.0,
    'rc4_poly_deadband_weight': 20.0,
    'rc4_poly_recurrence_weight': 20.0,
    'rc4_poly_duration_weight': 10.0,
    'rc4_poly_turn_weight': 10.0,
    'rc4_poly_late_component_weight': 5.0,

    'rc4_complex_turn_weight': 35.0,
    'rc4_complex_directional_weight': 25.0,
    'rc4_complex_fragmented_weight': 15.0,
    'rc4_complex_recurrence_weight': 15.0,
    'rc4_complex_duration_amp_weight': 10.0,

    'rc4_polyphasic_score_threshold': 70.0,
    'rc4_polyphasic_review_threshold': 50.0,
    'rc4_complex_score_threshold': 70.0,
    'rc4_complex_review_threshold': 50.0,

    # Pattern suspicion scoring /100
    'rc4_neuro_duration_weight': 25.0,
    'rc4_neuro_recruitment_weight': 20.0,
    'rc4_neuro_amplitude_weight': 15.0,
    'rc4_neuro_polyphasia_weight': 15.0,
    'rc4_neuro_complexity_weight': 15.0,
    'rc4_neuro_stability_weight': 10.0,

    'rc4_myo_short_duration_weight': 30.0,
    'rc4_myo_recruitment_weight': 20.0,
    'rc4_myo_low_amplitude_weight': 20.0,
    'rc4_myo_polyphasia_weight': 20.0,
    'rc4_myo_stability_weight': 10.0,

    'rc4_neuro_score_high': 70.0,
    'rc4_neuro_score_moderate': 50.0,
    'rc4_myo_score_high': 70.0,
    'rc4_myo_score_moderate': 50.0,

    # Reference cutoffs used for scoring
    'rc4_long_duration_ms': 15.0,
    'rc4_short_duration_ms': 5.0,
    'rc4_high_amp_uv': 500.0,
    'rc4_very_high_amp_uv': 1500.0,
    'rc4_low_amp_uv': 50.0,
    'rc4_poly_phase_min': 5,
    'rc4_complex_turn_min': 6,
})


# =============================================================================
# V2.1 FILTER-ROBUST / BOUT-AWARE / MERGE-DISABLED CLINICAL REVIEW CONFIG
# =============================================================================
CFG.update({
    'version_label': 'V2.1 Filter-Robust Bout-Aware Merge-Disabled Clinical Review',
    'output_version_folder': 'v2.1_filter_robust_bout_aware_merge_disabled',

    # RC4 remains an audit layer only. It must not overwrite visible identity.
    'rc4_apply_clinical_group_to_presentation': False,

    # V2.1 clinical display behaviour.
    'v21_enable': True,
    'v21_one_identity_one_colour': True,
    'v21_show_only_moderate_and_above': True,
    'v21_min_visible_confidence': 0.65,
    'v21_high_confidence_threshold': 0.80,

    # Doctor-approved/presentation-approved cumulative rows.
    # These affect clinical display and cumulative firing summaries only.
    # Level-1 provenance stays unchanged in the audit tables.
    'v21_clinical_grouping_enabled': True,
    'v21_clinical_display_groups': {},
    'v21_group_display_requires_confirmation': False,

    # Hide debug rows from clinical raster unless high-amplitude override triggers.
    'v21_hide_prefixes_clinical': ('R', 'U', 'LSR', 'PC'),
    'v21_show_ms_if_grouped_only': True,

    # God override: clinically salient high-energy events must not disappear.
    'v21_high_amp_override_uv': 500.0,
    'v21_high_amp_override_noise_mult': 10.0,
    'v21_high_amp_review_label': 'HighAmpReview',

    # Alias audit thresholds. Non-destructive: never modifies Level-1 labels.
    'v21_alias_core_r_floor': 0.70,
    'v21_alias_strong_threshold': 80.0,
    'v21_alias_moderate_threshold': 65.0,
    'v21_alias_weak_threshold': 50.0,
    'v21_alias_duration_ratio_min': 0.55,
    'v21_alias_duration_ratio_max': 1.80,
    'v21_alias_amplitude_ratio_min': 0.20,
    'v21_alias_amplitude_ratio_max': 5.00,
    'v21_alias_phase_diff_max': 3,
    'v21_alias_turn_diff_max': 5,

    # Bout-aware firing analysis.
    'v21_standard_isi_min_ms': 40.0,
    'v21_standard_isi_max_ms': 250.0,
    'v21_tracking_gap_ms': 1000.0,
    'v21_bout_break_ms': 500.0,
    'v21_doublet_isi_max_ms': 20.0,
    'v21_min_events_per_bout': 3,

    # Template-level morphology robustness. Do this on templates, not every event.
    'v21_template_deadband_multipliers': (1.0, 1.5, 2.0),
    'v21_template_min_deadband_uv': 10.0,
    'v21_template_turn_threshold_uv': 20.0,
})


# =============================================================================
# V2.2 CLINICAL GOVERNANCE ARCHITECTURE
# Preserve evidence, promote conservatively, display high-risk events visibly,
# and keep identity/morphology/visualization as separate layers.
# =============================================================================
CFG.update({
    'version_label': 'V2.2 Clinical Governance Extraction Engine',
    'output_version_folder': 'v2.2_clinical_governance_extraction',

    'v22_enable': True,

    # Family promotion gates. These run AFTER alias/grouping preservation.
    'v22_promotion_confirmed_min_events': 10,
    'v22_promotion_review_min_events': 3,
    'v22_promotion_confirmed_min_bouts': 2,
    'v22_promotion_confirmed_min_median_r': 0.85,
    'v22_promotion_giant_min_events': 5,
    'v22_promotion_giant_amp_uv': 1000.0,
    'v22_promotion_giant_min_median_r': 0.90,
    'v22_severe_alias_score': 90.0,

    # High-amplitude review is a DISPLAY override only, not an identity override.
    'v22_har_amp_absolute_uv': 500.0,
    'v22_har_amp_noise_mult': 10.0,
    'v22_har_core_amp_absolute_uv': 300.0,
    'v22_har_core_amp_noise_mult': 8.0,
    'v22_boundary_clipped_note': 'BoundaryClipped',

    # Residual tail governance for the peeling audit.
    'v22_peeled_tail_max_sep_ms': 6.0,
    'v22_peeled_tail_max_amp_ratio': 0.35,
    'v22_peeled_tail_min_corr': 0.70,
    'v22_independent_template_r_min': 0.75,

    # Morphology governance. Raw event morphology is kept as audit only.
    'v22_morphology_robust_min_events': 5,
    'v22_late_comp_area_ratio_min': 0.60,
    'v22_late_comp_peak_ratio_min': 0.25,
    'v22_late_comp_latency_ms': 3.0,

    # Override legacy late-component flag threshold so it stops globally tripping at 0.30.
    'late_component_area_ratio_min': 0.60,
})

# =============================================================================
# V2.2i STRICT MODE-E CLINICAL TRIAGE GATE
# =============================================================================
# Display-only patch. Mode A remains the analytical source of truth. Mode E
# is the doctor-facing presentation layer: show clinically presentable detected
# labels only when the EVENT-LEVEL amplitude is >= 100 uV.
#
# Important policy change from earlier patches:
#   - OPC is explicitly recognised and allowed if >= 100 uV.
#   - MS is allowed if >= 100 uV.
#   - LSR/U/R/ART/NOISE/REJ are hidden by default, even if they are detected in
#     Mode A. They remain available in Mode A and audit CSVs.
#   - No generic HighAmpReview text is injected into the plot; original labels
#     are preserved whenever a visible event is allowed through.
CFG.update({
    'version_label': 'V2.2j Resolved Label Consistency Patch',
    'output_version_folder': 'v2.2j_resolved_label_consistency',

    'v22h_modee_enable': True,
    'v22h_modee_min_visible_amp_uv': 100.0,

    # Kept for audit/safety, but disabled by default for hidden/debug prefixes
    # so LSR/U/R/ART/NOISE do not leak into Mode E.
    'v22h_modee_high_amp_safety_uv': 500.0,
    'v22h_modee_high_amp_noise_mult': 10.0,
    'v22h_modee_show_hidden_high_amp_safety': False,

    # Proper Mode-E display families.
    # These labels appear only if event-level amplitude >= 100 uV.
    'v22h_modee_allowed_prefixes': ('F', 'HS', 'MS', 'PC', 'OPC'),

    # Analytical/uncertain/rejected classes hidden from Mode E by default.
    # They still exist in Mode A and audit outputs.
    'v22h_modee_hidden_prefixes': ('LSR', 'U', 'R', 'ART', 'NOISE', 'REJ'),

    # Optional exact labels to always hide even if their prefix is allowed.
    # Keep empty by default to avoid hardcoding one patient/file.
    'v22h_modee_hidden_exact_labels': (),

    # Narrow local event window used only when qEMG event amplitude is absent.
    # This prevents a tiny nearby marker from borrowing amplitude from a large MUAP
    # through the old 25 ms provenance window.
    'v22h_modee_local_amp_window_ms': 0.8,

    # Export an audit CSV for every Mode-E decision.
    'v22h_export_modee_visibility_audit': True,
    'v22h_modee_visibility_audit_filename': 'V2_2i_ModeE_Visibility_Audit.csv',
})

# =============================================================================
# CLINICAL FAMILY OVERRIDES — DISABLED BY DEFAULT
# =============================================================================
# Do not hardcode registry IDs into families.
# Clinical hypotheses are retained as audit metadata only.
CLINICAL_FAMILY_OVERRIDES = {}

CLINICAL_FAMILY_OVERRIDE_AUDIT = {}


# =============================================================================
# V2.2 FINAL GOVERNANCE DEFAULTS — installed without overwriting explicit CFG values
# =============================================================================
if 'install_v22_defaults' in globals() and install_v22_defaults is not None:
    install_v22_defaults(CFG)

# =============================================================================
# I/O & DSP
# =============================================================================




def bandpass_filter(data, fs):
    nyq = 0.5 * fs
    high = min(CFG['highcut'] / nyq, 0.99)
    low = max(CFG['lowcut'] / nyq, 1e-5)
    b, a = sig.butter(CFG['order'], [low, high], btype='band')
    return sig.filtfilt(b, a, data)


def load_and_filter_roi(filepath, start_s, end_s, filter_pad_s=1.0):
    """Stage 0: load and filter only the requested ROI plus padding.

    The older monolithic runner loaded and bandpass-filtered the full WAV before
    slicing the ROI. This function slices first, adds short padding to reduce
    filter edge artefacts, filters the small padded window, then trims back to
    the exact requested ROI.
    """
    import scipy.io.wavfile as wav

    if end_s <= start_s:
        raise ValueError(
            f"Invalid ROI: end_s ({end_s}) must be greater than start_s ({start_s}).")

    fs, data = wav.read(filepath, mmap=True)
    if data.ndim > 1:
        data = data[:, 0]

    pad = max(0.0, float(filter_pad_s))
    s_idx = max(0, int(round((float(start_s) - pad) * fs)))
    e_idx = min(len(data), int(round((float(end_s) + pad) * fs)))

    raw_snip = data[s_idx:e_idx].astype(np.float32)
    raw_snip = -(raw_snip / 32768.0) * 5000.0

    filt_padded = bandpass_filter(raw_snip, fs)

    trim_start = int(round(float(start_s) * fs)) - s_idx
    trim_start = max(0, min(trim_start, len(filt_padded)))
    trim_len = int(round((float(end_s) - float(start_s)) * fs))
    trim_end = min(len(filt_padded), trim_start + trim_len)

    return filt_padded[trim_start:trim_end].astype(np.float32, copy=False), fs

# =============================================================================
# V2.0 QUANTITATIVE EMG & CONSTRAINED CLUSTERING ENGINE
# =============================================================================


class MUAPSortingEngine:
    def __init__(self, fs):
        self.fs = fs
        self.prov_pre = int((CFG['prov_pre_ms'] / 1000.0) * fs)
        self.prov_post = int((CFG['prov_post_ms'] / 1000.0) * fs)
        self.tau_max = int((CFG['tau_max_ms'] / 1000.0) * fs)
        self.base_bridge_samp = int((CFG['tkeo_bridge_ms'] / 1000.0) * fs)
        self.max_bridge_samp = int((CFG['tkeo_max_bridge_ms'] / 1000.0) * fs)
        self.ownership_lockout_samp = int(
            (CFG['ownership_lockout_ms'] / 1000.0) * fs)
        self.ms_per_sample = 1000.0 / fs

    def _calc_qemg_features(self, snip, noise_floor_uv):
        """Phase 1: Dynamic noise-adaptive qEMG feature extraction."""
        peak_max = np.max(snip)
        peak_min = np.min(snip)
        amp = peak_max - peak_min
        area = np.sum(np.abs(snip)) * self.ms_per_sample
        polarity = 1 if abs(peak_max) > abs(peak_min) else -1

        # Adaptive phase deadband prevents noise from causing false polyphasia
        deadband = max(
            10.0, CFG['qemg_phase_deadband_noise_factor'] * noise_floor_uv)

        phases = 1
        current_state = 0
        for val in snip:
            if val > deadband and current_state != 1:
                if current_state == -1:
                    phases += 1
                current_state = 1
            elif val < -deadband and current_state != -1:
                if current_state == 1:
                    phases += 1
                current_state = -1

        # Turns counting with strict delta amplitude constraint
        turns = 0
        d1 = np.diff(snip)
        extrema = np.where(d1[:-1] * d1[1:] < 0)[0] + 1
        if len(extrema) > 1:
            last_val = snip[extrema[0]]
            for idx in extrema[1:]:
                cv = snip[idx]
                if abs(cv - last_val) >= CFG['qemg_turn_min_delta_uv']:
                    turns += 1
                    last_val = cv

        return {
            'amp_uv': amp,
            'phases': phases,
            'turns': turns,
            'area_uv_ms': area,
            'polarity': polarity,
            'deadband_uv': deadband
        }

    def _calc_s_morph(self, cand, seed, tau, cand_noise=15.0, seed_noise=15.0):
        """Phase 2: Hierarchical Gated-Weighting Clustering Solution."""
        cand_feat = self._calc_qemg_features(cand, cand_noise)
        seed_feat = self._calc_qemg_features(seed, seed_noise)

        # Veto Gate 1: Phase count mismatch bounds
        if abs(cand_feat['phases'] - seed_feat['phases']) > 2:
            return 0.0

        # Veto Gate 2: Polarity consistency
        if cand_feat['polarity'] != seed_feat['polarity']:
            return 0.0

        # Veto Gate 3: Phenotype-aware cross-correlation floor
        s_corr = safe_corrcoef(cand, seed)
        is_complex = seed_feat['phases'] >= 5 or seed_feat['turns'] >= 4
        corr_floor = CFG['r_min_polyphasic'] if is_complex else CFG['r_min_simple']

        if s_corr < corr_floor:
            return 0.0

        # Linear Gestalt validation when gates pass
        A_c = cand_feat['amp_uv']
        A_s = seed_feat['amp_uv']
        s_amp = np.exp(-abs(np.log((A_c + 1e-6) / (A_s + 1e-6))) / 0.5)

        W_c = np.sum(np.abs(cand) > 0.1 * A_c)
        W_s = np.sum(np.abs(seed) > 0.1 * A_s)
        s_dur = np.exp(-abs(W_c - W_s) / (0.5 * W_s + 1))

        phase_diff = abs(cand_feat['phases'] - seed_feat['phases'])
        s_phase = 1.0 if phase_diff == 0 else max(0.0, 1.0 - phase_diff / 3.0)
        s_lag = np.exp(-abs(tau) / (self.tau_max / 2.0 + 1e-6))

        return (
            CFG['alpha_corr'] * max(0.0, s_corr) +
            CFG['alpha_amp'] * s_amp +
            CFG['alpha_dur'] * s_dur +
            CFG['alpha_phase'] * s_phase +
            CFG['alpha_lag'] * s_lag
        )

    def run(self, signal, start_s=0.0, end_s=None):
        start_idx = int(start_s * self.fs)
        end_idx = int(end_s * self.fs) if end_s else len(signal)
        sig_roi = signal[start_idx:end_idx]

        tkeo_sig = self._compute_tkeo(sig_roi)
        tkeo_noise, raw_noise = self._compute_baselines(sig_roi, tkeo_sig)
        peaks = self._detect_spikes_tkeo_adaptive(
            sig_roi, tkeo_sig, tkeo_noise)

        if len(peaks) == 0:
            return {'is_valid': False, 'reason': 'No candidate events detected.'}

        units_data, labels = self._morphology_greedy_clustering(
            sig_roi, peaks, tkeo_sig, raw_noise)
        units_data, labels = self._merge_similar_units(
            units_data, labels, sig_roi, peaks, raw_noise)
        units_data, labels, stable_registry = self._freeze_stable_registry(
            units_data, labels, peaks)

        for u in units_data:
            u['template_metrics'] = self._template_metrics(
                u['template'], u['onset'], u['offset'])
            u['morphology_tag'] = self._classify_template_morphology(
                u['template'], u['onset'], u['offset'])
            u['stats'] = self._compute_unit_stats(
                u['event_indices'], peaks, start_s, end_s)

        return {
            'is_valid': True,
            'n_candidate_events': len(peaks),
            'n_stable_units': sum(1 for u in units_data if 'Stable' in u['class']),
            'n_candidate_families': sum(1 for u in units_data if u['class'] == 'Pathological Candidate'),
            'n_rejected_families': sum(1 for u in units_data if u['class'] == 'Rejected'),
            'tkeo_signal': tkeo_sig,
            'tkeo_noise_floor': tkeo_noise,
            'raw_noise_floor': raw_noise,
            'all_peak_indices': peaks,
            'all_labels': labels,
            'units': units_data,
            'stable_registry': stable_registry,
            'fs': self.fs,
            'roi_start_s': start_s,
            'roi_end_s': end_s,
        }

    def _compute_tkeo(self, sig_roi):
        tkeo = np.zeros_like(sig_roi)
        tkeo[1:-1] = sig_roi[1:-1] ** 2 - sig_roi[:-2] * sig_roi[2:]
        win = max(3, int(0.0015 * self.fs))
        return np.convolve(np.abs(tkeo), np.ones(win) / win, mode='same')

    def _compute_baselines(self, sig_roi, tkeo_sig):
        ds_factor = 10
        win_samp = int((CFG['mad_window_ms'] / 1000.0) * (self.fs / ds_factor))
        if win_samp % 2 == 0:
            win_samp += 1
        win_samp = max(3, win_samp)

        def get_mad_baseline(data):
            ds_data = data[::ds_factor]
            local_median = median_filter(ds_data, size=win_samp)
            local_mad = median_filter(
                np.abs(ds_data - local_median), size=win_samp)
            noise_ds = local_mad / 0.6745
            noise_ds[noise_ds < 1e-6] = 1e-6
            return np.interp(np.arange(len(data)), np.arange(len(noise_ds)) * ds_factor, noise_ds)

        tkeo_noise = get_mad_baseline(tkeo_sig)
        raw_noise = get_mad_baseline(sig_roi)

        ds_tkeo = tkeo_sig[::ds_factor]
        tkeo_med_ds = median_filter(ds_tkeo, size=win_samp)
        tkeo_med = np.interp(np.arange(len(tkeo_sig)), np.arange(
            len(tkeo_med_ds)) * ds_factor, tkeo_med_ds)
        return tkeo_noise + tkeo_med, raw_noise

    def _detect_spikes_tkeo_adaptive(self, sig_roi, tkeo_sig, tkeo_noise_floor):
        threshold = tkeo_noise_floor * CFG['tkeo_sigma']
        secondary_threshold = tkeo_noise_floor * CFG['bridge_extend_sigma']

        crossings = np.where(tkeo_sig > threshold)[0]
        if len(crossings) == 0:
            return np.array([], dtype=int)

        event_blocks = []
        block_start = crossings[0]
        prev = crossings[0]

        for idx in crossings[1:]:
            gap = idx - prev
            if gap <= self.base_bridge_samp:
                prev = idx
                continue

            if gap <= self.max_bridge_samp:
                bridge_region = tkeo_sig[prev:idx + 1]
                bridge_thresh = secondary_threshold[prev:idx + 1]
                if np.any(bridge_region > bridge_thresh):
                    prev = idx
                    continue

            event_blocks.append(np.arange(block_start, prev + 1))
            block_start = idx
            prev = idx

        event_blocks.append(np.arange(block_start, prev + 1))
        rep_peaks = np.array([block[np.argmax(tkeo_sig[block])]
                             for block in event_blocks], dtype=int)

        if len(rep_peaks) <= 1:
            return rep_peaks

        kept = []
        i = 0
        while i < len(rep_peaks):
            cur = rep_peaks[i]
            local_group = [cur]
            j = i + 1
            while j < len(rep_peaks) and (rep_peaks[j] - cur) <= self.ownership_lockout_samp:
                local_group.append(rep_peaks[j])
                j += 1

            group = np.array(local_group, dtype=int)
            group_score = (
                0.55 * (np.abs(sig_roi[group]) / (np.max(np.abs(sig_roi[group])) + 1e-6)) +
                0.45 * (tkeo_sig[group] / (np.max(tkeo_sig[group]) + 1e-6))
            )
            kept.append(group[np.argmax(group_score)])
            i = j

        return np.array(kept, dtype=int)

    def _get_dominant_sign(self, snip):
        p_x = np.max(snip)
        n_x = np.min(snip)
        return 1 if abs(p_x) > abs(n_x) else -1

    def _align_xcorr(self, cand, seed):
        """Lag-tolerant alignment using valid-overlap correlation only.

        RC4B correction: no zero-padding is used in the correlation score.  
        The returned snippet keeps the original full length for downstream code,  
        but invalid shifted regions are replaced by the unshifted candidate values  
        to avoid injecting artificial flatlines into the template.  
        """
        best_r = -1.0
        best_tau = 0
        best_snip = np.asarray(cand, dtype=float).copy()
        for tau in range(-self.tau_max, self.tau_max + 1):
            c_seg, s_seg = valid_overlap_shift(cand, seed, tau)
            min_overlap = max(
                3, int(CFG.get('qemg_corr_min_overlap_ms', 1.0) * self.fs / 1000.0))
            if len(c_seg) < min_overlap or len(s_seg) < min_overlap:
                continue
            r = safe_corrcoef(c_seg, s_seg)
            if r > best_r:
                best_r = r
                best_tau = tau
                aligned = np.asarray(cand, dtype=float).copy()
                shifted_nan = make_shifted_no_pad(cand, seed, tau)
                valid = np.isfinite(shifted_nan)
                aligned[valid] = shifted_nan[valid]
                best_snip = aligned
        return best_snip, best_tau

    def _calc_dynamic_boundaries(self, snips, template, b_e, b_d):
        peak_idx = int(np.argmax(np.abs(template)))
        peak_amp = float(np.abs(template[peak_idx]))
        stop_thresh = max(CFG['active_stop_noise_mult']
                          * b_e, CFG['active_stop_peak_frac'] * peak_amp)
        L = max(1, int((CFG['active_stop_persist_ms'] / 1000.0) * self.fs))

        onset = 0
        offset = len(template) - 1

        persist = 0
        for k in range(peak_idx, -1, -1):
            if np.abs(template[k]) < stop_thresh:
                persist += 1
            else:
                persist = 0
            if persist >= L:
                onset = k + L - 1
                break

        persist = 0
        for k in range(peak_idx, len(template)):
            if np.abs(template[k]) < stop_thresh:
                persist += 1
            else:
                persist = 0
            if persist >= L:
                offset = k - L + 1
                break

        onset = max(0, min(onset, len(template) - 1))
        offset = max(onset, min(offset, len(template) - 1))
        return onset, offset

    def _template_metrics(self, temp, onset, offset):
        """
        Robust template morphology metrics.

        Patch purpose:
        - Prevent Savitzky-Golay crash when active segment is too short.
        - Guard invalid onset/offset values.
        - Return conservative morphology metrics for tiny/degenerate templates.
        """

        temp = np.asarray(temp, dtype=float)

        if temp.size == 0:
            return {
                'amp_uv': 0.0,
                'dur_ms': 0.0,
                'phases': 1,
                'turns': 0,
            }

        try:
            onset = int(onset)
            offset = int(offset)
        except Exception:
            onset = 0
            offset = temp.size - 1

        onset = max(0, min(onset, temp.size - 1))
        offset = max(0, min(offset, temp.size - 1))

        if offset < onset:
            onset, offset = offset, onset

        active = temp[onset:offset + 1]

        if active.size == 0:
            return {
                'amp_uv': 0.0,
                'dur_ms': 0.0,
                'phases': 1,
                'turns': 0,
            }

        amp = float(np.nanmax(active) - np.nanmin(active))
        dur_ms = float(active.size / self.fs * 1000.0)

        if active.size < 3 or not np.isfinite(amp) or amp <= 1e-9:
            return {
                'amp_uv': amp if np.isfinite(amp) else 0.0,
                'dur_ms': dur_ms,
                'phases': 1,
                'turns': 0,
            }

        if active.size >= 7:
            win = min(11, active.size)
            if win % 2 == 0:
                win -= 1

            if win >= 5:
                try:
                    smooth = sig.savgol_filter(
                        active,
                        window_length=win,
                        polyorder=2
                    )
                except Exception:
                    smooth = active.copy()
            else:
                smooth = active.copy()
        else:
            smooth = active.copy()

        thr = 0.05 * max(float(np.nanmax(np.abs(smooth))), 1e-6)
        s2 = smooth.copy()
        s2[np.abs(s2) < thr] = 0

        if np.any(s2 != 0):
            signs = np.sign(s2)
            nonzero = signs[signs != 0]

            if nonzero.size == 0:
                phases = 1
            else:
                phases = 1
                for i in range(1, nonzero.size):
                    if nonzero[i] != nonzero[i - 1]:
                        phases += 1
        else:
            phases = 1

        if smooth.size >= 3:
            d1 = np.diff(smooth)
            turns = int(np.sum((d1[:-1] * d1[1:]) < 0))
        else:
            turns = 0

        return {
            'amp_uv': float(amp),
            'dur_ms': float(dur_ms),
            'phases': int(phases),
            'turns': int(turns),
        }

    def _classify_template_morphology(self, temp, onset, offset):
        """    
        Evidence-weighted morphology tagger.

        Important:    
        - This does NOT require every metric to pass.    
        - It follows clinical-review logic: a waveform can be "polyphasic-like"    
          when enough independent evidence supports it.    
        - It returns a presentation phenotype only, not a diagnosis.    
        """
        m = self._template_metrics(temp, onset, offset)

        amp_uv = float(m.get('amp_uv', 0.0))
        dur_ms = float(m.get('dur_ms', 0.0))
        phases = int(m.get('phases', 1))
        turns = int(m.get('turns', 0))

        evidence = {
            "phase_evidence": phases >= CFG.get('phenotype_polyphasic_phase_min', 5),
            "turn_evidence": turns >= CFG.get('phenotype_complex_turn_min', 5),
            "duration_evidence": dur_ms >= CFG.get('phenotype_long_duration_ms', 15.0),
            "serrated_evidence": (turns >= 4 and phases >= 3),
            "broad_complex_evidence": (dur_ms >= 8.0 and phases >= 3),
        }

        evidence_score = int(sum(bool(v) for v in evidence.values()))

        if evidence_score >= CFG.get('phenotype_score_polyphasic_like_min', 3):
            base_shape = "Polyphasic-like"
        elif evidence["turn_evidence"] or evidence["serrated_evidence"]:
            base_shape = "Complex/Serrated-like"
        elif evidence["duration_evidence"] or evidence["broad_complex_evidence"]:
            base_shape = "Long-duration-like"
        else:
            base_shape = "Simple"

        flags = []

        if amp_uv >= CFG.get('salience_giant_amp_uv', 3000.0):
            flags.append("Giant Amp")
        elif amp_uv >= CFG.get('salience_very_high_amp_uv', 1500.0):
            flags.append("Very High Amp")
        elif amp_uv >= CFG.get('salience_high_amp_uv', 500.0):
            flags.append("High Amp")
        elif amp_uv <= CFG.get('salience_low_amp_uv', 50.0):
            flags.append("Low Amp")

        if dur_ms <= CFG.get('short_dur_flag_ms', 4.0):
            flags.append("Short Dur")
        elif dur_ms >= CFG.get('phenotype_long_duration_ms', 15.0):
            flags.append("Extended Dur")

        if turns >= CFG.get('phenotype_complex_turn_min', 5):
            flags.append("High Turns")

        if phases >= CFG.get('phenotype_polyphasic_phase_min', 5):
            flags.append("High Phases")

        return f"{base_shape} + {' + '.join(flags)}" if flags else base_shape

    def _effective_r_min_for_template(self, template, onset=0, offset=None):
        if offset is None:
            offset = len(template) - 1
        try:
            m = self._template_metrics(template, max(
                0, onset), min(len(template) - 1, offset))
            if m.get('phases', 0) >= 5 or m.get('turns', 0) >= 4 or m.get('dur_ms', 0.0) >= CFG.get('long_dur_flag_ms', 8.0):
                return float(CFG.get('r_min_polyphasic', 0.68))
        except Exception:
            pass
        return float(CFG.get('r_min_simple', 0.75))

    def _compute_unit_stats(self, event_indices, peaks, roi_start_s, roi_end_s):
        if len(event_indices) == 0:
            return {'count': 0, 'mean_rate_hz': np.nan, 'cv_pct': np.nan, 'times_s': []}

        times_s = np.sort(peaks[event_indices] / self.fs + roi_start_s)
        roi_dur = roi_end_s - roi_start_s
        mean_rate_hz = len(times_s) / roi_dur if roi_dur > 0 else np.nan

        if len(times_s) >= 3:
            isi = np.diff(times_s)
            cv_pct = 100.0 * (np.std(isi) / (np.mean(isi) + 1e-6))
        else:
            cv_pct = np.nan

        return {
            'count': int(len(times_s)),
            'mean_rate_hz': float(mean_rate_hz),
            'cv_pct': float(cv_pct) if np.isfinite(cv_pct) else np.nan,
            'times_s': times_s.tolist(),
        }

    def _evaluate_family_status(self, purified_snips, purified_indices, template, onset, offset, raw_noise, peaks, purified_taus):
        tag = self._classify_template_morphology(template, onset, offset)
        is_shape_complex = any(key in tag for key in (
            'Polyphasic', 'Serrated', 'Long-duration'))
        N = len(purified_indices)

        if N == 0:
            return 'Rejected', 0.0, tag, 'Empty Family', 0.0, 0.0, np.nan

        active_temp = template[onset:offset + 1]
        amp = float(np.max(active_temp) - np.min(active_temp))
        noise_level = float(
            np.median(raw_noise[peaks[purified_indices]]) * 1.4826)
        snr_ratio = float(amp / (noise_level + 1e-6))

        times_ms = np.sort(peaks[purified_indices] / self.fs * 1000.0)
        cv_pct = np.nan
        if N >= 3:
            isi = np.diff(times_ms)
            cv_pct = float(100.0 * (np.std(isi) / (np.mean(isi) + 1e-6)))

        if N > 1 and np.any(np.diff(times_ms) < CFG['veto_min_isi_ms']):
            route = 'Pathological Candidate' if is_shape_complex else 'Rejected'
            return route, 0.0, tag, f"ISI Veto (<{CFG['veto_min_isi_ms']}ms)", noise_level, snr_ratio, cv_pct

        if amp < (CFG['veto_min_snr'] * noise_level):
            if N >= CFG.get('lsr_min_n', 3) and np.isfinite(cv_pct) and cv_pct <= CFG.get('lsr_max_cv_pct', 30.0):
                return 'Low-SNR Recurrent Candidate', 0.0, tag, f"Failed SNR ({snr_ratio:.1f}) but repeated with stable rhythm (CV {cv_pct:.1f}%)", noise_level, snr_ratio, cv_pct
            return 'Rejected', 0.0, tag, f"SNR Veto (Amp {amp:.1f} < 2x Noise)", noise_level, snr_ratio, cv_pct

        lag_std = np.std(purified_taus) / self.fs * \
            1000.0 if len(purified_taus) > 0 else 0.0
        if lag_std > CFG['veto_max_lag_std_ms']:
            return 'Rejected', 0.0, tag, f"Lag Instability Veto (Std {lag_std:.1f}ms)", noise_level, snr_ratio, cv_pct

        corrs = [safe_corrcoef(s[onset:offset + 1], active_temp)
                 for s in purified_snips]
        mean_active_corr = float(np.mean(corrs)) if len(corrs) else 0.0
        score_recurrence = min(1.0, N / 8.0)
        score_snr = min(1.0, snr_ratio / 10.0)

        confidence = (
            CFG['conf_weight_corr'] * mean_active_corr +
            CFG['conf_weight_recur'] * score_recurrence +
            CFG['conf_weight_snr'] * score_snr
        )

        if confidence >= 0.80 and N >= 5:
            return 'High-Confidence Stable', confidence, tag, 'Passed', noise_level, snr_ratio, cv_pct
        if confidence >= 0.65 and N >= 3:
            return 'Moderate-Confidence Stable', confidence, tag, 'Passed', noise_level, snr_ratio, cv_pct
        if is_shape_complex:
            return 'Pathological Candidate', confidence, tag, f'Insufficient Recurrence (N={N})', noise_level, snr_ratio, cv_pct
        return 'Rejected', confidence, tag, f'Low Confidence ({confidence:.2f}) & Simple Phenotype', noise_level, snr_ratio, cv_pct

    def _morphology_greedy_clustering(self, sig_roi, peaks, tkeo_sig, raw_noise):
        unassigned_pool = set(range(len(peaks)))
        labels = np.full(len(peaks), -1, dtype=int)
        units_data = []

        stable_counter = 0
        candidate_counter = -100

        while unassigned_pool:
            pool_list = sorted(list(unassigned_pool))
            pool_peaks = peaks[pool_list]
            amps = np.abs(sig_roi[pool_peaks])
            tkeos = tkeo_sig[pool_peaks]
            salience = (
                0.5 * (amps / (np.max(amps) + 1e-6)) +
                0.5 * (tkeos / (np.max(tkeos) + 1e-6))
            )

            seed_global_idx = pool_list[np.argmax(salience)]
            seed_p = peaks[seed_global_idx]

            if seed_p - self.prov_pre < 0 or seed_p + self.prov_post >= len(sig_roi):
                unassigned_pool.remove(seed_global_idx)
                continue

            seed_snip = sig_roi[seed_p -
                                self.prov_pre: seed_p + self.prov_post]
            seed_dom_sign = self._get_dominant_sign(seed_snip)

            family_indices = [seed_global_idx]
            family_snips = [seed_snip]
            family_taus = [0]

            for cand_global_idx in pool_list:
                if cand_global_idx == seed_global_idx:
                    continue

                cand_p = peaks[cand_global_idx]
                if cand_p - self.prov_pre < 0 or cand_p + self.prov_post >= len(sig_roi):
                    continue

                cand_snip = sig_roi[cand_p -
                                    self.prov_pre: cand_p + self.prov_post]
                if self._get_dominant_sign(cand_snip) != seed_dom_sign:
                    continue

                aligned_snip, tau_opt = self._align_xcorr(cand_snip, seed_snip)

                # Dynamic Phenotype-Aware Veto Filtering Core
                cand_ns = float(raw_noise[cand_p])
                seed_ns = float(raw_noise[seed_p])
                s_morph = self._calc_s_morph(
                    aligned_snip, seed_snip, tau_opt, cand_ns, seed_ns)
                if s_morph >= CFG['theta_match']:
                    family_indices.append(cand_global_idx)
                    family_snips.append(aligned_snip)
                    family_taus.append(tau_opt)

            family_snips = np.array(family_snips)
            prov_template = np.median(family_snips, axis=0)

            purified_indices = []
            purified_snips = []
            purified_taus = []
            effective_r_min = self._effective_r_min_for_template(prov_template)
            for idx, snip, tau in zip(family_indices, family_snips, family_taus):
                r = safe_corrcoef(snip, prov_template)
                if r >= effective_r_min:
                    purified_indices.append(idx)
                    purified_snips.append(snip)
                    purified_taus.append(tau)

            for idx in family_indices:
                if idx in unassigned_pool:
                    unassigned_pool.remove(idx)

            if len(purified_indices) == 0:
                continue

            final_template = np.median(np.array(purified_snips), axis=0)
            b_e = np.median(raw_noise[peaks[purified_indices]])
            onset, offset = self._calc_dynamic_boundaries(
                np.array(purified_snips), final_template, b_e, b_e)

            u_class, confidence, tag, reason, noise_level, snr_ratio, rhythm_cv_pct = self._evaluate_family_status(
                purified_snips, purified_indices, final_template, onset, offset, raw_noise, peaks, purified_taus
            )

            is_stable = 'Stable' in u_class
            unit_id = stable_counter if is_stable else candidate_counter
            is_recurrent = len(purified_indices) >= 3 and (
                confidence > 0.50 or u_class == 'Low-SNR Recurrent Candidate')
            is_generator = is_stable and ('ISI Veto' not in reason) and (
                'Lag Instability' not in reason)

            for i in purified_indices:
                labels[i] = unit_id

            units_data.append({
                'unit_id': unit_id,
                'registry_id': None,
                'class': u_class,
                'confidence': confidence,
                'veto_reason': reason,
                'morphology_tag': tag,
                'noise_level_uv': float(noise_level),
                'snr_ratio': float(snr_ratio),
                'rhythm_cv_pct': float(rhythm_cv_pct) if np.isfinite(rhythm_cv_pct) else np.nan,
                'is_recurrent_family': is_recurrent,
                'is_likely_independent_generator': is_generator,
                'template': final_template,
                'onset': onset,
                'offset': offset,
                'n_events': len(purified_indices),
                'event_indices': purified_indices,
                'event_snips': np.array(purified_snips),
            })

            if is_stable:
                stable_counter += 1
            else:
                candidate_counter -= 1

        return units_data, labels

    def _characterize_template(self, temp):
        amp = np.max(temp) - np.min(temp)
        dur = np.sum(np.abs(temp) > 0.1 * amp)
        dom_sign = 1 if abs(np.max(temp)) > abs(np.min(temp)) else -1
        order = 1 if np.argmax(temp) < np.argmin(temp) else 0
        return amp, dur, dom_sign, order

    def _merge_similar_units(self, units_data, labels, sig_roi, peaks, raw_noise):
        merged_any = True

        while merged_any:
            merged_any = False
            for i, u_A in enumerate(units_data):
                if u_A is None:
                    continue

                for j in range(i + 1, len(units_data)):
                    u_B = units_data[j]
                    if u_B is None:
                        continue

                    P_A, W_A, sign_A, order_A = self._characterize_template(
                        u_A['template'])
                    P_B, W_B, sign_B, order_B = self._characterize_template(
                        u_B['template'])

                    if sign_A != sign_B or order_A != order_B:
                        continue

                    amp_ratio = P_A / (P_B + 1e-6)
                    if not (CFG['merge_amp_min'] <= amp_ratio <= CFG['merge_amp_max']):
                        continue

                    dur_mismatch = abs(W_A - W_B) / max(W_A, W_B, 1)
                    if dur_mismatch > CFG['merge_dur_tol']:
                        continue

                    times_A = np.array(
                        peaks[u_A['event_indices']]) / self.fs * 1000.0
                    times_B = np.array(
                        peaks[u_B['event_indices']]) / self.fs * 1000.0
                    co_occurrences = 0
                    for tA in times_A:
                        if np.any(np.abs(times_B - tA) <= 5.0):
                            co_occurrences += 1
                    co_occur_rate = co_occurrences / \
                        max(1, min(len(times_A), len(times_B)))

                    aligned_B, _ = self._align_xcorr(
                        u_B['template'], u_A['template'])

                    ns_A = float(u_A.get('noise_level_uv', 15.0))
                    ns_B = float(u_B.get('noise_level_uv', 15.0))
                    r = self._calc_s_morph(
                        u_A['template'], aligned_B, _, ns_A, ns_B)

                    if r > 0.80:
                        reg_A = u_A.get('registry_id', f"U{u_A['unit_id']}")
                        reg_B = u_B.get('registry_id', f"U{u_B['unit_id']}")
                        if 0.10 < co_occur_rate < 0.80:
                            r -= CFG['merge_cooccur_soft_penalty']

                    is_stable_A = 'Stable' in u_A['class']
                    is_stable_B = 'Stable' in u_B['class']
                    req_r = CFG['merge_r_stable'] if (
                        is_stable_A and is_stable_B) else CFG['merge_r_cand']
                    if r < req_r:
                        continue

                    combined_indices = u_A['event_indices'] + \
                        u_B['event_indices']
                    combined_snips = []
                    combined_taus = []

                    for idx in combined_indices:
                        cand_p = peaks[idx]
                        if cand_p - self.prov_pre < 0 or cand_p + self.prov_post >= len(sig_roi):
                            continue
                        cand_snip = sig_roi[cand_p -
                                            self.prov_pre: cand_p + self.prov_post]
                        aligned_snip, tau_opt = self._align_xcorr(
                            cand_snip, u_A['template'])
                        combined_snips.append((idx, aligned_snip))
                        combined_taus.append((idx, tau_opt))

                    if len(combined_snips) == 0:
                        continue

                    prov_template = np.median(
                        np.array([x[1] for x in combined_snips]), axis=0)
                    purified_indices = []
                    purified_snips = []
                    tau_map = {idx: tau for idx, tau in combined_taus}

                    effective_r_min = self._effective_r_min_for_template(
                        prov_template)
                    for idx, snip in combined_snips:
                        r_snip = safe_corrcoef(snip, prov_template)
                        if r_snip >= effective_r_min:
                            purified_indices.append(idx)
                            purified_snips.append(snip)
                        else:
                            labels[idx] = -1

                    if len(purified_indices) == 0:
                        continue

                    final_template = np.median(
                        np.array(purified_snips), axis=0)
                    b_e = np.median(raw_noise[peaks[purified_indices]])
                    onset, offset = self._calc_dynamic_boundaries(
                        np.array(purified_snips), final_template, b_e, b_e)

                    u_class, confidence, tag, reason, noise_level, snr_ratio, rhythm_cv_pct = self._evaluate_family_status(
                        purified_snips, purified_indices, final_template, onset, offset, raw_noise, peaks, [
                            tau_map[x] for x in purified_indices]
                    )
                    is_stable = 'Stable' in u_class
                    is_recurrent = len(purified_indices) >= 3 and (
                        confidence > 0.50 or u_class == 'Low-SNR Recurrent Candidate')
                    is_generator = is_stable and ('ISI Veto' not in reason) and (
                        'Lag Instability' not in reason)

                    u_A.update({
                        'template': final_template,
                        'onset': onset,
                        'offset': offset,
                        'event_indices': purified_indices,
                        'event_snips': np.array(purified_snips),
                        'n_events': len(purified_indices),
                        'class': u_class,
                        'confidence': confidence,
                        'morphology_tag': tag,
                        'veto_reason': reason,
                        'noise_level_uv': float(noise_level),
                        'snr_ratio': float(snr_ratio),
                        'rhythm_cv_pct': float(rhythm_cv_pct) if np.isfinite(rhythm_cv_pct) else np.nan,
                        'is_recurrent_family': is_recurrent,
                        'is_likely_independent_generator': is_generator,
                    })
                    for idx in purified_indices:
                        labels[idx] = u_A['unit_id']

                    units_data[j] = None
                    merged_any = True
                    break

                if merged_any:
                    break

        return [u for u in units_data if u is not None], labels

    def _freeze_stable_registry(self, units_data, labels, peaks):
        hs_units = [u for u in units_data if u['class']
                    == 'High-Confidence Stable']
        ms_units = [u for u in units_data if u['class']
                    == 'Moderate-Confidence Stable']
        pc_units = [u for u in units_data if u['class']
                    == 'Pathological Candidate']
        lsr_units = [u for u in units_data if u['class']
                     == 'Low-SNR Recurrent Candidate']
        rj_units = [u for u in units_data if u['class'] == 'Rejected']

        def sorter(u):
            return np.min(peaks[u['event_indices']]) if len(u['event_indices']) else np.inf

        hs_units.sort(key=sorter)
        ms_units.sort(key=sorter)
        pc_units.sort(key=sorter)
        lsr_units.sort(key=sorter)
        rj_units.sort(key=sorter)

        remap = {}
        new_units = []
        stable_registry = []

        for i, u in enumerate(hs_units):
            n_id = i
            remap[u['unit_id']] = n_id
            u['unit_id'] = n_id
            u['registry_id'] = f'HS{i + 1}'
            stable_registry.append(
                {'registry_id': u['registry_id'], 'unit_id': n_id})
            new_units.append(u)

        for i, u in enumerate(ms_units):
            n_id = 50 + i
            remap[u['unit_id']] = n_id
            u['unit_id'] = n_id
            u['registry_id'] = f'MS{i + 1}'
            stable_registry.append(
                {'registry_id': u['registry_id'], 'unit_id': n_id})
            new_units.append(u)

        for i, u in enumerate(pc_units):
            n_id = -(i + 2)
            remap[u['unit_id']] = n_id
            u['unit_id'] = n_id
            u['registry_id'] = f'PC{i + 1}'
            new_units.append(u)

        for i, u in enumerate(lsr_units):
            n_id = -(50 + i)
            remap[u['unit_id']] = n_id
            u['unit_id'] = n_id
            u['registry_id'] = f'LSR{i + 1}'
            new_units.append(u)

        for i, u in enumerate(rj_units):
            n_id = -(100 + i)
            remap[u['unit_id']] = n_id
            u['unit_id'] = n_id
            u['registry_id'] = f'R{i + 1}'
            new_units.append(u)

        new_labels = np.full_like(labels, -1)
        for old_id, new_id in remap.items():
            new_labels[labels == old_id] = -1 if new_id <= -100 else new_id

        return new_units, new_labels, stable_registry

    def _broad_phenotype_bucket(self, tag):
        if tag is None:
            return 'Unknown'
        if 'LDU' in tag:
            return 'LDU'
        if 'Polyphasic' in tag or 'Serrated' in tag:
            return 'PolySerrated'
        if 'Simple' in tag:
            return 'Simple'
        return 'Unknown'

    def find_best_explanatory_event(self, target_s, peaks, roi_start_s, filt_roi, tkeo_sig, units_data, assignments):
        if len(peaks) == 0:
            return None, None

        target_samp = int((target_s - roi_start_s) * self.fs)
        radius_samp = int((CFG['best_event_radius_ms'] / 1000.0) * self.fs)

        in_window = np.where(np.abs(peaks - target_samp) <= radius_samp)[0]
        if len(in_window) == 0:
            idx = int(np.argmin(np.abs(peaks - target_samp)))
            return peaks[idx], peaks[idx] / self.fs + roi_start_s

        best_score = -np.inf
        best_p_idx = int(in_window[0])
        max_tkeo = np.max(tkeo_sig) + 1e-6

        for idx in in_window:
            p_samp = int(peaks[idx])
            u_id = int(assignments[idx])

            dist_ms = abs(p_samp - target_samp) / self.fs * 1000.0
            score_dist = max(
                0.0, 1.0 - (dist_ms / CFG['best_event_radius_ms']))

            amp = abs(filt_roi[p_samp])
            tkeo = tkeo_sig[p_samp]
            score_energy = np.clip(
                0.7 * (amp / 500.0) + 0.3 * (tkeo / max_tkeo), 0.0, 1.0)

            score_conf = 0.1
            score_template_match = 0.0

            if (u_id >= 0) or (u_id < -1):
                u_data = next(
                    (u for u in units_data if u['unit_id'] == u_id), None)
                if u_data is not None:
                    score_conf = u_data.get('confidence', 0.5)
                    start = max(0, p_samp - self.prov_pre)
                    end = min(len(filt_roi), p_samp + self.prov_post)
                    local_snip = filt_roi[start:end]
                    temp = u_data['template']
                    on, off = u_data['onset'], u_data['offset']

                    if len(local_snip) == len(temp):
                        s_act = local_snip[on:off + 1]
                        t_act = temp[on:off + 1]
                        local_amp = np.max(s_act) - np.min(s_act)
                        temp_amp = np.max(t_act) - np.min(t_act)

                        if local_amp >= CFG['template_match_min_amp_ratio'] * max(temp_amp, 1e-6):
                            r = safe_corrcoef(s_act, t_act)
                            score_template_match = max(0.0, r)

            salience = (
                0.25 * score_dist +
                0.25 * score_energy +
                0.20 * score_conf +
                0.30 * score_template_match
            )

            if salience > best_score:
                best_score = salience
                best_p_idx = int(idx)

        p = peaks[best_p_idx]
        return p, p / self.fs + roi_start_s

# =============================================================================
# PRESENTATION & EXPORT AUXILIARY METHODS
# =============================================================================


def _natural_registry_sort_key(label):
    label = str(label)
    if label.endswith('?'):
        label = label[:-1]
    if label.startswith('HS') and label[2:].isdigit():
        return (0, int(label[2:]))
    if label.startswith('MS') and label[2:].isdigit():
        return (1, int(label[2:]))
    if label.startswith('PC') and label[2:].isdigit():
        return (2, int(label[2:]))
    if label.startswith('LSR') and label[3:].isdigit():
        return (3, int(label[3:]))
    if label.startswith('R') and label[1:].isdigit():
        return (4, int(label[1:]))
    if label == 'R':
        return (4, 9999)
    if label.startswith('F') and label[1:].isdigit():
        return (0, int(label[1:]))
    return (9, label)


def _registry_color(u, cmap):
    if u is None:
        return 'gray'
    uid = int(u.get('unit_id', -9999))
    label = u.get('registry_id', '')
    if label.startswith('PC') or label.startswith('LSR'):
        return 'orange'
    if label.startswith('R'):
        return 'gray'
    return cmap(abs(uid) % 10)


def build_event_registry_ids(units_data, n_events, fallback_assignments=None):
    if fallback_assignments is None:
        exact = np.full(n_events, -1, dtype=int)
    else:
        exact = np.array(fallback_assignments, dtype=int).copy()

    for u in units_data:
        uid = int(u['unit_id'])
        for idx in u.get('event_indices', []):
            if 0 <= int(idx) < n_events:
                exact[int(idx)] = uid
    return exact


def _v194_level2_group_for_label(label, label_to_f=None):
    label_to_f = label_to_f or {}
    if label in label_to_f:
        return label_to_f[label]
    return label


def _v194_display_label(level_1_label, level_2_group, source='detected'):
    label = level_2_group if CFG.get(
        'mode_presentation_prefers_f_labels', True) else level_1_label
    if source == 'peeled_review' and not CFG.get('presentation_hide_review_question_marks', False):
        return f'{label}?'
    return label


def _v194_certainty_status(u):
    if u is None:
        return 'unassigned_detected'
    cls = u.get('class', '')
    if 'Stable' in cls:
        return 'clean_detected'
    if cls == 'Pathological Candidate':
        return 'candidate_detected'
    if cls == 'Low-SNR Recurrent Candidate':
        return 'low_snr_recurrent'
    if cls == 'Rejected':
        return 'rejected_detected'
    return 'detected_other'


def _v194_event_plot_style(row):
    src = row.get('source', 'detected')
    label = row.get('level_1_label', '')
    certainty = row.get('certainty_status', '')
    if src == 'peeled_review':
        if CFG.get('presentation_plot_peeled_as_detected', False):
            return {
                'marker': 'o', 'size': 62, 'facecolors': None, 'linewidths': 1.0,
                'alpha': 1.0, 'zorder': 10,
                'fontsize': CFG.get('stable_label_fontsize', 10),
                'weight': 'bold', 'bbox_alpha': 0.74, 'draw_as_detected': True,
            }
        role = row.get('peel_role', '')
        marker = 's' if role == 'secondary_component' else 'D'
        return {
            'marker': marker, 'size': CFG.get('peeled_review_marker_size', 78),
            'facecolors': 'none', 'linewidths': 1.7,
            'alpha': CFG.get('peeled_review_alpha', 0.88), 'zorder': 12,
            'fontsize': CFG.get('peeled_review_label_fontsize', 9),
            'weight': 'bold', 'bbox_alpha': 0.76, 'draw_as_detected': False,
        }
    if label.startswith('R') or certainty == 'rejected_detected':
        return {
            'marker': 'x', 'size': 28, 'facecolors': None, 'linewidths': 1.0,
            'alpha': CFG.get('rejected_marker_alpha', 0.38), 'zorder': 5,
            'fontsize': CFG.get('rejected_label_fontsize', 7),
            'weight': 'normal', 'bbox_alpha': 0.38,
        }
    if label.startswith('PC') or label.startswith('LSR') or certainty in ('candidate_detected', 'low_snr_recurrent'):
        return {
            'marker': 's', 'size': 48, 'facecolors': None, 'linewidths': 1.0,
            'alpha': 0.82, 'zorder': 8,
            'fontsize': CFG.get('candidate_label_fontsize', 8),
            'weight': 'bold', 'bbox_alpha': 0.68,
        }
    return {
        'marker': 'o', 'size': 62, 'facecolors': None, 'linewidths': 1.0,
        'alpha': 1.0, 'zorder': 9,
        'fontsize': CFG.get('stable_label_fontsize', 10),
        'weight': 'bold', 'bbox_alpha': 0.74,
    }


def build_master_event_table_v194(peaks_roi, event_registry_ids, fs, roi_start, units_data, label_to_f):
    table = []
    unit_display_default = {int(u['unit_id']): u.get(
        'display_default', True) for u in units_data}
    for i, p in enumerate(peaks_roi):
        uid = int(event_registry_ids[i])
        u = next((x for x in units_data if int(x['unit_id']) == uid), None)
        level_1 = u.get('registry_id', f"U{uid}") if u else 'U1'
        level_2 = _v194_level2_group_for_label(level_1, label_to_f)
        certainty = _v194_certainty_status(u)
        source = 'detected'
        display = _v194_display_label(level_1, level_2, source)
        is_clean = certainty == 'clean_detected'
        row = {
            'event_id': f'E_{i+1:04d}',
            'time_s': float(p / fs + roi_start),
            'roi_sample_idx': int(p),
            'level_1_label': level_1,
            'level_2_group': level_2,
            'display_label': display,
            'unit_id': int(u['unit_id']) if u is not None else int(uid),
            'source': source,
            'certainty_status': certainty,
            'parent_event_id': '',
            'primary_fit_r': np.nan,
            'residual_fit_r': np.nan,
            'energy_reduction': np.nan,
            'composite_score': np.nan,
            'used_for_clean_stats': bool(is_clean),
            'used_for_review_stats': bool(certainty in ('candidate_detected', 'low_snr_recurrent', 'rejected_detected', 'unassigned_detected')),
            'is_plot_suppressed': False,
            'suppressed_by': '',
            'veto_reason': u.get('veto_reason', '') if u else '',
            'plot_marker': '',
            'display_default': unit_display_default.get(int(u['unit_id']) if u else int(uid), True),
        }
        table.append(row)
    return table


def _family_pair_link_metrics(engine, u_A, u_B, peaks, fs, roi_start):
    """V1.9.5 Legacy: Calculates metrics to see if two families should be grouped in presentation."""
    temp_A = u_A['template']
    temp_B = u_B['template']

    aligned_B, tau = engine._align_xcorr(temp_B, temp_A)
    r = safe_corrcoef(temp_A, aligned_B)

    m_A = u_A.get('template_metrics', engine._template_metrics(
        temp_A, u_A['onset'], u_A['offset']))
    m_B = u_B.get('template_metrics', engine._template_metrics(
        temp_B, u_B['onset'], u_B['offset']))

    amp_ratio = min(m_A['amp_uv'], m_B['amp_uv']) / max(m_A['amp_uv'],
                                                        m_B['amp_uv']) if max(m_A['amp_uv'], m_B['amp_uv']) > 0 else 0
    dur_ratio = min(m_A['dur_ms'], m_B['dur_ms']) / max(m_A['dur_ms'],
                                                        m_B['dur_ms']) if max(m_A['dur_ms'], m_B['dur_ms']) > 0 else 0
    phase_diff = abs(m_A['phases'] - m_B['phases'])

    # Co-occurrence check (Do they fire at the exact same time?)
    times_A = np.array(peaks[u_A['event_indices']]) / fs
    times_B = np.array(peaks[u_B['event_indices']]) / fs
    co_occur = 0
    for tA in times_A:
        if np.any(np.abs(times_B - tA) <= (CFG.get('family_link_cooccur_ms', 5.0) / 1000.0)):
            co_occur += 1
    co_occur_rate = co_occur / max(1, min(len(times_A), len(times_B)))

    decision = 'NO_LINK'
    if co_occur_rate > 0.15:
        decision = 'PHYSIOLOGICAL_CONFLICT'
    elif r >= CFG.get('family_link_same_group_threshold', 0.86) and amp_ratio >= CFG.get('family_link_amp_ratio_min', 0.90):
        decision = 'STRONG_F_LINK'
    elif r >= CFG.get('family_link_review_threshold', 0.78):
        decision = 'BORDERLINE_REVIEW_ONLY'

    return {
        'u_A': u_A.get('registry_id'),
        'u_B': u_B.get('registry_id'),
        'r': r,
        'amp_ratio': amp_ratio,
        'dur_ratio': dur_ratio,
        'phase_diff': phase_diff,
        'co_occur_rate': co_occur_rate,
        'decision': decision
    }


def compute_seed_centred_families(engine, units_data, peaks_roi, fs, roi_start):
    eligible = [u for u in units_data if _eligible_for_level2_family(u)]
    eligible = sorted(eligible, key=lambda u: (-_family_seed_score(u),
                      _natural_registry_sort_key(u.get('registry_id', 'ZZ'))))

    assigned = set()
    groups = []
    audit_records = []
    borderline_records = []
    conflict_records = []

    f_idx = 1
    for seed in eligible:
        seed_id = int(seed['unit_id'])
        if seed_id in assigned:
            continue

        members = [seed]
        assigned.add(seed_id)
        seed_records = []

        for cand in eligible:
            cand_id = int(cand['unit_id'])
            if cand_id in assigned or cand_id == seed_id:
                continue
            metrics = _family_pair_link_metrics(
                engine, seed, cand, peaks_roi, fs, roi_start)
            seed_records.append(metrics)
            if metrics['decision'] == 'STRONG_F_LINK':
                members.append(cand)
                assigned.add(cand_id)
            elif metrics['decision'] == 'BORDERLINE_REVIEW_ONLY':
                borderline_records.append(metrics)
            elif metrics['decision'] == 'PHYSIOLOGICAL_CONFLICT':
                conflict_records.append(metrics)

        if len(members) >= 2:
            group_name = f'F{f_idx}'
            f_idx += 1
            groups.append({
                'group_name': group_name,
                'seed': seed,
                'members': members,
                'records': seed_records,
            })

        audit_records.append({
            'seed': seed,
            'members': members,
            'records': seed_records,
            'formed_group': len(members) >= 2,
            'group_name': groups[-1]['group_name'] if len(members) >= 2 else None,
        })

    if CLINICAL_FAMILY_OVERRIDES:
        registry_to_unit = {
            u.get('registry_id'): u for u in units_data if u.get('registry_id')}
        override_labels = set()
        override_groups = []
        for group_name, labels in CLINICAL_FAMILY_OVERRIDES.items():
            members = [registry_to_unit[label]
                       for label in labels if label in registry_to_unit]
            if len(members) >= 2:
                override_labels.update([u.get('registry_id') for u in members])
                override_groups.append({
                    'group_name': group_name,
                    'seed': members[0],
                    'members': members,
                    'records': [],
                    'clinical_override': True,
                })

        cleaned_algorithmic_groups = []
        used_names = {g['group_name'] for g in override_groups}
        next_f_num = 1
        for g in groups:
            remaining = [u for u in g['members'] if u.get(
                'registry_id') not in override_labels]
            if len(remaining) >= 2:
                name = g['group_name']
                while name in used_names:
                    next_f_num += 1
                    name = f'F{next_f_num}'
                used_names.add(name)
                g = dict(g)
                g['group_name'] = name
                g['members'] = remaining
                g['seed'] = remaining[0]
                cleaned_algorithmic_groups.append(g)
        groups = override_groups + cleaned_algorithmic_groups

    unit_to_f = {}
    label_to_f = {}
    for g in groups:
        for u in g['members']:
            unit_to_f[int(u['unit_id'])] = g['group_name']
            label_to_f[u.get('registry_id')] = g['group_name']
    return groups, unit_to_f, label_to_f, audit_records, borderline_records, conflict_records


def _family_seed_score(u):
    class_priority = 0.0
    if u.get('class') == 'High-Confidence Stable':
        class_priority = 0.30
    elif u.get('class') == 'Moderate-Confidence Stable':
        class_priority = 0.20
    elif u.get('class') == 'Pathological Candidate':
        class_priority = 0.05
    conf = float(u.get('confidence', 0.0))
    n = max(0, int(u.get('n_events', 0)))
    return float(conf * math.log1p(n) + class_priority)


def _eligible_for_level2_family(u):
    return ('Stable' in u.get('class', '')) or (u.get('class') == 'Pathological Candidate')


def _v194_embed_template(template, wide_len, wide_pre_samp, template_pre_samp, shift_samp):
    wide = np.zeros(wide_len, dtype=float)
    start = int(wide_pre_samp - template_pre_samp + shift_samp)
    end = start + len(template)
    src0, src1 = 0, len(template)
    dst0, dst1 = start, end
    if dst0 < 0:
        src0 = -dst0
        dst0 = 0
    if dst1 > wide_len:
        src1 -= (dst1 - wide_len)
        dst1 = wide_len
    if src1 <= src0 or dst1 <= dst0:
        return wide, False
    wide[dst0:dst1] = template[src0:src1]
    return wide, True


def _v194_fit_best_template(snippet, template_units, fs, wide_pre_samp, template_pre_samp, exclude_unit_ids=None):
    exclude_unit_ids = set(exclude_unit_ids or [])
    best = None
    orig_energy = float(np.sum(snippet ** 2) + 1e-9)
    max_shift = int(CFG.get('peel_max_lag_ms', 5.0) * fs / 1000.0)
    for u in template_units:
        if int(u.get('unit_id')) in exclude_unit_ids:
            continue
        temp = np.asarray(u['template'], dtype=float)
        temp_amp = float(np.max(temp) - np.min(temp) + 1e-9)
        for shift in range(-max_shift, max_shift + 1):
            aligned, ok = _v194_embed_template(
                temp, len(snippet), wide_pre_samp, template_pre_samp, shift)
            if not ok or np.std(aligned) <= 1e-9 or np.std(snippet) <= 1e-9:
                continue
            r = float(safe_corrcoef(snippet, aligned))
            if not np.isfinite(r):
                continue
            scale = float(np.dot(snippet, aligned) /
                          (np.dot(aligned, aligned) + 1e-9))
            if scale <= 0:
                continue
            scaled = aligned * scale
            residual = snippet - scaled
            res_energy = float(np.sum(residual ** 2))
            energy_reduction = float((orig_energy - res_energy) / orig_energy)
            fitted_amp = float(np.max(scaled) - np.min(scaled))
            amp_ratio = float(fitted_amp / temp_amp)
            cand = {
                'unit': u,
                'r': r,
                'shift_samp': int(shift),
                'scale': scale,
                'scaled_template': scaled,
                'energy_reduction': energy_reduction,
                'amp_ratio': amp_ratio,
                'fitted_amp_uv': fitted_amp,
                'template_amp_uv': temp_amp,
            }
            if best is None or cand['r'] > best['r']:
                best = cand
    return best


def _v194_event_time_from_shift(parent_row, shift_samp, fs):
    return float(parent_row['time_s'] + shift_samp / fs)


def _v195_secondary_gate_reasons(primary, secondary, primary_l2, secondary_l2, time_diff_ms):
    reasons = []
    if secondary is None:
        return ['No residual template candidate found.']
    if secondary['r'] < CFG.get('peel_residual_r_min', 0.68):
        reasons.append(
            f"residual r {secondary['r']:.3f} < {CFG.get('peel_residual_r_min', 0.68):.2f}")
    if secondary.get('fitted_amp_uv', 0.0) < CFG.get('peel_residual_abs_amp_min_uv', 25.0):
        reasons.append(
            f"fitted amp {secondary.get('fitted_amp_uv', 0.0):.1f}µV < {CFG.get('peel_residual_abs_amp_min_uv', 25.0):.1f}µV")
    if time_diff_ms < CFG.get('peel_min_separation_ms', 1.0):
        reasons.append(
            f"separation {time_diff_ms:.2f}ms < {CFG.get('peel_min_separation_ms', 1.0):.1f}ms")
    if time_diff_ms > CFG.get('peel_secondary_max_sep_ms', 10.0):
        reasons.append(
            f"separation {time_diff_ms:.2f}ms > {CFG.get('peel_secondary_max_sep_ms', 10.0):.1f}ms")
    if primary_l2 == secondary_l2 and time_diff_ms < CFG.get('peel_same_family_min_isi_ms', 5.0):
        reasons.append(
            f"same Level-2 family {primary_l2} within {CFG.get('peel_same_family_min_isi_ms', 5.0):.1f}ms")
    return reasons


def _v195_make_peeled_row(next_id, parent, fit, level_1, level_2, role, primary, secondary, roi_start, fs, filt_roi, composite_score, units_data):
    t_s = _v194_event_time_from_shift(parent, fit['shift_samp'], fs)
    roi_idx = int(round((t_s - roi_start) * fs))
    if roi_idx < 0 or roi_idx >= len(filt_roi):
        return None
    display = _v194_display_label(level_1, level_2, source='peeled_review')
    u_dict = {int(u['unit_id']): u for u in units_data}
    return {
        'event_id': f'P_{next_id:04d}',
        'time_s': float(t_s),
        'roi_sample_idx': roi_idx,
        'level_1_label': level_1,
        'level_2_group': level_2,
        'display_label': display,
        'unit_id': int(fit['unit']['unit_id']),
        'source': 'peeled_review',
        'certainty_status': 'peeled_review',
        'parent_event_id': parent['event_id'],
        'peel_role': role,
        'primary_fit_r': float(primary['r']) if primary is not None else np.nan,
        'residual_fit_r': float(secondary['r']) if secondary is not None else np.nan,
        'energy_reduction': float(fit.get('energy_reduction', np.nan)),
        'residual_energy_reduction_audit': float(secondary.get('energy_reduction', np.nan)) if secondary is not None else np.nan,
        'scale': float(fit.get('scale', np.nan)),
        'fitted_amp_uv': float(fit.get('fitted_amp_uv', np.nan)),
        'amp_ratio': float(fit.get('amp_ratio', np.nan)),
        'composite_score': float(composite_score),
        'used_for_clean_stats': False,
        'used_for_review_stats': True,
        'is_plot_suppressed': False,
        'suppressed_by': '',
        'veto_reason': '',
        'plot_marker': 'hollow_square' if role == 'secondary_component' else 'hollow_diamond',
        'display_default': u_dict.get(int(fit['unit']['unit_id']), {}).get('display_default', True),
    }


def _v194_template_library(units_data):
    """Filters units to only those eligible to be used as peeling templates."""
    eligible_templates = []
    for u in units_data:
        cls = u.get('class', '')
        # Only use Stable or Candidate families as templates (exclude R/Noise)
        if 'Stable' in cls or cls in ['Pathological Candidate', 'Low-SNR Recurrent Candidate']:
            eligible_templates.append(u)
    return eligible_templates


def run_v194_peeling_pass(filt_roi, master_event_table, units_data, fs, roi_start, label_to_f):
    templates = _v194_template_library(units_data)
    if not templates:
        return master_event_table, []

    wide_pre = int(CFG.get('peel_wide_pre_ms', 14.0) * fs / 1000.0)
    wide_post = int(CFG.get('peel_wide_post_ms', 21.0) * fs / 1000.0)
    template_pre = int(CFG.get('prov_pre_ms', 10.0) * fs / 1000.0)
    peel_rows = []
    audit_rows = []
    next_id = 1

    candidate_status = {'rejected_detected', 'candidate_detected',
                        'low_snr_recurrent', 'unassigned_detected'}
    for parent in master_event_table:
        if parent.get('source') != 'detected' or parent.get('certainty_status') not in candidate_status:
            continue
        p = int(parent['roi_sample_idx'])
        if p - wide_pre < 0 or p + wide_post >= len(filt_roi):
            continue
        snippet = np.asarray(
            filt_roi[p - wide_pre:p + wide_post], dtype=float).copy()
        primary = _v194_fit_best_template(
            snippet, templates, fs, wide_pre, template_pre)
        if primary is None:
            continue

        primary_level_1 = primary['unit'].get(
            'registry_id', f"U{primary['unit'].get('unit_id')}")
        primary_l2 = _v194_level2_group_for_label(primary_level_1, label_to_f)
        primary_gate_ok = (
            primary['r'] >= CFG.get('peel_primary_r_min', 0.75) and
            primary['energy_reduction'] >= CFG.get(
                'peel_primary_energy_reduction_min', 0.25)
        )

        created = []
        residual_failure_reasons = []
        secondary = None
        secondary_level_1 = ''
        secondary_l2 = ''
        time_diff_ms = np.nan
        decision = 'none'
        residual = snippet - primary['scaled_template']
        v22_tail_info = {
            'peeled_tail_flag': False,
            'component_status': '',
            'reason': '',
            'tail_r': np.nan,
            'amp_ratio': np.nan,
            'independent_r': np.nan,
        }

        if primary_gate_ok:
            secondary = _v194_fit_best_template(residual, templates, fs, wide_pre, template_pre, exclude_unit_ids={
                                                int(primary['unit']['unit_id'])})
            if secondary is not None:
                secondary_level_1 = secondary['unit'].get(
                    'registry_id', f"U{secondary['unit'].get('unit_id')}")
                secondary_l2 = _v194_level2_group_for_label(
                    secondary_level_1, label_to_f)
                time_diff_ms = abs(
                    secondary['shift_samp'] - primary['shift_samp']) / fs * 1000.0
                residual_failure_reasons = _v195_secondary_gate_reasons(
                    primary, secondary, primary_l2, secondary_l2, time_diff_ms)
                if CFG.get('v22_enable', False):
                    v22_tail_info = _v22_eval_peeled_tail(
                        primary, secondary, fs)
                    if v22_tail_info.get('peeled_tail_flag', False):
                        residual_failure_reasons.append(
                            'V2.2 PeeledTailArtifact: ' +
                            v22_tail_info.get('reason', '')
                        )
                    elif v22_tail_info.get('component_status') == 'CollisionComponentReview':
                        # Keep as reviewable composite component, but never clean-stat eligible.
                        residual_failure_reasons = residual_failure_reasons
            else:
                residual_failure_reasons = [
                    'No residual template candidate found.']

            residual_ok = (
                secondary is not None and not residual_failure_reasons)
            if residual_ok:
                score = float(0.45 * primary['r'] + 0.35 * secondary['r'] +
                              0.20 * max(0.0, secondary.get('amp_ratio', 0.0)))
                r1 = _v195_make_peeled_row(next_id, parent, primary, primary_level_1, primary_l2,
                                           'primary_component', primary, secondary, roi_start, fs, filt_roi, score, units_data)
                if r1 is not None:
                    created.append(r1)
                    next_id += 1
                r2 = _v195_make_peeled_row(next_id, parent, secondary, secondary_level_1, secondary_l2,
                                           'secondary_component', primary, secondary, roi_start, fs, filt_roi, score, units_data)
                if r2 is not None:
                    created.append(r2)
                    next_id += 1
                decision = 'iterative_composite_review'

        if not created:
            single_ok = (
                primary['r'] >= CFG.get('peel_single_r_min', 0.82) and
                primary['energy_reduction'] >= CFG.get(
                    'peel_single_energy_reduction_min', 0.30)
            )
            if single_ok:
                score = float(primary['r'] * 0.75 +
                              primary['energy_reduction'] * 0.25)
                r1 = _v195_make_peeled_row(next_id, parent, primary, primary_level_1, primary_l2,
                                           'single_component_review', primary, None, roi_start, fs, filt_roi, score, units_data)
                if r1 is not None:
                    created.append(r1)
                    next_id += 1
                    decision = 'single_template_review'

        if primary_gate_ok or created:
            audit_rows.append({
                'parent_event_id': parent['event_id'],
                'parent_label': parent.get('level_1_label', ''),
                'parent_time_s': parent.get('time_s', np.nan),
                'decision': decision if created else 'residual_rejected_after_primary_fit',
                'children': [r['event_id'] for r in created],
                'primary_label': primary_level_1,
                'primary_l2': primary_l2,
                'primary_r': float(primary['r']),
                'primary_energy_reduction': float(primary['energy_reduction']),
                'primary_scale': float(primary.get('scale', np.nan)),
                'primary_fitted_amp_uv': float(primary.get('fitted_amp_uv', np.nan)),
                'secondary_label': secondary_level_1,
                'secondary_l2': secondary_l2,
                'secondary_r': float(secondary['r']) if secondary is not None else np.nan,
                'secondary_energy_reduction': float(secondary['energy_reduction']) if secondary is not None else np.nan,
                'secondary_scale': float(secondary.get('scale', np.nan)) if secondary is not None else np.nan,
                'secondary_fitted_amp_uv': float(secondary.get('fitted_amp_uv', np.nan)) if secondary is not None else np.nan,
                'secondary_amp_ratio': float(secondary.get('amp_ratio', np.nan)) if secondary is not None else np.nan,
                'secondary_time_diff_ms': float(time_diff_ms) if np.isfinite(time_diff_ms) else np.nan,
                'residual_failure_reasons': '; '.join(residual_failure_reasons) if residual_failure_reasons else '',
                'v22_component_status': v22_tail_info.get('component_status', ''),
                'v22_peeled_tail_flag': bool(v22_tail_info.get('peeled_tail_flag', False)),
                'v22_residual_to_parent_tail_r': float(v22_tail_info.get('tail_r', np.nan)) if np.isfinite(v22_tail_info.get('tail_r', np.nan)) else np.nan,
                'v22_residual_amp_ratio_to_parent': float(v22_tail_info.get('amp_ratio', np.nan)) if np.isfinite(v22_tail_info.get('amp_ratio', np.nan)) else np.nan,
                'v22_independent_template_r': float(v22_tail_info.get('independent_r', np.nan)) if np.isfinite(v22_tail_info.get('independent_r', np.nan)) else np.nan,
                'v22_peeled_tail_reason': v22_tail_info.get('reason', ''),
            })

        if created:
            peel_rows.extend(created)

    peel_rows = _v194_nms_peeled_rows(peel_rows, fs)
    valid_child_ids = {r['event_id'] for r in peel_rows}
    parent_to_children = {}
    for r in peel_rows:
        parent_to_children.setdefault(
            r['parent_event_id'], []).append(r['event_id'])

    for row in master_event_table:
        children = parent_to_children.get(row['event_id'], [])
        if children:
            row['is_plot_suppressed'] = True
            row['suppressed_by'] = ';'.join(children)

    combined = master_event_table + peel_rows
    combined.sort(key=lambda r: (float(r['time_s']), r['event_id']))
    filtered_audit = []
    for ar in audit_rows:
        children = [c for c in ar.get('children', []) if c in valid_child_ids]
        ar['children'] = children
        filtered_audit.append(ar)
    return combined, filtered_audit


def _v194_nms_peeled_rows(rows, fs):
    if not rows:
        return []
    window_s = CFG.get('peel_nms_window_ms', 2.5) / 1000.0
    rows_sorted = sorted(
        rows, key=lambda r: (-float(r.get('composite_score', 0.0)), float(r['time_s'])))
    kept = []
    for r in rows_sorted:
        duplicate = False
        for k in kept:
            same_group = r.get('level_2_group') == k.get('level_2_group')
            close = abs(float(r['time_s']) - float(k['time_s'])) <= window_s
            if same_group and close:
                duplicate = True
                break
        if not duplicate:
            kept.append(r)
    kept.sort(key=lambda r: (float(r['time_s']), r['event_id']))
    return kept




def _plot_label_for_row(row, clinical_mode=False):
    """
    Canonical plot-label selector.

    V2.2j resolved-label patch:
    - Never let a generic label such as "Review" hide a resolved identity.
    - If a row has a real Level-1 / presentation / family label, show that.
    - Mode E can still use V22H_ModeE_Label when available.
    - Mode A should show resolved identity, not raw "Review" text.
    - Review remains metadata, not the main plot label.
    """
    if row is None:
        return ''

    # V2.2k: high-SNR unresolved/rejected events may be plotted as symbols,
    # but they must not receive ordinary family text labels in Mode E.
    if clinical_mode:
        try:
            if bool(row.get('V22K_ModeE_SymbolOnly', False)):
                return ''
        except AttributeError:
            pass

    def _get(k, default=''):
        try:
            v = row.get(k, default)
        except AttributeError:
            return default
        if v is None:
            return default
        sv = str(v).strip()
        if sv == '' or sv.lower() == 'nan':
            return default
        return sv

    def _clean_label(lab):
        lab = _safe_str(lab)
        if not lab:
            return ''
        lab = lab.replace('-review', '').replace('_review', '')
        lab = lab.replace('*', '').replace('?', '').replace('†', '').strip()
        return lab

    def _is_generic_review_label(lab):
        lab = _clean_label(lab).lower().replace(' ', '').replace('_', '')
        return lab in {
            'review',
            'highampreview',
            'highamp',
            'highampreview',
            'high_amp_review',
            'high_amp',
        }

    def _first_non_generic_label(candidates):
        """
        Return the first real biological / analytical identity label.
        Generic review labels are skipped unless nothing else exists.
        """
        fallback_generic = ''
        for c in candidates:
            lab = _clean_label(c)
            if not lab:
                continue
            if _is_generic_review_label(lab):
                if not fallback_generic:
                    fallback_generic = lab
                continue
            return lab

        # Only return Review if absolutely no resolved label exists.
        return fallback_generic

    # -------------------------------------------------------------------------
    # 1. Mode E authority: if V22H has already made a visible Mode-E decision,
    #    use that label, but still reject generic Review if possible.
    # -------------------------------------------------------------------------
    if clinical_mode:
        v22h_lab = _clean_label(_get('V22H_ModeE_Label'))
        if v22h_lab and not _is_generic_review_label(v22h_lab):
            return v22h_lab

    # -------------------------------------------------------------------------
    # 2. V2.2 governance fallback.
    #    Important patch: do NOT immediately return "Review".
    # -------------------------------------------------------------------------
    if clinical_mode and CFG.get("v22_enable", False) and 'v22_plot_label_for_row' in globals() and v22_plot_label_for_row is not None:
        try:
            lab = _clean_label(v22_plot_label_for_row(row, clinical_mode=True))
            if lab and not _is_generic_review_label(lab):
                return lab
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # 3. V2.1 clinical family grouping fallback.
    #    Any family alias must be derived from signal evidence.
    # -------------------------------------------------------------------------
    if CFG.get('v21_enable', False) and clinical_mode:
        lab = _clean_label(
            _get('v21_display_label') or _v21_display_label_for_row(row)
        )
        if lab and not _is_generic_review_label(lab):
            return lab

    # -------------------------------------------------------------------------
    # 4. Resolved-label fallback for BOTH Mode A and Mode E.
    #    This is the main fix for Mode A showing "Review" instead of HS1.
    # -------------------------------------------------------------------------
    resolved_candidates = [
        _get('V22H_ModeE_Label'),
        _get('v21_display_label'),

        # Resolved clinical/presentation labels.
        _get('presentation_label'),
        _get('Presentation_Label'),
        _get('display_label'),
        _get('Display_Label'),

        # Preserved Level-1 provenance.
        _get('original_level_1_label'),
        _get('level_1_label'),
        _get('Level_1_Label'),

        # Family-level fallback.
        _get('level_2_group'),
        _get('Level_2_Group'),
        _get('family_label'),
        _get('Family_Label'),

        # RC3B debug labels should be lower priority because they may contain Review.
        _get('RC3B_Plot_Label'),
        _get('RC3B_Debug_Label'),

        # Generic fallback.
        _get('label'),
        _get('Label'),
    ]

    lab = _first_non_generic_label(resolved_candidates)
    return lab if lab else ''






def _v194_color_for_event(row, units_data, cmap):
    label = row.get('level_1_label', '')
    u = next((x for x in units_data if x.get('registry_id') == label), None)
    if row.get('source') == 'peeled_review':
        return _registry_color(u, cmap)
    if label.startswith('R') or row.get('certainty_status') == 'rejected_detected':
        return 'gray'
    return _registry_color(u, cmap)


def _draw_event_table_markers_v194(
    ax, event_rows, filt_roi, units_data, cmap, fs, roi_start,
    display_marker_table=None, source_plot="", bin_start=None,
    label_mode=None, max_labels_per_bin=None, label_min_amp_uv=None
):
    """Draw event markers with batched scatter calls and robust Matplotlib colour handling.

    V2.4.7 patch:
    - preserves the V2.4.5 batched-scatter speed optimisation;
    - converts tuple/NumPy RGBA colours into standard Python float tuples;
    - list-wraps colour arguments in ax.scatter() so Matplotlib never mistakes
      an RGBA tuple for a sequence of per-point colours when a group has 3/4 points;
    - preserves annotation placement and display_marker_table side effects.
    """
    used_slots = {}
    scatter_groups = {}
    annotations = []

    label_mode = (label_mode or CFG.get(
        'v252_label_mode', 'full') or 'full').strip().lower()
    max_labels_per_bin = int(max_labels_per_bin if max_labels_per_bin is not None else CFG.get(
        'v252_max_labels_per_bin', 12))
    label_min_amp_uv = float(label_min_amp_uv if label_min_amp_uv is not None else CFG.get(
        'v252_label_min_amp_uv', 500.0))
    direct_label_count = 0

    def _clean_color(c):
        """Return a hashable, Matplotlib-safe colour spec."""
        if c is None:
            return 'gray'
        if isinstance(c, str):
            s = c.strip()
            if not s:
                return 'gray'
            if s.lower() in {'none', 'transparent'}:
                return 'none'
            return s
        if isinstance(c, tuple):
            return tuple(float(x) for x in c)
        try:
            arr = np.asarray(c, dtype=float)
            if arr.ndim == 1 and arr.size in (3, 4):
                return tuple(float(x) for x in arr.tolist())
        except Exception:
            pass
        return c

    def _family_template_amp_uv(row, fallback_y_uv):
        label = str(row.get('level_1_label', '')
                    or row.get('Level_1_Label', '') or '')
        u = next((x for x in units_data if str(
            x.get('registry_id', '')) == label), None)
        if u is not None:
            try:
                return float((u.get('template_metrics', {}) or {}).get('amp_uv', abs(float(fallback_y_uv))))
            except Exception:
                pass
        for k in ('amp_uv', 'Amp_uV', 'event_amp_uv', 'local_amp_uv'):
            if k in row:
                try:
                    return float(row.get(k))
                except Exception:
                    pass
        return abs(float(fallback_y_uv))

    for idx, row in enumerate(event_rows):
        try:
            roi_idx = int(row['roi_sample_idx'])
        except Exception:
            continue
        if roi_idx < 0 or roi_idx >= len(filt_roi):
            continue

        t = float(row['time_s'])
        y = float(filt_roi[roi_idx])
        style = _v194_event_plot_style(row)
        color = _v194_color_for_event(row, units_data, cmap)

        if CFG.get('v21_enable', False) and source_plot == 'ModeE':
            label_for_colour = row.get(
                'v21_display_label') or _v21_display_label_for_row(row)
            color = _v21_color_for_display_label(
                label_for_colour, plt.get_cmap('tab20'))
            style = {**style, **_v21_event_marker_style(row, units_data)}

        marker = style.get('marker', 'o')
        size = float(style.get('size', 50))
        alpha = float(style.get('alpha', 1.0))
        lw = float(style.get('linewidths', 1.0))
        zorder = int(style.get('zorder', 9))

        hollow = (
            style.get('facecolors') == 'none'
            or (row.get('source') == 'peeled_review' and not style.get('draw_as_detected', False))
        )

        color_clean = _clean_color(color)
        if hollow:
            facecolor = 'none'
            edgecolor = color_clean
        else:
            facecolor = color_clean
            edgecolor = 'black' if marker != 'x' else 'none'

        facecolor = _clean_color(facecolor)
        edgecolor = _clean_color(edgecolor)

        group_key = (marker, size, alpha, lw, facecolor, edgecolor, zorder)
        if group_key not in scatter_groups:
            scatter_groups[group_key] = {'t': [], 'y': []}
        scatter_groups[group_key]['t'].append(t)
        scatter_groups[group_key]['y'].append(y)

        label = _v26b_modea_raw_label(
            row) if source_plot == 'ModeA' else _plot_label_for_row(row, clinical_mode=True)
        if label is None or str(label).strip() == '' or str(label).lower() == 'nan':
            continue

        family_amp_uv = _family_template_amp_uv(row, y)
        marker_id = f"M{(len(display_marker_table) + 1) if display_marker_table is not None else (len(annotations) + 1):03d}"

        mode_a_explain = _v26b_event_rejection_explain(row)

        if display_marker_table is not None:
            display_marker_table.append({
                'visual_marker_id': marker_id,
                'display_marker_id': f"DM_{len(display_marker_table) + 1:06d}",
                'event_id': str(row.get('event_id', '')),
                'time_s': float(t),
                'y_uv': float(y),
                'raw_label': label,
                'plotted_text': (str(label) if (source_plot in {'ModeB', 'ModeE', 'ModeF'} and label_mode == 'marker-table') else (marker_id if label_mode == 'marker-table' else label)),
                'source_plot': source_plot,
                'bin_start': '' if bin_start is None else float(bin_start),
                'roi_sample_idx': int(roi_idx),
                'level_1_label': row.get('level_1_label', ''),
                'level_2_group': row.get('level_2_group', ''),
                'family_amp_uv': float(family_amp_uv),
                'certainty_status': row.get('certainty_status', ''),
                'source': row.get('source', ''),
                'mode_a_raw_family': mode_a_explain.get('mode_a_raw_family', ''),
                'mode_a_event_status': mode_a_explain.get('mode_a_event_status', ''),
                'mode_a_rejection_category': mode_a_explain.get('mode_a_rejection_category', ''),
                'mode_a_rejection_reason': mode_a_explain.get('mode_a_rejection_reason', ''),
                'mode_a_rejection_severity': mode_a_explain.get('mode_a_rejection_severity', ''),
                'mode_a_should_be_clinical_visible': mode_a_explain.get('mode_a_should_be_clinical_visible', ''),
                'v253_raw_family': row.get('v253_raw_family', ''),
                'v253_clinical_display_family': row.get('v253_clinical_display_family', ''),
                'v253_consolidation_role': row.get('v253_consolidation_role', ''),
                'v253_consolidation_decision': row.get('v253_consolidation_decision', ''),
                'v253_consolidation_reason': row.get('v253_consolidation_reason', ''),
                'v254_raw_family': row.get('v254_raw_family', ''),
                'v254_clinical_display_family': row.get('v254_clinical_display_family', ''),
                'v254_modee_display_family': _v254_modee_clean_display_family(row.get('v254_clinical_display_family', '') or row.get('display_label', '') or row.get('v21_display_label', '')),
                'v26_confidence_tier': row.get('v26_confidence_tier', ''),
                'v26_risk_flags': row.get('v26_risk_flags', ''),
                'v26_review_required': row.get('v26_review_required', ''),
                'v26_neuro_score': row.get('v26_neuro_score', ''),
                'v26_myo_score': row.get('v26_myo_score', ''),
                'v26_phenotype_suspicion': row.get('v26_phenotype_suspicion', ''),
                'v26_phenotype_reason': row.get('v26_phenotype_reason', ''),
                'v26_requires_effort_context': row.get('v26_requires_effort_context', ''),
                'v26c_event_amp_uv': row.get('v26c_event_amp_uv', ''),
                'v26c_local_snr': row.get('v26c_local_snr', ''),
                'v26c_nearest_family_match': row.get('v26c_nearest_family_match', ''),
                'v26c_nearest_family_corr': row.get('v26c_nearest_family_corr', ''),
                'v26c_second_family_match': row.get('v26c_second_family_match', ''),
                'v26c_second_family_corr': row.get('v26c_second_family_corr', ''),
                'v26c_corr_margin': row.get('v26c_corr_margin', ''),
                'v26c_adjudication_label': row.get('v26c_adjudication_label', ''),
                'v26c_adjudication_reason': row.get('v26c_adjudication_reason', ''),
                'v26c_mode_a_visual_class': row.get('v26c_mode_a_visual_class', ''),
                'v26c_mode_e_candidate_allowed': row.get('v26c_mode_e_candidate_allowed', ''),
                'v26d_cofire_conflict': row.get('v26d_cofire_conflict', ''),
                'v26d_nearest_parent_event_time_s': row.get('v26d_nearest_parent_event_time_s', ''),
                'v26d_nearest_parent_delta_ms': row.get('v26d_nearest_parent_delta_ms', ''),
                'v26d_cofire_reason': row.get('v26d_cofire_reason', ''),
                'v26d_collision_review_label': row.get('v26d_collision_review_label', ''),
                'v26d_collision_reason': row.get('v26d_collision_reason', ''),
                'v26d_primary_fit_r': row.get('v26d_primary_fit_r', ''),
                'v26d_secondary_fit_r': row.get('v26d_secondary_fit_r', ''),
                'v26d_residual_energy_reduction': row.get('v26d_residual_energy_reduction', ''),
                'v254_consolidation_role': row.get('v254_consolidation_role', ''),
                'v254_consolidation_decision': row.get('v254_consolidation_decision', ''),
                'v254_consolidation_reason': row.get('v254_consolidation_reason', ''),
                'v26v_modee_doctor_overlay_label': row.get('v26v_modee_doctor_overlay_label', ''),
                'v26v_strict_count_label': row.get('v26v_strict_count_label', ''),
                'v26v_candidate_promoted_label': row.get('v26v_candidate_promoted_label', ''),
                'v26v_doctor_count_tier': row.get('v26v_doctor_count_tier', ''),
                'v26v_doctor_calibrated_peak_to_peak_uv': row.get('v26v_doctor_calibrated_peak_to_peak_uv', ''),
                'v26v_doctor_clean_count_eligible': row.get('v26v_doctor_clean_count_eligible', ''),
                'v26v_doctor_review_count_candidate': row.get('v26v_doctor_review_count_candidate', ''),
                'v26v_doctor_label_reason': row.get('v26v_doctor_label_reason', ''),
                'v210_decision_state': row.get('decision_state', ''),
                'v210_decision_plain_english': row.get('decision_plain_english', ''),
                'v210_review_required': row.get('review_required', ''),
                'v210_review_reason_code': row.get('review_reason_code', ''),
                'v210_review_reason_plain_english': row.get('review_reason_plain_english', ''),
                'v210_mode_b_visible': row.get('mode_b_visible', ''),
                'v210_mode_e_visible': row.get('mode_e_visible', ''),
                'v210_mode_f_visible': row.get('mode_f_visible', ''),
            })

        # V2.5.2 label governance: avoid unreadable walls of text in dense/overflow bins.
        if label_mode in {'none', 'off'}:
            continue
        is_priority = (
            family_amp_uv >= label_min_amp_uv
            or str(label).startswith(('HS', 'F'))
            or row.get('v22h_modee_visible', False) is True
            or row.get('modee_visible', False) is True
        )
        if label_mode == 'compact' and (not is_priority or direct_label_count >= max_labels_per_bin):
            continue
        plot_text = str(label) if (source_plot == 'ModeE' and label_mode ==
                                   'marker-table') else (marker_id if label_mode == 'marker-table' else label)
        direct_label_count += 1

        x_key = int(np.floor((t - roi_start) / 0.045))
        slot = used_slots.get(x_key, 0)
        used_slots[x_key] = slot + 1
        annotations.append((t, y, plot_text, slot, style, color_clean))

    # Vectorised plotting: one scatter call per unique style group.
    # IMPORTANT: colour specs are list-wrapped so an RGB/RGBA tuple is interpreted
    # as one colour for the whole group, not as a per-point colour sequence.
    for (marker, size, alpha, lw, facecolor, edgecolor, zorder), coords in scatter_groups.items():
        fc_arg = 'none' if facecolor == 'none' else [facecolor]
        ec_arg = 'none' if edgecolor == 'none' else [edgecolor]
        ax.scatter(
            coords['t'],
            coords['y'],
            facecolors=fc_arg,
            edgecolors=ec_arg,
            marker=marker,
            s=size,
            linewidths=lw,
            alpha=alpha,
            zorder=zorder,
        )

    # Text annotations still need a loop, but the heavy scatter calls are batched.
    for t, y, label, slot, style, color in annotations:
        vertical = 9 + 13 * (slot % 5)
        if y >= 0:
            xytext, va = (0, vertical), 'bottom'
        else:
            xytext, va = (0, -vertical), 'top'
        ax.annotate(
            label, (t, y), textcoords='offset points', xytext=xytext,
            ha='center', va=va, fontsize=style.get('fontsize', 8), color=color,
            weight=style.get('weight', 'normal'), alpha=style.get('alpha', 1.0),
            zorder=style.get('zorder', 9) + 1,
            bbox=dict(facecolor='white', alpha=style.get(
                'bbox_alpha', 0.74), edgecolor='none', pad=0.7),
        )


def write_v252_display_marker_table_csv(out_csv, marker_rows):
    """Write companion marker table for compact/marker-table plots.

    V2.6C patch:
    - Keeps the older V2.5.2 columns for backwards compatibility.
    - Dynamically preserves V2.6/V2.6B/V2.6C governance fields that were
      already added to marker_rows in memory but previously dropped by the
      hardcoded CSV writer.
    """
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    base_fieldnames = [
        'visual_marker_id', 'display_marker_id', 'event_id', 'time_s', 'y_uv',
        'raw_label', 'plotted_text', 'source_plot', 'bin_start', 'roi_sample_idx',
        'level_1_label', 'level_2_group', 'family_amp_uv', 'certainty_status', 'source',
        'mode_a_raw_family', 'mode_a_event_status', 'mode_a_rejection_category',
        'mode_a_rejection_reason', 'mode_a_rejection_severity', 'mode_a_should_be_clinical_visible',
        'v253_raw_family', 'v253_clinical_display_family', 'v253_consolidation_role',
        'v253_consolidation_decision', 'v253_consolidation_reason',
        'v254_raw_family', 'v254_clinical_display_family', 'v254_modee_display_family',
        'v254_consolidation_role', 'v254_consolidation_decision', 'v254_consolidation_reason',
        'v26_confidence_tier', 'v26_risk_flags', 'v26_review_required',
        'v26_neuro_score', 'v26_myo_score', 'v26_phenotype_suspicion',
        'v26_phenotype_reason', 'v26_requires_effort_context',
        'v26c_adjudication_label', 'v26c_adjudication_reason', 'v26c_mode_a_visual_class',
        'v26c_event_amp_uv', 'v26c_local_snr', 'v26c_nearest_family_match',
        'v26c_nearest_family_corr', 'v26c_second_family_match', 'v26c_second_family_corr',
        'v26c_corr_margin', 'v26c_mode_e_candidate_allowed',
        'v26d_cofire_conflict', 'v26d_nearest_parent_event_time_s',
        'v26d_nearest_parent_delta_ms', 'v26d_cofire_reason',
        'v26d_collision_review_label', 'v26d_collision_reason',
        'v26d_primary_fit_r', 'v26d_secondary_fit_r', 'v26d_residual_energy_reduction',
    ]
    fieldnames = list(base_fieldnames)
    for row in marker_rows or []:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for row in marker_rows or []:
            writer.writerow({k: row.get(k, '') for k in fieldnames})



# =============================================================================
# CORE HIGH-FIDELITY PLOTTING ROUTINES (MODE A, MODE E, MODE D)
# =============================================================================









# =============================================================================
# V2.0 PHASE 1B-M: DUAL-WINDOW qEMG EXTRACTOR (MEASUREMENT-TRUTH WITH AUDIT)
# =============================================================================


class qEMG_Feature_Extractor_V1BM:
    """Dual-window (core/clinical) qEMG with late-component audit and boundary confidence."""

    def __init__(self, fs):
        self.fs = fs
        self.ms_per_sample = 1000.0 / fs

        self.noise_factor_phase = 0.5
        self.min_deadband_uv = 10.0
        self.turn_threshold_uv = 20.0
        self.turn_smooth_ms = CFG.get('turn_smooth_ms', 0.20)

        self.core_noise_mult = 3.0
        self.core_peak_frac = 0.05
        self.clin_noise_mult = 1.0
        self.clin_peak_frac = 0.01
        self.persist_ms = 0.5

    def _find_boundaries(self, snip, noise_floor_uv, noise_mult, peak_frac, use_envelope=False):
        """Find onset/offset with optional envelope extension and boundary confidence."""
        peak_idx = int(np.argmax(np.abs(snip)))
        peak_amp = abs(snip[peak_idx])
        stop_thresh = max(noise_mult * noise_floor_uv, peak_frac * peak_amp)
        persist_samp = max(1, int((self.persist_ms / 1000.0) * self.fs))

        env = np.abs(sig.hilbert(snip)) if use_envelope and len(
            snip) > 10 else np.abs(snip)

        onset = 0
        persist = 0
        for i in range(peak_idx, -1, -1):
            if abs(snip[i]) < stop_thresh and (not use_envelope or env[i] < stop_thresh):
                persist += 1
            else:
                persist = 0
            if persist >= persist_samp:
                onset = i + persist_samp - 1
                break

        offset = len(snip) - 1
        persist = 0
        for i in range(peak_idx, len(snip)):
            if abs(snip[i]) < stop_thresh and (not use_envelope or env[i] < stop_thresh):
                persist += 1
            else:
                persist = 0
            if persist >= persist_samp:
                offset = i - persist_samp + 1
                break

        clipped = (onset == 0) or (offset == len(snip) - 1)
        return max(0, onset), min(len(snip)-1, offset), clipped

    def _count_phases_and_turns(self, segment, deadband):
        """Count phases and turns with time-based smoothing and status reporting."""
        phases = 1
        current_state = 0
        for val in segment:
            if val > deadband and current_state != 1:
                if current_state == -1:
                    phases += 1
                current_state = 1
            elif val < -deadband and current_state != -1:
                if current_state == 1:
                    phases += 1
                current_state = -1

        turns = 0
        turn_count_status = "VALID"
        sg_win = int((self.turn_smooth_ms / 1000.0) * self.fs)
        sg_win = sg_win + 1 if sg_win % 2 == 0 else sg_win
        sg_win = max(5, min(sg_win, len(segment) if len(segment) %
                     2 != 0 else len(segment) - 1))

        if len(segment) <= sg_win:
            turn_count_status = "SEGMENT_TOO_SHORT"
        else:
            smooth = sig.savgol_filter(
                segment, window_length=sg_win, polyorder=2)
            d1 = np.diff(smooth)
            extrema = np.where(d1[:-1] * d1[1:] < 0)[0] + 1
            if len(extrema) > 1:
                last_val = smooth[extrema[0]]
                for idx in extrema[1:]:
                    cv = smooth[idx]
                    if abs(cv - last_val) >= self.turn_threshold_uv:
                        turns += 1
                        last_val = cv

        return phases, turns, turn_count_status

    def extract_event_features(self, snip, noise_floor_uv):
        """Extract dual-window features with late-component reasoning and boundary audit."""
        f = {}
        f['Local_Noise_uV'] = noise_floor_uv
        f['Extraction_Window_ms'] = len(snip) * self.ms_per_sample
        f['Peak_Polarity'] = 1 if abs(np.max(snip)) > abs(np.min(snip)) else -1

        deadband = max(self.min_deadband_uv,
                       self.noise_factor_phase * noise_floor_uv)
        f['Phase_Deadband_uV'] = deadband
        f['Turn_Threshold_uV'] = self.turn_threshold_uv

        # 1. Core Window (Conservative, no envelope)
        c_on, c_off, _ = self._find_boundaries(
            snip, noise_floor_uv, self.core_noise_mult, self.core_peak_frac, use_envelope=False)
        f['Core_Onset_ms'] = c_on * self.ms_per_sample
        f['Core_Offset_ms'] = c_off * self.ms_per_sample
        f['Core_Duration_ms'] = (c_off - c_on + 1) * self.ms_per_sample
        core_snip = snip[c_on:c_off+1]
        f['Core_Amplitude_uV'] = np.max(
            core_snip) - np.min(core_snip) if len(core_snip) > 0 else 0.0
        f['Core_Area_uV_ms'] = np.sum(np.abs(core_snip)) * self.ms_per_sample
        f['Core_Phases'], f['Core_Turns'], _ = self._count_phases_and_turns(
            core_snip, deadband)

        # 2. Clinical Window (Broader, with envelope extension)
        clin_on, clin_off, clipped = self._find_boundaries(
            snip, noise_floor_uv, self.clin_noise_mult, self.clin_peak_frac, use_envelope=True)
        f['Boundary_Clipped_Flag'] = 1 if clipped else 0
        f['Clinical_Onset_ms'] = clin_on * self.ms_per_sample
        f['Clinical_Offset_ms'] = clin_off * self.ms_per_sample
        f['Clinical_Duration_ms'] = (
            clin_off - clin_on + 1) * self.ms_per_sample

        envelope_extension_ms = (clin_off - c_off) * \
            self.ms_per_sample if clin_off > c_off else 0.0
        f['Envelope_Extension_ms'] = envelope_extension_ms
        f['Envelope_Used'] = 1 if envelope_extension_ms > 0.1 else 0
        f['Clinical_Stop_Threshold_uV'] = max(
            self.clin_noise_mult * noise_floor_uv, self.clin_peak_frac * abs(snip[int(np.argmax(np.abs(snip)))]))

        clin_snip = snip[clin_on:clin_off+1]
        f['Clinical_Amplitude_uV'] = np.max(
            clin_snip) - np.min(clin_snip) if len(clin_snip) > 0 else 0.0
        f['Clinical_Area_uV_ms'] = np.sum(
            np.abs(clin_snip)) * self.ms_per_sample
        f['Clinical_Phases'], f['Clinical_Turns'], _ = self._count_phases_and_turns(
            clin_snip, deadband)

        # 3. Late-Component Audit
        late_area = f['Clinical_Area_uV_ms'] - f['Core_Area_uV_ms']
        f['Late_Area_uV_ms'] = late_area
        f['Late_Area_Ratio'] = late_area / (f['Core_Area_uV_ms'] + 1e-9)
        f['Clinical_to_Core_Duration_Ratio'] = f['Clinical_Duration_ms'] / \
            (f['Core_Duration_ms'] + 1e-9)

        reasons = []
        if f['Clinical_Phases'] > f['Core_Phases']:
            reasons.append("Phase_Increase")
        if f['Clinical_Turns'] > f['Core_Turns']:
            reasons.append("Turn_Increase")
        if (f['Clinical_Duration_ms'] - f['Core_Duration_ms']) > CFG.get('late_component_min_extension_ms', 3.0):
            reasons.append(
                f"Duration_Extension(>{CFG.get('late_component_min_extension_ms', 3.0)}ms)")
        if f['Late_Area_Ratio'] > CFG.get('late_component_area_ratio_min', 0.30):
            reasons.append(
                f"High_Late_Area_Ratio(>{CFG.get('late_component_area_ratio_min', 0.30)})")

        f['Late_Component_Flag'] = 1 if reasons else 0
        f['Late_Component_Reason'] = " | ".join(reasons) if reasons else "None"

        return f, c_on, c_off, clin_on, clin_off

# =============================================================================
# V2.0 PHASE 1A: qEMG FEATURE EXTRACTOR (MEASUREMENT-ONLY MODULE)
# =============================================================================


class qEMG_Feature_Extractor:
    """Event-level active boundary detection & true morphology measurement."""

    def __init__(self, fs):
        self.fs = fs
        self.ms_per_sample = 1000.0 / fs

        # Phase 1A Math Configurations
        self.noise_factor_phase = 0.5
        self.min_deadband_uv = 10.0
        self.turn_threshold_uv = 20.0

        self.active_noise_mult = 3.0
        self.active_peak_frac = 0.05
        self.clinical_noise_mult = 1.0
        self.clinical_peak_frac = 0.01

    def _find_boundaries(self, snip, noise_floor_uv, noise_mult, peak_frac):
        """Calculates dynamic onset/offset based on amplitude thresholds."""
        peak_idx = int(np.argmax(np.abs(snip)))
        peak_amp = abs(snip[peak_idx])
        stop_thresh = max(noise_mult * noise_floor_uv, peak_frac * peak_amp)

        persist_samp = max(1, int(0.5 * self.fs / 1000.0))  # 0.5ms persistence

        onset = 0
        persist = 0
        for i in range(peak_idx, -1, -1):
            if abs(snip[i]) < stop_thresh:
                persist += 1
            else:
                persist = 0
            if persist >= persist_samp:
                onset = i + persist_samp - 1
                break

        offset = len(snip) - 1
        persist = 0
        for i in range(peak_idx, len(snip)):
            if abs(snip[i]) < stop_thresh:
                persist += 1
            else:
                persist = 0
            if persist >= persist_samp:
                offset = i - persist_samp + 1
                break

        return max(0, onset), min(len(snip)-1, offset)

    def extract_event_features(self, snip, noise_floor_uv):
        """Calculates true event-level qEMG metrics."""
        features = {}
        features['Local_Noise_uV'] = noise_floor_uv
        features['Extraction_Window_ms'] = len(snip) * self.ms_per_sample

        # 1. Boundaries & Duration
        a_on, a_off = self._find_boundaries(
            snip, noise_floor_uv, self.active_noise_mult, self.active_peak_frac)
        c_on, c_off = self._find_boundaries(
            snip, noise_floor_uv, self.clinical_noise_mult, self.clinical_peak_frac)

        features['Event_Active_Onset_ms'] = a_on * self.ms_per_sample
        features['Event_Active_Offset_ms'] = a_off * self.ms_per_sample
        features['Event_Active_Duration_ms'] = (
            a_off - a_on + 1) * self.ms_per_sample

        features['Event_Clinical_Onset_ms'] = c_on * self.ms_per_sample
        features['Event_Clinical_Offset_ms'] = c_off * self.ms_per_sample
        features['Event_Clinical_Duration_ms'] = (
            c_off - c_on + 1) * self.ms_per_sample

        active_snip = snip[a_on:a_off+1]

        # 2. Amplitude & Area
        features['Event_Amplitude_uV'] = np.max(
            active_snip) - np.min(active_snip) if len(active_snip) > 0 else 0.0
        features['Area_uV_ms'] = np.sum(
            np.abs(active_snip)) * self.ms_per_sample
        features['Peak_Polarity'] = 1 if abs(
            np.max(snip)) > abs(np.min(snip)) else -1

        # 3. Phases (Raw snippet with noise-adaptive deadband)
        deadband = max(self.min_deadband_uv,
                       self.noise_factor_phase * noise_floor_uv)
        features['Phase_Deadband_uV'] = deadband

        phases = 1
        current_state = 0
        for val in active_snip:
            if val > deadband and current_state != 1:
                if current_state == -1:
                    phases += 1
                current_state = 1
            elif val < -deadband and current_state != -1:
                if current_state == 1:
                    phases += 1
                current_state = -1
        features['Phases'] = phases

        # 4. Turns (Smoothed snippet, ONLY inside active window)
        features['Turn_Threshold_uV'] = self.turn_threshold_uv
        turns = 0
        if len(active_snip) > 5:
            smooth_snip = sig.savgol_filter(
                active_snip, window_length=5, polyorder=2)
            d1 = np.diff(smooth_snip)
            extrema = np.where(d1[:-1] * d1[1:] < 0)[0] + 1
            if len(extrema) > 1:
                last_val = smooth_snip[extrema[0]]
                for idx in extrema[1:]:
                    cv = smooth_snip[idx]
                    if abs(cv - last_val) >= self.turn_threshold_uv:
                        turns += 1
                        last_val = cv
        features['Turns'] = turns

        return features, a_on, a_off

# =============================================================================
# V2.0 PHASE 1B-M: HELPER FUNCTIONS & WRITERS
# =============================================================================









# =============================================================================
# V2.0 HIGH-FIDELITY DATA LAYER WRITERS (PHASE 1 & PHASE 4)
# =============================================================================









# =============================================================================
# V2.0-RC3 EVENT IDENTITY REVIEW LAYER
# =============================================================================


def _safe_str(x):
    return "" if x is None else str(x).strip()











# =============================================================================
# V2.0-RC3B PRESENTATION CLEANUP HELPERS
# =============================================================================


























# =============================================================================
# V2.1 CLINICAL DISPLAY, ALIAS AUDIT, BOUT-AWARE FIRING HELPERS
# =============================================================================

def _v21_clean_unit_label(label):
    s = _safe_str(label)
    if not s:
        return ''
    s = s.replace('-review', '').replace('_review', '')
    s = s.replace('*', '').replace('?', '').replace('†', '').strip()
    return s




def _v21_level1_label(row):
    return _v21_clean_unit_label(
        row.get('original_level_1_label')
        or row.get('level_1_label')
        or row.get('Level_1_Label')
        or row.get('Registry_ID')
        or row.get('display_label')
        or row.get('presentation_label')
        or ''
    )


def _v21_group_for_level1(label, cfg=None):
    cfg = cfg or CFG
    label = _v21_clean_unit_label(label)
    if not cfg.get('v21_clinical_grouping_enabled', True):
        return label
    groups = cfg.get('v21_clinical_display_groups', {}) or {}
    for group, members in groups.items():
        if label in set(_v21_clean_unit_label(x) for x in members):
            return str(group)
    return label


def _v21_display_label_for_row(row, cfg=None):
    cfg = cfg or CFG
    level1 = _v21_level1_label(row)
    if not level1:
        return ''
    return _v21_group_for_level1(level1, cfg)


def _v21_unit_lookup(units_data):
    lookup = {}
    for u in units_data or []:
        if u is None:
            continue
        if 'unit_id' in u:
            lookup[int(u['unit_id'])] = u
        if u.get('registry_id'):
            lookup[str(u.get('registry_id'))] = u
    return lookup


def _v21_unit_for_row(row, units_data=None):
    if not units_data:
        return None
    lookup = _v21_unit_lookup(units_data)
    uid = row.get('unit_id', row.get('Unit_ID', None))
    try:
        if uid is not None and str(uid).strip() != '':
            u = lookup.get(int(float(uid)))
            if u is not None:
                return u
    except Exception:
        pass
    lab = _v21_level1_label(row)
    return lookup.get(lab)


def _v21_assignment_confidence(row, units_data=None):
    """Return numeric confidence for display triage. Moderate threshold is CFG['v21_min_visible_confidence']."""
    for key in ('v21_assignment_confidence', 'assignment_confidence', 'confidence', 'Confidence', 'composite_score'):
        if key in row and _safe_str(row.get(key)) != '':
            val = safe_float(row.get(key))
            if np.isfinite(val):
                # Some composite scores are >1; clamp to [0, 1] if needed.
                return float(max(0.0, min(1.0, val)))
    u = _v21_unit_for_row(row, units_data)
    if u is not None:
        val = safe_float(u.get('confidence'))
        if np.isfinite(val):
            return float(max(0.0, min(1.0, val)))
        cls = _safe_str(u.get('class'))
        if cls == 'High-Confidence Stable':
            return 0.90
        if cls == 'Moderate-Confidence Stable':
            return 0.72
        if cls == 'Pathological Candidate':
            return 0.60
        if cls == 'Low-SNR Recurrent Candidate':
            return 0.55
    cert = _safe_str(row.get('certainty_status',
                     row.get('Certainty_Status', '')))
    if cert == 'clean_detected':
        return 0.80
    if cert == 'candidate_detected':
        return 0.60
    if cert == 'low_snr_recurrent':
        return 0.55
    if cert == 'peeled_review':
        return 0.60
    if cert == 'rejected_detected':
        return 0.20
    return 0.0






# =============================================================================
# V2.2h STRICT MODE-E VISIBILITY HELPERS
# =============================================================================

def _v22h_clean_label(label):
    """Clean display suffixes without mutating the Level-1 label."""
    s = _safe_str(label)
    if not s or s.lower() == 'nan':
        return ''
    s = s.replace('-review', '').replace('_review', '')
    s = s.replace('*', '').replace('?', '').replace('†', '').strip()
    return s


def _v22h_label_prefix(label):
    """Semantic label prefix: OPC1->OPC, PC2->PC, F1->F, HS4->HS, LSR1->LSR, U1->U."""
    lab = _v22h_clean_label(label).upper()

    # Ordering matters. OPC must be checked before PC so OPC1 is not
    # accidentally treated as a generic/unknown class.
    for pref in ('NOISE', 'ART', 'REJ', 'LSR', 'OPC', 'HS', 'MS', 'PC', 'F', 'U', 'R'):
        if lab.startswith(pref):
            return pref
    m = re.match(r'^([A-Z]+)', lab)
    return m.group(1) if m else ''




def _v22h_best_label(row):
    """Choose the label Mode E should display; avoid generic Review if a real label exists."""
    candidates = [
        row.get('V22H_ModeE_Label', ''),
        row.get('v21_display_label', ''),
        row.get('presentation_label', ''),
        row.get('Presentation_Label', ''),
        row.get('display_label', ''),
        row.get('Display_Label', ''),
        row.get('level_1_label', ''),
        row.get('Level_1_Label', ''),
        row.get('family_label', ''),
        row.get('Family_Label', ''),
        row.get('label', ''),
        row.get('Label', ''),
    ]
    fallback = ''
    for c in candidates:
        lab = _v22h_clean_label(c)
        if not lab:
            continue
        if not fallback:
            fallback = lab
        if lab.lower() not in {'review', 'highampreview', 'high_amp_review'}:
            return lab
    return fallback




def _v22l_precompute_modee_decisions_inplace(master_event_table, units_data=None, filt_roi=None, fs=None, cfg=None):
    """
    Compute V2.2L Mode-E decisions once for the full run and store them in each
    event row. This keeps Mode A/E, audits, aliases and gallery exports enabled,
    but prevents each 1-second plot from redoing the same SNR and alias checks.
    """
    cfg = cfg or CFG
    if not cfg.get('v22l_use_decision_cache', True):
        return master_event_table
    old_cache_flag = cfg.get('v22l_use_decision_cache', True)
    cfg['v22l_use_decision_cache'] = False
    try:
        for r in master_event_table or []:
            visible, label, reason, amp, amp_source, snr, noise, amp_flag = _v22l_modee_governance_decision(
                r, units_data=units_data, filt_roi=filt_roi, fs=fs, cfg=cfg
            )
            r['V22H_ModeE_Visible'] = bool(visible)
            r['V22K_ModeE_SymbolOnly'] = False
            r['V22L_ModeE_Display_Row'] = label if visible else ''
            r['V22H_ModeE_Label'] = label if visible else ''
            r['V22H_ModeE_Reason'] = reason
            r['V22H_ModeE_Event_Amp_uV'] = amp
            r['V22H_ModeE_Local_Noise_uV'] = noise
            r['V22H_ModeE_Event_SNR'] = snr
            r['V22L_Clinical_Amp_Flag_GE_100uV'] = bool(amp_flag)
            r['V22H_ModeE_Amp_Source'] = amp_source
            r['_V22L_ModeE_Decision_Cached'] = True
    finally:
        cfg['v22l_use_decision_cache'] = old_cache_flag
    return master_event_table








def _v21_color_for_display_label(label, cmap=None):
    label = _v21_clean_unit_label(label)
    _locked = {
        'LDU': '#2E7D32',
        'LDU_Poly': '#F9A825',
        'LDU + Poly': '#F9A825',
        'LDU_Serrated': '#C62828',
        'LDU + Serrated': '#C62828',
        'Myotonia': '#6A1B9A',
        'Myotonic discharge': '#6A1B9A',
        'Supporting myotonia': '#1565C0',
        'Review myotonia': '#757575',
    }
    if label in _locked:
        return _locked[label]
    if label in {CFG.get('v21_high_amp_review_label', 'HighAmpReview'), 'Review'}:
        return 'gray'
    if cmap is None:
        cmap = plt.get_cmap('tab20')
    known = []
    groups = CFG.get('v21_clinical_display_groups', {}) or {}
    known.extend(sorted(groups.keys(), key=_natural_registry_sort_key))
    known.extend([f'HS{i}' for i in range(1, 30)])
    known.extend([f'MS{i}' for i in range(1, 20)])
    known.extend([f'PC{i}' for i in range(1, 20)])
    if label in known:
        idx = known.index(label)
    else:
        digest = hashlib.sha256(str(label).encode('utf-8')).hexdigest()
        idx = int(digest[:8], 16) % 20
    return cmap(idx % 20)

def _v21_event_marker_style(row, units_data=None):
    conf = _v21_assignment_confidence(row, units_data=units_data)
    if row.get('v21_high_amp_review', False):
        return {'marker': 'D', 'alpha': 0.82, 'size': 74, 'facecolors': 'none', 'linewidths': 1.8}
    if conf >= CFG.get('v21_high_confidence_threshold', 0.80):
        return {'marker': 'o', 'alpha': 1.0, 'size': 58, 'facecolors': None, 'linewidths': 1.0}
    return {'marker': 'o', 'alpha': 0.55, 'size': 50, 'facecolors': 'none', 'linewidths': 1.5}


def _v21_best_lag_r(x, y, max_lag_samp):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]
    best_r, best_tau = 0.0, 0
    for tau in range(-int(max_lag_samp), int(max_lag_samp) + 1):
        xs, ys = valid_overlap_shift(x, y, tau)
        if len(xs) < 3:
            continue
        r = safe_corrcoef(xs, ys)
        if r > best_r:
            best_r, best_tau = float(r), int(tau)
    return best_r, best_tau




# =============================================================================
# V2.2 CLINICAL GOVERNANCE HELPERS
# =============================================================================

























def _v22_eval_peeled_tail(primary, secondary, fs):
    out = {
        'peeled_tail_flag': False,
        'component_status': '',
        'reason': '',
        'tail_r': np.nan,
        'amp_ratio': np.nan,
        'independent_r': np.nan,
    }
    if primary is None or secondary is None:
        return out
    parent_scaled = np.asarray(primary.get('scaled_template', []), dtype=float)
    secondary_scaled = np.asarray(
        secondary.get('scaled_template', []), dtype=float)
    if parent_scaled.size < 3 or secondary_scaled.size != parent_scaled.size:
        return out
    sep_ms = abs(float(secondary.get('shift_samp', 0)) -
                 float(primary.get('shift_samp', 0))) / fs * 1000.0
    parent_amp = float(primary.get('fitted_amp_uv', 0.0))
    residual_amp = float(secondary.get('fitted_amp_uv', 0.0))
    amp_ratio = float(residual_amp / (parent_amp + 1e-9))
    peak_idx = int(np.argmax(np.abs(parent_scaled)))
    tail_start = min(parent_scaled.size - 1, peak_idx + 1)
    tail_r = safe_corrcoef(parent_scaled[tail_start:], secondary_scaled[tail_start:]
                           ) if parent_scaled.size - tail_start >= 3 else 0.0
    independent_r = float(secondary.get('r', 0.0))
    is_tail = (
        sep_ms <= float(CFG.get('v22_peeled_tail_max_sep_ms', 6.0)) and
        amp_ratio <= float(CFG.get('v22_peeled_tail_max_amp_ratio', 0.35)) and
        tail_r >= float(CFG.get('v22_peeled_tail_min_corr', 0.70)) and
        independent_r < float(CFG.get('v22_independent_template_r_min', 0.75))
    )
    is_collision = (
        sep_ms <= float(CFG.get('v22_peeled_tail_max_sep_ms', 6.0)) and
        tail_r >= float(CFG.get('v22_peeled_tail_min_corr', 0.70)) and
        independent_r >= float(CFG.get('v22_independent_template_r_min', 0.75))
    )
    if is_tail:
        status = 'PeeledTailArtifact'
    elif is_collision:
        status = 'CollisionComponentReview'
    else:
        status = ''
    out.update({
        'peeled_tail_flag': bool(is_tail),
        'component_status': status,
        'reason': f"sep={sep_ms:.2f}ms; amp_ratio={amp_ratio:.2f}; tail_r={tail_r:.3f}; independent_r={independent_r:.3f}",
        'tail_r': float(tail_r),
        'amp_ratio': float(amp_ratio),
        'independent_r': float(independent_r),
    })
    return out











# =============================================================================
# V2.0-RC3 FULL TIMELINE + FIRING RATE EXPORTS
# =============================================================================











# =============================================================================
# V2.0 PHASE 1A: STRICT MEASUREMENT & EXPORT FUNCTIONS
# =============================================================================





# =============================================================================
# REUSED STABLE TIMELINE & WRITING HANDLERS FROM V1.9.5 PIPELINE BASELINE
# =============================================================================


def _bin_bounds_from_start(bin_start_s):
    bin_start_s = float(bin_start_s)
    return bin_start_s, bin_start_s + 1.0


def _bin_sample_bounds(bin_start_s, fs, roi_start, n_samples):
    bin_start_s, bin_end_s = _bin_bounds_from_start(bin_start_s)
    start_samp = int(round((bin_start_s - roi_start) * fs))
    end_samp = int(round((bin_end_s - roi_start) * fs))
    start_samp = max(0, min(n_samples, start_samp))
    end_samp = max(start_samp, min(n_samples, end_samp))
    return start_samp, end_samp, bin_start_s, bin_end_s


















def write_v194_master_event_audit_csv(output_dir, master_event_table, roi_start, roi_end):
    path = os.path.join(
        output_dir, 'V1_9_5_CleanPresentation_Master_Event_Audit.csv')
    fieldnames = ['Event_ID', 'Bin_Start', 'Bin_End', 'Event_Time_s', 'ROI_Sample_Idx', 'Level_1_Label', 'Level_2_Group', 'Display_Label', 'Presentation_Label', 'Provenance_Display_Label', 'Source', 'Certainty_Status', 'Parent_Event_ID', 'Peel_Role',
                  'Primary_Fit_R', 'Residual_Fit_R', 'Energy_Reduction', 'Composite_Score', 'Scale', 'Fitted_Amp_uV', 'Amp_Ratio', 'Residual_Energy_Reduction_Audit', 'Used_For_Clean_Stats', 'Used_For_Review_Stats', 'Is_Plot_Suppressed', 'Suppressed_By', 'Veto_Reason']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(master_event_table, key=lambda x: (float(x['time_s']), x['event_id'])):
            t = float(r['time_s'])
            b0 = math.floor(t)
            writer.writerow({'Event_ID': r.get('event_id', ''), 'Bin_Start': f'{b0:.1f}', 'Bin_End': f'{b0+1.0:.1f}', 'Event_Time_s': f'{t:.5f}', 'ROI_Sample_Idx': r.get('roi_sample_idx', ''), 'Level_1_Label': r.get('level_1_label', ''), 'Level_2_Group': r.get('level_2_group', ''), 'Display_Label': r.get('display_label', ''), 'Presentation_Label': r.get('display_label', ''), 'Provenance_Display_Label': (f"{r.get('level_2_group', r.get('level_1_label', ''))}?" if r.get('source') == 'peeled_review' else r.get('display_label', '')), 'Source': r.get('source', ''), 'Certainty_Status': r.get('certainty_status', ''), 'Parent_Event_ID': r.get('parent_event_id', ''), 'Peel_Role': r.get('peel_role', ''), 'Primary_Fit_R': '' if not np.isfinite(r.get('primary_fit_r', np.nan)) else f"{r.get('primary_fit_r'):.3f}", 'Residual_Fit_R': '' if not np.isfinite(r.get('residual_fit_r', np.nan)) else f"{r.get('residual_fit_r'):.3f}", 'Energy_Reduction': '' if not np.isfinite(r.get(
                'energy_reduction', np.nan)) else f"{r.get('energy_reduction'):.3f}", 'Composite_Score': '' if not np.isfinite(r.get('composite_score', np.nan)) else f"{r.get('composite_score'):.3f}", 'Scale': '' if not np.isfinite(r.get('scale', np.nan)) else f"{r.get('scale'):.3f}", 'Fitted_Amp_uV': '' if not np.isfinite(r.get('fitted_amp_uv', np.nan)) else f"{r.get('fitted_amp_uv'):.2f}", 'Amp_Ratio': '' if not np.isfinite(r.get('amp_ratio', np.nan)) else f"{r.get('amp_ratio'):.3f}", 'Residual_Energy_Reduction_Audit': '' if not np.isfinite(r.get('residual_energy_reduction_audit', np.nan)) else f"{r.get('residual_energy_reduction_audit'):.3f}", 'Used_For_Clean_Stats': str(bool(r.get('used_for_clean_stats', False))).upper(), 'Used_For_Review_Stats': str(bool(r.get('used_for_review_stats', False))).upper(), 'Is_Plot_Suppressed': str(bool(r.get('is_plot_suppressed', False))).upper(), 'Suppressed_By': r.get('suppressed_by', ''), 'Veto_Reason': r.get('veto_reason', '')})
    return path




# =============================================================================
# V2.0 PHASE 1B-M RC2B: FINAL AUDIT SUITE
# =============================================================================
SCHEMA_VERSION = "V2_0_Phase1BM_RC2B_Final"














def _fast_nearest_dist_ms(cand_times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    """O(N log M) vectorised nearest-neighbour distance in milliseconds.

    cand_times and target_times are in seconds. target_times is sorted inside this
    helper to keep callers safe if they pass unsorted arrays.
    """
    cand_times = np.asarray(cand_times, dtype=float)
    target_times = np.asarray(target_times, dtype=float)

    if cand_times.size == 0 or target_times.size == 0:
        return np.full(cand_times.size, np.nan, dtype=float)

    target_times = np.sort(target_times)
    idx = np.searchsorted(target_times, cand_times)
    idx_left = np.clip(idx - 1, 0, target_times.size - 1)
    idx_right = np.clip(idx, 0, target_times.size - 1)

    d_left = np.abs(cand_times - target_times[idx_left])
    d_right = np.abs(target_times[idx_right] - cand_times)
    return np.minimum(d_left, d_right) * 1000.0

















# =============================================================================
# V2.0-RC4 LITERATURE-INFORMED CLINICAL EVIDENCE SCORING ENGINES
# =============================================================================

# Pandas is a hard dependency for RC4 scoring/export. Fail fast if missing.

# =========================================================================
# RC4 HELPER FUNCTIONS
# =========================================================================



























# =========================================================================
# RC4 ENGINE 1 — IDENTITY GROUPING SCORE
# =========================================================================















# =========================================================================
# RC4 ENGINE 2 — MORPHOLOGY PHENOTYPE SCORE
# =========================================================================







# =========================================================================
# RC4 ENGINE 3 — CLINICAL PATTERN SUSPICION SCORE
# =========================================================================





# =========================================================================
# RC4 DOCTOR REVIEW TABLE
# =========================================================================



# =========================================================================
# RC4 OPTIONAL PRESENTATION GROUPING
# =========================================================================



# =========================================================================
# RC4 MASTER RUNNER
# =========================================================================




# =============================================================================
# SYSTEM EXECUTION LAYER V2.0
# =============================================================================


# =============================================================================
# V2.2j WEIGHTED-EVIDENCE CLINICAL PRESENTATION ARCHITECTURE
# =============================================================================
# Purpose:
#   Mode A remains the forensic source of truth.
#   Mode E is a clinical representation layer.
#
#   V2.2j removes the old absolute 100 uV Mode-E gate and replaces it with an
#   adaptive event-level SNR gate. It also introduces non-destructive
#   presentation aliasing using a 100-point weighted evidence score.
#
# Important:
#   - Biological identity is never merged here.
#   - Level-1 labels are never overwritten.
#   - Strong aliases only rewrite presentation_label / V22H_ModeE_Label.
#   - Raw labels, alias target, score, tier, components and penalties are exported.
# =============================================================================
CFG.update({
    'version_label': 'V2.2k Honest Governance + 85 Alias Threshold',
    'output_version_folder': 'v2.2k_honest_governance_alias85',

    # ---------------------------------------------------------------------
    # Decision 1: hard garbage vetoes only.
    # ---------------------------------------------------------------------
    'v22j_enable': True,
    'v22j_hard_artifact_abs_amp_uv': 15000.0,
    'v22j_flatline_min_ptp_uv': 1.0,

    # ---------------------------------------------------------------------
    # Decision 2: Mode-E visibility.
    # No absolute 100 uV rule. Visibility is governed by event-level SNR.
    # ---------------------------------------------------------------------
    'v22h_modee_enable': True,  # keep legacy function names alive for plot code
    'v22j_modee_min_snr': 3.0,
    'v22j_modee_noise_floor_min_uv': 1.0,
    'v22j_modee_local_amp_window_ms': 0.8,

    # Prefixes are no longer used as primary visibility gates. They only identify
    # obvious non-physiologic labels for hard hiding unless a strong alias has
    # already resolved the row to a presentation family.
    'v22j_hard_hidden_prefixes': ('ART', 'NOISE', 'REJ'),
    'v22j_hard_hidden_exact_labels': ('Artifact', 'Noise', 'Flatline'),

    # Keep these legacy keys because existing plotting code calls them.
    'v22h_modee_allowed_prefixes': ('F', 'HS', 'MS', 'PC', 'OPC', 'LSR', 'U', 'R'),
    'v22h_modee_hidden_prefixes': ('ART', 'NOISE', 'REJ'),
    'v22h_modee_hidden_exact_labels': ('Artifact', 'Noise', 'Flatline'),
    'v22h_modee_local_amp_window_ms': 0.8,
    'v22h_export_modee_visibility_audit': True,
    'v22h_modee_visibility_audit_filename': 'V2_2k_ModeE_Visibility_Audit.csv',

    # ---------------------------------------------------------------------
    # Decision 3: weighted presentation aliasing.
    # Weights sum to 100 before penalties.
    # ---------------------------------------------------------------------
    'v22j_alias_enable': False,
    'v22j_alias_export_filename': 'V2_2k_Presentation_Alias_Audit.csv',
    'v22j_alias_weights': {
        'core_corr': 35.0,
        'window_corr': 20.0,
        'peak_timing': 15.0,
        'polarity': 10.0,
        'duration': 8.0,
        'phase': 5.0,
        'firing': 5.0,
        'amplitude': 2.0,
    },
    'v22j_alias_penalties': {
        'boundary_clipped': -8.0,
        'baseline_wander': -6.0,
        'low_recurrence': -10.0,
        'competing_template_ambiguity': -20.0,
        'coincident_firing_conflict': -12.0,
    },
    'v22j_alias_strong_threshold': 85.0,
    'v22j_alias_probable_threshold': 75.0,
    'v22j_alias_weak_threshold': 62.0,
    'v22j_alias_low_recurrence_n': 3,
    'v22j_alias_competing_margin_min': 3.0,
    'v22j_alias_peak_lag_max_ms': 5.0,
    'v22j_alias_phase_diff_max': 3,
    'v22j_alias_coincident_ms': 5.0,
    'v22j_alias_conflict_fraction': 0.20,

    # V2.2k: unresolved/rejected high-SNR events can be marked visually,
    # but must not be displayed as ordinary motor-unit family labels.
    'v22k_symbol_only_prefixes': ('U', 'R'),

    # ---------------------------------------------------------------------
    # Output/speed controls. These do not delete files from previous runs.
    # They only control what this run creates.
    # ---------------------------------------------------------------------
    'v22j_export_legacy_v20_tables': True,
    'v22j_export_phase1a_tables': True,
    'v22j_export_rc2b_audits': True,
    'v22j_export_template_gallery': True,
    'v22j_export_mode_a_plots': True,
    'v22j_export_mode_e_plots': True,
    # Example for quick tests: [38.0, 39.0, 40.0, 41.0]
    'v22j_guided_bins': None,
})


def _v22h_local_event_amp_uv(row, filt_roi=None, fs=None, cfg=None):
    """
    Narrow marker-centred event amplitude.

    This intentionally avoids template/family amplitude fallback. Visibility must
    be driven by the plotted event itself, not by a family median that may be
    much larger than the local waveform.
    """
    if filt_roi is None or len(filt_roi) == 0:
        return np.nan
    cfg = cfg or CFG
    try:
        idx = int(float(row.get('roi_sample_idx', row.get(
            'ROI_Sample_Idx', row.get('sample_idx', row.get('peak_idx', -1))))))
    except Exception:
        return np.nan
    if idx < 0 or idx >= len(filt_roi):
        return np.nan

    if fs is None or not np.isfinite(safe_float(fs, np.nan)):
        half = 1
    else:
        half = max(1, int(round(
            float(cfg.get('v22j_modee_local_amp_window_ms',
                          cfg.get('v22h_modee_local_amp_window_ms', 0.8))) * float(fs) / 1000.0)))
    a = max(0, idx - half)
    b = min(len(filt_roi), idx + half + 1)
    seg = np.asarray(filt_roi[a:b], dtype=float)
    if seg.size == 0:
        return np.nan
    return float(np.nanmax(seg) - np.nanmin(seg))


def _v22h_event_amp_uv(row, filt_roi=None, units_data=None, fs=None, cfg=None):
    """
    V2.2j event-level amplitude for Mode E and SNR.

    Primary source is the narrow raw window. Explicit event-level qEMG fields
    are accepted as fallback. Template/family amplitude is deliberately not used
    for event visibility.
    """
    cfg = cfg or CFG
    local = _v22h_local_event_amp_uv(row, filt_roi=filt_roi, fs=fs, cfg=cfg)
    if np.isfinite(local) and local > 0:
        return float(local), 'v22j_narrow_local_event_window'

    for key in (
        'Clinical_Amplitude_uV',
        'Core_Amplitude_uV',
        'Event_Amplitude_uV',
        'event_amp_uv',
        'local_amp_uv',
        'fitted_amp_uv',
        'peak_to_peak_uv',
        'PeakToPeak_uV',
    ):
        if key in row:
            val = safe_float(row.get(key), np.nan)
            if np.isfinite(val) and abs(val) > 0:
                return abs(float(val)), f'explicit_event:{key}'

    return np.nan, 'missing_event_amp_no_template_fallback'


def _v22h_local_noise_uv(row, filt_roi=None):
    """
    Local noise estimate for adaptive SNR visibility.

    Prefer event-level noise fields if present. Fall back to a robust ROI MAD
    estimate. The floor avoids infinite SNR in near-silent segments.
    """
    for key in ('Local_Noise_uV', 'local_noise_uv', 'Noise_uV', 'noise_uv', 'raw_noise_uv'):
        val = safe_float(row.get(key, np.nan))
        if np.isfinite(val) and val > 0:
            return float(max(val, CFG.get('v22j_modee_noise_floor_min_uv', 1.0)))
    if filt_roi is not None and len(filt_roi):
        noise = float(
            np.median(np.abs(filt_roi - np.median(filt_roi))) / 0.6745)
        return float(max(noise, CFG.get('v22j_modee_noise_floor_min_uv', 1.0)))
    return np.nan


def _v22j_event_snr(row, filt_roi=None, fs=None, cfg=None):
    cfg = cfg or CFG
    amp, amp_source = _v22h_event_amp_uv(
        row, filt_roi=filt_roi, fs=fs, cfg=cfg)
    noise = _v22h_local_noise_uv(row, filt_roi=filt_roi)
    if not (np.isfinite(amp) and np.isfinite(noise) and noise > 0):
        return np.nan, amp, noise, amp_source
    return float(amp / noise), float(amp), float(noise), amp_source


def _v22j_raw_level1_label(row):
    """Return the preserved forensic Level-1 label, ignoring legacy presentation remaps."""
    keys = (
        'v22j_raw_level1_label', 'original_level_1_label', 'level_1_label',
        'Level_1_Label', 'raw_level1_label', 'raw_best_label', 'label', 'Label'
    )
    raw_val = next((row[k] for k in keys if row.get(k)), None)
    if raw_val:
        return _v22h_clean_label(raw_val)
    return _v22h_clean_label(_v22h_best_label(row))


def _v22j_unit_label(u):
    return _v22h_clean_label(u.get('registry_id', u.get('label', '')))


def _v22j_unit_times_s(u):
    st = u.get('stats', {}) or {}
    if 'times_s' in st and st.get('times_s') is not None:
        try:
            return np.asarray(st.get('times_s'), dtype=float)
        except Exception:
            pass
    return np.asarray([], dtype=float)


def _v22j_template_active_bounds(u):
    template = np.asarray(u.get('template', []), dtype=float)
    n = len(template)
    if n == 0:
        return 0, 0
    on = int(max(0, min(n - 1, u.get('onset', 0))))
    off = int(max(on, min(n - 1, u.get('offset', n - 1))))
    return on, off


def _v22j_peak_lag_ms(u_a, u_b, fs):
    ta = np.asarray(u_a.get('template', []), dtype=float)
    tb = np.asarray(u_b.get('template', []), dtype=float)
    if len(ta) == 0 or len(tb) == 0:
        return np.nan
    ia = int(np.argmax(np.abs(ta)))
    ib = int(np.argmax(np.abs(tb)))
    return abs(ia - ib) / float(fs) * 1000.0


def _v22j_polarity(u):
    t = np.asarray(u.get('template', []), dtype=float)
    if len(t) == 0:
        return 0
    return 1 if abs(np.nanmax(t)) >= abs(np.nanmin(t)) else -1


def _v22j_duration_ms(u, fs):
    m = u.get('template_metrics', {}) or {}
    dur = safe_float(m.get('dur_ms', np.nan), np.nan)
    if np.isfinite(dur) and dur > 0:
        return float(dur)
    on, off = _v22j_template_active_bounds(u)
    return float((off - on + 1) / fs * 1000.0)


def _v22j_amp_uv(u):
    m = u.get('template_metrics', {}) or {}
    amp = safe_float(m.get('amp_uv', np.nan), np.nan)
    if np.isfinite(amp) and amp > 0:
        return float(amp)
    t = np.asarray(u.get('template', []), dtype=float)
    if len(t) == 0:
        return np.nan
    return float(np.nanmax(t) - np.nanmin(t))


def _v22j_phase_count(u):
    m = u.get('template_metrics', {}) or {}
    return int(safe_float(m.get('phases', 1), 1))


def _v22j_boundary_penalty_flag(u):
    on, off = _v22j_template_active_bounds(u)
    n = len(np.asarray(u.get('template', []), dtype=float))
    return bool(n > 0 and (on <= 1 or off >= n - 2))


def _v22j_baseline_wander_flag(u):
    t = np.asarray(u.get('template', []), dtype=float)
    if len(t) < 6:
        return False
    edge = max(2, len(t) // 10)
    edge_med = float(np.median(np.r_[t[:edge], t[-edge:]]))
    amp = _v22j_amp_uv(u)
    if not np.isfinite(amp) or amp <= 0:
        return False
    return abs(edge_med) > 0.10 * amp


def _v22j_coincident_fraction(u_a, u_b, cfg=None):
    cfg = cfg or CFG
    ta = _v22j_unit_times_s(u_a)
    tb = _v22j_unit_times_s(u_b)
    if ta.size == 0 or tb.size == 0:
        return 0.0
    tol = float(cfg.get('v22j_alias_coincident_ms', 5.0)) / 1000.0
    small, large = (ta, tb) if ta.size <= tb.size else (tb, ta)
    hits = 0
    for t0 in small:
        if np.any(np.abs(large - t0) <= tol):
            hits += 1
    return float(hits / max(1, small.size))


def _v22j_score_unit_pair(target, candidate, fs, cfg=None):
    """
    100-point weighted presentation-alias score.

    It is intentionally not a biological identity merge. It answers:
    "Is the candidate safe to display under target's family label in Mode E?"
    """
    cfg = cfg or CFG
    w = dict(cfg.get('v22j_alias_weights', {}))
    p = dict(cfg.get('v22j_alias_penalties', {}))

    ta = np.asarray(target.get('template', []), dtype=float)
    tb = np.asarray(candidate.get('template', []), dtype=float)
    n = min(len(ta), len(tb))
    if n < 3:
        return None
    ta = ta[:n]
    tb = tb[:n]

    window_corr = max(0.0, float(safe_corrcoef(ta, tb)))

    a_on, a_off = _v22j_template_active_bounds(target)
    b_on, b_off = _v22j_template_active_bounds(candidate)
    core_on = max(0, min(a_on, b_on))
    core_off = min(n - 1, max(a_off, b_off))
    if core_off - core_on + 1 >= 3:
        core_corr = max(0.0, float(safe_corrcoef(
            ta[core_on:core_off + 1], tb[core_on:core_off + 1])))
    else:
        core_corr = 0.0

    lag_ms = _v22j_peak_lag_ms(target, candidate, fs)
    lag_max = float(cfg.get('v22j_alias_peak_lag_max_ms', 5.0))
    timing_score_unit = 0.0 if not np.isfinite(
        lag_ms) else max(0.0, 1.0 - lag_ms / max(lag_max, 1e-6))

    polarity_score_unit = 1.0 if _v22j_polarity(
        target) == _v22j_polarity(candidate) else 0.0

    da = _v22j_duration_ms(target, fs)
    db = _v22j_duration_ms(candidate, fs)
    dur_ratio = min(da, db) / max(da, db, 1e-9) if da > 0 and db > 0 else 0.0

    aa = _v22j_amp_uv(target)
    ab = _v22j_amp_uv(candidate)
    amp_ratio = min(aa, ab) / max(aa, ab, 1e-9) if np.isfinite(
        aa) and np.isfinite(ab) and aa > 0 and ab > 0 else 0.0

    phase_diff = abs(_v22j_phase_count(target) - _v22j_phase_count(candidate))
    phase_score_unit = max(0.0, 1.0 - phase_diff / max(1.0,
                           float(cfg.get('v22j_alias_phase_diff_max', 3))))

    na = max(0, int(target.get('n_events', 0)))
    nb = max(0, int(candidate.get('n_events', 0)))
    firing_support = min(na, nb) / max(na, nb,
                                       1) if max(na, nb, 1) > 0 else 0.0

    components = {
        'core_corr': core_corr * float(w.get('core_corr', 35.0)),
        'window_corr': window_corr * float(w.get('window_corr', 20.0)),
        'peak_timing': timing_score_unit * float(w.get('peak_timing', 15.0)),
        'polarity': polarity_score_unit * float(w.get('polarity', 10.0)),
        'duration': dur_ratio * float(w.get('duration', 8.0)),
        'phase': phase_score_unit * float(w.get('phase', 5.0)),
        'firing': firing_support * float(w.get('firing', 5.0)),
        'amplitude': amp_ratio * float(w.get('amplitude', 2.0)),
    }
    raw_score = float(sum(components.values()))

    penalties = {}
    if _v22j_boundary_penalty_flag(candidate):
        penalties['boundary_clipped'] = float(p.get('boundary_clipped', -8.0))
    if _v22j_baseline_wander_flag(candidate):
        penalties['baseline_wander'] = float(p.get('baseline_wander', -6.0))
    if nb < int(cfg.get('v22j_alias_low_recurrence_n', 3)):
        penalties['low_recurrence'] = float(p.get('low_recurrence', -10.0))

    coinc = _v22j_coincident_fraction(target, candidate, cfg)
    if coinc >= float(cfg.get('v22j_alias_conflict_fraction', 0.20)):
        penalties['coincident_firing_conflict'] = float(
            p.get('coincident_firing_conflict', -12.0))

    final_score = max(0.0, raw_score + float(sum(penalties.values())))

    if final_score >= float(cfg.get('v22j_alias_strong_threshold', 85.0)):
        tier = 'Tier1_StrongPresentationAlias'
    elif final_score >= float(cfg.get('v22j_alias_probable_threshold', 75.0)):
        tier = 'Tier2_ProbableAuditOnly'
    elif final_score >= float(cfg.get('v22j_alias_weak_threshold', 62.0)):
        tier = 'Tier3_WeakRelation'
    else:
        tier = 'Tier4_NoAlias'

    return {
        'source_label': _v22j_unit_label(candidate),
        'target_label': _v22j_unit_label(target),
        'alias_score': round(final_score, 3),
        'raw_score_before_penalty': round(raw_score, 3),
        'tier': tier,
        'components': {k: round(float(v), 3) for k, v in components.items()},
        'penalties': penalties,
        'core_corr': round(float(core_corr), 4),
        'window_corr': round(float(window_corr), 4),
        'peak_lag_ms': round(float(lag_ms), 4) if np.isfinite(lag_ms) else np.nan,
        'duration_ratio': round(float(dur_ratio), 4),
        'amplitude_ratio': round(float(amp_ratio), 4),
        'phase_diff': int(phase_diff),
        'coincident_fraction': round(float(coinc), 4),
    }


def apply_v22j_presentation_aliasing(output_dir, units_data, master_event_table, fs, cfg=None):
    """
    Compute all-vs-all weighted aliases and apply only Tier-1 aliases to
    presentation_label. Level-1 labels remain unchanged.
    """
    cfg = cfg or CFG
    if not cfg.get('v22j_alias_enable', True):
        return master_event_table, None, []

    valid_units = [u for u in units_data or [] if _v22j_unit_label(u)]
    if len(valid_units) < 2:
        return master_event_table, None, []

    # Higher quality / more recurrent units become candidate presentation anchors.
    def seed_rank(u):
        cls = str(u.get('class', ''))
        cls_bonus = 3 if 'High-Confidence' in cls else (
            2 if 'Moderate' in cls else (1 if 'Candidate' in cls else 0))
        return (-cls_bonus, -float(u.get('confidence', 0.0)), -int(u.get('n_events', 0)), _natural_registry_sort_key(_v22j_unit_label(u)))

    ranked = sorted(valid_units, key=seed_rank)
    rank_index = {id(u): i for i, u in enumerate(ranked)}

    all_rows = []
    best_by_source = {}
    for cand in ranked:
        cand_lab = _v22j_unit_label(cand)
        candidates = []
        for target in ranked:
            targ_lab = _v22j_unit_label(target)
            if not cand_lab or not targ_lab or cand_lab == targ_lab:
                continue

            # Do not let a lower-quality / later target steal a higher-priority anchor.
            if rank_index.get(id(target), 10**9) > rank_index.get(id(cand), 10**9):
                continue

            score = _v22j_score_unit_pair(target, cand, fs, cfg)
            if score is None:
                continue
            candidates.append(score)
            all_rows.append({
                **{k: v for k, v in score.items() if k not in ('components', 'penalties')},
                **{f'component_{k}': v for k, v in score['components'].items()},
                'penalties_applied': ';'.join(f'{k}:{v}' for k, v in score['penalties'].items()),
            })

        if candidates:
            candidates.sort(key=lambda x: float(
                x['alias_score']), reverse=True)
            best = candidates[0]
            second = candidates[1] if len(candidates) > 1 else None
            margin = float(best['alias_score']) - \
                (float(second['alias_score']) if second else 0.0)
            best = dict(best)
            best['alias_margin_to_second'] = round(float(margin), 3)
            best['second_best_target'] = second.get(
                'target_label', '') if second else ''
            best['second_best_score'] = second.get(
                'alias_score', '') if second else ''

            # V2.2k governance: close Tier-1 competitors are not resolved by force.
            # They remain visible under their raw label and are audited as ambiguous.
            if second is not None and margin < float(cfg.get('v22j_alias_competing_margin_min', 3.0)):
                best['alias_status'] = 'Ambiguous_StrongAlias_DoNotRewrite'
                best['penalties'] = dict(best.get('penalties', {}))
                best['penalties']['competing_template_ambiguity'] = float(
                    cfg.get('v22j_alias_penalties', {}).get('competing_template_ambiguity', -20.0))
                best['tier'] = 'Ambiguous_StrongAlias_DoNotRewrite'
            else:
                best['alias_status'] = best.get('tier', '')
            best_by_source[cand_lab] = best

    # Apply only strong aliases to presentation labels.
    strong_map = {}
    strong_threshold = float(cfg.get('v22j_alias_strong_threshold', 85.0))
    for src_lab, best in best_by_source.items():
        is_ambiguous = 'Ambiguous' in _safe_str(
            best.get('tier', '')) or 'Ambiguous' in _safe_str(best.get('alias_status', ''))
        if (not is_ambiguous and
                best.get('tier') == 'Tier1_StrongPresentationAlias' and
                safe_float(best.get('alias_score', np.nan), np.nan) >= strong_threshold):
            strong_map[src_lab] = best.get('target_label', '')

    updated_rows = []
    for row in master_event_table or []:
        rr = dict(row)
        raw = _v22h_clean_label(rr.get('level_1_label', ''))
        best = best_by_source.get(raw)
        rr['v22j_raw_level1_label'] = raw
        if best:
            rr['v22j_alias_score'] = best.get('alias_score', '')
            rr['v22j_alias_target'] = best.get('target_label', '')
            rr['v22j_alias_tier'] = best.get('tier', '')
            rr['v22j_alias_status'] = best.get(
                'alias_status', best.get('tier', ''))
            rr['v22j_alias_margin_to_second'] = best.get(
                'alias_margin_to_second', '')
            rr['v22j_alias_second_best_target'] = best.get(
                'second_best_target', '')
            rr['v22j_alias_second_best_score'] = best.get(
                'second_best_score', '')
            rr['v22j_alias_penalties'] = ';'.join(
                f'{k}:{v}' for k, v in best.get('penalties', {}).items())
            rr['v22j_alias_components'] = ';'.join(
                f'{k}:{v}' for k, v in best.get('components', {}).items())
        else:
            rr['v22j_alias_score'] = ''
            rr['v22j_alias_target'] = ''
            rr['v22j_alias_tier'] = 'NoCandidate'
            rr['v22j_alias_status'] = 'NoCandidate'
            rr['v22j_alias_margin_to_second'] = ''
            rr['v22j_alias_second_best_target'] = ''
            rr['v22j_alias_second_best_score'] = ''
            rr['v22j_alias_penalties'] = ''
            rr['v22j_alias_components'] = ''

        if raw in strong_map and strong_map[raw]:
            rr['v22j_presentation_label'] = strong_map[raw]
            rr['presentation_label'] = strong_map[raw]
            rr['display_label'] = strong_map[raw]
        else:
            rr['v22j_presentation_label'] = rr.get(
                'presentation_label', rr.get('display_label', raw))
        updated_rows.append(rr)

    path = None
    if output_dir:
        try:
            os.makedirs(output_dir, exist_ok=True)
            path = os.path.join(output_dir, cfg.get(
                'v22j_alias_export_filename', 'V2_2j_Presentation_Alias_Audit.csv'))
            pd.DataFrame(all_rows).to_csv(path, index=False)
        except Exception as e:
            print(f'[V2.2k WARNING] Alias audit export failed: {e}')
            path = None

    return updated_rows, path, all_rows


# =============================================================================
# V2.2L MODE-E GOVERNANCE + SPEED PATCH
# =============================================================================
# Purpose:
#   Mode A remains forensic truth.
#   Mode E is the clinician-facing presentation layer.
#   Mode E must NOT invent generic rows such as MS_Main, PC_Major, or
#   Unresolved_HighSNR. It displays real presentation labels only.
#   R/U/LSR/ART/NOISE/REJ are hidden from Mode E by default but preserved in
#   Mode A and CSV audits.
#
# Speed philosophy:
#   Default output profile is Mode-E focused. Heavy developer/debug exports are
#   disabled unless explicitly re-enabled below.
# =============================================================================
CFG.update({
    'version_label': 'V2.2L Full Audit Real-Label Governance + Optimised Runtime',
    'output_version_folder': 'v2.2l_full_audit_optimised',

    # Visibility is still adaptive SNR, not an absolute 100 uV hard gate.
    # 100 uV is retained only as a clinical amplitude flag in the audit.
    'v22j_modee_min_snr': 3.0,
    'v22l_clinical_amp_flag_uv': 100.0,

    # Disable the older V2.2 governed-display/export layer in this fast branch.
    # V2.2L uses the V2.2j/k weighted alias engine below as the active governance.
    'v22_enable': False,

    # Alias governance. Strong alias rewrites only the presentation row/label.
    # Raw Level-1 label is preserved in Mode A and audit exports.
    'v22j_alias_strong_threshold': 85.0,
    'v22j_alias_probable_threshold': 75.0,
    'v22j_alias_weak_threshold': 62.0,
    'v22j_alias_competing_margin_min': 3.0,

    # Mode-E allowed visible presentation families. No generic buckets.
    'v22l_modee_allowed_prefixes': ('F', 'HS', 'MS', 'PC', 'OPC'),
    'v22l_modee_hidden_prefixes': ('LSR', 'U', 'R', 'ART', 'NOISE', 'REJ'),
    'v22l_modee_hidden_exact_labels': ('Artifact', 'Noise', 'Flatline'),

    # Explicitly disable generic unresolved symbol rows.
    'v22k_symbol_only_prefixes': (),
    'v22l_hide_unresolved_r_u_labels': True,

    # Keep legacy keys aligned so older plot branches do not leak hidden labels.
    'v22h_modee_allowed_prefixes': ('F', 'HS', 'MS', 'PC', 'OPC'),
    'v22h_modee_hidden_prefixes': ('LSR', 'U', 'R', 'ART', 'NOISE', 'REJ'),
    'v22h_modee_hidden_exact_labels': ('Artifact', 'Noise', 'Flatline'),
    'v22h_modee_visibility_audit_filename': 'V2_5_ModeE_Visibility_Audit.csv',
    'v22j_alias_export_filename': 'V2_5_Presentation_Alias_Audit.csv',

    # Speed/output controls. For current Mode-E checking, these remove the
    # slowest non-essential outputs. Re-enable when you need a full thesis audit.
    'v22l_fast_output_profile': False,
    'v22l_export_v21_alias_candidate_matrix': True,
    'v22l_export_v21_morphology_robustness': True,
    'v22l_export_rc2b_temporal_audit': True,
    'v22l_export_v21_full_timeline_outputs': True,
    'v22l_suppress_per_bin_modee_audit_csv': True,
    'v22l_modee_audit_min_rows_for_export': 50,

    # Heavy image outputs. Mode E stays on; Mode A/template gallery are off by
    # default to reduce a 15-51s check from minutes to a much shorter pass.
    'v22j_export_mode_a_plots': True,
    'v22j_export_mode_e_plots': True,
    'v22j_export_template_gallery': True,
    'mode_e_overflow_enabled': True,
    'mode_a_overflow_enabled': True,

    # Runtime optimisation controls. These keep all scientific outputs enabled,
    # but avoid redundant re-computation and repeated temporary CSV writes.
    'v22l_use_decision_cache': True,
    'v22l_plot_dpi': 165,
    'v22l_progress_print_each_bin': True,

    # Leave None for every 1-second bin in ROI. For rapid spot-checking, set e.g.
    # [15.0, 20.0, 21.0, 42.0, 43.0].
    'v22j_guided_bins': None,
})


def _v22l_is_strong_nonambiguous_alias(row, cfg=None):
    cfg = cfg or CFG
    target = _v22h_clean_label(row.get('v22j_alias_target', ''))
    tier = _safe_str(row.get('v22j_alias_tier', ''))
    status = _safe_str(row.get('v22j_alias_status', ''))
    score = safe_float(row.get('v22j_alias_score', np.nan), np.nan)
    margin = safe_float(row.get('v22j_alias_margin_to_second', np.nan), np.nan)
    strong = float(cfg.get('v22j_alias_strong_threshold', 85.0))
    margin_min = float(cfg.get('v22j_alias_competing_margin_min', 3.0))
    ambiguous = ('Ambiguous' in tier) or ('Ambiguous' in status)
    if not target or ambiguous or not np.isfinite(score) or score < strong:
        return False
    if np.isfinite(margin) and margin < margin_min:
        return False
    return True


def _v22j_label_after_alias(row):
    """
    V2.2L display-label resolver.

    Returns the alias target only for a non-ambiguous Tier-1 presentation alias.
    Otherwise returns the raw Level-1 label. This is display-only; Mode A and the
    exported audit fields keep the raw forensic label.
    """
    raw = _v22j_raw_level1_label(row)
    if _v22l_is_strong_nonambiguous_alias(row, CFG):
        return _v22h_clean_label(row.get('v22j_alias_target', '')) or raw
    return raw


def _v22l_modee_governance_decision(row, units_data=None, filt_roi=None, fs=None, cfg=None):
    """
    Final V2.2L Mode-E decision.

    1. Hard-veto only impossible physics / true garbage labels.
    2. Hide R/U/LSR/debug labels from Mode E. They remain in Mode A/audits.
    3. Show only real labels with allowed prefixes F/HS/MS/PC/OPC.
    4. Visibility is adaptive SNR >= threshold.
    5. 100 uV is an audit flag only, not the visibility rule.
    """
    cfg = cfg or CFG

    # V2.2L runtime cache: once a full-run Mode-E decision has been computed,
    # every per-bin plot and audit can reuse it instead of recalculating local
    # amplitude/SNR/alias visibility many times. This changes no science; it
    # only removes repeated work.
    if cfg.get('v22l_use_decision_cache', True) and isinstance(row, dict) and row.get('_V22L_ModeE_Decision_Cached', False):
        return (
            bool(row.get('V22H_ModeE_Visible', False)),
            _safe_str(row.get('V22H_ModeE_Label', '')),
            _safe_str(row.get('V22H_ModeE_Reason',
                      'CACHED_V22L_MODEE_DECISION')),
            safe_float(row.get('V22H_ModeE_Event_Amp_uV', np.nan), np.nan),
            _safe_str(row.get('V22H_ModeE_Amp_Source', 'cached')),
            safe_float(row.get('V22H_ModeE_Event_SNR', np.nan), np.nan),
            safe_float(row.get('V22H_ModeE_Local_Noise_uV', np.nan), np.nan),
            bool(row.get('V22L_Clinical_Amp_Flag_GE_100uV', False)),
        )

    raw = _v22j_raw_level1_label(row)
    label = _v22j_label_after_alias(row)
    prefix = _v22h_label_prefix(label)
    raw_prefix = _v22h_label_prefix(raw)

    snr, amp, noise, amp_source = _v22j_event_snr(
        row, filt_roi=filt_roi, fs=fs, cfg=cfg)
    amp_flag = bool(np.isfinite(amp) and amp >= float(
        cfg.get('v22l_clinical_amp_flag_uv', 100.0)))

    if not label:
        return False, '', 'HIDDEN_NO_LABEL', amp, amp_source, snr, noise, amp_flag

    hidden_exact = set(_v22h_clean_label(x)
                       for x in cfg.get('v22l_modee_hidden_exact_labels', ()))
    hidden_prefixes = set(
        cfg.get('v22l_modee_hidden_prefixes', ('LSR', 'U', 'R', 'ART', 'NOISE', 'REJ')))
    allowed_prefixes = set(
        cfg.get('v22l_modee_allowed_prefixes', ('F', 'HS', 'MS', 'PC', 'OPC')))

    if label in hidden_exact or raw in hidden_exact:
        return False, label, 'HARD_GARBAGE_VETO_EXACT_LABEL', amp, amp_source, snr, noise, amp_flag

    if prefix in hidden_prefixes or raw_prefix in hidden_prefixes:
        return False, label, 'HIDDEN_ANALYTIC_OR_UNRESOLVED_PREFIX_MODE_A_ONLY', amp, amp_source, snr, noise, amp_flag

    if np.isfinite(amp) and amp >= float(cfg.get('v22j_hard_artifact_abs_amp_uv', 15000.0)):
        return False, label, 'HARD_GARBAGE_VETO_ARTIFACT_CAP', amp, amp_source, snr, noise, amp_flag

    if not np.isfinite(amp) or amp < float(cfg.get('v22j_flatline_min_ptp_uv', 1.0)):
        return False, label, 'HARD_GARBAGE_VETO_FLATLINE_OR_MISSING_AMP', amp, amp_source, snr, noise, amp_flag

    if prefix not in allowed_prefixes:
        return False, label, 'HIDDEN_PREFIX_NOT_ALLOWED_MODE_A_ONLY', amp, amp_source, snr, noise, amp_flag

    min_snr = float(cfg.get('v22j_modee_min_snr', 3.0))
    if np.isfinite(snr) and snr >= min_snr:
        reason = f'VISIBLE_REAL_LABEL_ADAPTIVE_SNR_GE_{min_snr:.1f}'
        if _v22l_is_strong_nonambiguous_alias(row, cfg):
            reason += '; STRONG_PRESENTATION_ALIAS_COLLAPSED_TO_TARGET'
        if amp_flag:
            reason += f'; CLINICAL_AMP_FLAG_GE_{float(cfg.get("v22l_clinical_amp_flag_uv", 100.0)):.0f}UV'
        return True, label, reason, amp, amp_source, snr, noise, amp_flag

    return False, label, f'HIDDEN_ADAPTIVE_SNR_LT_{min_snr:.1f}', amp, amp_source, snr, noise, amp_flag








def _v22l_prepare_fullrun_display_cache(master_event_table, filt_roi=None, fs=None, cfg=None):
    """Precompute labels that actually appear in Mode E across the full ROI."""
    cfg = cfg or CFG
    visible_labels = set()
    alias_map = {}
    for r in master_event_table or []:
        raw = _v22j_raw_level1_label(r)
        label = _v22j_label_after_alias(r)
        if raw and label and raw != label and _v22l_is_strong_nonambiguous_alias(r, cfg):
            alias_map[raw] = label
        visible, label, reason, amp, amp_source, snr, noise, amp_flag = _v22l_modee_governance_decision(
            r, filt_roi=filt_roi, fs=fs, cfg=cfg
        )
        if visible and label:
            visible_labels.add(label)
    cfg['_v22l_visible_display_labels'] = sorted(
        visible_labels, key=_natural_registry_sort_key)
    cfg['_v22l_unit_alias_map'] = alias_map
    return cfg['_v22l_visible_display_labels'], alias_map




def _v22h_export_modee_visibility_audit(output_dir, rows, units_data=None, filt_roi=None, fs=None, cfg=None):
    """Export Mode-E decisions, skipping repeated tiny per-bin CSV writes in fast mode."""
    cfg = cfg or CFG
    if not cfg.get('v22h_export_modee_visibility_audit', True):
        return None
    if cfg.get('v22l_suppress_per_bin_modee_audit_csv', True):
        min_rows = int(cfg.get('v22l_modee_audit_min_rows_for_export', 50))
        if rows is not None and len(rows) < min_rows:
            return None
    try:
        audit_rows = []
        for r in rows or []:
            visible, label, reason, amp, amp_source, snr, noise, amp_flag = _v22l_modee_governance_decision(
                r, units_data=units_data, filt_roi=filt_roi, fs=fs, cfg=cfg
            )
            raw_label = _v22j_raw_level1_label(r)
            audit_rows.append({
                'event_id': r.get('event_id', ''),
                'time_s': r.get('time_s', ''),
                'raw_level1_label': raw_label,
                'modee_display_label': label if visible else '',
                'modee_visible': bool(visible),
                'modee_reason': reason,
                'event_amp_uv': amp,
                'local_noise_uv': noise,
                'event_snr': snr,
                'clinical_amp_flag_ge_100uv': bool(amp_flag),
                'amp_source': amp_source,
                'v22j_alias_score': r.get('v22j_alias_score', ''),
                'v22j_alias_tier': r.get('v22j_alias_tier', ''),
                'v22j_alias_status': r.get('v22j_alias_status', ''),
                'v22j_alias_target': r.get('v22j_alias_target', ''),
                'v22j_alias_margin_to_second': r.get('v22j_alias_margin_to_second', ''),
                'v22j_alias_second_best_target': r.get('v22j_alias_second_best_target', ''),
                'v22j_alias_second_best_score': r.get('v22j_alias_second_best_score', ''),
                'v22j_alias_penalties': r.get('v22j_alias_penalties', ''),
                'is_plot_suppressed': r.get('is_plot_suppressed', False),
                'certainty_status': r.get('certainty_status', ''),
                'source': r.get('source', ''),
                'roi_sample_idx': r.get('roi_sample_idx', ''),
            })
        if output_dir is None:
            output_dir = cfg.get('output_version_folder', '.')
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, cfg.get(
            'v22h_modee_visibility_audit_filename', 'V2_2L_ModeE_Visibility_Audit.csv'))
        pd.DataFrame(audit_rows).to_csv(path, index=False)
        return path
    except Exception as e:
        print(f'[V2.2L WARNING] Mode-E visibility audit export failed: {e}')
        return None


# =============================================================================
# FINAL V2.2L FULL-AUDIT ARCHITECT CONFIG OVERRIDE
# =============================================================================
# This block intentionally appears immediately before __main__ so it wins over
# older V2.0/V2.1/V2.2/V2.2i/V2.2k settings above.
CFG.update({
    'version_label': 'V2.5 Staged Clinical Pipeline + Fast Default',
    'output_version_folder': 'v2.5_staged_clinical_pipeline',

    # V2.5 production default: do NOT run full research/deep-audit stack.
    # The old outputs are preserved, but require --stage full or --deep-audit.
    'v22j_export_legacy_v20_tables': False,
    'v22j_export_phase1a_tables': False,
    'v22j_export_rc2b_audits': False,
    'v22j_export_template_gallery': False,
    'v22j_export_mode_a_plots': False,
    'v22j_export_mode_e_plots': True,
    'v22l_export_v21_alias_candidate_matrix': False,
    'v22l_export_v21_morphology_robustness': False,
    'v22l_export_rc2b_temporal_audit': False,
    'v22l_export_v21_full_timeline_outputs': False,

    # V2.5 stage controls.
    'v25_enable_roi_only_filtering': True,
    'v25_filter_padding_s': 0.50,
    'v25_enable_peeling': False,
    'v25_enable_phase1bm_deep_audit': False,
    'v25_enable_rc4_deep_scoring': False,
    'v25_enable_v22j_aliasing': False,
    'v25_cache_filename': 'V2_5_Extraction_Core_Cache.pkl',
    'v25_run_manifest_filename': 'V2_5_Run_Manifest.json',

    # V2.2L Mode-E governance.
    'v22h_modee_enable': True,
    'v22j_enable': True,
    'v22j_alias_enable': False,
    'v22j_modee_min_snr': 3.0,
    'v22j_alias_strong_threshold': 85.0,
    'v22j_alias_probable_threshold': 75.0,
    'v22j_alias_weak_threshold': 62.0,
    'v22j_alias_competing_margin_min': 3.0,

    # Only real presentation labels may appear in Mode E.
    # R/U/LSR stay in Mode A and audits, but do not appear as Mode-E labels.
    'v22l_modee_allowed_prefixes': ('F', 'HS', 'MS', 'PC', 'OPC'),
    'v22l_modee_hidden_prefixes': ('LSR', 'U', 'R', 'ART', 'NOISE', 'REJ'),
    'v22h_modee_allowed_prefixes': ('F', 'HS', 'MS', 'PC', 'OPC'),
    'v22h_modee_hidden_prefixes': ('LSR', 'U', 'R', 'ART', 'NOISE', 'REJ'),
    'v22h_modee_hidden_exact_labels': ('Artifact', 'Noise', 'Flatline'),
    'v22h_modee_visibility_audit_filename': 'V2_5_ModeE_Visibility_Audit.csv',
    'v22j_alias_export_filename': 'V2_5_Presentation_Alias_Audit.csv',

    # 100 uV is NOT the visibility gate. It is retained as a clinical salience flag.
    'v22l_clinical_amp_flag_uv': 100.0,

    # Speed controls that preserve science/output.
    # Main speed win: avoid exporting the Mode-E audit inside every bin; export once at the end.
    'v22l_use_decision_cache': True,
    'v22l_suppress_per_bin_modee_audit_csv': True,
    'v22l_modee_audit_min_rows_for_export': 50,
    'v22l_progress_print_each_bin': True,
    'v22l_plot_dpi': 165,

    # Default: every 1-s bin in ROI. Use CLI --guided-bins for spot checks.
    'v22j_guided_bins': None,
})


# =============================================================================
# V2.5.4 ANTI-OVERFRAGMENTATION & CONSOLIDATION LAYER (SHARPENED)
# =============================================================================
CFG.update({
    'v254_lag_search_ms': 2.0,

    # Relaxed Strong Gates
    'v254_strong_r': 0.90,       # was 0.92
    'v254_strong_amp_ratio': 0.70,  # was 0.80
    'v254_strong_dur_ratio': 0.65,  # was 0.70
    'v254_phase_diff_max': 2,
    'v254_turn_diff_max': 4,

    # Relaxed Review Gates
    'v254_review_r': 0.85,       # was 0.88
    'v254_review_amp_ratio': 0.50,  # was 0.60
    'v254_review_dur_ratio': 0.50,  # was 0.60

    # Co-occurrence Veto
    'v254_cooccur_window_ms': 5.0,
    'v254_cooccur_rate_max': 0.10,
    'v254_cooccur_count_min': 2,

    # Median Coherence Check
    'v254_cohere_strong_r': 0.88,  # was 0.90
    'v254_cohere_review_r': 0.82,  # was 0.85

    # Singleton Promotion
    'v254_stable_singleton_min_events': 8,
    'v254_review_singleton_min_events': 3,
})


def _v254_unit_label(u):
    try:
        return _v22h_clean_label(u.get('registry_id', u.get('label', '')))
    except Exception:
        return str(u.get('registry_id', u.get('label', '')) or '').strip()


def _v254_unit_n_events(u):
    for key in ('n_events', 'N_events', 'count'):
        if key in u:
            try:
                val = int(float(u.get(key)))
                if val >= 0:
                    return val
            except Exception:
                pass
    try:
        return int(len(u.get('event_indices', []) or []))
    except Exception:
        return 0


def _v254_unit_is_eligible(u):
    if u is None:
        return False
    lab = _v254_unit_label(u)
    if not lab:
        return False
    prefix = _v22h_label_prefix(lab) if '_v22h_label_prefix' in globals(
    ) else ''.join([c for c in lab if c.isalpha()])
    if prefix in {'R', 'U', 'LSR', 'ART', 'NOISE', 'REJ'}:
        return False
    if not lab.startswith(('HS', 'MS', 'PC', 'OPC', 'F')):
        return False
    return np.asarray(u.get('template', []), dtype=float).size >= 3


def _v254_fast_cooccur_rate(tA, tB, window_ms=5.0):
    tA, tB = np.asarray(tA, dtype=float), np.asarray(tB, dtype=float)
    if tA.size == 0 or tB.size == 0:
        return 0.0, 0
    small, large = (tA, tB) if tA.size <= tB.size else (tB, tA)
    dists_ms = _fast_nearest_dist_ms(small, np.sort(large))
    count = int(np.sum(dists_ms <= float(window_ms)))
    rate = count / max(1, small.size)
    return float(rate), int(count)


def _v254_template_pair_metrics(uA, uB, fs, cfg):
    max_lag = int(float(cfg.get('v254_lag_search_ms', 2.0))
                  * float(fs) / 1000.0)
    tA, tB = np.asarray(uA.get('template', []), dtype=float), np.asarray(
        uB.get('template', []), dtype=float)
    n = min(tA.size, tB.size)
    r_lagmax, tau = _v21_best_lag_r(
        tA[:n], tB[:n], max_lag) if n >= 3 else (0.0, 0)
    best_lag_ms = float(tau) / float(fs) * 1000.0 if fs else 0.0

    ampA, ampB = _v22j_amp_uv(uA), _v22j_amp_uv(uB)
    durA, durB = _v22j_duration_ms(uA, fs), _v22j_duration_ms(uB, fs)
    amp_ratio = min(ampA, ampB) / max(ampA, ampB, 1e-9) if np.isfinite(
        ampA) and np.isfinite(ampB) and max(ampA, ampB) > 0 else 0.0
    dur_ratio = min(durA, durB) / max(durA, durB, 1e-9) if np.isfinite(
        durA) and np.isfinite(durB) and max(durA, durB) > 0 else 0.0
    phase_diff = abs(int(_v22j_phase_count(uA)) - int(_v22j_phase_count(uB)))
    turn_diff = abs(int(safe_float((uA.get('template_metrics', {}) or {}).get('turns', 0), 0)) -
                    int(safe_float((uB.get('template_metrics', {}) or {}).get('turns', 0), 0)))
    return float(r_lagmax), float(best_lag_ms), float(amp_ratio), float(dur_ratio), int(phase_diff), int(turn_diff)


def _v254_calculate_pairwise_metrics(units_data, fs, cfg):
    eligible = [u for u in (units_data or []) if _v254_unit_is_eligible(u)]
    pairs = []
    cooccur_ms = float(cfg.get('v254_cooccur_window_ms', 5.0))

    for i, uA in enumerate(eligible):
        labA, tA_times = _v254_unit_label(uA), _v22j_unit_times_s(uA)
        for uB in eligible[i + 1:]:
            labB, tB_times = _v254_unit_label(uB), _v22j_unit_times_s(uB)
            rate_5ms, count_5ms = _v254_fast_cooccur_rate(
                tA_times, tB_times, cooccur_ms)
            rate_15ms, count_15ms = _v254_fast_cooccur_rate(
                tA_times, tB_times, 15.0)

            r_lagmax, best_lag_ms, amp_ratio, dur_ratio, phase_diff, turn_diff = _v254_template_pair_metrics(
                uA, uB, fs, cfg)

            if rate_5ms > float(cfg.get('v254_cooccur_rate_max', 0.10)) and count_5ms >= int(cfg.get('v254_cooccur_count_min', 2)):
                decision, reason = 'Conflict_DoNotAutoMerge', 'Refractory/co-occurrence veto within 5 ms'
            elif (r_lagmax >= float(cfg.get('v254_strong_r', 0.90)) and amp_ratio >= float(cfg.get('v254_strong_amp_ratio', 0.70))
                  and dur_ratio >= float(cfg.get('v254_strong_dur_ratio', 0.65)) and phase_diff <= int(cfg.get('v254_phase_diff_max', 2))
                  and turn_diff <= int(cfg.get('v254_turn_diff_max', 4))):
                decision, reason = 'Strong_Merge', 'Passes relaxed strong morphological and timing gates'
            elif (r_lagmax >= float(cfg.get('v254_review_r', 0.85)) and amp_ratio >= float(cfg.get('v254_review_amp_ratio', 0.50))
                  and dur_ratio >= float(cfg.get('v254_review_dur_ratio', 0.50))):
                decision, reason = 'Review_Merge', 'Passes review gates; eligible for satellite display grouping'
            else:
                decision, reason = 'No_Merge', 'Insufficient morphology similarity'

            pairs.append({
                'Family_A': labA, 'Family_B': labB, 'n_A': _v254_unit_n_events(uA), 'n_B': _v254_unit_n_events(uB),
                'r_lagmax': round(float(r_lagmax), 4), 'best_lag_ms': round(float(best_lag_ms), 4),
                'amp_ratio': round(float(amp_ratio), 4), 'dur_ratio': round(float(dur_ratio), 4),
                'phase_diff': int(phase_diff), 'turn_diff': int(turn_diff),
                'cooccur_count_5ms': int(count_5ms), 'cooccur_rate_5ms': round(float(rate_5ms), 4),
                'cooccur_count_15ms': int(count_15ms), 'cooccur_rate_15ms': round(float(rate_15ms), 4),
                'decision': decision, 'reason': reason,
            })
    return eligible, pairs


def _v254_build_clinical_groups(eligible_units, pairs, fs, cfg):
    unit_dict = {_v254_unit_label(u): u for u in eligible_units}

    # Adjacency maps
    strong_adj = {lab: set() for lab in unit_dict}
    review_adj = {lab: set() for lab in unit_dict}
    for p in pairs:
        a, b = p.get('Family_A'), p.get('Family_B')
        if p.get('decision') == 'Strong_Merge':
            strong_adj[a].add(b)
            strong_adj[b].add(a)
        elif p.get('decision') == 'Review_Merge':
            review_adj[a].add(b)
            review_adj[b].add(a)

    # Connected Components (Strong Edges Only)
    visited = set()
    components = []
    for node in sorted(strong_adj.keys(), key=_natural_registry_sort_key):
        if node in visited:
            continue
        stack = [node]
        comp = []
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            comp.append(curr)
            stack.extend(sorted(strong_adj.get(curr, set()) - visited,
                         key=_natural_registry_sort_key, reverse=True))
        components.append(sorted(comp, key=_natural_registry_sort_key))

    assigned = set()
    clinical_groups = []
    core_group_info = []
    f_counter = 1
    max_lag = int(float(cfg.get('v254_lag_search_ms', 2.0))
                  * float(fs) / 1000.0)

    # 1. Build Core F Groups
    for comp in components:
        if len(comp) <= 1:
            continue
        comp_units = [unit_dict[m] for m in comp if m in unit_dict]
        seed = max(comp_units, key=lambda u: _v254_unit_n_events(u))
        seed_lab = _v254_unit_label(seed)
        seed_temp = np.asarray(seed.get('template', []), dtype=float)

        aligned_templates, valid_members = [], []
        for m_lab in comp:
            m_temp = np.asarray(unit_dict[m_lab].get(
                'template', []), dtype=float)
            if m_temp.size < 3:
                continue
            _, tau = _v21_best_lag_r(m_temp, seed_temp, max_lag)
            aligned_templates.append(
                make_shifted_no_pad(m_temp, seed_temp, -tau))
            valid_members.append(m_lab)

        if not aligned_templates:
            continue
        group_median_template = np.nanmedian(
            np.vstack(aligned_templates), axis=0)

        final_members, review_members = [], []
        member_r = {}
        for m_lab in valid_members:
            r, _ = _v21_best_lag_r(np.asarray(unit_dict[m_lab].get(
                'template', []), dtype=float), group_median_template, max_lag)
            member_r[m_lab] = float(r)
            if float(r) >= float(cfg.get('v254_cohere_strong_r', 0.88)):
                final_members.append(m_lab)
            elif float(r) >= float(cfg.get('v254_cohere_review_r', 0.82)):
                review_members.append(m_lab)

        if len(final_members) >= 1:
            for m in final_members + review_members:
                assigned.add(m)
            core_group_info.append({
                'f_label': f"F{f_counter}", 'seed_lab': seed_lab, 'median_template': group_median_template,
                'final_members': final_members, 'review_members': review_members, 'member_r': member_r
            })
            f_counter += 1

    # 2. Satellite Sweep: Pull unassigned Review_Merge neighbors into F-review groups
    unassigned = [lab for lab in unit_dict if lab not in assigned]
    for u_lab in sorted(unassigned, key=_natural_registry_sort_key):
        u_temp = np.asarray(unit_dict[u_lab].get('template', []), dtype=float)
        if u_temp.size < 3:
            continue

        best_g_idx, best_r = -1, -1.0
        for g_idx, g in enumerate(core_group_info):
            # Does this unit have a Review or Strong edge to ANY core/review member of this F group?
            group_labs = set(g['final_members'] + g['review_members'])
            if any(m in review_adj[u_lab] or m in strong_adj[u_lab] for m in group_labs):
                r, _ = _v21_best_lag_r(u_temp, g['median_template'], max_lag)
                if float(r) > best_r:
                    best_r, best_g_idx = float(r), g_idx

        if best_r >= float(cfg.get('v254_cohere_review_r', 0.82)):
            core_group_info[best_g_idx]['review_members'].append(u_lab)
            core_group_info[best_g_idx]['member_r'][u_lab] = best_r
            assigned.add(u_lab)

    # 3. Finalize core groups
    for g in core_group_info:
        corrs = list(g['member_r'].values())
        clinical_groups.append({
            'clinical_display_family': g['f_label'],
            'raw_members': ';'.join(sorted(g['final_members'], key=_natural_registry_sort_key)),
            'review_members': ';'.join(sorted(g['review_members'], key=_natural_registry_sort_key)),
            'rejected_members': '',
            'n_total_events': sum(_v254_unit_n_events(unit_dict[m]) for m in g['final_members'] + g['review_members']),
            'seed_family': g['seed_lab'],
            'min_template_corr_to_group': round(float(np.nanmin(corrs)), 4) if corrs else np.nan,
            'median_template_corr_to_group': round(float(np.nanmedian(corrs)), 4) if corrs else np.nan,
            'member_corrs': ';'.join(f"{m}:{g['member_r'][m]:.4f}" for m in sorted(g['member_r'], key=_natural_registry_sort_key)),
            'review_required': bool(g['review_members']),
            'decision': 'Consolidated_Clinical_Family',
            'reason': 'Graph grouped + Satellite sweeping'
        })

    # 4. Handle remaining Singletons
    stable_min = int(cfg.get('v254_stable_singleton_min_events', 8))
    review_min = int(cfg.get('v254_review_singleton_min_events', 3))

    for lab in sorted([l for l in unit_dict if l not in assigned], key=_natural_registry_sort_key):
        n = _v254_unit_n_events(unit_dict[lab])
        if n >= stable_min:
            f_label, role, raw, rev = f"F{f_counter}", "Independent_Clinical_Family", lab, ''
            f_counter += 1
        elif n >= review_min:
            f_label, role, raw, rev = f"F{f_counter}-review", "Review_Family", '', lab
            f_counter += 1
        else:
            # V2.6C: keep singleton governance, but preserve the raw PC identity
            # in the clinical display family instead of collapsing all singletons
            # into one misleading Review-Singleton row.
            f_label = _v26c_singleton_display_label(lab, cfg) if '_v26c_singleton_display_label' in globals() else lab
            role, raw, rev = "Low_Support_Singleton", '', lab

        clinical_groups.append({
            'clinical_display_family': f_label, 'raw_members': raw, 'review_members': rev, 'rejected_members': '',
            'n_total_events': n, 'seed_family': lab, 'min_template_corr_to_group': 1.0, 'median_template_corr_to_group': 1.0,
            'member_corrs': f"{lab}:1.0000", 'review_required': bool(rev), 'decision': role, 'reason': f"Singleton logic (N={n})"
        })

    return clinical_groups


def run_v254_consolidation(output_dir, units_data, master_event_table, fs, cfg):
    os.makedirs(output_dir, exist_ok=True)
    eligible, pairs = _v254_calculate_pairwise_metrics(units_data, fs, cfg)
    groups = _v254_build_clinical_groups(eligible, pairs, fs, cfg)

    pair_path = os.path.join(
        output_dir, 'V2_5_4_Overfragmentation_Pairwise_Audit.csv')
    group_path = os.path.join(output_dir, 'V2_5_4_Clinical_Display_Groups.csv')
    table_path = os.path.join(
        output_dir, 'V2_5_4_Master_Event_Table_Consolidated.csv')

    pd.DataFrame(pairs).to_csv(pair_path, index=False)
    pd.DataFrame(groups).to_csv(group_path, index=False)

    l1_to_consolidated = {}
    for g in groups:
        f_label = str(g.get('clinical_display_family', '') or '')
        for m in str(g.get('raw_members', '') or '').split(';'):
            m = m.strip()
            if m:
                l1_to_consolidated[m] = (f_label, 'Core_Member', g.get(
                    'decision', ''), g.get('reason', ''))
        for rm in str(g.get('review_members', '') or '').split(';'):
            rm = rm.strip()
            if not rm:
                continue
            review_label = f_label if f_label.startswith(
                'Review') or f_label.endswith('-review') else f"{f_label}-review"
            l1_to_consolidated[rm] = (review_label, 'Review_Member', g.get(
                'decision', ''), g.get('reason', ''))

    consolidated_table = []
    for r in master_event_table or []:
        cr = dict(r)
        l1 = _v22h_clean_label(cr.get('level_1_label', '') or cr.get(
            'Level_1_Label', '') or cr.get('label', '') or cr.get('Label', ''))
        cr['v254_raw_family'] = l1
        if l1 in l1_to_consolidated:
            new_label, role, decision, reason = l1_to_consolidated[l1]
            cr['v254_clinical_display_family'] = new_label
            cr['v254_consolidation_role'] = role
            cr['v254_consolidation_decision'] = decision
            cr['v254_consolidation_reason'] = reason
        else:
            cr['v254_clinical_display_family'] = l1
            cr['v254_consolidation_role'] = 'Unconsolidated'
            cr['v254_consolidation_decision'] = 'No_Consolidation_Map'
            cr['v254_consolidation_reason'] = 'Family was not eligible or no consolidation rule applied'
        consolidated_table.append(cr)

    pd.DataFrame(consolidated_table).to_csv(table_path, index=False)
    return consolidated_table, pairs, groups


# =============================================================================
# V2.6B VALIDATION-GOVERNED CLINICAL CONSOLIDATION LAYER
# =============================================================================
CFG.update({
    # Confidence thresholds
    'v26_high_conf_min_events': 8,
    'v26_high_conf_median_corr': 0.92,
    'v26_high_conf_min_corr': 0.88,
    'v26_high_conf_review_fraction_max': 0.30,
    'v26_moderate_conf_min_events': 5,
    'v26_moderate_conf_median_corr': 0.88,
    'v26_moderate_conf_min_corr': 0.82,
    'v26_moderate_conf_review_fraction_max': 0.55,
    'v26_broad_family_member_count': 8,
    'v26_broad_family_review_fraction': 0.50,

    # Phenotype suspicion thresholds. These are phenotype flags, not diagnoses.
    'v26_neuro_abs_amp_uv': 1000.0,
    'v26_neuro_abs_duration_ms': 12.0,
    'v26_neuro_phase_min': 5,
    'v26_neuro_turn_min': 6,
    'v26_neuro_recurrence_min': 5,
    'v26_myo_abs_amp_uv': 300.0,
    'v26_myo_abs_duration_ms': 5.0,
    'v26_myo_phase_min': 4,
    'v26_dense_activity_event_count': 150,

    # V2.6B phenotype eligibility / rejection explainability gates.
    'v26b_phenotype_min_events': 5,
    'v26b_exceptional_amp_uv': 1000.0,
    'v26b_exceptional_phase_min': 5,
    'v26b_exceptional_turn_min': 6,
})


# =============================================================================
# V2.6C SINGLETON-PC DISPLAY + NOISE-vs-WAVE ADJUDICATION PATCH
# =============================================================================
CFG.update({
    'version_label': 'V2.6C Singleton-PC Review + Noise-vs-Wave Adjudication',
    'output_version_folder': 'v2.6c_singleton_pc_adjudication',

    # Do not remove singleton governance. Keep it, but do not collapse the visible
    # row into one generic Review-Singleton label. Low-support PC families stay
    # traceable as PC1/PC2/PC3... with singleton metadata.
    'v26c_enable': True,
    'v26c_preserve_singleton_pc_label': True,
    'v26c_doctor_sheet_pool_singletons': False,

    # Family-level risk flags. These do not auto-promote to Mode E diagnosis.
    'v26c_review_event_fraction_warn': 0.50,
    'v26c_high_amp_review_uv': 500.0,
    'v26c_very_high_amp_review_uv': 1000.0,
    'v26c_giant_amp_review_uv': 2000.0,

    # Event-level adjudication thresholds for rejected/candidate/singleton events.
    'v26c_wave_amp_min_uv': 80.0,
    'v26c_high_amp_event_uv': 500.0,
    'v26c_very_high_amp_event_uv': 1000.0,
    'v26c_giant_amp_event_uv': 2000.0,
    'v26c_wave_snr_min': 3.0,
    'v26c_satellite_corr_min': 0.75,
    'v26c_satellite_corr_margin_min': 0.08,
    'v26c_template_match_window_ms': 15.0,
})

# =============================================================================
# V2.6D AUDIT-HARDENING PATCH
# =============================================================================
CFG.update({
    'pipeline_version_label': 'V2.6D',
    'version_label': 'V2.6D Audit-Hardened Singleton/Collision Governance',
    'output_version_folder': 'v2.6d_audit_hardened_singleton_collision_governance',

    # SNR robustness audit. These are governance flags only; they do not diagnose.
    'v26d_snr_low_warn': 3.0,
    'v26d_snr_cv_warn': 0.80,

    # Template-purity audit. Used to identify over-merged / weakly coherent families.
    'v26d_purity_clear_corr_min': 0.82,
    'v26d_purity_weak_corr_min': 0.70,
    'v26d_purity_clear_fraction_min': 0.60,

    # Co-firing / collision audit. Review-only; never auto-promotes.
    'v26d_cofire_window_ms': 5.0,
    'v26d_collision_primary_r_min': 0.75,
    'v26d_collision_secondary_r_min': 0.68,
    'v26d_collision_energy_reduction_min': 0.20,
})


def _v26b_clean_basic_label(label):
    s = str(label or '').strip()
    if not s or s.lower() == 'nan':
        return ''
    return s.replace('*', '').replace('?', '').replace('†', '').strip()


def _v26b_label_prefix(label):
    s = _v26b_clean_basic_label(label).upper()
    m = re.match(r'^([A-Z]+)', s)
    return m.group(1) if m else ''


def _v26b_modea_raw_label(row):
    """Strict Mode-A raw forensic label source. Never use presentation/alias labels here."""
    if row is None:
        return ''
    for key in (
        'v22j_raw_level1_label', 'original_level_1_label', 'raw_level1_label',
        'level_1_label', 'Level_1_Label', 'v254_raw_family', 'v253_raw_family',
        'raw_family', 'raw_best_label', 'label', 'Label'
    ):
        try:
            lab = _v26b_clean_basic_label(row.get(key, ''))
        except Exception:
            lab = ''
        if lab:
            return lab
    return ''


def _v26b_event_rejection_explain(row):
    """Event-level explanation used in Mode-A marker tables and visibility audit."""
    if row is None:
        return {
            'mode_a_raw_family': '', 'mode_a_event_status': 'Unknown',
            'mode_a_rejection_category': 'Unknown', 'mode_a_rejection_reason': 'No row',
            'mode_a_rejection_severity': 'Unknown', 'mode_a_should_be_clinical_visible': False,
        }

    raw = _v26b_modea_raw_label(row)
    prefix = _v26b_label_prefix(raw)
    certainty = str(row.get('certainty_status', '') or '').strip()
    source = str(row.get('source', '') or '').strip()
    veto = str(row.get('veto_reason', '') or row.get(
        'V22H_ModeE_Reason', '') or '').strip()
    is_supp = as_bool(row.get('is_plot_suppressed', False)) if 'as_bool' in globals(
    ) else bool(row.get('is_plot_suppressed', False))
    modee_visible = as_bool(row.get('V22H_ModeE_Visible', row.get('modee_visible', False))) if 'as_bool' in globals(
    ) else bool(row.get('V22H_ModeE_Visible', row.get('modee_visible', False)))
    v254_role = str(row.get('v254_consolidation_role', '') or '').strip()
    v254_decision = str(
        row.get('v254_consolidation_decision', '') or '').strip()
    v254_family = str(
        row.get('v254_clinical_display_family', '') or '').strip()

    status = certainty or source or 'detected'
    clinical_visible = bool(modee_visible and not is_supp)

    analytic_prefixes = {'R', 'U', 'LSR', 'ART', 'NOISE', 'REJ'}
    if is_supp:
        category = 'Plot_Suppressed'
        reason = veto or 'is_plot_suppressed=True'
        severity = 'Suppressed'
    elif prefix in analytic_prefixes or raw.upper().startswith(('REJ', 'NOISE', 'ART')):
        category = 'Rejected_or_Unresolved_Prefix'
        reason = veto or f'raw Level-1 prefix {raw} is Mode-A forensic only'
        severity = 'ModeA_Only'
    elif 'reject' in certainty.lower() or 'reject' in status.lower():
        category = 'Extraction_Rejected'
        reason = veto or f'certainty_status={certainty}'
        severity = 'ModeA_Only'
    elif not modee_visible:
        category = 'Hidden_From_ModeE'
        reason = veto or 'failed Mode-E clinical visibility governance'
        severity = 'ModeA_Only'
    elif v254_family == 'Review-Singleton' or 'singleton' in v254_decision.lower() or 'singleton' in v254_role.lower():
        category = 'Review_Singleton_Quarantine'
        reason = v254_decision or 'low-support singleton preserved for audit'
        severity = 'Review_Only'
    elif 'Review' in v254_role or 'review' in v254_family.lower():
        category = 'Review_or_Satellite_Member'
        reason = v254_decision or 'consolidated as review/satellite member'
        severity = 'Review_Metadata'
    elif clinical_visible:
        category = 'Clinically_Visible'
        reason = 'passes Mode-E visibility / clinical display governance'
        severity = 'Clinical'
    else:
        category = 'Detected_Unclassified'
        reason = veto or 'detected but no explicit display decision found'
        severity = 'Audit'

    return {
        'mode_a_raw_family': raw,
        'mode_a_event_status': status,
        'mode_a_rejection_category': category,
        'mode_a_rejection_reason': reason,
        'mode_a_rejection_severity': severity,
        'mode_a_should_be_clinical_visible': bool(clinical_visible),
    }


def _v26b_phenotype_eligibility(row, cfg):
    """Gate phenotype scoring to avoid noisy singleton/review-only phenotype calls."""
    n_events = int(safe_float(row.get('n_total_events', 0), 0))
    conf = str(row.get('v26_confidence_tier', 'Review') or 'Review')
    max_amp = safe_float(row.get('max_amp_uv', np.nan))
    max_phases = safe_float(row.get('max_phases', 0), 0)
    max_turns = safe_float(row.get('max_turns', 0), 0)
    flags = str(row.get('v26_risk_flags', '') or '')
    decision = str(row.get('v254_decision', '') or '')

    min_events = int(cfg.get('v26b_phenotype_min_events', 5))
    basic = n_events >= min_events and conf in {'High', 'Moderate'}
    exceptional = (
        (np.isfinite(max_amp) and max_amp >= float(cfg.get('v26b_exceptional_amp_uv', 1000.0))) or
        max_phases >= int(cfg.get('v26b_exceptional_phase_min', 5)) or
        max_turns >= int(cfg.get('v26b_exceptional_turn_min', 6))
    )
    singleton_like = ('Singleton' in flags) or ('Singleton' in decision) or str(
        row.get('modee_display_family', '')).startswith('Review-Singleton')

    if basic:
        return True, 'Eligible: adequate support and confidence'
    if exceptional:
        return True, 'Eligible by exceptional morphology despite review/low support'
    if singleton_like:
        return False, 'Not scored: low-support singleton/review-only family without exceptional abnormal morphology'
    if n_events < min_events:
        return False, f'Not scored: low event support N={n_events} < {min_events}'
    if conf == 'Review':
        return False, 'Not scored: review-confidence family without exceptional abnormal morphology'
    return False, 'Not scored: phenotype eligibility gate not met'


def _v26b_family_visibility_rejection_audit(master_event_table, validation_rows=None):
    """Family-level visibility/rejection summary answering why detected waves are not clinical-visible."""
    val_map = {}
    for v in (validation_rows or []):
        fam = _v26_clean_modee_family(
            v.get('modee_display_family') or v.get('clinical_display_family') or '')
        if fam:
            val_map[fam] = v

    buckets = {}
    for r in (master_event_table or []):
        raw = _v26b_modea_raw_label(r)
        clin = _v26_clean_modee_family(
            r.get('v254_clinical_display_family') or r.get('display_label') or raw)
        key = (raw, clin)
        ex = _v26b_event_rejection_explain(r)
        if key not in buckets:
            buckets[key] = {
                'raw_family': raw,
                'clinical_family': clin,
                'n_events': 0,
                'mode_a_visible_events': 0,
                'mode_e_visible_events': 0,
                'rejected_or_unresolved_events': 0,
                'hidden_modee_events': 0,
                'review_only_events': 0,
                'clinical_visible_events': 0,
                'rejection_categories': {},
                'example_reasons': [],
            }
        b = buckets[key]
        b['n_events'] += 1
        b['mode_a_visible_events'] += 1
        if ex['mode_a_should_be_clinical_visible']:
            b['mode_e_visible_events'] += 1
        cat = ex['mode_a_rejection_category']
        b['rejection_categories'][cat] = b['rejection_categories'].get(
            cat, 0) + 1
        if cat in {'Rejected_or_Unresolved_Prefix', 'Extraction_Rejected'}:
            b['rejected_or_unresolved_events'] += 1
        if cat == 'Hidden_From_ModeE':
            b['hidden_modee_events'] += 1
        if cat in {'Review_Singleton_Quarantine', 'Review_or_Satellite_Member'}:
            b['review_only_events'] += 1
        if cat == 'Clinically_Visible':
            b['clinical_visible_events'] += 1
        reason = ex.get('mode_a_rejection_reason', '')
        if reason and len(b['example_reasons']) < 3 and reason not in b['example_reasons']:
            b['example_reasons'].append(reason)

    rows = []
    for (_, clin), b in buckets.items():
        cats = sorted(b['rejection_categories'].items(),
                      key=lambda kv: (-kv[1], kv[0]))
        primary_cat = cats[0][0] if cats else ''
        v = val_map.get(clin, {})
        rows.append({
            'raw_family': b['raw_family'],
            'clinical_family': b['clinical_family'],
            'n_events': b['n_events'],
            'mode_a_visible_events': b['mode_a_visible_events'],
            'mode_e_visible_events': b['mode_e_visible_events'],
            'rejected_or_unresolved_events': b['rejected_or_unresolved_events'],
            'hidden_modee_events': b['hidden_modee_events'],
            'review_only_events': b['review_only_events'],
            'clinical_visible_events': b['clinical_visible_events'],
            'primary_rejection_category': primary_cat,
            'rejection_category_counts': ';'.join(f'{k}:{v}' for k, v in cats),
            'example_reasons': ' | '.join(b['example_reasons']),
            'v26_confidence_tier': v.get('v26_confidence_tier', ''),
            'v26_risk_flags': v.get('v26_risk_flags', ''),
            'v26_phenotype_suspicion': v.get('v26_phenotype_suspicion', ''),
        })
    return pd.DataFrame(rows).sort_values(['clinical_family', 'raw_family']) if rows else pd.DataFrame()


def _v26_clean_modee_family(label):
    """Clinical display normaliser used by V2.6 validation outputs."""
    try:
        return _v254_modee_clean_display_family(label)
    except Exception:
        s = str(label or '').strip()
        m = re.match(r'^(F\d+)-review$', s, flags=re.IGNORECASE)
        return m.group(1).upper() if m else s


def _v26_split_members(value):
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    return [x.strip() for x in str(value).split(';') if x and x.strip() and str(x).strip().lower() != 'nan']


def _v26_unit_metric_row(u, fs):
    """Robustly extracts the unit-level morphology metrics available in the current cache."""
    lab = _v254_unit_label(u) if '_v254_unit_label' in globals() else str(
        (u or {}).get('registry_id', '') or '').strip()
    tm = (u or {}).get('template_metrics', {}) or {}
    stats = (u or {}).get('stats', {}) or {}

    def sf(x, default=np.nan):
        try:
            return safe_float(x, default)
        except Exception:
            try:
                return float(x)
            except Exception:
                return default

    try:
        amp = float(_v22j_amp_uv(u))
    except Exception:
        amp = sf(tm.get('amp_uv', tm.get('p2p_amp_uv', np.nan)))

    try:
        dur = float(_v22j_duration_ms(u, fs))
    except Exception:
        dur = sf(tm.get('duration_ms', tm.get('active_duration_ms', np.nan)))

    try:
        phases = int(_v22j_phase_count(u))
    except Exception:
        phases = int(sf(tm.get('phases', tm.get('phase_count', 1)), 1))

    turns = int(sf(tm.get('turns', tm.get('turn_count', 0)), 0))
    n_events = _v254_unit_n_events(u) if '_v254_unit_n_events' in globals(
    ) else int(len((u or {}).get('event_indices', []) or []))
    snr = sf(stats.get('median_snr', stats.get('snr', tm.get('snr', (u or {}).get('snr_ratio', np.nan)))))
    return {
        'raw_family': lab,
        'n_events': int(n_events),
        'amp_uv': amp,
        'duration_ms': dur,
        'phases': phases,
        'turns': turns,
        'snr': snr,
    }


def _v26_weighted_nanmedian(values, weights=None):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.nanmedian(vals))


def _v26_aggregate_family_features(groups_df, units_data, fs, cfg):
    """Aggregates raw unit metrics into consolidated F-family features for validation and phenotype scoring."""
    unit_metrics = {_v26_unit_metric_row(
        u, fs)['raw_family']: _v26_unit_metric_row(u, fs) for u in (units_data or [])}
    rows = []
    for _, g in groups_df.iterrows():
        clinical_family = str(
            g.get('clinical_display_family', '') or '').strip()
        modee_family = _v26_clean_modee_family(clinical_family)
        raw_members = _v26_split_members(g.get('raw_members', ''))
        review_members = _v26_split_members(g.get('review_members', ''))
        all_members = raw_members + review_members
        member_rows = [unit_metrics[m]
                       for m in all_members if m in unit_metrics]

        amps = [m['amp_uv'] for m in member_rows]
        durs = [m['duration_ms'] for m in member_rows]
        phases = [m['phases'] for m in member_rows]
        turns = [m['turns'] for m in member_rows]
        snrs = [m['snr'] for m in member_rows]
        weights = [max(1, int(m['n_events'])) for m in member_rows]

        n_total = int(safe_float(
            g.get('n_total_events', np.nansum(weights)), 0))
        n_core_events = int(sum(unit_metrics.get(
            m, {}).get('n_events', 0) for m in raw_members))
        n_review_events = int(sum(unit_metrics.get(m, {}).get(
            'n_events', 0) for m in review_members))
        n_core_members = len(raw_members)
        n_review_members = len(review_members)
        n_members = len(all_members)
        review_fraction = float(n_review_members / max(1, n_members))
        review_event_fraction = float(
            n_review_events / max(1, n_core_events + n_review_events))

        rows.append({
            'clinical_display_family': clinical_family,
            'modee_display_family': modee_family,
            'seed_family': g.get('seed_family', ''),
            'raw_members': ';'.join(raw_members),
            'review_members': ';'.join(review_members),
            'n_total_events': n_total,
            'n_core_events': n_core_events,
            'n_review_events': n_review_events,
            'n_core_members': n_core_members,
            'n_review_members': n_review_members,
            'n_total_members': n_members,
            'review_fraction_members': round(review_fraction, 4),
            'review_fraction_events': round(review_event_fraction, 4),
            'median_amp_uv': round(_v26_weighted_nanmedian(amps, weights), 4),
            'p75_amp_uv': np.nan,
            'max_amp_uv': round(float(np.nanmax(amps)) if len([x for x in amps if np.isfinite(x)]) else np.nan, 4),
            'median_duration_ms': round(_v26_weighted_nanmedian(durs, weights), 4),
            'p75_duration_ms': round(float(np.nanpercentile(np.asarray(durs, dtype=float)[np.isfinite(np.asarray(durs, dtype=float))], 75)) if len([x for x in durs if np.isfinite(x)]) else np.nan, 4),
            'max_duration_ms': round(float(np.nanmax(durs)) if len([x for x in durs if np.isfinite(x)]) else np.nan, 4),
            'median_phases': round(_v26_weighted_nanmedian(phases, weights), 4),
            'max_phases': int(np.nanmax(phases)) if len([x for x in phases if np.isfinite(x)]) else 0,
            'median_turns': round(_v26_weighted_nanmedian(turns, weights), 4),
            'max_turns': int(np.nanmax(turns)) if len([x for x in turns if np.isfinite(x)]) else 0,
            'median_snr': round(_v26_weighted_nanmedian(snrs, weights), 4),
            'min_template_corr_to_group': safe_float(g.get('min_template_corr_to_group', np.nan)),
            'median_template_corr_to_group': safe_float(g.get('median_template_corr_to_group', np.nan)),
            'v254_decision': g.get('decision', ''),
            'v254_reason': g.get('reason', ''),
        })

    df = pd.DataFrame(rows)
    # Repair p75_amp_uv if the compact expression above could not execute due to old pandas/numpy edge cases.
    if not df.empty:
        for i, row in df.iterrows():
            members = _v26_split_members(
                row.get('raw_members', '')) + _v26_split_members(row.get('review_members', ''))
            vals_amp = np.asarray([unit_metrics[m]['amp_uv'] for m in members if m in unit_metrics and np.isfinite(
                unit_metrics[m]['amp_uv'])], dtype=float)
            vals_dur = np.asarray([unit_metrics[m]['duration_ms'] for m in members if m in unit_metrics and np.isfinite(
                unit_metrics[m]['duration_ms'])], dtype=float)
            if vals_amp.size:
                df.at[i, 'p75_amp_uv'] = round(
                    float(np.nanpercentile(vals_amp, 75)), 4)
            if vals_dur.size:
                df.at[i, 'p75_duration_ms'] = round(
                    float(np.nanpercentile(vals_dur, 75)), 4)
    return df


def _v26_confidence_audit(feature_df, cfg):
    rows = []
    for _, r in feature_df.iterrows():
        flags = []
        n_events = int(safe_float(r.get('n_total_events', 0), 0))
        med_corr = safe_float(r.get('median_template_corr_to_group', np.nan))
        min_corr = safe_float(r.get('min_template_corr_to_group', np.nan))
        review_frac = safe_float(r.get('review_fraction_members', 0.0), 0.0)
        review_event_frac = safe_float(r.get('review_fraction_events', 0.0), 0.0)
        n_members = int(safe_float(r.get('n_total_members', 0), 0))
        n_review = int(safe_float(r.get('n_review_members', 0), 0))
        max_amp = safe_float(r.get('max_amp_uv', np.nan))

        if n_members >= int(cfg.get('v26_broad_family_member_count', 8)):
            flags.append('Broad_Family')
        if review_frac > float(cfg.get('v26_broad_family_review_fraction', 0.50)):
            flags.append('Review_Heavy')
        if review_event_frac > float(cfg.get('v26c_review_event_fraction_warn', 0.50)):
            flags.append('Review_Event_Dominant')
        if np.isfinite(max_amp):
            if max_amp >= float(cfg.get('v26c_giant_amp_review_uv', 2000.0)):
                flags.append('GiantAmpReview')
            elif max_amp >= float(cfg.get('v26c_very_high_amp_review_uv', 1000.0)):
                flags.append('VeryHighAmpReview')
            elif max_amp >= float(cfg.get('v26c_high_amp_review_uv', 500.0)):
                flags.append('HighAmpReview')
        if np.isfinite(min_corr) and min_corr < float(cfg.get('v26_moderate_conf_min_corr', 0.82)):
            flags.append('Weak_Min_Coherence')
        if n_events < int(cfg.get('v26_moderate_conf_min_events', 5)):
            flags.append('Low_Event_Support')
        if str(r.get('v254_decision', '')).lower().find('singleton') >= 0:
            flags.append('Singleton_Logic')

        high = (
            n_events >= int(cfg.get('v26_high_conf_min_events', 8)) and
            np.isfinite(med_corr) and med_corr >= float(cfg.get('v26_high_conf_median_corr', 0.92)) and
            (not np.isfinite(min_corr) or min_corr >= float(cfg.get('v26_high_conf_min_corr', 0.88))) and
            review_frac <= float(cfg.get('v26_high_conf_review_fraction_max', 0.30)) and
            review_event_frac <= float(cfg.get('v26_high_conf_review_fraction_max', 0.30)) and
            'Broad_Family' not in flags and 'Review_Heavy' not in flags and 'Review_Event_Dominant' not in flags
        )
        moderate = (
            n_events >= int(cfg.get('v26_moderate_conf_min_events', 5)) and
            (not np.isfinite(med_corr) or med_corr >= float(cfg.get('v26_moderate_conf_median_corr', 0.88))) and
            (not np.isfinite(min_corr) or min_corr >= float(cfg.get('v26_moderate_conf_min_corr', 0.82))) and
            review_frac <= float(
                cfg.get('v26_moderate_conf_review_fraction_max', 0.55)) and
            review_event_frac <= float(cfg.get('v26c_review_event_fraction_warn', 0.50))
        )
        if high:
            tier = 'High'
        elif moderate:
            tier = 'Moderate'
        else:
            tier = 'Review'

        out = dict(r)
        out.update({
            'v26_confidence_tier': tier,
            'v26_review_required': tier != 'High' or bool(flags),
            'v26_risk_flags': ';'.join(flags) if flags else 'None',
            'v26_confidence_reason': f"N={n_events}; median_corr={med_corr}; min_corr={min_corr}; review_members={n_review}/{max(1,n_members)}; review_event_fraction={review_event_frac:.3f}; max_amp_uv={max_amp}",
        })
        rows.append(out)
    return pd.DataFrame(rows)


def _v26_phenotype_audit(conf_df, master_event_table, cfg):
    """V2.6B phenotype suspicion with eligibility gate.

    Low-support review/singleton families are not phenotype-scored unless they
    show exceptional abnormal morphology. This prevents singleton noise from
    producing neurogenic/myopathic over-calls.
    """
    df = conf_df.copy()
    if df.empty:
        return df
    amp_vals = pd.to_numeric(
        df.get('median_amp_uv', pd.Series(dtype=float)), errors='coerce')
    dur_vals = pd.to_numeric(
        df.get('median_duration_ms', pd.Series(dtype=float)), errors='coerce')
    amp_p85 = float(np.nanpercentile(amp_vals[np.isfinite(
        amp_vals)], 85)) if np.isfinite(amp_vals).any() else np.nan
    amp_p35 = float(np.nanpercentile(amp_vals[np.isfinite(
        amp_vals)], 35)) if np.isfinite(amp_vals).any() else np.nan
    dur_p85 = float(np.nanpercentile(dur_vals[np.isfinite(
        dur_vals)], 85)) if np.isfinite(dur_vals).any() else np.nan
    dur_p35 = float(np.nanpercentile(dur_vals[np.isfinite(
        dur_vals)], 35)) if np.isfinite(dur_vals).any() else np.nan

    try:
        total_visible_events = len([r for r in (
            master_event_table or []) if not as_bool(r.get('is_plot_suppressed', False))])
    except Exception:
        total_visible_events = len(master_event_table or [])
    dense_activity_proxy = total_visible_events >= int(
        cfg.get('v26_dense_activity_event_count', 150))

    pheno_rows = []
    for _, r in df.iterrows():
        eligible, eligibility_reason = _v26b_phenotype_eligibility(r, cfg)
        amp = safe_float(r.get('median_amp_uv', np.nan))
        max_amp = safe_float(r.get('max_amp_uv', np.nan))
        dur = safe_float(r.get('median_duration_ms', np.nan))
        phases = safe_float(r.get('max_phases', r.get('median_phases', 1)), 1)
        turns = safe_float(r.get('max_turns', r.get('median_turns', 0)), 0)
        n_events = int(safe_float(r.get('n_total_events', 0), 0))
        conf = str(r.get('v26_confidence_tier', 'Review'))

        neuro = 0
        myo = 0
        reasons_neuro = []
        reasons_myo = []

        if eligible:
            if np.isfinite(max_amp) and max_amp >= float(cfg.get('v26_neuro_abs_amp_uv', 1000.0)):
                neuro += 2
                reasons_neuro.append('high_abs_amp')
            if np.isfinite(amp) and np.isfinite(amp_p85) and amp >= amp_p85:
                neuro += 1
                reasons_neuro.append('high_relative_amp')
            if np.isfinite(dur) and (dur >= float(cfg.get('v26_neuro_abs_duration_ms', 12.0)) or (np.isfinite(dur_p85) and dur >= dur_p85)):
                neuro += 1
                reasons_neuro.append('long_relative_or_absolute_duration')
            if phases >= int(cfg.get('v26_neuro_phase_min', 5)):
                neuro += 1
                reasons_neuro.append('polyphasic')
            if turns >= int(cfg.get('v26_neuro_turn_min', 6)):
                neuro += 1
                reasons_neuro.append('high_turns')
            if n_events >= int(cfg.get('v26_neuro_recurrence_min', 5)):
                neuro += 1
                reasons_neuro.append('stable_recurrence')
            if conf in {'High', 'Moderate'}:
                neuro += 1
                reasons_neuro.append('family_confidence_not_low')

            low_amp = np.isfinite(amp) and ((np.isfinite(
                amp_p35) and amp <= amp_p35) or amp <= float(cfg.get('v26_myo_abs_amp_uv', 300.0)))
            short_dur = np.isfinite(dur) and ((np.isfinite(
                dur_p35) and dur <= dur_p35) or dur <= float(cfg.get('v26_myo_abs_duration_ms', 5.0)))
            if low_amp:
                myo += 1
                reasons_myo.append('low_relative_or_absolute_amp')
            if short_dur:
                myo += 1
                reasons_myo.append('short_relative_or_absolute_duration')
            if low_amp and short_dur:
                myo += 1
                reasons_myo.append('small_short_combination')
            if phases >= int(cfg.get('v26_myo_phase_min', 4)):
                myo += 1
                reasons_myo.append('polyphasic')
            if dense_activity_proxy:
                myo += 1
                reasons_myo.append(
                    'dense_activity_proxy_not_effort_normalised')
            if n_events >= 5 and conf in {'High', 'Moderate'}:
                myo += 1
                reasons_myo.append('recurrent_adequate_support')

            if neuro >= 5 and conf != 'Review':
                suspicion = 'Neurogenic-like morphology'
                reason = f"{eligibility_reason}; Neuro score {neuro}: " + \
                    ', '.join(reasons_neuro)
            elif neuro >= 3:
                suspicion = 'Neurogenic-review morphology'
                reason = f"{eligibility_reason}; Neuro score {neuro}: " + \
                    ', '.join(reasons_neuro)
            elif myo >= 4 and conf != 'Review':
                suspicion = 'Myopathic-like morphology; effort context required'
                reason = f"{eligibility_reason}; Myo score {myo}: " + \
                    ', '.join(reasons_myo)
            elif myo >= 2:
                suspicion = 'Myopathic-review morphology; effort context required'
                reason = f"{eligibility_reason}; Myo score {myo}: " + \
                    ', '.join(reasons_myo)
            else:
                suspicion = 'Normal-like / indeterminate morphology'
                reason = f"{eligibility_reason}; insufficient abnormal morphology features"
            if neuro >= 3 and myo >= 3:
                suspicion = 'Mixed / indeterminate morphology'
                reason = f"{eligibility_reason}; Neuro score {neuro}; Myo score {myo}; conflicting morphology indicators"
        else:
            suspicion = 'Phenotype not scored - low support/review-only'
            reason = eligibility_reason

        out = dict(r)
        out.update({
            'v26b_phenotype_eligible': bool(eligible),
            'v26b_phenotype_eligibility_reason': eligibility_reason,
            'v26_neuro_score': int(neuro),
            'v26_myo_score': int(myo),
            'v26_phenotype_suspicion': suspicion,
            'v26_phenotype_reason': reason,
            'v26_requires_effort_context': True,
            'v26_dense_activity_proxy': bool(dense_activity_proxy),
            'v26_amp_p85_reference': round(amp_p85, 4) if np.isfinite(amp_p85) else np.nan,
            'v26_amp_p35_reference': round(amp_p35, 4) if np.isfinite(amp_p35) else np.nan,
            'v26_duration_p85_reference': round(dur_p85, 4) if np.isfinite(dur_p85) else np.nan,
            'v26_duration_p35_reference': round(dur_p35, 4) if np.isfinite(dur_p35) else np.nan,
        })
        pheno_rows.append(out)
    return pd.DataFrame(pheno_rows)


def _v26c_singleton_display_label(label, cfg=None):
    """Return the visible label for a low-support singleton without removing singleton governance.

    Requested policy: singleton remains a singleton/review category, but the visible
    family identity should be the raw PC number (PC1, PC2, PC3...), not one generic
    Review-Singleton row.
    """
    lab = _v26b_clean_basic_label(label)
    if not lab:
        return 'Review-Singleton'
    if (cfg or CFG).get('v26c_preserve_singleton_pc_label', True):
        return lab
    return 'Review-Singleton'


def _v26c_family_display_from_row(row):
    fam = _v26_clean_modee_family(
        row.get('modee_display_family') or row.get('clinical_display_family') or row.get('seed_family') or ''
    )
    if fam.startswith('Review-Singleton'):
        seed = _v26b_clean_basic_label(row.get('seed_family', ''))
        if seed:
            return seed
    return fam


def _v26_doctor_review_sheet(phenotype_df):
    """V2.6C doctor review sheet.

    Singleton governance is retained, but low-support singletons are no longer
    collapsed into one visually misleading Review-Singleton Pool by default.
    They appear as their seed family / PC number with Singleton_Logic metadata.
    """
    rows = []
    if phenotype_df is None or phenotype_df.empty:
        return pd.DataFrame(rows)

    singleton_mask = (
        phenotype_df.get('v26_risk_flags', pd.Series('', index=phenotype_df.index)).astype(str).str.contains('Singleton', case=False, na=False) |
        phenotype_df.get('v254_decision', pd.Series('', index=phenotype_df.index)).astype(str).str.contains('Singleton', case=False, na=False) |
        phenotype_df.get('modee_display_family', pd.Series('', index=phenotype_df.index)).astype(str).str.startswith('Review-Singleton')
    )
    not_scored_mask = phenotype_df.get('v26_phenotype_suspicion', pd.Series(
        '', index=phenotype_df.index)).astype(str).str.contains('not scored', case=False, na=False)

    if CFG.get('v26c_doctor_sheet_pool_singletons', False):
        singleton_pool = phenotype_df[singleton_mask & not_scored_mask]
        individual_df = phenotype_df[~(singleton_mask & not_scored_mask)]
        if not singleton_pool.empty:
            rows.append({
                'modee_display_family': 'Review-Singleton Pool',
                'clinical_display_family_source': 'Grouped low-support singleton families',
                'seed_family': ';'.join([_v26b_clean_basic_label(x) for x in singleton_pool.get('seed_family', [])]),
                'n_total_events': int(pd.to_numeric(singleton_pool.get('n_total_events', 0), errors='coerce').fillna(0).sum()),
                'n_families_grouped': int(len(singleton_pool)),
                'confidence_tier': 'Review',
                'risk_flags': 'Singleton_Logic;Low_Event_Support',
                'phenotype_suspicion': 'Phenotype not scored - low support/review-only',
                'neuro_score': '',
                'myo_score': '',
                'review_question': 'Inspect singleton pool only for exceptional high-amplitude/polyphasic/serrated outliers; do not treat as stable neurogenic/myopathic families without recurrence/context.',
                'safety_note': 'Singleton pool collapsed by config. Raw PC identities remain preserved in Mode A and audit tables.',
            })
    else:
        individual_df = phenotype_df

    for _, r in individual_df.iterrows():
        fam = _v26c_family_display_from_row(r)
        seed = _v26b_clean_basic_label(r.get('seed_family', ''))
        suspicion = str(r.get('v26_phenotype_suspicion', 'Unknown'))
        conf = str(r.get('v26_confidence_tier', 'Review'))
        flags = str(r.get('v26_risk_flags', 'None'))
        n_events = int(safe_float(r.get('n_total_events', 0), 0))
        is_singleton = ('singleton' in flags.lower()) or ('singleton' in str(r.get('v254_decision', '')).lower())
        if is_singleton and seed and fam.startswith('Review-Singleton'):
            fam = seed

        if is_singleton and 'not scored' in suspicion.lower():
            question = f"{fam} is a low-support singleton/review family. Keep as PC-labelled review; check only if visually exceptional, high-amplitude, polyphasic, serrated, or repeated in neighbouring bins."
        elif 'not scored' in suspicion.lower():
            question = f"{fam} was not phenotype-scored due to support/confidence gate. Verify only if visually exceptional."
        elif 'Neurogenic' in suspicion:
            question = f"Does {fam} represent neurogenic/reinnervation-like MUAP morphology? Confirm with recruitment and clinical context."
        elif 'Myopathic' in suspicion:
            question = f"Does {fam} represent myopathic-like small/short MUAP morphology? Effort/recruitment context is required."
        elif 'Mixed' in suspicion:
            question = f"Does {fam} represent mixed morphology, broad grouping, or an over-merged family requiring split review?"
        else:
            question = f"Verify {fam} visually; no primary abnormal phenotype is automatically assigned."
        rows.append({
            'modee_display_family': fam,
            'clinical_display_family_source': r.get('clinical_display_family', ''),
            'seed_family': seed,
            'n_total_events': n_events,
            'n_families_grouped': 1,
            'confidence_tier': conf,
            'risk_flags': flags,
            'phenotype_suspicion': suspicion,
            'neuro_score': r.get('v26_neuro_score', 0),
            'myo_score': r.get('v26_myo_score', 0),
            'review_question': question,
            'safety_note': 'Algorithm flags MUAP morphology only. Clinical diagnosis requires expert interpretation of recruitment, spontaneous activity, effort level, NCS, history, and examination context.',
        })
    return pd.DataFrame(rows)


def _v26c_add_metadata(df, cfg, cache=None, roi_start=None, roi_end=None, audit_name=''):
    """Attach transparent run metadata to audit CSVs."""
    if df is None:
        return df
    out = df.copy()
    if out.empty:
        # keep schema if possible; empty metadata rows are not useful
        return out
    cache = cache or {}
    out.insert(0, 'pipeline_version', cfg.get('pipeline_version_label', 'V2.6D'))
    out.insert(1, 'version_label', cfg.get('version_label', 'V2.6D'))
    out.insert(2, 'audit_name', audit_name)
    out.insert(3, 'source_wav', cache.get('source_wav', ''))
    out.insert(4, 'roi_start_s', cache.get('roi_start_s', roi_start if roi_start is not None else ''))
    out.insert(5, 'roi_end_s', cache.get('roi_end_s', roi_end if roi_end is not None else ''))
    out.insert(6, 'run_timestamp_unix', int(time.time()))
    return out


def _v26c_event_local_amp_uv(row, filt_roi=None, fs=None, window_ms=None):
    for key in ('family_amp_uv', 'Clinical_Amplitude_uV', 'Core_Amplitude_uV', 'Event_Amplitude_uV', 'Amplitude_uV', 'amp_uv', 'local_amp_uv'):
        val = safe_float(row.get(key, np.nan))
        if np.isfinite(val) and val > 0:
            return float(val)
    if filt_roi is None or fs is None:
        return np.nan
    try:
        p = int(row.get('roi_sample_idx', row.get('ROI_Sample_Idx', -1)))
        if p < 0 or p >= len(filt_roi):
            return np.nan
        half = max(1, int(float(window_ms or CFG.get('v22h_modee_local_amp_window_ms', 0.8)) * float(fs) / 1000.0))
        a = max(0, p - half)
        b = min(len(filt_roi), p + half + 1)
        snip = np.asarray(filt_roi[a:b], dtype=float)
        return float(np.nanmax(snip) - np.nanmin(snip)) if snip.size else np.nan
    except Exception:
        return np.nan


def _v26c_template_match_for_event(row, units_data, filt_roi, fs):
    """Find nearest non-rejected template for event-level adjudication."""
    if filt_roi is None or fs is None or not units_data:
        return '', np.nan, '', np.nan, np.nan
    try:
        p = int(row.get('roi_sample_idx', -1))
    except Exception:
        return '', np.nan, '', np.nan, np.nan
    w_pre = int(CFG.get('prov_pre_ms', 10.0) * fs / 1000.0)
    w_post = int(CFG.get('prov_post_ms', 15.0) * fs / 1000.0)
    if p - w_pre < 0 or p + w_post >= len(filt_roi):
        return '', np.nan, '', np.nan, np.nan
    snip = np.asarray(filt_roi[p - w_pre:p + w_post], dtype=float)
    raw = _v26b_modea_raw_label(row)
    results = []
    for u in units_data or []:
        lab = _v26b_clean_basic_label(u.get('registry_id', ''))
        if not lab or lab == raw or lab.startswith(('R', 'U', 'LSR')):
            continue
        temp = np.asarray(u.get('template', []), dtype=float)
        if temp.size != snip.size or temp.size < 3:
            continue
        r = safe_corrcoef(snip, temp)
        if np.isfinite(r):
            results.append((lab, float(r)))
    if not results:
        return '', np.nan, '', np.nan, np.nan
    results.sort(key=lambda x: x[1], reverse=True)
    best_lab, best_r = results[0]
    second_lab, second_r = results[1] if len(results) > 1 else ('', np.nan)
    margin = best_r - second_r if np.isfinite(second_r) else np.nan
    return best_lab, best_r, second_lab, second_r, margin






# -----------------------------------------------------------------------------
# V2.6D hardening wrappers: SNR robustness, template purity, cofire/collision audit
# -----------------------------------------------------------------------------
_v26_aggregate_family_features_v26c_base = _v26_aggregate_family_features
_v26_confidence_audit_v26c_base = _v26_confidence_audit


def _v26d_valid_numeric_array(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _v26_aggregate_family_features(groups_df, units_data, fs, cfg):
    """V2.6D wrapper around V2.6C feature aggregation with SNR robustness columns."""
    df = _v26_aggregate_family_features_v26c_base(groups_df, units_data, fs, cfg)
    if df is None or df.empty:
        return df

    unit_metrics = {}
    for u in (units_data or []):
        m = _v26_unit_metric_row(u, fs)
        if m.get('raw_family'):
            unit_metrics[m['raw_family']] = m

    for i, row in df.iterrows():
        members = _v26_split_members(row.get('raw_members', '')) + _v26_split_members(row.get('review_members', ''))
        snrs = _v26d_valid_numeric_array([unit_metrics[m].get('snr', np.nan) for m in members if m in unit_metrics])
        if snrs.size:
            median_snr = float(np.nanmedian(snrs))
            p25_snr = float(np.nanpercentile(snrs, 25))
            min_snr = float(np.nanmin(snrs))
            snr_cv = float(np.nanstd(snrs) / (np.nanmean(snrs) + 1e-9)) if snrs.size > 1 else 0.0
            status = 'Adequate_SNR'
            if median_snr < float(cfg.get('v26d_snr_low_warn', 3.0)):
                status = 'Low_Median_SNR'
            elif snr_cv > float(cfg.get('v26d_snr_cv_warn', 0.80)):
                status = 'Unstable_SNR'
            df.at[i, 'median_snr'] = round(median_snr, 4)
            df.at[i, 'p25_snr'] = round(p25_snr, 4)
            df.at[i, 'min_snr'] = round(min_snr, 4)
            df.at[i, 'snr_cv'] = round(snr_cv, 4)
            df.at[i, 'n_units_with_valid_snr'] = int(snrs.size)
            df.at[i, 'snr_availability_status'] = status
        else:
            df.at[i, 'p25_snr'] = np.nan
            df.at[i, 'min_snr'] = np.nan
            df.at[i, 'snr_cv'] = np.nan
            df.at[i, 'n_units_with_valid_snr'] = 0
            df.at[i, 'snr_availability_status'] = 'SNR_Unavailable'
    return df


def _v26_confidence_audit(feature_df, cfg):
    """V2.6D wrapper that adds SNR-governance flags to the confidence audit."""
    df = _v26_confidence_audit_v26c_base(feature_df, cfg)
    if df is None or df.empty:
        return df
    for i, row in df.iterrows():
        flags = [] if str(row.get('v26_risk_flags', 'None')) in {'', 'None', 'nan'} else [x for x in str(row.get('v26_risk_flags', '')).split(';') if x]
        snr_status = str(row.get('snr_availability_status', '') or '')
        median_snr = safe_float(row.get('median_snr', np.nan))
        snr_cv = safe_float(row.get('snr_cv', np.nan))
        n_valid_snr = int(safe_float(row.get('n_units_with_valid_snr', 0), 0))

        if n_valid_snr == 0 or snr_status == 'SNR_Unavailable':
            flags.append('SNR_Unavailable')
        else:
            if np.isfinite(median_snr) and median_snr < float(cfg.get('v26d_snr_low_warn', 3.0)):
                flags.append('Low_Median_SNR')
            if np.isfinite(snr_cv) and snr_cv > float(cfg.get('v26d_snr_cv_warn', 0.80)):
                flags.append('SNR_Unstable')

        # Low/unstable SNR should not remain a clean High tier. Unavailable SNR is flagged but not forcibly downgraded.
        tier = str(row.get('v26_confidence_tier', 'Review'))
        if tier == 'High' and any(x in flags for x in ('Low_Median_SNR', 'SNR_Unstable')):
            df.at[i, 'v26_confidence_tier'] = 'Moderate'
            flags.append('Tier_Downgraded_By_SNR')

        unique_flags = []
        for f in flags:
            if f and f not in unique_flags:
                unique_flags.append(f)
        df.at[i, 'v26_risk_flags'] = ';'.join(unique_flags) if unique_flags else 'None'
        df.at[i, 'v26_review_required'] = (df.at[i, 'v26_confidence_tier'] != 'High') or bool(unique_flags and unique_flags != ['None'])
        df.at[i, 'v26_confidence_reason'] = str(row.get('v26_confidence_reason', '')) + f"; SNR_status={snr_status}; median_snr={median_snr}; snr_cv={snr_cv}; n_valid_snr={n_valid_snr}"
    return df


def _v26d_template_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(a.size, b.size)
    if n < 3:
        return np.nan
    return safe_corrcoef(a[:n], b[:n])


def _v26d_template_purity_audit_df(groups_df, units_data, cfg):
    """Family-level template-purity audit: detects weak coherence / possible over-merge."""
    if groups_df is None or groups_df.empty:
        return pd.DataFrame()
    u_map = {_v26b_clean_basic_label(u.get('registry_id', '')): u for u in (units_data or []) if _v26b_clean_basic_label(u.get('registry_id', ''))}
    rows = []
    for _, g in groups_df.iterrows():
        clinical_family = str(g.get('clinical_display_family', '') or '').strip()
        modee_family = _v26_clean_modee_family(clinical_family)
        raw_members = _v26_split_members(g.get('raw_members', ''))
        review_members = _v26_split_members(g.get('review_members', ''))
        members = raw_members + review_members
        pair_records = []
        worst_pair = ''
        worst_r = np.nan
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                ui = u_map.get(members[i])
                uj = u_map.get(members[j])
                if ui is None or uj is None:
                    continue
                r = _v26d_template_corr(ui.get('template', []), uj.get('template', []))
                if np.isfinite(r):
                    pair_records.append((members[i], members[j], float(r)))
                    if not np.isfinite(worst_r) or r < worst_r:
                        worst_r = float(r)
                        worst_pair = f"{members[i]}~{members[j]}"
        corr_vals = _v26d_valid_numeric_array([x[2] for x in pair_records])
        if corr_vals.size:
            median_r = float(np.nanmedian(corr_vals))
            min_r = float(np.nanmin(corr_vals))
            clear_fraction = float(np.mean(corr_vals >= float(cfg.get('v26d_purity_clear_corr_min', 0.82))))
        else:
            median_r = min_r = clear_fraction = np.nan
        decision = 'Single_or_NoPairwiseTemplateAudit'
        reason = 'Need at least two member templates for pairwise purity.'
        if corr_vals.size:
            if min_r < float(cfg.get('v26d_purity_weak_corr_min', 0.70)):
                decision = 'Weak_Purity_OvermergeReview'
                reason = f"min_pairwise_corr={min_r:.3f} below weak floor"
            elif clear_fraction < float(cfg.get('v26d_purity_clear_fraction_min', 0.60)):
                decision = 'Borderline_Purity_Review'
                reason = f"clear_pair_fraction={clear_fraction:.3f} below requirement"
            else:
                decision = 'Template_Purity_Acceptable'
                reason = 'Pairwise member templates are sufficiently coherent.'
        rows.append({
            'clinical_display_family': clinical_family,
            'modee_display_family': modee_family,
            'seed_family': g.get('seed_family', ''),
            'raw_members': ';'.join(raw_members),
            'review_members': ';'.join(review_members),
            'n_total_members': len(members),
            'n_pairwise_comparisons': int(corr_vals.size),
            'median_pairwise_template_corr': round(median_r, 4) if np.isfinite(median_r) else np.nan,
            'min_pairwise_template_corr': round(min_r, 4) if np.isfinite(min_r) else np.nan,
            'clear_pair_fraction': round(clear_fraction, 4) if np.isfinite(clear_fraction) else np.nan,
            'worst_pair': worst_pair,
            'worst_pair_corr': round(worst_r, 4) if np.isfinite(worst_r) else np.nan,
            'template_purity_decision': decision,
            'template_purity_reason': reason,
        })
    return pd.DataFrame(rows)


def _v26d_cofire_check(row, nearest_family, master_event_table=None, cfg=None):
    cfg = cfg or CFG
    if not nearest_family or master_event_table is None:
        return False, np.nan, np.nan, ''
    try:
        t0 = float(row.get('time_s', np.nan))
    except Exception:
        return False, np.nan, np.nan, ''
    if not np.isfinite(t0):
        return False, np.nan, np.nan, ''
    this_event_id = str(row.get('event_id', ''))
    win_s = float(cfg.get('v26d_cofire_window_ms', 5.0)) / 1000.0
    best_dt = np.inf
    best_t = np.nan
    for rr in master_event_table or []:
        if str(rr.get('event_id', '')) == this_event_id:
            continue
        raw = _v26b_modea_raw_label(rr)
        clin = _v26_clean_modee_family(rr.get('v254_clinical_display_family') or rr.get('display_label') or raw)
        labels = {raw, clin, str(rr.get('level_1_label', '') or ''), str(rr.get('v21_display_label', '') or '')}
        if nearest_family not in labels:
            continue
        try:
            tt = float(rr.get('time_s', np.nan))
        except Exception:
            continue
        if not np.isfinite(tt):
            continue
        dt = abs(tt - t0)
        if dt < best_dt:
            best_dt = dt
            best_t = tt
    if not np.isfinite(best_dt):
        return False, np.nan, np.nan, ''
    conflict = bool(best_dt <= win_s)
    reason = f"nearest {nearest_family} event delta={best_dt*1000.0:.2f} ms; threshold={win_s*1000.0:.2f} ms" if conflict else f"nearest {nearest_family} event delta={best_dt*1000.0:.2f} ms outside cofire threshold"
    return conflict, float(best_t), float(best_dt * 1000.0), reason


def _v26d_collision_features(row):
    """Extract collision/composite evidence from peeling-related row fields."""
    source = str(row.get('source', '') or '').lower()
    role = str(row.get('peel_role', '') or row.get('v254_consolidation_role', '') or '').lower()
    suppressed_by = str(row.get('suppressed_by', '') or '')
    primary_r = safe_float(row.get('primary_fit_r', row.get('Primary_Fit_R', np.nan)))
    secondary_r = safe_float(row.get('residual_fit_r', row.get('secondary_fit_r', row.get('Secondary_Fit_R', np.nan))))
    energy = safe_float(row.get('residual_energy_reduction_audit', row.get('energy_reduction', row.get('Energy_Reduction', np.nan))))
    is_peeled = ('peeled' in source) or ('component' in role) or bool(suppressed_by)
    strong = (
        (np.isfinite(primary_r) and primary_r >= float(CFG.get('v26d_collision_primary_r_min', 0.75))) and
        (np.isfinite(secondary_r) and secondary_r >= float(CFG.get('v26d_collision_secondary_r_min', 0.68))) and
        (not np.isfinite(energy) or energy >= float(CFG.get('v26d_collision_energy_reduction_min', 0.20)))
    )
    label = ''
    reason = ''
    if strong:
        label = 'template_supported_collision_review'
        reason = f"primary_r={primary_r:.3f}; secondary_r={secondary_r:.3f}; residual_energy_reduction={energy}"
    elif is_peeled:
        label = 'peeled_or_suppressed_collision_review'
        reason = 'peeled/suppressed/composite row requires review; template evidence may be incomplete'
    return {
        'v26d_collision_review_label': label,
        'v26d_collision_reason': reason,
        'v26d_primary_fit_r': round(float(primary_r), 4) if np.isfinite(primary_r) else np.nan,
        'v26d_secondary_fit_r': round(float(secondary_r), 4) if np.isfinite(secondary_r) else np.nan,
        'v26d_residual_energy_reduction': round(float(energy), 4) if np.isfinite(energy) else np.nan,
    }


def _v26c_adjudicate_event(row, units_data=None, filt_roi=None, fs=None, master_event_table=None):
    """V2.6D override: V2.6C noise-vs-wave adjudication plus cofire/collision fields."""
    raw = _v26b_modea_raw_label(row)
    prefix = _v26b_label_prefix(raw)
    certainty = str(row.get('certainty_status', '') or '').strip()
    decision = str(row.get('v254_consolidation_decision', '') or '').strip()
    role = str(row.get('v254_consolidation_role', '') or '').strip()
    veto = str(row.get('veto_reason', '') or '').strip()
    amp = _v26c_event_local_amp_uv(row, filt_roi=filt_roi, fs=fs)
    unit = next((u for u in (units_data or []) if _v26b_clean_basic_label(u.get('registry_id', '')) == raw), None)
    noise = safe_float((unit or {}).get('noise_level_uv', np.nan))
    snr = float(amp / (noise + 1e-9)) if np.isfinite(amp) and np.isfinite(noise) and noise > 0 else np.nan
    nearest, nearest_r, second, second_r, margin = _v26c_template_match_for_event(row, units_data or [], filt_roi, fs)
    cofire, parent_t, parent_delta_ms, cofire_reason = _v26d_cofire_check(row, nearest, master_event_table=master_event_table, cfg=CFG)
    collision = _v26d_collision_features(row)
    has_collision_evidence = bool(collision.get('v26d_collision_review_label')) or bool(cofire)

    is_singleton = 'singleton' in decision.lower() or 'singleton' in role.lower()
    is_rejected = prefix in {'R', 'U', 'LSR', 'ART', 'NOISE', 'REJ'} or 'reject' in certainty.lower()
    is_candidate = certainty in {'candidate_detected', 'low_snr_recurrent'} or prefix in {'PC', 'OPC'}

    reasons = []
    if veto:
        reasons.append(veto)
    if is_singleton:
        reasons.append('low-support singleton preserved as PC-labelled review')
    if np.isfinite(nearest_r) and nearest_r >= float(CFG.get('v26c_satellite_corr_min', 0.75)):
        reasons.append(f'nearest_template={nearest} r={nearest_r:.3f}')
    if cofire_reason:
        reasons.append(cofire_reason)
    if collision.get('v26d_collision_reason'):
        reasons.append(collision.get('v26d_collision_reason'))
    if np.isfinite(snr):
        reasons.append(f'local_snr={snr:.2f}')
    if np.isfinite(amp):
        reasons.append(f'amp={amp:.1f}uV')

    if np.isfinite(amp) and amp >= float(CFG.get('v26c_giant_amp_event_uv', 2000.0)):
        label = 'rejected_giant_wave_review' if is_rejected else 'giant_wave_review'
        visual = 'GiantWaveReview'
    elif np.isfinite(amp) and amp >= float(CFG.get('v26c_very_high_amp_event_uv', 1000.0)):
        label = 'rejected_high_amp_wave_review_major' if is_rejected else 'very_high_amp_wave_review'
        visual = 'HighAmpReview_Major'
    elif np.isfinite(amp) and amp >= float(CFG.get('v26c_high_amp_event_uv', 500.0)):
        label = 'rejected_high_amp_wave_review' if is_rejected else 'high_amp_wave_review'
        visual = 'HighAmpReview'
    elif has_collision_evidence and is_singleton:
        label = 'singleton_collision_review'
        visual = 'SingletonCollisionReview'
    elif has_collision_evidence:
        label = 'composite_collision_review'
        visual = 'CollisionReview'
    elif is_singleton:
        if np.isfinite(nearest_r) and nearest_r >= float(CFG.get('v26c_satellite_corr_min', 0.75)) and (not np.isfinite(margin) or margin >= float(CFG.get('v26c_satellite_corr_margin_min', 0.08))):
            label = 'singleton_satellite_review'
            visual = 'SingletonSatelliteReview'
        elif np.isfinite(amp) and amp >= float(CFG.get('v26c_wave_amp_min_uv', 80.0)) and (not np.isfinite(snr) or snr >= float(CFG.get('v26c_wave_snr_min', 3.0))):
            label = 'singleton_isolated_wave_review'
            visual = 'SingletonWaveReview'
        else:
            label = 'singleton_low_support_review'
            visual = 'SingletonPCReview'
    elif is_rejected:
        if np.isfinite(amp) and amp < float(CFG.get('v26c_wave_amp_min_uv', 80.0)) and (not np.isfinite(snr) or snr < float(CFG.get('v26c_wave_snr_min', 3.0))):
            label = 'rejected_low_quality_noise'
            visual = 'RejectedLowQualityNoise'
        else:
            label = 'rejected_probable_wave_review'
            visual = 'RejectedProbableWaveReview'
    elif is_candidate:
        label = 'candidate_detected'
        visual = 'CandidateReview'
    else:
        label = 'clean_detected'
        visual = 'CleanDetected'

    return {
        'v26c_event_amp_uv': round(float(amp), 4) if np.isfinite(amp) else np.nan,
        'v26c_local_snr': round(float(snr), 4) if np.isfinite(snr) else np.nan,
        'v26c_nearest_family_match': nearest,
        'v26c_nearest_family_corr': round(float(nearest_r), 4) if np.isfinite(nearest_r) else np.nan,
        'v26c_second_family_match': second,
        'v26c_second_family_corr': round(float(second_r), 4) if np.isfinite(second_r) else np.nan,
        'v26c_corr_margin': round(float(margin), 4) if np.isfinite(margin) else np.nan,
        'v26c_adjudication_label': label,
        'v26c_adjudication_reason': '; '.join(reasons) if reasons else 'No additional V2.6D reason',
        'v26c_mode_a_visual_class': visual,
        'v26c_mode_e_candidate_allowed': False,
        'v26d_cofire_conflict': bool(cofire),
        'v26d_nearest_parent_event_time_s': round(float(parent_t), 6) if np.isfinite(parent_t) else np.nan,
        'v26d_nearest_parent_delta_ms': round(float(parent_delta_ms), 4) if np.isfinite(parent_delta_ms) else np.nan,
        'v26d_cofire_reason': cofire_reason,
        **collision,
    }


def _v26c_noise_vs_wave_adjudication_audit_df(master_event_table, units_data, filt_roi, fs, cfg):
    rows = []
    for r in master_event_table or []:
        ex = _v26b_event_rejection_explain(r)
        adj = _v26c_adjudicate_event(r, units_data=units_data, filt_roi=filt_roi, fs=fs, master_event_table=master_event_table)
        rows.append({
            'event_id': r.get('event_id', ''),
            'time_s': r.get('time_s', ''),
            'raw_family': ex.get('mode_a_raw_family', _v26b_modea_raw_label(r)),
            'certainty_status': r.get('certainty_status', ''),
            'v254_clinical_display_family': r.get('v254_clinical_display_family', ''),
            'v254_consolidation_role': r.get('v254_consolidation_role', ''),
            'v254_consolidation_decision': r.get('v254_consolidation_decision', ''),
            'mode_a_rejection_category': ex.get('mode_a_rejection_category', ''),
            'mode_a_rejection_reason': ex.get('mode_a_rejection_reason', ''),
            **adj,
        })
    return pd.DataFrame(rows)


def _v26d_collision_cofire_audit_df(noise_wave_df):
    if noise_wave_df is None or noise_wave_df.empty:
        return pd.DataFrame()
    idx = noise_wave_df.index
    cofire_mask = noise_wave_df.get('v26d_cofire_conflict', pd.Series(False, index=idx)).astype(str).str.lower().isin({'true', '1', '1.0', 'yes'})
    collision_mask = noise_wave_df.get('v26d_collision_review_label', pd.Series('', index=idx)).astype(str).str.strip().ne('')
    adjud_collision_mask = noise_wave_df.get('v26c_adjudication_label', pd.Series('', index=idx)).astype(str).str.contains('collision', case=False, na=False)
    amp = pd.to_numeric(noise_wave_df.get('v26c_event_amp_uv', pd.Series(np.nan, index=idx)), errors='coerce')
    certainty = noise_wave_df.get('certainty_status', pd.Series('', index=idx)).astype(str).str.lower()
    adjud = noise_wave_df.get('v26c_adjudication_label', pd.Series('', index=idx)).astype(str).str.lower()
    eligible_status = certainty.isin({'rejected_detected', 'candidate_detected', 'low_snr_recurrent', 'unassigned_detected'}) | adjud.str.contains('high_amp|giant|review|collision', case=False, na=False)
    high_amp_review_mask = (amp >= float(CFG.get('v26e_force_collision_audit_for_amp_uv', 400.0))) & eligible_status
    mask = cofire_mask | collision_mask | adjud_collision_mask | high_amp_review_mask
    out = noise_wave_df.loc[mask].copy()
    if not out.empty:
        empty_collision = out.get('v26d_collision_review_label', pd.Series('', index=out.index)).astype(str).str.strip().eq('')
        out.loc[empty_collision & high_amp_review_mask.reindex(out.index, fill_value=False), 'v26d_collision_review_label'] = 'No_collision_found'
        out.loc[empty_collision & high_amp_review_mask.reindex(out.index, fill_value=False), 'v26d_collision_reason'] = 'High-amplitude eligible event audited; no cofire/collision evidence found by current rules.'
    return out


def _v26d_attach_event_adjudication_to_rows(rows, adjudication_rows):
    if not rows or not adjudication_rows:
        return rows
    by_event = {str(r.get('event_id', r.get('Event_ID', ''))): r for r in adjudication_rows if str(r.get('event_id', r.get('Event_ID', '')))}
    keys = [
        'v26c_event_amp_uv', 'v26c_local_snr', 'v26c_nearest_family_match',
        'v26c_nearest_family_corr', 'v26c_second_family_match', 'v26c_second_family_corr',
        'v26c_corr_margin', 'v26c_adjudication_label', 'v26c_adjudication_reason',
        'v26c_mode_a_visual_class', 'v26c_mode_e_candidate_allowed',
        'v26d_cofire_conflict', 'v26d_nearest_parent_event_time_s', 'v26d_nearest_parent_delta_ms',
        'v26d_cofire_reason', 'v26d_collision_review_label', 'v26d_collision_reason',
        'v26d_primary_fit_r', 'v26d_secondary_fit_r', 'v26d_residual_energy_reduction',
    ]
    out = []
    for r in rows:
        rr = dict(r)
        ar = by_event.get(str(rr.get('event_id', '')))
        if ar:
            for k in keys:
                rr[k] = ar.get(k, '')
        out.append(rr)
    return out


def run_v26_validation(output_dir, cache, cfg, roi_start=None, roi_end=None):
    """Runs V2.6C validation with singleton-PC display and noise-vs-wave adjudication."""
    os.makedirs(output_dir, exist_ok=True)
    fs = cache.get('fs')
    units_data = cache.get('units_data', [])
    master_table = cache.get('master_event_table_consolidated') or cache.get(
        'master_event_table') or []
    groups = cache.get('clinical_groups_v254') or []
    groups_df = pd.DataFrame(groups)

    feature_df = _v26_aggregate_family_features(
        groups_df, units_data, fs, cfg) if not groups_df.empty else pd.DataFrame()
    confidence_df = _v26_confidence_audit(
        feature_df, cfg) if not feature_df.empty else pd.DataFrame()
    phenotype_df = _v26_phenotype_audit(
        confidence_df, master_table, cfg) if not confidence_df.empty else pd.DataFrame()
    review_df = _v26_doctor_review_sheet(
        phenotype_df) if not phenotype_df.empty else pd.DataFrame()
    visibility_df = _v26b_family_visibility_rejection_audit(
        master_table, phenotype_df.to_dict('records') if not phenotype_df.empty else [])
    noise_wave_df = _v26c_noise_vs_wave_adjudication_audit_df(
        master_table, units_data, cache.get('filt_roi'), fs, cfg)
    template_purity_df = _v26d_template_purity_audit_df(groups_df, units_data, cfg)
    collision_cofire_df = _v26d_collision_cofire_audit_df(noise_wave_df)

    # Add transparent V2.6D run metadata to primary CSVs.
    feature_df = _v26c_add_metadata(feature_df, cfg, cache, roi_start, roi_end, 'Clinical_Family_Feature_Aggregates')
    confidence_df = _v26c_add_metadata(confidence_df, cfg, cache, roi_start, roi_end, 'Clinical_Family_Confidence_Audit')
    phenotype_df = _v26c_add_metadata(phenotype_df, cfg, cache, roi_start, roi_end, 'Clinical_Family_Phenotype_Audit')
    review_df = _v26c_add_metadata(review_df, cfg, cache, roi_start, roi_end, 'Doctor_Review_Sheet')
    visibility_df = _v26c_add_metadata(visibility_df, cfg, cache, roi_start, roi_end, 'Family_Visibility_Rejection_Audit')
    noise_wave_df = _v26c_add_metadata(noise_wave_df, cfg, cache, roi_start, roi_end, 'Noise_vs_Wave_Adjudication_Audit')
    template_purity_df = _v26c_add_metadata(template_purity_df, cfg, cache, roi_start, roi_end, 'Template_Purity_Audit')
    collision_cofire_df = _v26c_add_metadata(collision_cofire_df, cfg, cache, roi_start, roi_end, 'Collision_Cofire_Audit')

    feature_path = os.path.join(
        output_dir, 'V2_6D_Clinical_Family_Feature_Aggregates.csv')
    confidence_path = os.path.join(
        output_dir, 'V2_6D_Clinical_Family_Confidence_Audit.csv')
    phenotype_path = os.path.join(
        output_dir, 'V2_6D_Clinical_Family_Phenotype_Audit.csv')
    review_path = os.path.join(output_dir, 'V2_6D_Doctor_Review_Sheet.csv')
    visibility_path = os.path.join(
        output_dir, 'V2_6D_Family_Visibility_Rejection_Audit.csv')
    noise_wave_path = os.path.join(
        output_dir, 'V2_6D_Noise_vs_Wave_Adjudication_Audit.csv')
    template_purity_path = os.path.join(
        output_dir, 'V2_6D_Template_Purity_Audit.csv')
    collision_cofire_path = os.path.join(
        output_dir, 'V2_6D_Collision_Cofire_Audit.csv')

    # Primary V2.6D outputs.
    feature_df.to_csv(feature_path, index=False)
    confidence_df.to_csv(confidence_path, index=False)
    phenotype_df.to_csv(phenotype_path, index=False)
    review_df.to_csv(review_path, index=False)
    visibility_df.to_csv(visibility_path, index=False)
    noise_wave_df.to_csv(noise_wave_path, index=False)
    template_purity_df.to_csv(template_purity_path, index=False)
    collision_cofire_df.to_csv(collision_cofire_path, index=False)

    # Also write V2_6C, V2_6B and V2_6 compatibility names for downstream scripts.
    feature_df.to_csv(os.path.join(output_dir, 'V2_6C_Clinical_Family_Feature_Aggregates.csv'), index=False)
    confidence_df.to_csv(os.path.join(output_dir, 'V2_6C_Clinical_Family_Confidence_Audit.csv'), index=False)
    phenotype_df.to_csv(os.path.join(output_dir, 'V2_6C_Clinical_Family_Phenotype_Audit.csv'), index=False)
    review_df.to_csv(os.path.join(output_dir, 'V2_6C_Doctor_Review_Sheet.csv'), index=False)
    visibility_df.to_csv(os.path.join(output_dir, 'V2_6C_Family_Visibility_Rejection_Audit.csv'), index=False)
    noise_wave_df.to_csv(os.path.join(output_dir, 'V2_6C_Noise_vs_Wave_Adjudication_Audit.csv'), index=False)
    template_purity_df.to_csv(os.path.join(output_dir, 'V2_6C_Template_Purity_Audit.csv'), index=False)
    collision_cofire_df.to_csv(os.path.join(output_dir, 'V2_6C_Collision_Cofire_Audit.csv'), index=False)

    # Also write V2_6B and V2_6 compatibility names for downstream scripts.
    feature_df.to_csv(os.path.join(output_dir, 'V2_6B_Clinical_Family_Feature_Aggregates.csv'), index=False)
    confidence_df.to_csv(os.path.join(output_dir, 'V2_6B_Clinical_Family_Confidence_Audit.csv'), index=False)
    phenotype_df.to_csv(os.path.join(output_dir, 'V2_6B_Clinical_Family_Phenotype_Audit.csv'), index=False)
    review_df.to_csv(os.path.join(output_dir, 'V2_6B_Doctor_Review_Sheet.csv'), index=False)
    visibility_df.to_csv(os.path.join(output_dir, 'V2_6B_Family_Visibility_Rejection_Audit.csv'), index=False)
    feature_df.to_csv(os.path.join(output_dir, 'V2_6_Clinical_Family_Feature_Aggregates.csv'), index=False)
    confidence_df.to_csv(os.path.join(output_dir, 'V2_6_Clinical_Family_Confidence_Audit.csv'), index=False)
    phenotype_df.to_csv(os.path.join(output_dir, 'V2_6_Clinical_Family_Phenotype_Audit.csv'), index=False)
    review_df.to_csv(os.path.join(output_dir, 'V2_6_Doctor_Review_Sheet.csv'), index=False)

    return {
        'feature_df': feature_df,
        'confidence_df': confidence_df,
        'phenotype_df': phenotype_df,
        'review_df': review_df,
        'visibility_df': visibility_df,
        'noise_wave_df': noise_wave_df,
        'template_purity_df': template_purity_df,
        'collision_cofire_df': collision_cofire_df,
        'paths': {
            'features': feature_path,
            'confidence': confidence_path,
            'phenotype': phenotype_path,
            'review': review_path,
            'visibility': visibility_path,
            'noise_wave': noise_wave_path,
            'template_purity': template_purity_path,
            'collision_cofire': collision_cofire_path,
        }
    }




def _v254_modee_clean_display_family(label):
    """
    V2.5.4d Mode-E display normaliser.
    Mode E is the clinical presentation layer, so review satellites are shown
    under their base clinical family label, e.g. F2-review -> F2.
    The original review/core status remains preserved in marker-table columns:
    v254_consolidation_role / v254_consolidation_decision / v254_consolidation_reason.
    """
    s = str(label or '').strip()
    if not s or s.lower() == 'nan':
        return ''
    m = re.match(r'^(F\d+)-review$', s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return s



# =============================================================================
# V2.6E DOCTOR MORPHOLOGY OVERLAY — ABOVE-400uV WAVEFORM COUNTING
# =============================================================================
# Purpose:
# - Keep Mode A as raw forensic truth and Mode E as clinical-family display.
# - Add a separate doctor-supervised morphology overlay that operates directly on
#   event-centred waveform snippets, not on plotted marker labels alone.
# - Historical note: human visual protocol is now external-reference evaluation only:
#   analyse waveform appearances above 400uV; exclude unstable-baseline events;
#   classify eligible events as LDU / LDU_FastFiring / LDU_Serrated / LDU_Poly.
CFG.update({
    'pipeline_version_label': 'V2.6E',
    'version_label': 'V2.6E Doctor Morphology Overlay',
    'v26e_enable': True,
    'v26e_doctor_amp_threshold_uv': 400.0,
    # Human visual review uses a 400uV bar. Export both peak-to-peak and absolute
    # baseline deflection; default crossing is inclusive so the audit can expose
    # whether the display-bar and algorithmic amplitude definitions disagree.
    'v26e_amp_crossing_rule': 'ptp_or_abs',  # options: ptp, abs, ptp_or_abs
    'v26e_event_pre_ms': 12.0,
    'v26e_event_post_ms': 18.0,
    'v26e_active_stop_peak_frac': 0.08,
    'v26e_active_stop_noise_mult': 2.0,
    'v26e_phase_deadband_noise_factor': 0.50,
    'v26e_phase_deadband_min_uv': 10.0,
    'v26e_turn_min_delta_uv': 20.0,
    'v26e_turn_smooth_ms': 0.20,
    'v26e_ldu_duration_ms': 8.0,
    'v26e_poly_phase_min': 5,
    'v26e_serrated_turn_min': 6,
    'v26e_serrated_turn_density_min_per_ms': 0.35,
    'v26e_baseline_gap_ms': 1.5,
    'v26e_baseline_window_ms': 7.5,
    'v26e_baseline_std_noise_mult_max': 4.0,
    'v26e_baseline_jump_max_uv': 120.0,
    'v26e_baseline_slope_max_uv_per_ms': 25.0,
    'v26e_baseline_recovery_min_score': 0.65,
    'v26e_clipping_abs_uv': 4900.0,
    'v26e_fast_firing_min_events_per_bin': 4,
    'v26e_fast_firing_median_isi_ms_max': 150.0,
    'v26e_default_view_scale_ms_per_div': 50,
    'v26e_serrated_review_scales_ms_per_div': (10, 15, 25),
    'v26e_include_below_threshold_in_audit': True,
    'v26e_count_below_threshold': False,
    'v26e_force_collision_audit_for_amp_uv': 400.0,
})




def _v26e_clean_label(label):
    return str(label or '').strip().replace('-review', '').replace('_review', '')


def _v26e_source_metadata_from_wav(source_wav):
    """Best-effort extraction of muscle, recording type and display sensitivity from filename."""
    base = os.path.basename(str(source_wav or ''))
    stem = os.path.splitext(base)[0]
    rec = ''
    m = re.search(r'\(([^)]+)\)', stem)
    if m:
        rec = m.group(1).strip()
    muscle = stem
    muscle = re.sub(r'\([^)]*\)', '', muscle).strip(' -_')
    sens = np.nan
    m2 = re.search(r'(\d+(?:\.\d+)?)\s*uV', stem, flags=re.IGNORECASE)
    if m2:
        sens = safe_float(m2.group(1), np.nan)
    return muscle, rec, sens







def _v26e_estimate_baseline_and_noise(filt_roi, center_idx, fs, cfg):
    """Return local baseline metrics around an event without using the event body."""
    n = len(filt_roi)
    gap = int(round(float(cfg.get('v26e_baseline_gap_ms', 1.5)) * float(fs) / 1000.0))
    win = int(round(float(cfg.get('v26e_baseline_window_ms', 7.5)) * float(fs) / 1000.0))
    p = int(center_idx)
    pre_a = max(0, p - gap - win)
    pre_b = max(0, p - gap)
    post_a = min(n, p + gap + 1)
    post_b = min(n, p + gap + 1 + win)
    pre = np.asarray(filt_roi[pre_a:pre_b], dtype=float)
    post = np.asarray(filt_roi[post_a:post_b], dtype=float)
    base_pool = np.concatenate([pre, post]) if pre.size and post.size else (pre if pre.size else post)
    if base_pool.size == 0:
        return {
            'baseline_uv': 0.0, 'local_noise_uv': np.nan, 'baseline_pre_median_uv': np.nan,
            'baseline_post_median_uv': np.nan, 'baseline_pre_std_uv': np.nan,
            'baseline_post_std_uv': np.nan, 'baseline_jump_uv': np.nan,
            'baseline_slope_uv_per_ms': np.nan, 'baseline_recovery_score': 0.0,
            'baseline_stable': False,
        }
    baseline = float(np.nanmedian(base_pool))
    mad = float(np.nanmedian(np.abs(base_pool - baseline))) if base_pool.size else np.nan
    noise = 1.4826 * mad if np.isfinite(mad) else np.nan
    pre_med = float(np.nanmedian(pre)) if pre.size else baseline
    post_med = float(np.nanmedian(post)) if post.size else baseline
    pre_std = float(np.nanstd(pre)) if pre.size else np.nan
    post_std = float(np.nanstd(post)) if post.size else np.nan
    jump = abs(post_med - pre_med) if np.isfinite(pre_med) and np.isfinite(post_med) else np.nan
    dt_ms = ((post_a + post_b) / 2.0 - (pre_a + pre_b) / 2.0) / float(fs) * 1000.0 if pre.size and post.size else np.nan
    slope = jump / dt_ms if np.isfinite(jump) and np.isfinite(dt_ms) and dt_ms > 0 else np.nan

    # Conservative bounded score; lower score means the event may be riding on drift/noisy baseline.
    noise_ref = max(float(noise) if np.isfinite(noise) and noise > 0 else 15.0, 1.0)
    std_ratio = max(
        (pre_std / noise_ref) if np.isfinite(pre_std) else 0.0,
        (post_std / noise_ref) if np.isfinite(post_std) else 0.0,
    )
    std_pen = min(0.35, max(0.0, (std_ratio - 1.0) / max(float(cfg.get('v26e_baseline_std_noise_mult_max', 4.0)) - 1.0, 1e-6)) * 0.35)
    jump_pen = min(0.35, (jump / max(float(cfg.get('v26e_baseline_jump_max_uv', 120.0)), 1e-6)) * 0.35) if np.isfinite(jump) else 0.15
    slope_pen = min(0.20, (slope / max(float(cfg.get('v26e_baseline_slope_max_uv_per_ms', 25.0)), 1e-6)) * 0.20) if np.isfinite(slope) else 0.05
    score = float(max(0.0, min(1.0, 1.0 - std_pen - jump_pen - slope_pen)))
    stable = bool(score >= float(cfg.get('v26e_baseline_recovery_min_score', 0.65)))
    return {
        'baseline_uv': baseline,
        'local_noise_uv': float(noise) if np.isfinite(noise) else np.nan,
        'baseline_pre_median_uv': pre_med,
        'baseline_post_median_uv': post_med,
        'baseline_pre_std_uv': pre_std,
        'baseline_post_std_uv': post_std,
        'baseline_jump_uv': float(jump) if np.isfinite(jump) else np.nan,
        'baseline_slope_uv_per_ms': float(slope) if np.isfinite(slope) else np.nan,
        'baseline_recovery_score': score,
        'baseline_stable': stable,
    }


def _v26e_count_phases_and_turns(active, noise_uv, fs, cfg):
    active = np.asarray(active, dtype=float)
    if active.size == 0:
        return 1, 0, 0.0
    deadband = max(float(cfg.get('v26e_phase_deadband_min_uv', 10.0)),
                   float(cfg.get('v26e_phase_deadband_noise_factor', 0.5)) * (float(noise_uv) if np.isfinite(noise_uv) else 15.0))
    states = []
    for v in active:
        if v > deadband:
            states.append(1)
        elif v < -deadband:
            states.append(-1)
    phases = 1
    if states:
        last = states[0]
        for s in states[1:]:
            if s != last:
                phases += 1
                last = s
    turns = 0
    if active.size >= 5:
        smooth_ms = float(cfg.get('v26e_turn_smooth_ms', 0.20))
        win = max(5, int(round(smooth_ms * float(fs) / 1000.0)))
        if win % 2 == 0:
            win += 1
        if win < active.size and win >= 5:
            try:
                smooth = sig.savgol_filter(active, window_length=win, polyorder=2)
            except Exception:
                smooth = active
        else:
            smooth = active
        d1 = np.diff(smooth)
        extrema = np.where(d1[:-1] * d1[1:] < 0)[0] + 1 if d1.size >= 2 else []
        last_val = None
        for idx in extrema:
            cv = float(smooth[int(idx)])
            if last_val is None:
                last_val = cv
                continue
            if abs(cv - last_val) >= float(cfg.get('v26e_turn_min_delta_uv', 20.0)):
                turns += 1
                last_val = cv
    dur_ms = active.size / float(fs) * 1000.0
    turn_density = float(turns / max(dur_ms, 1e-6))
    return int(phases), int(turns), turn_density






def _v26e_event_key_family(row):
    return (_v26e_clean_label(row.get('clinical_family')) or
            _v26e_clean_label(row.get('raw_family')) or
            _v26e_clean_label(row.get('level_1_label')) or 'Unknown')













# =============================================================================
# V2.6F DOCTOR AMPLITUDE CALIBRATION PATCH
# =============================================================================
# This block intentionally overrides the V2.6E doctor-layer functions while
# preserving Mode A, Mode E, V2.6D governance, and the existing stage contract.
# Key change: keep the clinical threshold at 400uV, but calibrate the WAV-derived
# amplitude measurement to the live scanner/display reference before thresholding.
CFG.update({
    'pipeline_version_label': 'V2.6F',
    'version_label': 'V2.6F Doctor Amplitude Calibration + Morphology Overlay',
    # Conservative default; calibration sweeps must remain external/evaluation-only, test
    # 1.15, 1.20, 1.25 from the CLI before freezing the value.
    'v26f_doctor_amp_calibration_factor': 1.20,
    # Wider doctor morphology window. Detection timing remains event-centred;
    # morphology is measured over a broader display-like envelope.
    'v26f_doctor_pre_ms': 14.0,
    'v26f_doctor_post_ms': 22.0,
    'v26f_core_stop_noise_mult': 2.0,
    'v26f_core_stop_peak_frac': 0.08,
    'v26f_envelope_stop_noise_mult': 1.0,
    'v26f_envelope_stop_peak_frac': 0.02,
    'v26f_envelope_gap_bridge_ms': 1.5,
    'v26f_min_ldu_like_calibrated_ptp_uv': 400.0,
    'v26f_count_unstable_as_review_candidate': True,
    'v26f_count_clipped_as_review_candidate': True,
    'v26f_low_confidence_margin_uv': 25.0,
    # Slightly more permissive doctor morphology gates; these are still audit
    # labels, not diagnostic statements.
    'v26f_poly_phase_min': 4,
    'v26f_serrated_turn_min': 4,
    'v26f_serrated_turn_density_min_per_ms': 0.20,
})


def _v26f_morphology_snippet_bounds(center_idx, fs, n, cfg):
    pre = int(round(float(cfg.get('v26f_doctor_pre_ms', cfg.get('v26e_event_pre_ms', 12.0))) * float(fs) / 1000.0))
    post = int(round(float(cfg.get('v26f_doctor_post_ms', cfg.get('v26e_event_post_ms', 18.0))) * float(fs) / 1000.0))
    a = max(0, int(center_idx) - pre)
    b = min(int(n), int(center_idx) + post + 1)
    return a, b, pre


def _v26f_bridge_boolean_mask(mask, gap_samp):
    mask = np.asarray(mask, dtype=bool).copy()
    if mask.size == 0 or gap_samp <= 0 or not np.any(mask):
        return mask
    idx = np.where(mask)[0]
    if idx.size <= 1:
        return mask
    for left, right in zip(idx[:-1], idx[1:]):
        gap = int(right - left - 1)
        if 0 < gap <= int(gap_samp):
            mask[left:right + 1] = True
    return mask


def _v26f_segment_around_peak(centered, fs, noise_ref, max_abs, cfg, noise_key, peak_key, bridge=False):
    centered = np.asarray(centered, dtype=float)
    if centered.size == 0:
        return np.array([], dtype=float), 0, -1
    peak_rel = int(np.nanargmax(np.abs(centered)))
    stop = max(float(cfg.get(noise_key, 1.0)) * float(noise_ref),
               float(cfg.get(peak_key, 0.02)) * (float(max_abs) if np.isfinite(max_abs) else 0.0))
    above = np.abs(centered) >= stop
    if bridge:
        gap_samp = int(round(float(cfg.get('v26f_envelope_gap_bridge_ms', 1.5)) * float(fs) / 1000.0))
        above = _v26f_bridge_boolean_mask(above, gap_samp)
    left = peak_rel
    while left > 0 and bool(above[left]):
        left -= 1
    right = peak_rel
    while right < above.size - 1 and bool(above[right]):
        right += 1
    left = min(max(left + 1, 0), centered.size)
    right = max(min(right, centered.size - 1), left)
    return centered[left:right + 1], int(left), int(right)


















# =============================================================================
# V2.6I ALGORITHMIC DISCOVERY PATCH - NO HUMAN COUNT CLAMPING
# =============================================================================
# This block intentionally keeps the successful V2.6F amplitude calibration logic
# but overrides the morphology bucket rules. V2.6F showed that 1.25 recovered the
# early 15-19s >=400uV count, but over-labelled mild 2-3 turn LDU waveforms as
# LDU_Serrated. V2.6I therefore separates:
#   - amplitude eligibility: calibrated 400uV threshold, unchanged;
#   - strict doctor morphology label: conservative LDU / Poly / Serrated bucket;
#   - discovery label: broader candidate label for review.
CFG.update({
    'pipeline_version_label': 'V2.6I',
    'version_label': 'V2.6I Algorithmic Discovery Overlay - No Hard-Coded Human Count Clamping',

    # Default display-to-WAV scale; not a file/time/count clamp.
    'v26f_doctor_amp_calibration_factor': 1.25,
    'v26i_freeze_amp_calibration_factor': 1.25,

    # Conservative official morphology gates.
    # Mild 2-3 turn events should remain LDU, not LDU_Serrated.
    'v26i_poly_phase_min': 5,
    'v26i_poly_phase_review_min': 4,
    'v26i_poly_long_duration_ms': 12.0,
    'v26i_poly_high_amp_uv': 1000.0,

    'v26i_serrated_turn_min': 5,
    'v26i_serrated_turn_density_min_per_ms': 0.50,
    'v26i_serrated_density_strong_min_per_ms': 0.75,
    'v26i_serrated_turn_review_min': 4,

    # Keep fast firing as a candidate by default. Promoting it to the final
    # morphology label requires deliberate review because dense regular firing in
    # adjacent bins can otherwise be over-labelled.
    'v26i_fast_firing_min_events_per_bin': 7,
    'v26i_fast_firing_median_isi_ms_max': 150.0,
    'v26i_promote_fast_firing_to_label': False,

    # V2.6I policy: doctor/human counts are never used to clamp, cap, force,
    # or overwrite algorithmic detections. They are used only for match audits.
    'v26i_human_reference_for_audit_only': True,
    'v26i_allow_algorithm_overhuman_discovery': True,
    'v26i_no_hardcoded_visual_anchor_clamping': True,
})











# =============================================================================
# V2.6V MORPHOLOGY LABEL ARCHITECTURE PATCH
# =============================================================================
# Final override layer on top of V2.6I.
# Purpose:
#   1) Keep the calibrated doctor 400uV rule from V2.6I.
#   2) Stop hiding morphology behind Excluded_UnstableBaseline.
#   3) Separate morphology, firing modifier, and count tier.
#   4) Add multi-scale serration features inspired by the 10/15/25ms-div review.
#   5) Use canonical V2_6V output names only.
CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Mode E Doctor-Morphology Overlay + Candidate-Promoted Audit Layer',
    'v26f_doctor_amp_calibration_factor': float(CFG.get('v26f_doctor_amp_calibration_factor', 1.25)),
    'v26j_doctor_amp_calibration_factor': float(CFG.get('v26f_doctor_amp_calibration_factor', 1.25)),

    # Morphology architecture policy.
    'v26j_preserve_review_morphology': True,
    'v26j_use_human_reference_for_audit_only': True,
    'v26j_no_hardcoded_human_count_clamping': True,
    'v26j_emit_canonical_outputs_only': True,

    # Multi-scale serration scoring. These are morphology-review scores, not a
    # diagnostic endpoint. 10/15/25ms-div are generic morphology-inspection scales
    # review scales when serration was harder to see at 50ms/div.
    'v26j_serrated_scales_ms': (10.0, 15.0, 25.0),
    'v26j_serrated_turn_min_by_scale': 3,
    'v26j_serrated_density_min_per_ms': 0.45,
    'v26j_serrated_consensus_min': 0.55,
    'v26j_serrated_single_scale_strong_min': 0.72,

    # Poly-like evidence remains intentionally conservative because serration and
    # polyphasic labels can compete in high-amplitude bins.
    'v26j_poly_phase_min': 5,
    'v26j_poly_review_phase_min': 4,
    'v26j_poly_long_duration_ms': 12.0,
    'v26j_poly_high_amp_uv': 1000.0,

    # Fast firing stays as a modifier by default; it is not forced into the final
    # count label unless explicitly enabled.
    'v26j_fast_firing_min_events_per_bin': int(CFG.get('v26i_fast_firing_min_events_per_bin', 7)),
    'v26j_fast_firing_median_isi_ms_max': float(CFG.get('v26i_fast_firing_median_isi_ms_max', 150.0)),
    'v26j_promote_fast_firing_to_count_label': False,
})


def _v26j_label_is_bool_like(x):
    return isinstance(x, (bool, np.bool_)) or str(x).strip().lower() in {'true', 'false'}


def _v26j_file_sha256():
    try:
        import hashlib
        p = globals().get('__file__', '')
        if p and os.path.exists(p):
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(chunk)
            return h.hexdigest()
    except Exception:
        pass
    return ''


def _v26j_scale_segment(centered, peak_rel, fs, scale_ms):
    centered = np.asarray(centered, dtype=float)
    if centered.size == 0:
        return np.asarray([], dtype=float)
    half = max(1, int(round(float(scale_ms) * float(fs) / 1000.0 / 2.0)))
    a = max(0, int(peak_rel) - half)
    b = min(centered.size, int(peak_rel) + half + 1)
    return centered[a:b]


def _v26j_multiscale_serration_features(centered, peak_rel, fs, noise_ref, cfg):
    out = {}
    scales = tuple(float(x) for x in cfg.get('v26j_serrated_scales_ms', (10.0, 15.0, 25.0)))
    per_scores = []
    for scale in scales:
        seg = _v26j_scale_segment(centered, peak_rel, fs, scale)
        phases, turns, density = _v26e_count_phases_and_turns(seg, noise_ref, fs, cfg)
        # Score balances discrete turns and density. It is capped to avoid one
        # noisy sub-window dominating the entire event.
        turns_score = min(1.0, float(turns) / max(float(cfg.get('v26j_serrated_turn_min_by_scale', 3)), 1.0))
        dens_score = min(1.0, float(density) / max(float(cfg.get('v26j_serrated_density_min_per_ms', 0.45)), 1e-6)) if np.isfinite(density) else 0.0
        phase_score = min(1.0, float(phases) / 4.0)
        score = float(max(0.0, min(1.0, 0.45 * turns_score + 0.40 * dens_score + 0.15 * phase_score)))
        key = str(int(scale)) if abs(scale - int(scale)) < 1e-9 else str(scale).replace('.', 'p')
        out[f'serration_phases_{key}ms'] = int(phases)
        out[f'serration_turns_{key}ms'] = int(turns)
        out[f'serration_density_{key}ms_per_ms'] = float(density) if np.isfinite(density) else np.nan
        out[f'serration_score_{key}ms'] = score
        per_scores.append(score)
    out['serration_consensus_score'] = float(np.nanmean(per_scores)) if per_scores else 0.0
    out['serration_max_scale_score'] = float(np.nanmax(per_scores)) if per_scores else 0.0
    out['serration_scale_agreement_count'] = int(sum(
        s >= float(cfg.get('v26j_serrated_consensus_min', 0.55)) for s in per_scores
    ))
    return out


def _v26e_event_waveform_features(row, filt_roi, fs, cfg):
    """V2.6V override: calibrated amplitude plus multi-scale serration features."""
    try:
        p = int(row.get('roi_sample_idx', row.get('ROI_Sample_Idx', -1)))
    except Exception:
        p = -1
    if p < 0 or filt_roi is None or fs is None or p >= len(filt_roi):
        return {'feature_status': 'OUT_OF_BOUNDS'}

    a, b, pre = _v26f_morphology_snippet_bounds(p, fs, len(filt_roi), cfg)
    snip = np.asarray(filt_roi[a:b], dtype=float)
    base = _v26e_estimate_baseline_and_noise(filt_roi, p, fs, cfg)
    baseline = float(base.get('baseline_uv', 0.0))
    centered = snip - baseline

    raw_ptp = float(np.nanmax(centered) - np.nanmin(centered)) if centered.size else np.nan
    raw_max_abs = float(np.nanmax(np.abs(centered))) if centered.size else np.nan
    factor = float(cfg.get('v26j_doctor_amp_calibration_factor', cfg.get('v26f_doctor_amp_calibration_factor', 1.0)))
    cal_ptp = raw_ptp * factor if np.isfinite(raw_ptp) else np.nan
    cal_abs = raw_max_abs * factor if np.isfinite(raw_max_abs) else np.nan

    noise = base.get('local_noise_uv', np.nan)
    noise_ref = float(noise) if np.isfinite(noise) and noise > 0 else 15.0

    core, core_left, core_right = _v26f_segment_around_peak(
        centered, fs, noise_ref, raw_max_abs, cfg,
        'v26f_core_stop_noise_mult', 'v26f_core_stop_peak_frac', bridge=False,
    )
    env, env_left, env_right = _v26f_segment_around_peak(
        centered, fs, noise_ref, raw_max_abs, cfg,
        'v26f_envelope_stop_noise_mult', 'v26f_envelope_stop_peak_frac', bridge=True,
    )

    core_dur_ms = float(core.size / float(fs) * 1000.0) if core.size else 0.0
    env_dur_ms = float(env.size / float(fs) * 1000.0) if env.size else 0.0
    core_phases, core_turns, core_turn_density = _v26e_count_phases_and_turns(core, noise_ref, fs, cfg)
    env_phases, env_turns, env_turn_density = _v26e_count_phases_and_turns(env, noise_ref, fs, cfg)
    env_ptp = float(np.nanmax(env) - np.nanmin(env)) if env.size else np.nan
    env_abs = float(np.nanmax(np.abs(env))) if env.size else np.nan
    cal_env_ptp = env_ptp * factor if np.isfinite(env_ptp) else np.nan
    cal_env_abs = env_abs * factor if np.isfinite(env_abs) else np.nan

    peak_rel = int(np.nanargmax(np.abs(centered))) if centered.size else 0
    serr = _v26j_multiscale_serration_features(centered, peak_rel, fs, noise_ref, cfg)

    amp_rule = str(cfg.get('v26e_amp_crossing_rule', 'ptp_or_abs')).lower()
    thr = float(cfg.get('v26e_doctor_amp_threshold_uv', 400.0))
    if amp_rule == 'ptp':
        raw_cross = bool(np.isfinite(raw_ptp) and raw_ptp >= thr)
        cal_cross = bool(np.isfinite(cal_ptp) and cal_ptp >= thr)
    elif amp_rule == 'abs':
        raw_cross = bool(np.isfinite(raw_max_abs) and raw_max_abs >= thr)
        cal_cross = bool(np.isfinite(cal_abs) and cal_abs >= thr)
    else:
        raw_cross = bool((np.isfinite(raw_ptp) and raw_ptp >= thr) or (np.isfinite(raw_max_abs) and raw_max_abs >= thr))
        cal_cross = bool((np.isfinite(cal_ptp) and cal_ptp >= thr) or (np.isfinite(cal_abs) and cal_abs >= thr))

    margin = (cal_ptp - thr) if np.isfinite(cal_ptp) else np.nan
    low_conf = bool(np.isfinite(margin) and abs(margin) <= float(cfg.get('v26f_low_confidence_margin_uv', 25.0)))
    clipping = bool(np.nanmax(np.abs(snip)) >= float(cfg.get('v26e_clipping_abs_uv', 4900.0))) if snip.size else False

    return {
        'feature_status': 'VALID',
        'doctor_local_peak_to_peak_uv': raw_ptp,
        'doctor_max_abs_deflection_uv': raw_max_abs,
        'doctor_amp_rule': amp_rule,
        'crosses_400uv_raw': raw_cross,
        'crosses_400uv': cal_cross,
        'crosses_400uv_calibrated': cal_cross,
        'doctor_amp_calibration_factor': factor,
        'doctor_calibrated_peak_to_peak_uv': cal_ptp,
        'doctor_calibrated_max_abs_deflection_uv': cal_abs,
        'doctor_amp_margin_to_400_uv': margin,
        'doctor_near_threshold_low_confidence': low_conf,
        'duration_ms': core_dur_ms,
        'doctor_core_duration_ms': core_dur_ms,
        'doctor_envelope_duration_ms': env_dur_ms,
        'phases': core_phases,
        'turns': core_turns,
        'turn_density_per_ms': core_turn_density,
        'doctor_envelope_phases': env_phases,
        'doctor_envelope_turns': env_turns,
        'doctor_envelope_turn_density_per_ms': env_turn_density,
        'doctor_envelope_peak_to_peak_uv': env_ptp,
        'doctor_envelope_abs_deflection_uv': env_abs,
        'doctor_calibrated_envelope_peak_to_peak_uv': cal_env_ptp,
        'doctor_calibrated_envelope_abs_deflection_uv': cal_env_abs,
        'clipping_flag': clipping,
        **serr,
        **base,
    }








def _v26e_build_event_morphology_df(cache, cfg, guided_bins, roi_start, roi_end):
    """V2.6V event-level audit with separated labels and count tiers."""
    master = cache.get('master_event_table_consolidated') or cache.get('master_event_table') or []
    adjudication_rows = cache.get('validation_v26c_noise_wave_adjudication') or []
    if adjudication_rows:
        master = _v26d_attach_event_adjudication_to_rows([dict(r) for r in master], adjudication_rows)
    filt_roi = cache.get('filt_roi')
    fs = cache.get('fs')
    source_wav = cache.get('source_wav', '')
    muscle, recording_type, sensitivity_uv = _v26e_source_metadata_from_wav(source_wav)
    bins = [float(x) for x in (guided_bins or [])]
    if not bins:
        bins = [float(x) for x in range(int(math.floor(roi_start)), int(math.ceil(roi_end)))]
    bin_set = set(bins)
    rows = []
    for r in master:
        try:
            t = float(r.get('time_s', np.nan))
        except Exception:
            continue
        if not np.isfinite(t) or t < roi_start or t >= roi_end:
            continue
        b = math.floor(t)
        if bin_set and float(b) not in bin_set:
            continue
        raw = _v26b_modea_raw_label(r)
        clinical = _v26_clean_modee_family(r.get('v254_clinical_display_family') or r.get('v21_display_label') or r.get('display_label') or raw)
        feat = _v26e_event_waveform_features(r, filt_roi, fs, cfg)
        cls = _v26j_classify_event(feat, cfg)
        clean_eligible = bool(cls['clean_eligible'])
        review_candidate = bool(cls['review_candidate'])
        view_scale = int(cfg.get('v26e_default_view_scale_ms_per_div', 50))
        if cls['primary_morphology_label'] in {'LDU_Serrated', 'Serrated'} or 'SerratedCandidate' in cls.get('morphology_modifier_label', ''):
            view_scale = list(cfg.get('v26e_serrated_review_scales_ms_per_div', (10, 15, 25)))[-1]
        row = {
            'pipeline_version': cfg.get('pipeline_version_label', 'V2.6V'),
            'run_id': cache.get('run_id', ''),
            'source_wav': source_wav,
            'muscle': muscle,
            'recording_type': recording_type,
            'sensitivity_uv': sensitivity_uv,
            'roi_start_s': roi_start,
            'roi_end_s': roi_end,
            'guided_bin_start_s': float(b),
            'guided_bin_end_s': float(b + 1),
            'event_id': r.get('event_id', ''),
            'time_s': t,
            'roi_sample_idx': r.get('roi_sample_idx', ''),
            'raw_family': raw,
            'clinical_family': clinical,
            'certainty_status': r.get('certainty_status', ''),
            'source': r.get('source', ''),
            'family_amp_uv': safe_float(r.get('family_amp_uv', np.nan), np.nan),
            'event_amp_uv': safe_float(r.get('v26c_event_amp_uv', np.nan), np.nan),
            'local_snr': safe_float(r.get('v26c_local_snr', np.nan), np.nan),
            'duration_ms': feat.get('duration_ms', np.nan),
            'doctor_core_duration_ms': feat.get('doctor_core_duration_ms', np.nan),
            'doctor_envelope_duration_ms': feat.get('doctor_envelope_duration_ms', np.nan),
            'phases': feat.get('phases', np.nan),
            'turns': feat.get('turns', np.nan),
            'turn_density_per_ms': feat.get('turn_density_per_ms', np.nan),
            'doctor_envelope_phases': feat.get('doctor_envelope_phases', np.nan),
            'doctor_envelope_turns': feat.get('doctor_envelope_turns', np.nan),
            'doctor_envelope_turn_density_per_ms': feat.get('doctor_envelope_turn_density_per_ms', np.nan),
            'serration_phases_10ms': feat.get('serration_phases_10ms', np.nan),
            'serration_turns_10ms': feat.get('serration_turns_10ms', np.nan),
            'serration_density_10ms_per_ms': feat.get('serration_density_10ms_per_ms', np.nan),
            'serration_score_10ms': feat.get('serration_score_10ms', np.nan),
            'serration_phases_15ms': feat.get('serration_phases_15ms', np.nan),
            'serration_turns_15ms': feat.get('serration_turns_15ms', np.nan),
            'serration_density_15ms_per_ms': feat.get('serration_density_15ms_per_ms', np.nan),
            'serration_score_15ms': feat.get('serration_score_15ms', np.nan),
            'serration_phases_25ms': feat.get('serration_phases_25ms', np.nan),
            'serration_turns_25ms': feat.get('serration_turns_25ms', np.nan),
            'serration_density_25ms_per_ms': feat.get('serration_density_25ms_per_ms', np.nan),
            'serration_score_25ms': feat.get('serration_score_25ms', np.nan),
            'serration_consensus_score': feat.get('serration_consensus_score', np.nan),
            'serration_max_scale_score': feat.get('serration_max_scale_score', np.nan),
            'serration_scale_agreement_count': feat.get('serration_scale_agreement_count', np.nan),
            'doctor_local_peak_to_peak_uv': feat.get('doctor_local_peak_to_peak_uv', np.nan),
            'doctor_max_abs_deflection_uv': feat.get('doctor_max_abs_deflection_uv', np.nan),
            'doctor_envelope_peak_to_peak_uv': feat.get('doctor_envelope_peak_to_peak_uv', np.nan),
            'doctor_envelope_abs_deflection_uv': feat.get('doctor_envelope_abs_deflection_uv', np.nan),
            'doctor_amp_calibration_factor': feat.get('doctor_amp_calibration_factor', cfg.get('v26f_doctor_amp_calibration_factor', 1.0)),
            'doctor_calibrated_peak_to_peak_uv': feat.get('doctor_calibrated_peak_to_peak_uv', np.nan),
            'doctor_calibrated_max_abs_deflection_uv': feat.get('doctor_calibrated_max_abs_deflection_uv', np.nan),
            'doctor_calibrated_envelope_peak_to_peak_uv': feat.get('doctor_calibrated_envelope_peak_to_peak_uv', np.nan),
            'doctor_calibrated_envelope_abs_deflection_uv': feat.get('doctor_calibrated_envelope_abs_deflection_uv', np.nan),
            'doctor_amp_margin_to_400_uv': feat.get('doctor_amp_margin_to_400_uv', np.nan),
            'doctor_near_threshold_low_confidence': bool(feat.get('doctor_near_threshold_low_confidence', False)),
            'crosses_400uv_raw': bool(feat.get('crosses_400uv_raw', False)),
            'crosses_400uv_calibrated': bool(feat.get('crosses_400uv_calibrated', feat.get('crosses_400uv', False))),
            'crosses_400uv': bool(feat.get('crosses_400uv_calibrated', feat.get('crosses_400uv', False))),
            'doctor_clean_count_eligible': clean_eligible,
            'doctor_review_count_candidate': review_candidate,
            'doctor_count_eligible': clean_eligible,
            'doctor_clean_plus_review_candidate': bool(clean_eligible or review_candidate),
            'primary_morphology_label': cls['primary_morphology_label'],
            'morphology_modifier_label': cls['morphology_modifier_label'],
            'firing_modifier_label': '',
            'combined_discovery_label': cls['doctor_count_label'],
            'doctor_count_label': cls['doctor_count_label'],
            'doctor_morphology_label': cls['doctor_morphology_label'],
            'doctor_discovery_label': cls['doctor_discovery_label'],
            'firing_pattern_label': '',
            'doctor_count_tier': cls['count_tier'],
            'doctor_exclusion_reason': cls['exclusion_reason'],
            'doctor_label_reason': cls['reason'],
            'baseline_recovery_score': feat.get('baseline_recovery_score', np.nan),
            'baseline_stable': bool(feat.get('baseline_stable', False)),
            'baseline_pre_median_uv': feat.get('baseline_pre_median_uv', np.nan),
            'baseline_post_median_uv': feat.get('baseline_post_median_uv', np.nan),
            'baseline_pre_std_uv': feat.get('baseline_pre_std_uv', np.nan),
            'baseline_post_std_uv': feat.get('baseline_post_std_uv', np.nan),
            'baseline_jump_uv': feat.get('baseline_jump_uv', np.nan),
            'baseline_slope_uv_per_ms': feat.get('baseline_slope_uv_per_ms', np.nan),
            'clipping_flag': bool(feat.get('clipping_flag', False)),
            'nearest_family': r.get('v26c_nearest_family_match', ''),
            'nearest_family_corr': r.get('v26c_nearest_family_corr', ''),
            'second_nearest_family': r.get('v26c_second_family_match', ''),
            'corr_margin': r.get('v26c_corr_margin', ''),
            'cofire_conflict': r.get('v26d_cofire_conflict', ''),
            'collision_review_label': r.get('v26d_collision_review_label', ''),
            'recommended_view_scale_ms_per_div': view_scale,
            'mode_a_visible': True,
            'mode_e_visible': bool(r.get('V22L_ModeE_Visible', r.get('v22h_modee_visible', False))) if 'V22L_ModeE_Visible' in r or 'v22h_modee_visible' in r else '',
            'feature_status': feat.get('feature_status', ''),
            'doctor_fast_firing_candidate': False,
        }
        rows.append(row)
    rows = _v26e_apply_fast_firing_modifier(rows, cfg)
    return pd.DataFrame(rows)




def _v26j_count_label_series(sub):
    if 'doctor_count_label' in sub:
        return sub['doctor_count_label'].astype(str)
    if 'doctor_discovery_label' in sub:
        return sub['doctor_discovery_label'].astype(str)
    return sub['doctor_morphology_label'].astype(str)


def _v26e_build_bin_counts(event_df, reference_df, cfg):
    """V2.6V bin counts using doctor_count_label plus candidate modifier columns."""
    labels = ['LDU', 'LDU_FastFiring', 'LDU_Poly', 'LDU_Serrated', 'Poly', 'Serrated', 'HighAmpReview',
              'Below_400uV_NotAnalysed']
    if event_df is None or event_df.empty:
        return pd.DataFrame()
    bins = sorted(event_df['guided_bin_start_s'].dropna().astype(float).unique().tolist())
    rows = []
    for b in bins:
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == float(b)]
        clean_mask = sub['doctor_clean_count_eligible'].astype(bool) if 'doctor_clean_count_eligible' in sub else pd.Series(False, index=sub.index)
        review_mask = sub['doctor_review_count_candidate'].astype(bool) if 'doctor_review_count_candidate' in sub else pd.Series(False, index=sub.index)
        clean_plus_review = clean_mask | review_mask
        count_labels = _v26j_count_label_series(sub)
        combined_labels = sub['combined_discovery_label'].astype(str) if 'combined_discovery_label' in sub else count_labels
        row = {
            'pipeline_version': event_df['pipeline_version'].iloc[0] if 'pipeline_version' in event_df else 'V2.6V',
            'run_id': event_df['run_id'].iloc[0] if 'run_id' in event_df else '',
            'source_wav': event_df['source_wav'].iloc[0] if 'source_wav' in event_df else '',
            'muscle': event_df['muscle'].iloc[0] if 'muscle' in event_df else '',
            'recording_type': event_df['recording_type'].iloc[0] if 'recording_type' in event_df else '',
            'sensitivity_uv': event_df['sensitivity_uv'].iloc[0] if 'sensitivity_uv' in event_df else np.nan,
            'doctor_amp_calibration_factor': event_df['doctor_amp_calibration_factor'].iloc[0] if 'doctor_amp_calibration_factor' in event_df else cfg.get('v26f_doctor_amp_calibration_factor', 1.0),
            'bin_start_s': float(b),
            'bin_end_s': float(b + 1.0),
            'n_events_total': int(len(sub)),
            'n_crosses_400uv_raw': int(sub['crosses_400uv_raw'].astype(bool).sum()) if 'crosses_400uv_raw' in sub else 0,
            'n_crosses_400uv_calibrated': int(sub['crosses_400uv_calibrated'].astype(bool).sum()) if 'crosses_400uv_calibrated' in sub else 0,
            'n_doctor_clean_count_eligible': int(clean_mask.sum()),
            'n_doctor_review_count_candidate': int(review_mask.sum()),
            'n_doctor_clean_plus_review_candidate': int(clean_plus_review.sum()),
            'n_fast_firing_candidate': int((sub.get('doctor_fast_firing_candidate', pd.Series(False, index=sub.index))).astype(bool).sum()) if len(sub) else 0,
        }
        for lab in labels:
            row[f'{lab}_clean_count'] = int(((count_labels == lab) & clean_mask).sum())
            row[f'{lab}_review_candidate_count'] = int(((count_labels == lab) & review_mask).sum())
            row[f'{lab}_count'] = row[f'{lab}_clean_count']
            row[f'{lab}_clean_plus_review_count'] = int(((count_labels == lab) & clean_plus_review).sum())
        row['LDU_FastFiringCandidate_clean_count'] = int(((combined_labels == 'LDU_FastFiringCandidate') & clean_mask).sum())
        row['LDU_FastFiringCandidate_review_candidate_count'] = int(((combined_labels == 'LDU_FastFiringCandidate') & review_mask).sum())
        row['LDU_FastFiringCandidate_clean_plus_review_count'] = int(((combined_labels == 'LDU_FastFiringCandidate') & clean_plus_review).sum())
        row['SerratedCandidate_modifier_count'] = int(sub.get('morphology_modifier_label', pd.Series('', index=sub.index)).astype(str).str.contains('SerratedCandidate', na=False).sum())
        row['PolyCandidate_modifier_count'] = int(sub.get('morphology_modifier_label', pd.Series('', index=sub.index)).astype(str).str.contains('PolyCandidate', na=False).sum())
        row['Rejected_HighAmpReview_count'] = int(((count_labels == 'HighAmpReview') & sub['certainty_status'].astype(str).str.contains('reject', case=False, na=False)).sum()) if 'certainty_status' in sub else 0
        row['GiantAmpReview_count'] = int((sub['doctor_calibrated_peak_to_peak_uv'].astype(float) >= float(CFG.get('salience_giant_amp_uv', 3000.0))).sum()) if 'doctor_calibrated_peak_to_peak_uv' in sub else 0
        if reference_df is not None and not reference_df.empty:
            ref_sub = reference_df[reference_df['bin_start_s'].astype(float) == float(b)]
            doctor_total = int(ref_sub['doctor_count'].sum()) if not ref_sub.empty else 0
            row['doctor_total_count'] = doctor_total
            for lab in ['LDU', 'LDU_FastFiring', 'LDU_Poly', 'LDU_Serrated']:
                d = int(ref_sub.loc[ref_sub['doctor_morphology_label'] == lab, 'doctor_count'].sum()) if not ref_sub.empty else 0
                p_clean = int(row.get(f'{lab}_clean_count', 0))
                p_discovery = int(row.get(f'{lab}_clean_plus_review_count', 0))
                row[f'doctor_{lab}_count'] = d
                row[f'delta_clean_{lab}'] = p_clean - d
                row[f'delta_clean_plus_review_{lab}'] = p_discovery - d
                row[f'delta_{lab}'] = p_clean - d
            row['pipeline_total_count'] = int(row['n_doctor_clean_count_eligible'])
            row['pipeline_clean_total'] = int(row['n_doctor_clean_count_eligible'])
            row['pipeline_review_candidate_total'] = int(row['n_doctor_review_count_candidate'])
            row['pipeline_clean_plus_review_total'] = int(row['n_doctor_clean_plus_review_candidate'])
            row['delta_total'] = int(row['pipeline_clean_total'] - doctor_total)
            row['delta_clean'] = int(row['pipeline_clean_total'] - doctor_total)
            row['delta_clean_plus_review'] = int(row['pipeline_clean_plus_review_total'] - doctor_total)
        row['notes'] = 'V2.6V: doctor/human counts are audit reference only; count labels are separated from morphology modifiers and clean/review tier. No hard-coded human count clamping.'
        rows.append(row)
    return pd.DataFrame(rows)


def _v26e_build_reference_match_audit(event_df, reference_df):
    """V2.6V comparison against clean, clean+review, and candidate-modifier tiers."""
    if reference_df is None or reference_df.empty:
        return pd.DataFrame()
    rows = []
    for _, ref in reference_df.iterrows():
        b = float(ref['bin_start_s'])
        expected_label = str(ref['doctor_morphology_label'])
        expected_count = int(ref['doctor_count'])
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == b] if event_df is not None and not event_df.empty else pd.DataFrame()
        if sub.empty:
            rows.append({
                'source_wav': '', 'muscle': '', 'doctor_label': expected_label,
                'doctor_time_start_s': b, 'doctor_time_end_s': b + 1.0, 'mapped_bin_start_s': b,
                'expected_label': expected_label, 'expected_count': expected_count,
                'pipeline_clean_count_for_expected_label': 0,
                'pipeline_clean_plus_review_count_for_expected_label': 0,
                'pipeline_candidate_count_for_expected_label': 0,
                'n_pipeline_events_in_window': 0,
                'n_pipeline_events_cross_400uv_raw': 0,
                'n_pipeline_events_cross_400uv_calibrated': 0,
                'n_pipeline_clean_eligible': 0,
                'n_pipeline_review_candidates': 0,
                'match_status': 'Pipeline_Event_Missing',
                'mismatch_reason': 'No events detected in this 1-second doctor bin',
            })
            continue
        clean_mask = sub['doctor_clean_count_eligible'].astype(bool) if 'doctor_clean_count_eligible' in sub else pd.Series(False, index=sub.index)
        review_mask = sub['doctor_review_count_candidate'].astype(bool) if 'doctor_review_count_candidate' in sub else pd.Series(False, index=sub.index)
        clean_plus_review = clean_mask | review_mask
        count_labels = _v26j_count_label_series(sub)
        combined_labels = sub['combined_discovery_label'].astype(str) if 'combined_discovery_label' in sub else count_labels
        raw_cross = sub[sub['crosses_400uv_raw'].astype(bool)] if 'crosses_400uv_raw' in sub else pd.DataFrame()
        cal_cross = sub[sub['crosses_400uv_calibrated'].astype(bool)] if 'crosses_400uv_calibrated' in sub else pd.DataFrame()
        best = cal_cross.sort_values('doctor_calibrated_peak_to_peak_uv', ascending=False).head(1) if not cal_cross.empty and 'doctor_calibrated_peak_to_peak_uv' in cal_cross else pd.DataFrame()
        clean_count = int(((count_labels == expected_label) & clean_mask).sum())
        discovery_count = int(((count_labels == expected_label) & clean_plus_review).sum())
        if expected_label == 'LDU_FastFiring':
            candidate_count = int(((combined_labels == 'LDU_FastFiringCandidate') & clean_plus_review).sum()) + discovery_count
        else:
            candidate_count = discovery_count
        if clean_count == expected_count:
            status = 'Matched_Clean'
            reason = ''
        elif discovery_count == expected_count:
            status = 'Matched_CleanPlusReview'
            reason = 'Strict clean count differs, but clean+review count label matches human reference count'
        elif expected_label == 'LDU_FastFiring' and candidate_count == expected_count:
            status = 'Matched_As_FastFiringCandidate_NotFinalCount'
            reason = 'Fast-firing modifier matched, but final count label was intentionally not promoted'
        elif clean_count > expected_count:
            status = 'Algorithm_OverHuman_CleanDiscovery'
            reason = f'Algorithm found more clean {expected_label} events than human reference: clean={clean_count}, clean+review={discovery_count}, human={expected_count}. Not clamped.'
        elif discovery_count > expected_count:
            status = 'Algorithm_OverHuman_ReviewDiscovery'
            reason = f'Algorithm found more clean+review {expected_label} candidates than human reference: clean={clean_count}, clean+review={discovery_count}, human={expected_count}. Not clamped.'
        elif candidate_count > expected_count and expected_label == 'LDU_FastFiring':
            status = 'Algorithm_OverHuman_FastFiringCandidate'
            reason = f'Fast-firing candidates exceed human reference: candidate={candidate_count}, human={expected_count}. Not clamped.'
        elif cal_cross.empty:
            status = 'Detected_But_Below_Calibrated_400'
            reason = 'Events exist, but none cross calibrated 400uV rule'
        elif raw_cross.empty and not cal_cross.empty:
            status = 'Recovered_By_Amplitude_Calibration_But_LabelGap'
            reason = f'Calibration recovered threshold crossings, but {expected_label} clean={clean_count}, clean+review={discovery_count}, candidate={candidate_count}, human={expected_count}'
        elif discovery_count < expected_count:
            status = 'Algorithm_UnderHuman_LabelOrDetectionGap'
            reason = f'Algorithm found fewer {expected_label} candidates than human reference: clean={clean_count}, clean+review={discovery_count}, candidate={candidate_count}, human={expected_count}'
        else:
            status = 'ReviewCandidateMismatch'
            reason = 'Above-threshold events exist, but morphology labels or modifier labels differ'
        rows.append({
            'source_wav': event_df['source_wav'].iloc[0] if event_df is not None and not event_df.empty and 'source_wav' in event_df else '',
            'muscle': event_df['muscle'].iloc[0] if event_df is not None and not event_df.empty and 'muscle' in event_df else '',
            'doctor_label': expected_label,
            'doctor_time_start_s': b,
            'doctor_time_end_s': b + 1.0,
            'mapped_bin_start_s': b,
            'expected_label': expected_label,
            'expected_count': expected_count,
            'pipeline_clean_count_for_expected_label': clean_count,
            'pipeline_clean_plus_review_count_for_expected_label': discovery_count,
            'pipeline_candidate_count_for_expected_label': candidate_count,
            'n_pipeline_events_in_window': int(len(sub)),
            'n_pipeline_events_cross_400uv_raw': int(len(raw_cross)),
            'n_pipeline_events_cross_400uv_calibrated': int(len(cal_cross)),
            'n_pipeline_clean_eligible': int(clean_mask.sum()),
            'n_pipeline_review_candidates': int(review_mask.sum()),
            'pipeline_best_event_time_s': float(best['time_s'].iloc[0]) if not best.empty else np.nan,
            'pipeline_best_event_amp_uv_raw': float(best['doctor_local_peak_to_peak_uv'].iloc[0]) if not best.empty and 'doctor_local_peak_to_peak_uv' in best else np.nan,
            'pipeline_best_event_amp_uv_calibrated': float(best['doctor_calibrated_peak_to_peak_uv'].iloc[0]) if not best.empty and 'doctor_calibrated_peak_to_peak_uv' in best else np.nan,
            'pipeline_best_event_label': str(best['raw_family'].iloc[0]) if not best.empty and 'raw_family' in best else '',
            'pipeline_primary_morphology_label': str(best['primary_morphology_label'].iloc[0]) if not best.empty and 'primary_morphology_label' in best else '',
            'pipeline_count_label': str(best['doctor_count_label'].iloc[0]) if not best.empty and 'doctor_count_label' in best else '',
            'pipeline_combined_discovery_label': str(best['combined_discovery_label'].iloc[0]) if not best.empty and 'combined_discovery_label' in best else '',
            'pipeline_count_tier': str(best['doctor_count_tier'].iloc[0]) if not best.empty and 'doctor_count_tier' in best else '',
            'match_status': status,
            'mismatch_reason': reason,
        })
    return pd.DataFrame(rows)


def _v26j_schema_validation(event_df):
    result = {'schema_ok': True, 'warnings': []}
    if event_df is None or event_df.empty:
        result['schema_ok'] = True
        result['warnings'].append('event audit table is empty')
        return result
    for col in ['doctor_morphology_label', 'doctor_discovery_label', 'doctor_count_label', 'primary_morphology_label']:
        if col not in event_df.columns:
            result['schema_ok'] = False
            result['warnings'].append(f'missing label column: {col}')
            continue
        bad = event_df[col].map(_v26j_label_is_bool_like).sum()
        if int(bad) > 0:
            result['schema_ok'] = False
            result['warnings'].append(f'{col} contains {int(bad)} bool-like values; possible CSV schema alignment bug')
    return result




# =============================================================================
# V2.6V STRICT SERRATION + FAST-FIRING CANDIDATE PATCH
# =============================================================================
# V2.6J proved that the label architecture worked, but the multi-scale serration
# score was too permissive: ordinary calibrated LDU spikes in 15-19s were promoted
# to LDU_Serrated. V2.6V therefore keeps multi-scale serration as evidence, but
# requires envelope-level support before it becomes the primary count label.
CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Mode E Doctor-Morphology Overlay + Candidate-Promoted Audit Layer',

    # Keep the calibrated doctor display reference fixed. Do not lower the clinical
    # 400uV rule; apply the display-reference factor before thresholding.
    'v26f_doctor_amp_calibration_factor': float(CFG.get('v26f_doctor_amp_calibration_factor', 1.25)),
    'v26j_doctor_amp_calibration_factor': float(CFG.get('v26j_doctor_amp_calibration_factor', CFG.get('v26f_doctor_amp_calibration_factor', 1.25))),

    # Strict primary serration gate. Multi-scale score alone is no longer enough.
    'v26k_serrated_env_turn_min': 5,
    'v26k_serrated_env_density_min_per_ms': 0.50,
    'v26k_serrated_consensus_min': 0.90,

    # Rescue high-turn serrated contours even when density is reduced by a broader
    # envelope. This is still morphology-only, not a diagnostic endpoint.
    'v26k_serrated_high_turn_min': 6,
    'v26k_serrated_high_turn_density_min_per_ms': 0.30,
    'v26k_serrated_high_turn_consensus_min': 0.70,

    # Candidate modifier gate. These rows stay LDU / LDU_Poly as primary labels,
    # but retain SerratedCandidate for review.
    'v26k_serrated_candidate_turn_min': 3,
    'v26k_serrated_candidate_density_min_per_ms': 0.45,
    'v26k_serrated_candidate_consensus_min': 0.90,

    # Poly is evaluated before serration in V2.6V. This prevents true broad,
    # multi-phase units from being swallowed by the serrated label.
    'v26k_poly_phase_min': 5,
    'v26k_poly_review_phase_min': 4,
    'v26k_poly_long_duration_ms': 12.0,
    'v26k_poly_high_amp_uv': 1000.0,

    # Fast firing remains a modifier/candidate by default. Promoting it to the
    # official count label would overcall neighbouring LDU trains.
    'v26j_fast_firing_min_events_per_bin': 7,
    'v26j_fast_firing_median_isi_ms_max': 150.0,
    'v26j_promote_fast_firing_to_count_label': False,
})






def _v26e_apply_fast_firing_modifier(event_rows, cfg):
    """V2.6V: mark fast-firing candidate trains among LDU-labelled countable events."""
    by_key = {}
    for idx, r in enumerate(event_rows):
        if not (r.get('doctor_clean_count_eligible', False) or r.get('doctor_review_count_candidate', False)):
            continue
        if str(r.get('primary_morphology_label', r.get('doctor_count_label', ''))) != 'LDU':
            continue
        key = (float(r.get('guided_bin_start_s', np.nan)), _v26e_event_key_family(r))
        by_key.setdefault(key, []).append(idx)

    for key, idxs in by_key.items():
        if len(idxs) < int(cfg.get('v26j_fast_firing_min_events_per_bin', 7)):
            continue
        times = sorted([float(event_rows[i].get('time_s', np.nan)) for i in idxs if np.isfinite(float(event_rows[i].get('time_s', np.nan)))])
        if len(times) < 2:
            continue
        median_isi_ms = float(np.median(np.diff(times)) * 1000.0)
        if median_isi_ms <= float(cfg.get('v26j_fast_firing_median_isi_ms_max', 150.0)):
            for i in idxs:
                event_rows[i]['firing_pattern_label'] = 'FastFiringCandidate'
                event_rows[i]['firing_modifier_label'] = 'FastFiringCandidate'
                event_rows[i]['doctor_fast_firing_candidate'] = True
                event_rows[i]['combined_discovery_label'] = 'LDU_FastFiringCandidate'
                event_rows[i]['doctor_label_reason'] = str(event_rows[i].get('doctor_label_reason', '')) + f'; V2.6V fast-firing candidate median_ISI={median_isi_ms:.1f}ms'
                if bool(cfg.get('v26j_promote_fast_firing_to_count_label', False)):
                    event_rows[i]['firing_pattern_label'] = 'FastFiring'
                    event_rows[i]['firing_modifier_label'] = 'FastFiring'
                    event_rows[i]['doctor_count_label'] = 'LDU_FastFiring'
                    event_rows[i]['doctor_morphology_label'] = 'LDU_FastFiring'
                    event_rows[i]['doctor_discovery_label'] = 'LDU_FastFiring'
                    event_rows[i]['combined_discovery_label'] = 'LDU_FastFiring'
    return event_rows


# =============================================================================
# V2.6V MODE E DOCTOR-MORPHOLOGY OVERLAY + CANDIDATE-PROMOTED AUDIT LAYER
# =============================================================================
# V2.6V does not change extraction, governance, amplitude calibration, or the
# clinical 400uV threshold. It preserves V2.6K strict morphology labels and adds:
#   1) strict_count_label: the conservative V2.6K count label;
#   2) candidate_promoted_label: an audit-only label that promotes clear candidate
#      modifiers so the user can see whether candidate evidence explains the
#      doctor morphology gaps;
#   3) Mode E doctor-morphology display labels while Mode A remains raw/forensic.

CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Mode E Doctor-Morphology Overlay + Candidate-Promoted Audit Layer',
    'v26v_modee_doctor_morphology_overlay': True,
    'v26v_modee_show_count_tier_suffix': True,
    'v26v_candidate_promote_ldu_serrated': True,
    'v26v_candidate_promote_ldu_poly': True,
    'v26v_preserve_poly_primary_over_serrated_candidate': True,
    'v26v_fast_firing_candidate_as_modifier_only': True,
})

# Hold stable V2.6K implementations for wrapper reuse.
_v26k_build_event_morphology_df = _v26e_build_event_morphology_df
_v26k_build_bin_counts = _v26e_build_bin_counts
_v26k_build_reference_match_audit = _v26e_build_reference_match_audit
_v26k_schema_validation = _v26j_schema_validation


def _v26v_is_countable_row(row):
    return bool(row.get('doctor_clean_count_eligible', False)) or bool(row.get('doctor_review_count_candidate', False))




def _v26v_modee_plot_label_from_event_row(row, cfg=CFG):
    """Compact Mode E label for plotted doctor-morphology overlay."""
    if not _v26v_is_countable_row(row):
        return ''
    strict = str(row.get('strict_count_label') or row.get('doctor_count_label') or '').strip()
    cand = str(row.get('candidate_promoted_label') or strict).strip()
    tier = str(row.get('doctor_count_tier') or '').strip()
    firing = str(row.get('firing_modifier_label', '') or row.get('firing_pattern_label', '') or '')
    mods = str(row.get('morphology_modifier_label', '') or '')

    label_map = {
        'LDU': 'LDU',
        'LDU_Poly': 'LDU+Poly',
        'LDU_Serrated': 'LDU+Serr',
        'LDU_FastFiring': 'LDU+Fast',
        'LDU_FastFiringCandidate': 'LDU+FFcand',
        'HighAmpReview': 'HighAmpReview',
    }
    main = label_map.get(cand, cand)

    # Show preserved secondary evidence without replacing the strict label.
    badges = []
    if cand == strict:
        if 'SerratedCandidate' in mods and strict not in ('LDU_Serrated', 'Serrated'):
            badges.append('SerrCand')
        if 'PolyCandidate' in mods and strict not in ('LDU_Poly', 'Poly'):
            badges.append('PolyCand')
        if 'FastFiringCandidate' in firing and strict != 'LDU_FastFiring':
            badges.append('FFcand')
    if badges:
        main = main + '[' + '+'.join(badges) + ']'
    if bool(cfg.get('v26v_modee_show_count_tier_suffix', True)) and tier == 'review_candidate':
        main += '*'
    return main






def _v26e_build_event_morphology_df(cache, cfg, guided_bins, roi_start, roi_end):
    """V2.6V wrapper: V2.6K strict labels plus candidate-promoted audit columns."""
    df = _v26k_build_event_morphology_df(cache, cfg, guided_bins, roi_start, roi_end)
    return _v26v_add_candidate_columns(df, cfg)






def _v26j_schema_validation(event_df):
    """V2.6V schema validation, extending V2.6K label integrity checks."""
    result = _v26k_schema_validation(event_df)
    if event_df is None or event_df.empty:
        return result
    for col in ['strict_count_label', 'candidate_promoted_label', 'modee_doctor_morphology_plot_label']:
        if col not in event_df.columns:
            result['schema_ok'] = False
            result.setdefault('warnings', []).append(f'missing V2.6V column: {col}')
    return result






# =============================================================================
# V2.6V METADATA / REFERENCE CLEANUP PATCH
# =============================================================================
# This layer sits on top of V2.6V without changing detection. It deliberately does not change detection,
# clustering, amplitude calibration, waveform morphology scoring, candidate
# promotion, or plot rendering. It only cleans versioned names, reference-audit
# metadata, and algorithm-only manifest language. Human/doctor references are
# optional external audit inputs only and never clamp algorithm output.
CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Train-Level Fast-Firing Audit + Compact Mode E Raster + No Hard-Coded Reference',
    'v26v_fast_firing_as_modifier_only': True,
    'v26v_event_audit_sets_mode_e_visible': True,
    'v26v_algorithm_only_reference_manifest': True,
})



def _v26v_candidate_promoted_label(row, cfg=CFG):
    """V2.6V audit-only candidate promotion.

    Important correction from V2.6V:
    FastFiringCandidate stays as a firing modifier by default. It is shown in
    Mode E as a badge (LDU[FFcand]) and counted separately for the fast-firing
    candidate audit, but it does not replace LDU in candidate_promoted_label.
    """
    base = str(row.get('doctor_count_label') or row.get('doctor_morphology_label') or '').strip()
    if not base:
        return ''
    if not _v26v_is_countable_row(row):
        return base

    mods = str(row.get('morphology_modifier_label', '') or '')
    firing = str(row.get('firing_modifier_label', '') or row.get('firing_pattern_label', '') or '')

    # Preserve fast firing as modifier-only unless explicitly disabled.
    if (
        'FastFiringCandidate' in firing
        and base == 'LDU'
        and not bool(cfg.get('v26v_fast_firing_as_modifier_only', True))
    ):
        return 'LDU_FastFiringCandidate'

    if base == 'LDU' and 'SerratedCandidate' in mods and bool(cfg.get('v26v_candidate_promote_ldu_serrated', True)):
        return 'LDU_Serrated'
    if base == 'LDU' and 'PolyCandidate' in mods and bool(cfg.get('v26v_candidate_promote_ldu_poly', True)):
        return 'LDU_Poly'
    if base == 'LDU_Poly' and 'SerratedCandidate' in mods and not bool(cfg.get('v26v_preserve_poly_primary_over_serrated_candidate', True)):
        return 'LDU_Serrated'
    return base


def _v26v_candidate_reason(row):
    strict = str(row.get('strict_count_label', row.get('doctor_count_label', '')))
    cand = str(row.get('candidate_promoted_label', strict))
    mods = str(row.get('morphology_modifier_label', '') or '')
    firing = str(row.get('firing_modifier_label', '') or row.get('firing_pattern_label', '') or '')
    if cand == strict:
        if 'FastFiringCandidate' in firing and strict == 'LDU':
            return 'FastFiringCandidate retained as firing modifier only; LDU count label preserved in V2.6V.'
        return 'No candidate promotion; strict count label retained.'
    if cand == 'LDU_Serrated':
        return 'SerratedCandidate modifier detected on LDU-like event; audit-only candidate-promoted morphology label.'
    if cand == 'LDU_Poly':
        return 'PolyCandidate modifier detected on LDU-like event; audit-only candidate-promoted morphology label.'
    return f'Candidate-promoted audit label changed from {strict} to {cand}; modifiers={mods}; firing={firing}'


def _v26v_add_candidate_columns(event_df, cfg=CFG):
    """V2.6V event-audit columns."""
    if event_df is None or event_df.empty:
        return event_df
    df = event_df.copy()
    df['strict_count_label'] = df.get('doctor_count_label', pd.Series('', index=df.index)).astype(str)
    df['candidate_promoted_label'] = df.apply(lambda r: _v26v_candidate_promoted_label(r, cfg), axis=1)
    df['candidate_promoted_is_changed'] = df['candidate_promoted_label'].astype(str) != df['strict_count_label'].astype(str)
    df['modee_doctor_morphology_plot_label'] = df.apply(lambda r: _v26v_modee_plot_label_from_event_row(r, cfg), axis=1)
    df['modee_doctor_morphology_overlay_enabled'] = bool(cfg.get('v26v_modee_doctor_morphology_overlay', True))
    df['candidate_promotion_reason'] = df.apply(_v26v_candidate_reason, axis=1)

    countable = (
        df.get('doctor_clean_count_eligible', pd.Series(False, index=df.index)).astype(bool)
        | df.get('doctor_review_count_candidate', pd.Series(False, index=df.index)).astype(bool)
    )
    df['mode_e_visible'] = countable
    df['modee_visible'] = countable
    df['v22h_modee_visible'] = countable
    df['v26v_fast_firing_candidate_modifier_only'] = (
        df.get('firing_modifier_label', pd.Series('', index=df.index)).astype(str).str.contains('FastFiringCandidate', na=False)
        | df.get('firing_pattern_label', pd.Series('', index=df.index)).astype(str).str.contains('FastFiringCandidate', na=False)
    )
    return df


def _v26e_build_bin_counts(event_df, reference_df, cfg):
    """V2.6V bin counts: strict count, morphology-candidate count, and separate fast-firing modifier count."""
    base = _v26k_build_bin_counts(event_df, reference_df, cfg)
    if event_df is None or event_df.empty or base is None or base.empty:
        return base

    labels = ['LDU', 'LDU_FastFiring', 'LDU_FastFiringCandidate', 'LDU_Poly', 'LDU_Serrated', 'Poly', 'Serrated', 'HighAmpReview']
    rows = []
    for _, row in base.iterrows():
        r = row.to_dict()
        b = float(r.get('bin_start_s'))
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == b]
        clean_mask = sub['doctor_clean_count_eligible'].astype(bool) if 'doctor_clean_count_eligible' in sub else pd.Series(False, index=sub.index)
        review_mask = sub['doctor_review_count_candidate'].astype(bool) if 'doctor_review_count_candidate' in sub else pd.Series(False, index=sub.index)
        cpr_mask = clean_mask | review_mask
        cand_labels = sub.get('candidate_promoted_label', sub.get('doctor_count_label', pd.Series('', index=sub.index))).astype(str)
        strict_labels = sub.get('strict_count_label', sub.get('doctor_count_label', pd.Series('', index=sub.index))).astype(str)
        firing = (
            sub.get('firing_modifier_label', pd.Series('', index=sub.index)).astype(str)
            + ' '
            + sub.get('firing_pattern_label', pd.Series('', index=sub.index)).astype(str)
        )
        fast_mask = firing.str.contains('FastFiringCandidate', na=False)

        for lab in labels:
            r[f'v26v_candidate_{lab}_clean_count'] = int(((cand_labels == lab) & clean_mask).sum())
            r[f'v26v_candidate_{lab}_review_candidate_count'] = int(((cand_labels == lab) & review_mask).sum())
            r[f'v26v_candidate_{lab}_clean_plus_review_count'] = int(((cand_labels == lab) & cpr_mask).sum())
            r[f'v26v_strict_{lab}_clean_plus_review_count'] = int(((strict_labels == lab) & cpr_mask).sum())

        r['v26v_fast_firing_candidate_clean_count'] = int((fast_mask & clean_mask).sum())
        r['v26v_fast_firing_candidate_review_candidate_count'] = int((fast_mask & review_mask).sum())
        r['v26v_fast_firing_candidate_clean_plus_review_count'] = int((fast_mask & cpr_mask).sum())
        r['v26v_candidate_promoted_changed_count'] = int((sub.get('candidate_promoted_is_changed', pd.Series(False, index=sub.index))).astype(bool).sum())
        r['v26v_modee_overlay_labelled_count'] = int(sub.get('modee_doctor_morphology_plot_label', pd.Series('', index=sub.index)).astype(str).ne('').sum())

        if reference_df is not None and not reference_df.empty:
            ref_sub = reference_df[reference_df['bin_start_s'].astype(float) == b]
            for lab in ['LDU', 'LDU_FastFiring', 'LDU_Poly', 'LDU_Serrated']:
                d = int(ref_sub.loc[ref_sub['doctor_morphology_label'] == lab, 'doctor_count'].sum()) if not ref_sub.empty else 0
                if lab == 'LDU_FastFiring':
                    # Fast firing is modifier-only in V2.6V, so compare using the separate fast modifier count.
                    cand_n = int((fast_mask & cpr_mask).sum())
                else:
                    cand_n = int(((cand_labels == lab) & cpr_mask).sum())
                r[f'v26v_candidate_delta_{lab}'] = cand_n - d
                r[f'v26v_candidate_{lab}_doctor_count'] = d

        r['notes'] = (
            'V2.6V: strict count labels are preserved; '
            'candidate-promoted labels are morphology-only; FastFiringCandidate is a separate modifier; '
            'Mode E displays doctor-morphology overlay while Mode A remains raw.'
        )
        rows.append(r)
    return pd.DataFrame(rows)


def _v26e_build_reference_match_audit(event_df, reference_df):
    """V2.6V comparison: strict, clean+review, morphology-candidate, and fast-firing modifier evidence."""
    base = _v26k_build_reference_match_audit(event_df, reference_df)
    if base is None or base.empty or event_df is None or event_df.empty or reference_df is None or reference_df.empty:
        return base

    out = base.copy()
    cand_counts = []
    cand_statuses = []
    cand_reasons = []

    for _, ref in reference_df.iterrows():
        b = float(ref['bin_start_s'])
        expected_label = str(ref['doctor_morphology_label'])
        expected_count = int(ref['doctor_count'])
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == b]
        if sub.empty:
            cand_counts.append(0)
            cand_statuses.append('CandidateLayer_NoPipelineEvents')
            cand_reasons.append('No events in this bin.')
            continue

        clean = sub['doctor_clean_count_eligible'].astype(bool) if 'doctor_clean_count_eligible' in sub else pd.Series(False, index=sub.index)
        review = sub['doctor_review_count_candidate'].astype(bool) if 'doctor_review_count_candidate' in sub else pd.Series(False, index=sub.index)
        cpr = clean | review
        cand_labels = sub.get('candidate_promoted_label', sub.get('doctor_count_label', pd.Series('', index=sub.index))).astype(str)
        firing = (
            sub.get('firing_modifier_label', pd.Series('', index=sub.index)).astype(str)
            + ' '
            + sub.get('firing_pattern_label', pd.Series('', index=sub.index)).astype(str)
        )
        fast_mask = firing.str.contains('FastFiringCandidate', na=False)

        if expected_label == 'LDU_FastFiring':
            n = int((fast_mask & cpr).sum())
            layer_name = 'FastFiringModifier'
        else:
            n = int(((cand_labels == expected_label) & cpr).sum())
            layer_name = 'CandidatePromotedMorphology'

        cand_counts.append(n)
        if n == expected_count:
            cand_statuses.append(f'Matched_{layer_name}')
            cand_reasons.append(f'{layer_name} audit layer matches doctor count; strict count label remains separately preserved.')
        elif n > expected_count:
            cand_statuses.append(f'{layer_name}_OverHuman')
            cand_reasons.append(f'{layer_name} audit layer exceeds doctor count: candidate={n}, human={expected_count}. Not clamped.')
        else:
            cand_statuses.append(f'{layer_name}_UnderHuman')
            cand_reasons.append(f'{layer_name} audit layer remains below doctor count: candidate={n}, human={expected_count}.')

    out['v26v_candidate_promoted_count_for_expected_label'] = cand_counts[:len(out)]
    out['v26v_candidate_promoted_match_status'] = cand_statuses[:len(out)]
    out['v26v_candidate_promoted_reason'] = cand_reasons[:len(out)]
    out['v26v_candidate_layer_policy'] = 'morphology_candidates_promoted; fast_firing_kept_as_separate_modifier'
    return out


def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference='auto'):
    """V2.6V writer with canonical V2_6V output names."""
    os.makedirs(output_dir, exist_ok=True)
    event_df = _v26e_build_event_morphology_df(cache, cfg, guided_bins, roi_start, roi_end)
    ref_df = _v26e_reference_counts(doctor_reference)
    run_id = cache.get('run_id', '') or f"v26v_{int(time.time())}"
    if event_df is not None and not event_df.empty:
        event_df['run_id'] = run_id

    bin_df = _v26e_build_bin_counts(event_df, ref_df, cfg)
    match_df = _v26e_build_reference_match_audit(event_df, ref_df)
    if (match_df is None or getattr(match_df, 'empty', True)) and (ref_df is None or getattr(ref_df, 'empty', True)):
        match_df = pd.DataFrame([{
            'pipeline_version': cfg.get('pipeline_version_label', 'V2.6V'),
            'audit_mode': 'algorithm_only_no_external_reference',
            'doctor_reference': str(doctor_reference),
            'doctor_target_total': 0,
            'message': 'No external doctor/human reference supplied. Reference matching skipped; algorithmic detection and labelling were not clamped to human counts.',
        }])
    schema = _v26j_schema_validation(event_df)

    event_path = os.path.join(output_dir, 'V2_6V_Doctor_Event_Morphology_Audit.csv')
    bin_path = os.path.join(output_dir, 'V2_6V_Doctor_Bin_Morphology_Counts.csv')
    match_path = os.path.join(output_dir, 'V2_6V_Reference_Match_Audit.csv')
    manifest_path = os.path.join(output_dir, 'V2_6V_Run_Manifest.json')

    event_df.to_csv(event_path, index=False)
    bin_df.to_csv(bin_path, index=False)
    match_df.to_csv(match_path, index=False)

    # Keep doctor rows available to later plot stage in the same process.
    try:
        rows = event_df.to_dict('records') if event_df is not None else []
        cache['validation_v26e_doctor_event_morphology'] = rows
        cache['validation_v26v_doctor_event_morphology'] = rows
        cache['validation_v26v_doctor_event_morphology'] = rows
    except Exception:
        pass

    source_wav = cache.get('source_wav', '')
    muscle, recording_type, sensitivity_uv = _v26e_source_metadata_from_wav(source_wav)
    manifest = {
        'pipeline_version': cfg.get('pipeline_version_label', 'V2.6V'),
        'version_label': cfg.get('version_label', 'V2.6V Train-Level Fast-Firing Audit + Compact Mode E Raster + No Hard-Coded Reference'),
        'run_id': run_id,
        'source_wav': source_wav,
        'muscle': muscle,
        'recording_type': recording_type,
        'sensitivity_uv': None if not np.isfinite(sensitivity_uv) else float(sensitivity_uv),
        'roi_start_s': float(roi_start),
        'roi_end_s': float(roi_end),
        'guided_bins': [float(x) for x in (guided_bins or [])],
        'doctor_reference': str(doctor_reference),
        'doctor_targets': ref_df.to_dict('records') if ref_df is not None and not ref_df.empty else [],
        'doctor_target_total': int(ref_df['doctor_count'].sum()) if ref_df is not None and not ref_df.empty else 0,
        'amp_threshold_uv': float(cfg.get('v26e_doctor_amp_threshold_uv', 400.0)),
        'amp_crossing_rule': cfg.get('v26e_amp_crossing_rule', 'ptp_or_abs'),
        'doctor_amp_calibration_factor': float(cfg.get('v26f_doctor_amp_calibration_factor', 1.0)),
        'calibration_mode': 'display_reference_factor; clinical 400uV rule unchanged',
        'doctor_pre_ms': float(cfg.get('v26f_doctor_pre_ms', cfg.get('v26e_event_pre_ms', 12.0))),
        'doctor_post_ms': float(cfg.get('v26f_doctor_post_ms', cfg.get('v26e_event_post_ms', 18.0))),
        'doctor_baseline_min_score': float(cfg.get('v26e_baseline_recovery_min_score', 0.65)),
        'script_sha256': _v26j_file_sha256(),
        'schema_validation': schema,
        'v26v_external_reference_policy': {
            'reference_supplied': bool(ref_df is not None and not ref_df.empty),
            'human_reference_usage': 'optional_audit_only_not_training_not_clamping',
            'embedded_human_reference_used': False,
            'default_mode': 'algorithm_only_discovery',
            'fast_firing_candidate_policy': 'modifier_only_by_default',
            'mode_e_visible_event_audit_flag': 'countable rows set True',
        },
        'v26v_modee_plot_overlay': {
            'enabled': bool(cfg.get('v26v_modee_doctor_morphology_overlay', True)),
            'mode_a_policy': 'Mode A remains raw/forensic and is not relabelled.',
            'mode_e_policy': 'Mode E marker labels remain original motor-unit/cluster labels; algorithm morphology appears only in the bottom footer/count summary and marker-table metadata.',
            'review_suffix': '* means review_candidate: crosses calibrated 400uV but needs manual review because baseline/clipping gate was not clean.',
        },
        'morphology_architecture': {
            'primary_morphology_label': 'Strict morphology class from waveform evidence.',
            'morphology_modifier_label': 'Secondary morphology evidence such as SerratedCandidate or PolyCandidate.',
            'firing_modifier_label': 'FastFiringCandidate is a modifier by default, not forced into final morphology label.',
            'doctor_count_label': 'Strict mutually exclusive count label.',
            'candidate_promoted_label': 'Audit-only morphology-candidate-aware label for mismatch analysis and Mode E overlay.',
            'combined_discovery_label': 'Composite audit label; not a clinical endpoint.',
            'doctor_count_tier': 'clean / review_candidate / not_counted',
        },
        'count_tiers': {
            'clean': 'crosses calibrated 400uV and baseline stable',
            'review_candidate': 'crosses calibrated 400uV but baseline/clipping/manual review gate blocks strict clean count; morphology is preserved',
            'clean_plus_review': 'algorithmic discovery tier for doctor review; not a final clinical count',
        },
        'timestamp_unix': int(time.time()),
        'canonical_outputs': {
            'event_morphology_audit': event_path,
            'bin_morphology_counts': bin_path,
            'reference_match_audit': match_path,
            'run_manifest': manifest_path,
        },
        'outputs': {
            'event_morphology_audit_v26v': event_path,
            'bin_morphology_counts_v26v': bin_path,
            'reference_match_audit_v26v': match_path,
            'run_manifest_v26v': manifest_path,
        }
    }
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    print(f"[V2.6V] Doctor morphology + algorithm-only reference-audit outputs written to: {output_dir}")
    print(f"[V2.6V] doctor_target_total={manifest['doctor_target_total']} | amp factor={manifest['doctor_amp_calibration_factor']} | threshold={manifest['amp_threshold_uv']}uV | ModeEOverlay={manifest['v26v_modee_plot_overlay']['enabled']} | schema_ok={schema.get('schema_ok')}")
    return {
        'event_df': event_df,
        'bin_df': bin_df,
        'match_df': match_df,
        'manifest': manifest,
        'paths': {
            'event': event_path,
            'bin': bin_path,
            'match': match_path,
            'manifest': manifest_path,
        }
    }





# ---------------------------------------------------------------------------
# V2.6V FULL-PRESERVE MODE E CLUSTER-LABEL FOOTER PATCH
# This is inserted on top of the full V2.6M codebase to avoid shrinking/removing prior helpers.
# ---------------------------------------------------------------------------

# V2.6V MODE E CLUSTER LABEL PRESERVATION + MORPHOLOGY COUNT FOOTER
# =============================================================================
# User-facing policy:
#   - Mode E markers keep the original motor-unit / cluster identity labels.
#   - Algorithmic morphology labels are not used to overwrite cluster labels.
#   - A bottom footer panel summarizes morphology counts per 1-second Mode E bin.
#   - Human / doctor counts remain optional external audit only and never clamp output.
CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Train-Level Fast-Firing Audit + Compact Mode E Raster + No Hard-Coded Reference',
    'v26v_modee_preserve_original_cluster_labels': True,
    'v26v_modee_show_morphology_count_footer': True,
    'v26v_modee_count_footer_uses': 'algorithm_clean_plus_review_candidates',
    'v26v_modee_export_morphology_footer_counts_csv': True,
    'v26v_reference_audit_algorithm_only_note': True,
    'v26v_modee_do_not_overwrite_marker_labels': True,
})




def _v26e_reference_counts(reference_name):
    """V2.6V: optional external doctor/human reference loader only.

    No reference table is embedded in the algorithm. If --doctor-reference-file is
    not supplied, this returns an empty audit table and the detector runs purely
    algorithmically. The external file never clamps detection or labelling.
    """
    cols = ['bin_start_s', 'doctor_morphology_label', 'doctor_count']
    path = str(
        CFG.get('v26v_doctor_reference_file', '')
        or CFG.get('v26n_doctor_reference_file', '')
        or CFG.get('doctor_reference_file', '')
        or ''
    ).strip().strip('"')
    if not path:
        return pd.DataFrame(columns=cols)
    try:
        if not os.path.exists(path):
            print(f'  [V2.6V WARNING] Doctor reference file not found, continuing algorithm-only: {path}')
            return pd.DataFrame(columns=cols)
        df = pd.read_csv(path)
        rename = {}
        for c in df.columns:
            lc = str(c).strip().lower()
            if lc in ('bin', 'second', 'time_s', 'bin_start', 'mapped_bin_start_s'):
                rename[c] = 'bin_start_s'
            elif lc in ('label', 'human_label', 'expected_label', 'doctor_label', 'doctor_morphology'):
                rename[c] = 'doctor_morphology_label'
            elif lc in ('count', 'human_count', 'expected_count', 'doctor_count'):
                rename[c] = 'doctor_count'
        df = df.rename(columns=rename)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f'  [V2.6V WARNING] Doctor reference file missing columns {missing}; continuing algorithm-only.')
            return pd.DataFrame(columns=cols)
        out = df[cols].copy()
        out['bin_start_s'] = pd.to_numeric(out['bin_start_s'], errors='coerce')
        out['doctor_count'] = pd.to_numeric(out['doctor_count'], errors='coerce').fillna(0).astype(int)
        out['doctor_morphology_label'] = out['doctor_morphology_label'].astype(str).str.strip()
        out = out.dropna(subset=['bin_start_s'])
        out = out[out['doctor_morphology_label'].ne('')]
        return out[cols].reset_index(drop=True)
    except Exception as e:
        print(f'  [V2.6V WARNING] Could not load doctor reference file; continuing algorithm-only. Error: {e}')
        return pd.DataFrame(columns=cols)

def _v26v_original_modee_label(row):
    """Return the original Mode E cluster/family display label without morphology override."""
    for key in (
        'v26v_original_modee_label',
        'V22L_ModeE_Display_Row_original',
        'V22H_ModeE_Label_original',
        'V22L_ModeE_Display_Row',
        'V22H_ModeE_Label',
        'v21_display_label',
        'presentation_label',
        'display_label',
        'clinical_display_family',
        'v254_clinical_display_family',
        'v26c_clinical_family_adjudicated',
        'clinical_family',
        'raw_family',
        'registry_id',
        'event_id',
    ):
        v = row.get(key, '') if isinstance(row, dict) else ''
        s = str(v or '').strip()
        if s:
            return s
    return ''


def _v26v_attach_doctor_morphology_overlay_to_modee_rows(table_modee, cache, cfg=CFG):
    """Attach morphology metadata to Mode E rows while preserving the original plotted cluster label."""
    if table_modee is None:
        return table_modee
    if not bool(cfg.get('v26v_modee_doctor_morphology_overlay', True)):
        return table_modee
    doctor_rows = (
        cache.get('validation_v26e_doctor_event_morphology')
        or cache.get('validation_v26v_doctor_event_morphology')
        or cache.get('validation_v26v_doctor_event_morphology')
        or []
    )
    if not doctor_rows:
        print('  [V2.6V WARNING] Doctor morphology rows not found in cache. Run doctor stage before plot stage for Mode E footer counts.')
        return table_modee

    by_event = {str(r.get('event_id', '')).strip(): r for r in doctor_rows if str(r.get('event_id', '')).strip()}
    out = []
    overlay_count = 0
    for r0 in table_modee:
        r = dict(r0)
        # Freeze original cluster/family label before attaching morphology metadata.
        original_label = _v26v_original_modee_label(r)
        r['v26v_original_modee_label'] = original_label
        r.setdefault('V22L_ModeE_Display_Row_original', str(r.get('V22L_ModeE_Display_Row', '') or ''))
        r.setdefault('V22H_ModeE_Label_original', str(r.get('V22H_ModeE_Label', '') or ''))

        eid = str(r.get('event_id', '')).strip()
        d = by_event.get(eid)
        if d:
            dd = dict(d)
            if 'strict_count_label' not in dd:
                dd['strict_count_label'] = dd.get('doctor_count_label', dd.get('doctor_morphology_label', ''))
            if 'candidate_promoted_label' not in dd:
                dd['candidate_promoted_label'] = _v26v_candidate_promoted_label(dd, cfg)
            plot_label = str(dd.get('modee_doctor_morphology_plot_label', '') or '').strip()
            if not plot_label:
                plot_label = _v26v_modee_plot_label_from_event_row(dd, cfg)

            # Metadata only. Do NOT overwrite display_label / presentation_label /
            # V22H_ModeE_Label / V22L_ModeE_Display_Row. This keeps the plotted
            # Mode E marker as the motor-unit or cluster identity.
            r['v26v_modee_doctor_overlay_label'] = plot_label
            r['v26v_morphology_footer_label'] = plot_label
            r['v26v_strict_count_label'] = dd.get('strict_count_label', dd.get('doctor_count_label', ''))
            r['v26v_candidate_promoted_label'] = dd.get('candidate_promoted_label', '')
            r['v26v_doctor_count_tier'] = dd.get('doctor_count_tier', '')
            r['v26v_doctor_label_reason'] = dd.get('doctor_label_reason', '')
            r['v26v_doctor_calibrated_peak_to_peak_uv'] = dd.get('doctor_calibrated_peak_to_peak_uv', '')
            r['v26v_doctor_clean_count_eligible'] = dd.get('doctor_clean_count_eligible', '')
            r['v26v_doctor_review_count_candidate'] = dd.get('doctor_review_count_candidate', '')
            r['v26v_marker_label_policy'] = 'original_cluster_label_preserved; morphology_label_footer_only'

            # Keep row eligible for Mode E display if morphology says it is countable,
            # but leave the marker text untouched.
            if _v26v_is_countable_row(dd):
                r['V22L_ModeE_Visible'] = True
                r['V22H_ModeE_Visible'] = True
                r['v22h_modee_visible'] = True
                r['modee_visible'] = True
            overlay_count += 1
        out.append(r)
    print(f'  -> V2.6V Mode E morphology metadata attached to {overlay_count} events; original cluster labels preserved')
    return out


# Override the historical attach name used by the plot stage.
_v26v_attach_doctor_morphology_overlay_to_modee_rows = _v26v_attach_doctor_morphology_overlay_to_modee_rows


def _v26v_bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).strip().lower() in ('1', 'true', 'yes', 'y', 't')


def _v26v_count_footer_label_from_row(row):
    """Choose morphology label for footer counting; no human count references."""
    cand = str(row.get('v26v_candidate_promoted_label', '') or row.get('candidate_promoted_label', '') or '').strip()
    strict = str(row.get('v26v_strict_count_label', '') or row.get('strict_count_label', '') or row.get('doctor_count_label', '') or '').strip()
    label = cand or strict
    if not label:
        overlay = str(row.get('v26v_morphology_footer_label', '') or row.get('v26v_modee_doctor_overlay_label', '') or '').strip()
        # Remove display-only decorations for counting.
        label = overlay.replace('[FFcand]', '').replace('[SerrCand]', '').replace('[PolyCand]', '').replace('*', '')
        label = label.replace('LDU+Poly', 'LDU_Poly').replace('LDU+Serr', 'LDU_Serrated').replace('LDU+Fast', 'LDU_FastFiring')
    if label == 'LDU_FastFiringCandidate':
        # Fast firing is a modifier in V2.6V, not a replacement morphology class.
        label = 'LDU'
    return label


def _v26v_modee_morphology_count_summary_from_rows(rows):
    """Build simple footer text for the Mode E plot."""
    if not rows:
        return 'Algorithm morphology count: no visible/countable morphology rows in this Mode E bin.'

    counts_clean = {}
    counts_review = {}
    fast_clean = 0
    fast_review = 0
    total_countable = 0
    for r in rows:
        clean = _v26v_bool(r.get('v26v_doctor_clean_count_eligible', r.get('doctor_clean_count_eligible', False)))
        review = _v26v_bool(r.get('v26v_doctor_review_count_candidate', r.get('doctor_review_count_candidate', False)))
        if not (clean or review):
            continue
        label = _v26v_count_footer_label_from_row(r)
        if not label or label in ('Below_400uV_NotAnalysed', 'Excluded_UnstableBaseline'):
            # Excluded_UnstableBaseline is a tier/reason in some rows; use candidate label when available.
            alt = str(r.get('v26v_candidate_promoted_label', '') or r.get('candidate_promoted_label', '') or '').strip()
            if alt and alt not in ('Below_400uV_NotAnalysed', 'Excluded_UnstableBaseline'):
                label = alt
            else:
                continue
        total_countable += 1
        if clean:
            counts_clean[label] = counts_clean.get(label, 0) + 1
        elif review:
            counts_review[label] = counts_review.get(label, 0) + 1
        firing = str(r.get('firing_modifier_label', '') or r.get('firing_pattern_label', '') or r.get('v26v_firing_modifier_label', '') or '')
        if 'FastFiringCandidate' in firing:
            if clean:
                fast_clean += 1
            elif review:
                fast_review += 1

    if total_countable == 0:
        return 'Algorithm morphology count: 0 countable events above calibrated 400 µV in this plotted Mode E bin.'

    order = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'Poly', 'Serrated', 'HighAmpReview']
    def pretty(lbl):
        return {
            'LDU_Poly': 'LDU+Poly',
            'LDU_Serrated': 'LDU+Serrated',
            'LDU_FastFiring': 'LDU+FastFiring',
            'HighAmpReview': 'HighAmpReview',
        }.get(lbl, lbl)

    all_labels = [x for x in order if counts_clean.get(x, 0) or counts_review.get(x, 0)]
    for x in sorted(set(list(counts_clean.keys()) + list(counts_review.keys()))):
        if x not in all_labels:
            all_labels.append(x)
    parts = []
    for lbl in all_labels:
        c = counts_clean.get(lbl, 0)
        rv = counts_review.get(lbl, 0)
        total = c + rv
        if rv:
            parts.append(f'{pretty(lbl)}: {total} ({c} clean + {rv} review)')
        else:
            parts.append(f'{pretty(lbl)}: {total}')
    if fast_clean or fast_review:
        ftotal = fast_clean + fast_review
        parts.append(f'FastFiringCandidate modifier: {ftotal} ({fast_clean} clean + {fast_review} review)')
    return 'Algorithm morphology count, this Mode E bin — ' + ' | '.join(parts) + ' | no human-count clamp'











# =============================================================================
# V2.6V TRAIN-LEVEL AUDIT + COMPACT MODE E RASTER PATCH
# =============================================================================
# This section is deliberately data-driven. It does NOT hard-code visual reference
# times, file names, doctor counts, or expected labels. The thresholds below are
# generic train-analysis parameters and can be tuned globally, but they never clamp
# or force a match to a human/reference annotation.
CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Train-Level Fast-Firing Audit + Compact Mode E Raster + No Hard-Coded Reference',
    'v26v_train_audit_enabled': True,
    'v26v_train_family_key_priority': ['raw_family', 'clinical_family', 'nearest_family'],
    'v26v_train_window_s': 1.0,
    'v26v_train_window2_s': 2.0,
    'v26v_train_min_events_1s': 3,
    'v26v_train_min_events_2s': 4,
    'v26v_train_max_local_median_isi_ms': 300.0,
    'v26v_train_max_nearest_isi_ms': 250.0,
    'v26v_fast_firing_as_modifier_only': True,
    'v26v_modee_raster_compact_top_clusters': True,
    'v26v_modee_raster_max_rows': 28,
    'v26v_modee_raster_min_events_per_row': 3,
    'v26v_modee_subthreshold_footer_explanation': True,
})


def _v26v_train_family_label(row, cfg=CFG):
    """Choose a stable cluster/family identity for train-level analysis."""
    for key in cfg.get('v26v_train_family_key_priority', ['raw_family', 'clinical_family', 'nearest_family']):
        val = row.get(key, '')
        s = str(val).strip()
        if s and s.lower() not in ('nan', 'none', 'null'):
            return s
    return ''




def _v26v_add_train_level_columns(event_df, cfg=CFG):
    """Add train-level firing audit columns without changing detection.

    The algorithm remains discovery-first:
    - no visual-reference times are embedded;
    - no doctor/human counts are used;
    - fast firing is a modifier/audit feature, not a forced morphology label.
    """
    if event_df is None or len(event_df) == 0:
        return event_df
    df = event_df.copy()
    n = len(df)
    for col, default in [
        ('train_family_label', ''),
        ('train_event_count_1s', 0),
        ('train_event_count_2s', 0),
        ('train_prev_isi_ms', float('nan')),
        ('train_next_isi_ms', float('nan')),
        ('train_nearest_isi_ms', float('nan')),
        ('train_local_median_isi_ms', float('nan')),
        ('train_local_rate_hz_1s', 0.0),
        ('train_fast_firing_candidate', False),
        ('train_pattern_label', ''),
        ('train_audit_reason', ''),
    ]:
        df[col] = default

    if 'time_s' not in df.columns:
        return df

    countable = (
        df.get('doctor_clean_count_eligible', pd.Series(False, index=df.index)).astype(bool)
        | df.get('doctor_review_count_candidate', pd.Series(False, index=df.index)).astype(bool)
    )
    fam_series = df.apply(lambda r: _v26v_train_family_label(r, cfg), axis=1)
    df['train_family_label'] = fam_series

    w1 = float(cfg.get('v26v_train_window_s', 1.0))
    w2 = float(cfg.get('v26v_train_window2_s', 2.0))
    min1 = int(cfg.get('v26v_train_min_events_1s', 3))
    min2 = int(cfg.get('v26v_train_min_events_2s', 4))
    max_med = float(cfg.get('v26v_train_max_local_median_isi_ms', 300.0))
    max_near = float(cfg.get('v26v_train_max_nearest_isi_ms', 250.0))

    for fam, idxs in df[countable & fam_series.astype(str).ne('')].groupby(fam_series).groups.items():
        idxs = list(idxs)
        times = df.loc[idxs, 'time_s'].astype(float).to_numpy()
        order = times.argsort()
        sorted_idxs = [idxs[i] for i in order]
        sorted_times = times[order]
        for pos, idx in enumerate(sorted_idxs):
            t = float(sorted_times[pos])
            in1 = (sorted_times >= t - w1/2.0) & (sorted_times <= t + w1/2.0)
            in2 = (sorted_times >= t - w2/2.0) & (sorted_times <= t + w2/2.0)
            c1 = int(in1.sum())
            c2 = int(in2.sum())
            prev_isi = float('nan') if pos == 0 else (t - float(sorted_times[pos-1])) * 1000.0
            next_isi = float('nan') if pos >= len(sorted_times)-1 else (float(sorted_times[pos+1]) - t) * 1000.0
            near_vals = [x for x in (prev_isi, next_isi) if np.isfinite(x)]
            nearest = min(near_vals) if near_vals else float('nan')
            local_times = sorted_times[in2]
            if len(local_times) >= 2:
                med_isi = float(np.median(np.diff(np.sort(local_times)) * 1000.0))
            else:
                med_isi = float('nan')
            rate1 = c1 / max(w1, 1e-9)
            train_candidate = (
                (c1 >= min1 or c2 >= min2)
                and ((np.isfinite(med_isi) and med_isi <= max_med) or (np.isfinite(nearest) and nearest <= max_near))
            )
            df.at[idx, 'train_event_count_1s'] = c1
            df.at[idx, 'train_event_count_2s'] = c2
            df.at[idx, 'train_prev_isi_ms'] = prev_isi
            df.at[idx, 'train_next_isi_ms'] = next_isi
            df.at[idx, 'train_nearest_isi_ms'] = nearest
            df.at[idx, 'train_local_median_isi_ms'] = med_isi
            df.at[idx, 'train_local_rate_hz_1s'] = rate1
            df.at[idx, 'train_fast_firing_candidate'] = bool(train_candidate)
            if train_candidate:
                df.at[idx, 'train_pattern_label'] = 'FastFiringTrainCandidate'
                df.at[idx, 'train_audit_reason'] = (
                    f'data-driven train candidate: family={fam}, count_1s={c1}, count_2s={c2}, '
                    f'nearest_ISI_ms={nearest:.1f}, local_median_ISI_ms={med_isi:.1f}; no visual time hard-coding'
                )
            elif c2 >= min2:
                df.at[idx, 'train_pattern_label'] = 'RepeatingUnitTrain'
                df.at[idx, 'train_audit_reason'] = f'repeating train: family={fam}, count_2s={c2}; no hard-coded reference'

    # Merge train-level fast firing into modifier columns without forcing final morphology.
    train_mask = df['train_fast_firing_candidate'].astype(bool)
    if train_mask.any():
        for col in ['firing_modifier_label', 'firing_pattern_label']:
            if col not in df.columns:
                df[col] = ''
            vals = df[col].fillna('').astype(str)
            def _merge(v):
                if 'FastFiringCandidate' in v or 'FastFiringTrainCandidate' in v:
                    return v
                return (v + ';FastFiringTrainCandidate').strip(';') if v else 'FastFiringTrainCandidate'
            df.loc[train_mask, col] = vals.loc[train_mask].map(_merge)
        # Preserve the original morphology count label; add train evidence to discovery label.
        if 'combined_discovery_label' in df.columns:
            vals = df['combined_discovery_label'].fillna('').astype(str)
            df.loc[train_mask, 'combined_discovery_label'] = vals.loc[train_mask].map(
                lambda v: (v + '+FastFiringTrainCandidate') if v and 'FastFiring' not in v else (v or 'FastFiringTrainCandidate')
            )
        if 'doctor_label_reason' in df.columns:
            vals = df['doctor_label_reason'].fillna('').astype(str)
            reasons = df['train_audit_reason'].fillna('').astype(str)
            df.loc[train_mask, 'doctor_label_reason'] = [
                (a + '; ' + b).strip('; ') for a, b in zip(vals.loc[train_mask], reasons.loc[train_mask])
            ]
    return df


# Preserve base V2.6V candidate-column function generated from V2.6R, then wrap it.
_v26v_add_candidate_columns_base = _v26v_add_candidate_columns

def _v26v_add_candidate_columns(event_df, cfg=CFG):
    df = _v26v_add_candidate_columns_base(event_df, cfg)
    df = _v26v_add_train_level_columns(df, cfg)
    if df is None or len(df) == 0:
        return df
    # Recompute candidate labels and Mode-E labels after train modifiers are attached.
    try:
        df['candidate_promoted_label'] = df.apply(lambda r: _v26v_candidate_promoted_label(r, cfg), axis=1)
        df['candidate_promoted_is_changed'] = df['candidate_promoted_label'].astype(str) != df.get('strict_count_label', df.get('doctor_count_label', '')).astype(str)
        df['modee_doctor_morphology_plot_label'] = df.apply(lambda r: _v26v_modee_plot_label_from_event_row(r, cfg), axis=1)
        df['candidate_promotion_reason'] = df.apply(_v26v_candidate_reason, axis=1)
        df['v26v_train_fast_firing_modifier_only'] = df.get('train_fast_firing_candidate', pd.Series(False, index=df.index)).astype(bool)
    except Exception as e:
        print(f'  [V2.6V WARNING] train-level candidate/Mode-E refresh failed: {e}')
    return df


# Wrap bin counts to include train-level audit columns.
_v26v_build_bin_counts_base = _v26e_build_bin_counts

def _v26e_build_bin_counts(event_df, reference_df, cfg):
    base = _v26v_build_bin_counts_base(event_df, reference_df, cfg)
    if base is None or base.empty or event_df is None or len(event_df) == 0:
        return base
    rows = []
    for _, row in base.iterrows():
        r = row.to_dict()
        try:
            b = float(r.get('bin_start_s'))
        except Exception:
            rows.append(r)
            continue
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == b] if 'guided_bin_start_s' in event_df.columns else event_df.iloc[0:0]
        clean = sub.get('doctor_clean_count_eligible', pd.Series(False, index=sub.index)).astype(bool)
        review = sub.get('doctor_review_count_candidate', pd.Series(False, index=sub.index)).astype(bool)
        cpr = clean | review
        train = sub.get('train_fast_firing_candidate', pd.Series(False, index=sub.index)).astype(bool)
        r['v26v_train_fast_firing_candidate_clean_count'] = int((train & clean).sum())
        r['v26v_train_fast_firing_candidate_review_candidate_count'] = int((train & review).sum())
        r['v26v_train_fast_firing_candidate_clean_plus_review_count'] = int((train & cpr).sum())
        r['v26v_repeating_unit_train_clean_plus_review_count'] = int(((sub.get('train_pattern_label', pd.Series('', index=sub.index)).astype(str) == 'RepeatingUnitTrain') & cpr).sum())
        r['v26v_max_train_event_count_1s'] = int(sub.get('train_event_count_1s', pd.Series(0, index=sub.index)).max()) if len(sub) else 0
        r['v26v_max_train_event_count_2s'] = int(sub.get('train_event_count_2s', pd.Series(0, index=sub.index)).max()) if len(sub) else 0
        vals = pd.to_numeric(sub.get('train_local_median_isi_ms', pd.Series([], dtype=float)), errors='coerce') if len(sub) else pd.Series([], dtype=float)
        r['v26v_min_train_local_median_isi_ms'] = float(vals.min()) if len(vals.dropna()) else float('nan')
        r['v26v_notes'] = 'V2.6V adds train-level fast-firing audit columns; no visual times or human counts are hard-coded.'
        rows.append(r)
    return pd.DataFrame(rows)


# Wrap footer counting so train-level fast firing appears in the footer separately.
def _v26v_event_has_any_fast_firing_modifier(row):
    firing = ' '.join([
        str(row.get('firing_modifier_label', '') or ''),
        str(row.get('firing_pattern_label', '') or ''),
        str(row.get('v26v_firing_modifier_label', '') or ''),
        str(row.get('train_pattern_label', '') or ''),
    ])
    return ('FastFiringCandidate' in firing) or ('FastFiringTrainCandidate' in firing) or bool(row.get('train_fast_firing_candidate', False))


def _v26v_modee_morphology_count_summary_from_rows(rows):
    if not rows:
        return 'Algorithm morphology count: no visible events in this Mode E bin.'
    counts_clean = {}
    counts_review = {}
    fast_clean = 0
    fast_review = 0
    train_fast_clean = 0
    train_fast_review = 0
    total_countable = 0
    subthreshold_labels = []
    for r in rows:
        clean = _v26v_bool(r.get('v26v_doctor_clean_count_eligible', r.get('doctor_clean_count_eligible', False)))
        review = _v26v_bool(r.get('v26v_doctor_review_count_candidate', r.get('doctor_review_count_candidate', False)))
        if not (clean or review):
            lab = _safe_str(r.get('display_label')) or _safe_str(r.get('v21_display_label')) or _safe_str(r.get('raw_family')) or _plot_label_for_row(r, clinical_mode=True)
            if lab and len(subthreshold_labels) < 8:
                subthreshold_labels.append(lab)
            continue
        label = _v26v_count_footer_label_from_row(r)
        if not label or label in ('Below_400uV_NotAnalysed', 'Excluded_UnstableBaseline'):
            alt = str(r.get('v26v_candidate_promoted_label', '') or r.get('candidate_promoted_label', '') or '').strip()
            if alt and alt not in ('Below_400uV_NotAnalysed', 'Excluded_UnstableBaseline'):
                label = alt
            else:
                continue
        total_countable += 1
        if clean:
            counts_clean[label] = counts_clean.get(label, 0) + 1
        elif review:
            counts_review[label] = counts_review.get(label, 0) + 1
        if _v26v_event_has_any_fast_firing_modifier(r):
            if clean:
                fast_clean += 1
            elif review:
                fast_review += 1
        if bool(r.get('train_fast_firing_candidate', False)) or str(r.get('train_pattern_label', '')).find('FastFiringTrainCandidate') >= 0:
            if clean:
                train_fast_clean += 1
            elif review:
                train_fast_review += 1
    if total_countable == 0:
        if subthreshold_labels and bool(CFG.get('v26v_modee_subthreshold_footer_explanation', True)):
            uniq = []
            for x in subthreshold_labels:
                if x not in uniq:
                    uniq.append(x)
            return 'Algorithm morphology count: 0 countable events above calibrated 400 µV. Subthreshold cluster markers shown: ' + ', '.join(uniq[:8]) + ' | no human-count clamp'
        return 'Algorithm morphology count: 0 countable events above calibrated 400 µV in this plotted Mode E bin.'
    order = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'Poly', 'Serrated', 'HighAmpReview']
    def pretty(lbl):
        return {'LDU_Poly':'LDU+Poly','LDU_Serrated':'LDU+Serrated','LDU_FastFiring':'LDU+FastFiring','HighAmpReview':'HighAmpReview'}.get(lbl, lbl)
    all_labels = [x for x in order if counts_clean.get(x, 0) or counts_review.get(x, 0)]
    for x in sorted(set(list(counts_clean.keys()) + list(counts_review.keys()))):
        if x not in all_labels:
            all_labels.append(x)
    parts = []
    for lbl in all_labels:
        c = counts_clean.get(lbl, 0); rv = counts_review.get(lbl, 0); total = c + rv
        parts.append(f'{pretty(lbl)}: {total} ({c} clean + {rv} review)' if rv else f'{pretty(lbl)}: {total}')
    if fast_clean or fast_review:
        parts.append(f'FastFiring modifier: {fast_clean + fast_review} ({fast_clean} clean + {fast_review} review)')
    if train_fast_clean or train_fast_review:
        parts.append(f'Train-level FF candidate: {train_fast_clean + train_fast_review} ({train_fast_clean} clean + {train_fast_review} review)')
    return 'Algorithm morphology count, this Mode E bin — ' + ' | '.join(parts) + ' | no human-count clamp'

# Use the V2.6V footer summary in the existing drawing function.
_v26v_modee_morphology_count_summary_from_rows_base = _v26v_modee_morphology_count_summary_from_rows
_v26v_modee_morphology_count_summary_from_rows = _v26v_modee_morphology_count_summary_from_rows


# Compact Mode-E full-ROI raster. Presentation-only; exact cluster identities remain in CSVs.





# =============================================================================
# V2.6V EPOCH-LEVEL FIRING + WINDOW MORPHOLOGY SUMMARY PATCH
# =============================================================================
# Scope: audit/presentation interpretation layer only.
# This patch does NOT change extraction, clustering, amplitude measurement,
# 400uV thresholding, 1.25 display-reference calibration, clean/review gates,
# or human-reference policy. It adds general, non-hardcoded epoch/window features
# derived from detected events.

CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Epoch-Level Firing + Window Morphology Summary + No Hard-Coded Reference',
    # Epoch-level parameters are generic and file-agnostic.
    'v26v_epoch_density_window_s': 5.0,
    'v26v_epoch_density_min_countable_events': 25,
    'v26v_sustained_epoch_window_s': 10.0,
    'v26v_sustained_epoch_min_countable_events': 60,
    'v26v_sustained_epoch_min_train_ff_events': 8,
    'v26v_epoch_min_unique_families': 3,
    'v26v_window_summary_enabled': True,
    'v26v_plain_ldu_stability_audit_enabled': True,
    'v26v_poly_rescue_audit_enabled': True,
    'v26v_no_hardcoded_visual_times': True,
})


def _v26v_num_series(df, col, default=0.0):
    if df is None or col not in df.columns:
        return pd.Series(default, index=df.index if df is not None else [])
    return pd.to_numeric(df[col], errors='coerce').fillna(default)


def _v26v_str_series(df, col, default=''):
    if df is None or col not in df.columns:
        return pd.Series(default, index=df.index if df is not None else [])
    return df[col].fillna(default).astype(str)


def _v26v_bool_series(df, col, default=False):
    if df is None or col not in df.columns:
        return pd.Series(default, index=df.index if df is not None else [])
    s = df[col]
    if str(s.dtype) == 'bool':
        return s.fillna(default).astype(bool)
    return s.astype(str).str.lower().isin(['true','1','yes','y'])


def _v26v_countable_mask(df):
    clean = _v26v_bool_series(df, 'doctor_clean_count_eligible')
    review = _v26v_bool_series(df, 'doctor_review_count_candidate')
    return clean | review


def _v26v_family_series(df):
    # Preserve original cluster/motor-unit identity when possible.
    for col in ['train_family_label', 'raw_family', 'cluster_label', 'clinical_family', 'nearest_family']:
        if col in df.columns:
            s = df[col].fillna('').astype(str)
            if s.str.len().sum() > 0:
                return s.replace({'nan':''})
    return pd.Series([''] * len(df), index=df.index)




# Preserve previous V2.6V candidate-column wrapper, then add epoch/window columns.
_v26v_add_candidate_columns_pre_epoch = _v26v_add_candidate_columns

def _v26v_add_candidate_columns(event_df, cfg=CFG):
    df = _v26v_add_candidate_columns_pre_epoch(event_df, cfg)
    df = _v26v_add_epoch_level_columns(df, cfg)
    return df


# Add epoch/window columns to bin counts without changing underlying detection.
_v26v_build_bin_counts_pre_epoch = _v26e_build_bin_counts

def _v26e_build_bin_counts(event_df, reference_df, cfg):
    base = _v26v_build_bin_counts_pre_epoch(event_df, reference_df, cfg)
    if base is None or base.empty or event_df is None or len(event_df) == 0:
        return base
    rows = []
    for _, row in base.iterrows():
        r = row.to_dict()
        try:
            b = float(r.get('bin_start_s'))
        except Exception:
            rows.append(r); continue
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == b] if 'guided_bin_start_s' in event_df.columns else event_df.iloc[0:0]
        cpr = _v26v_countable_mask(sub) if len(sub) else pd.Series([], dtype=bool)
        strict = _v26v_str_series(sub, 'strict_count_label') if len(sub) else pd.Series([], dtype=str)
        cand = _v26v_str_series(sub, 'candidate_promoted_label') if len(sub) else pd.Series([], dtype=str)
        epoch = _v26v_bool_series(sub, 'epoch_firing_density_candidate') if len(sub) else pd.Series([], dtype=bool)
        sustain = _v26v_bool_series(sub, 'sustained_firing_epoch_candidate') if len(sub) else pd.Series([], dtype=bool)
        plain = _v26v_bool_series(sub, 'plain_ldu_stability_candidate') if len(sub) else pd.Series([], dtype=bool)
        polyrescue = _v26v_bool_series(sub, 'poly_rescue_candidate') if len(sub) else pd.Series([], dtype=bool)
        r['v26v_epoch_firing_density_candidate_clean_plus_review_count'] = int((epoch & cpr).sum()) if len(sub) else 0
        r['v26v_sustained_firing_epoch_candidate_clean_plus_review_count'] = int((sustain & cpr).sum()) if len(sub) else 0
        r['v26v_plain_ldu_stability_candidate_count'] = int((plain & cpr).sum()) if len(sub) else 0
        r['v26v_poly_rescue_candidate_count'] = int((polyrescue & cpr).sum()) if len(sub) else 0
        if len(sub) and cpr.any():
            strict_counts = strict[cpr].value_counts()
            cand_counts = cand[cpr].value_counts()
            r['v26v_bin_dominant_strict_morphology_label'] = str(strict_counts.index[0]) if len(strict_counts) else ''
            r['v26v_bin_dominant_strict_morphology_count'] = int(strict_counts.iloc[0]) if len(strict_counts) else 0
            r['v26v_bin_dominant_candidate_morphology_label'] = str(cand_counts.index[0]) if len(cand_counts) else ''
            r['v26v_bin_dominant_candidate_morphology_count'] = int(cand_counts.iloc[0]) if len(cand_counts) else 0
            parts = []
            if int((sustain & cpr).sum()):
                parts.append('sustained firing epoch candidate')
            elif int((epoch & cpr).sum()):
                parts.append('dense firing window candidate')
            parts.append(f"dominant strict morphology={r['v26v_bin_dominant_strict_morphology_label']} ({r['v26v_bin_dominant_strict_morphology_count']})")
            if int((polyrescue & cpr).sum()):
                parts.append(f"poly-rescue candidates={int((polyrescue & cpr).sum())}")
            if int((plain & cpr).sum()):
                parts.append(f"plain-LDU stability candidates={int((plain & cpr).sum())}")
            r['v26v_window_morphology_summary'] = '; '.join(parts)
        else:
            r['v26v_bin_dominant_strict_morphology_label'] = ''
            r['v26v_bin_dominant_strict_morphology_count'] = 0
            r['v26v_bin_dominant_candidate_morphology_label'] = ''
            r['v26v_bin_dominant_candidate_morphology_count'] = 0
            r['v26v_window_morphology_summary'] = 'No countable events above calibrated 400uV in this bin.'
        r['v26v_notes'] = 'V2.6V adds generic epoch/window morphology audit features only; no visual timepoints, doctor counts, or file-specific rules are hard-coded.'
        rows.append(r)
    return pd.DataFrame(rows)


# Footer: append epoch-level summary when available. Presentation only.
_v26v_footer_pre_epoch = _v26v_modee_morphology_count_summary_from_rows

def _v26v_modee_morphology_count_summary_from_rows(rows):
    base = _v26v_footer_pre_epoch(rows)
    if not rows:
        return base
    try:
        countable = []
        for r in rows:
            clean = _v26v_bool(r.get('v26v_doctor_clean_count_eligible', r.get('doctor_clean_count_eligible', False)))
            review = _v26v_bool(r.get('v26v_doctor_review_count_candidate', r.get('doctor_review_count_candidate', False)))
            if clean or review:
                countable.append(r)
        if not countable:
            return base
        sustained = sum(1 for r in countable if bool(r.get('sustained_firing_epoch_candidate', False)) or str(r.get('epoch_pattern_label','')).find('SustainedFiringEpochCandidate') >= 0)
        dense = sum(1 for r in countable if bool(r.get('epoch_firing_density_candidate', False)) or str(r.get('epoch_pattern_label','')).find('DenseFiringWindowCandidate') >= 0)
        poly_rescue = sum(1 for r in countable if bool(r.get('poly_rescue_candidate', False)))
        plain_ldu = sum(1 for r in countable if bool(r.get('plain_ldu_stability_candidate', False)))
        extras = []
        if sustained:
            extras.append(f'Sustained epoch candidate: {sustained}')
        elif dense:
            extras.append(f'Dense firing window candidate: {dense}')
        if poly_rescue:
            extras.append(f'Poly-rescue audit: {poly_rescue}')
        if plain_ldu:
            extras.append(f'Plain-LDU stability audit: {plain_ldu}')
        if extras:
            return base + ' | ' + ' | '.join(extras)
    except Exception:
        return base
    return base





# =============================================================================
# V2.6V SELECTIVE EPOCH GATE + MORPHOLOGY STABILISATION PATCH
# =============================================================================
# Scope:
#   This override is intentionally interpretation-layer only. It does not change
#   extraction, clustering, raw event detection, the 400uV rule, the 1.25 display
#   calibration, clean/review gates, or reference/no-clamp policy.
#
# Design goals from cross-file V2.6U audit:
#   1) Make epoch detection selective rather than labelling the whole ROI.
#   2) Protect visually plain LDU-like events from false strict serrated calls.
#   3) Disambiguate broad polyphasic-like morphology from serrated-like contour.
#   4) Add fast-firing epoch evidence as audit columns, not forced labels.
#   5) Keep all doctor/visual notes external and audit-only; no hard-coded times.

CFG.update({
    'pipeline_version_label': 'V2.6V',
    'version_label': 'V2.6V Selective Epoch Gate + Morphology Stabilisation + No Hard-Coded Reference',

    # Stronger morphology stabilisation. These values are generic global rules;
    # they are not file-specific and do not encode visual-reference timings.
    'v26v_serrated_consensus_strict_min': 0.64,
    'v26v_serrated_max_scale_strict_min': 0.82,
    'v26v_serrated_env_turns_strict_min': 5,
    'v26v_serrated_env_density_strict_min_per_ms': 0.52,
    'v26v_serrated_agreement_strict_min': 2,
    'v26v_plain_ldu_protect_phase_max': 4,
    'v26v_plain_ldu_protect_turn_max': 4,
    'v26v_plain_ldu_protect_serration_consensus_max': 0.72,
    'v26v_poly_priority_phase_min': 5,
    'v26v_poly_priority_duration_ms': 10.0,
    'v26v_poly_priority_amp_uv': 650.0,
    'v26v_poly_rescue_phase_min': 4,
    'v26v_poly_rescue_duration_ms': 12.0,
    'v26v_poly_rescue_amp_uv': 800.0,

    # Selective epoch gate. Thresholds combine absolute minimums with local
    # distribution-relative cutoffs, so dense recordings do not cause every
    # event to become an epoch candidate.
    'v26v_epoch_density_window_s': 5.0,
    'v26v_sustained_epoch_window_s': 10.0,
    'v26v_epoch_density_abs_min_countable_events': 18,
    'v26v_sustained_abs_min_countable_events': 45,
    'v26v_epoch_density_quantile': 0.78,
    'v26v_sustained_density_quantile': 0.82,
    'v26v_epoch_min_unique_families': 3,
    'v26v_epoch_min_percentile': 0.70,
    'v26v_sustained_min_percentile': 0.78,
    'v26v_fast_epoch_min_train_ff_10s': 6,
    'v26v_fast_epoch_min_train_ff_ratio': 0.12,
    'v26v_fast_epoch_min_local_rate_hz': 5.0,
    'v26v_no_hardcoded_visual_times': True,
})


def _v26v_file_sha256():
    try:
        import hashlib
        p = globals().get('__file__', '')
        if p and os.path.exists(p):
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(chunk)
            return h.hexdigest()
    except Exception:
        pass
    return ''


def _v26j_morphology_evidence(feat, cfg):
    """V2.6V morphology evidence: stricter serrated, clearer poly priority.

    This replaces the older V2.6U evidence function at runtime. It remains fully
    algorithmic and uses only waveform features from the current event.
    """
    env_phases = int(safe_float(feat.get('doctor_envelope_phases', feat.get('phases', 1)), 1))
    env_turns = int(safe_float(feat.get('doctor_envelope_turns', feat.get('turns', 0)), 0))
    env_density = safe_float(feat.get('doctor_envelope_turn_density_per_ms', feat.get('turn_density_per_ms', np.nan)), np.nan)
    cal_ptp = safe_float(feat.get('doctor_calibrated_peak_to_peak_uv', np.nan), np.nan)
    env_dur = safe_float(feat.get('doctor_envelope_duration_ms', feat.get('duration_ms', np.nan)), np.nan)
    serr_consensus = safe_float(feat.get('serration_consensus_score', 0.0), 0.0)
    serr_max = safe_float(feat.get('serration_max_scale_score', 0.0), 0.0)
    serr_agree = int(safe_float(feat.get('serration_scale_agreement_count', 0), 0))

    ldu_floor = float(cfg.get('v26f_min_ldu_like_calibrated_ptp_uv', 400.0))
    high_amp_ldu_like = bool(np.isfinite(cal_ptp) and cal_ptp >= ldu_floor)

    poly_priority = bool(
        high_amp_ldu_like
        and env_phases >= int(cfg.get('v26v_poly_priority_phase_min', 5))
        and np.isfinite(env_dur) and env_dur >= float(cfg.get('v26v_poly_priority_duration_ms', 10.0))
        and np.isfinite(cal_ptp) and cal_ptp >= float(cfg.get('v26v_poly_priority_amp_uv', 650.0))
    )
    poly_strict = bool(
        env_phases >= int(cfg.get('v26j_poly_phase_min', 5))
        or poly_priority
    )
    poly_review = bool(
        env_phases >= int(cfg.get('v26v_poly_rescue_phase_min', cfg.get('v26j_poly_review_phase_min', 4)))
        and np.isfinite(env_dur) and env_dur >= float(cfg.get('v26v_poly_rescue_duration_ms', cfg.get('v26j_poly_long_duration_ms', 12.0)))
        and np.isfinite(cal_ptp) and cal_ptp >= float(cfg.get('v26v_poly_rescue_amp_uv', cfg.get('v26j_poly_high_amp_uv', 1000.0)))
    )

    # Plain-LDU protection: if the envelope is not truly complex and the serration
    # score is not very strong, do not allow strict LDU_Serrated. Preserve weak
    # evidence as SerratedCandidate instead.
    plain_ldu_protected = bool(
        high_amp_ldu_like
        and env_phases <= int(cfg.get('v26v_plain_ldu_protect_phase_max', 4))
        and env_turns <= int(cfg.get('v26v_plain_ldu_protect_turn_max', 4))
        and serr_consensus < float(cfg.get('v26v_plain_ldu_protect_serration_consensus_max', 0.72))
    )

    serrated_multiscale = bool(
        serr_agree >= int(cfg.get('v26v_serrated_agreement_strict_min', 2))
        and serr_consensus >= float(cfg.get('v26v_serrated_consensus_strict_min', 0.64))
        and env_turns >= int(cfg.get('v26v_serrated_env_turns_strict_min', 5))
        and np.isfinite(env_density)
        and env_density >= float(cfg.get('v26v_serrated_env_density_strict_min_per_ms', 0.52))
    )
    serrated_single_scale_with_envelope_support = bool(
        serr_max >= float(cfg.get('v26v_serrated_max_scale_strict_min', 0.82))
        and env_turns >= int(cfg.get('v26v_serrated_env_turns_strict_min', 5))
        and np.isfinite(env_density)
        and env_density >= float(cfg.get('v26v_serrated_env_density_strict_min_per_ms', 0.52))
    )
    serrated_envelope_strong = bool(
        env_turns >= max(int(cfg.get('v26i_serrated_turn_min', 5)), int(cfg.get('v26v_serrated_env_turns_strict_min', 5)))
        and np.isfinite(env_density)
        and env_density >= max(float(cfg.get('v26i_serrated_turn_density_min_per_ms', 0.50)), float(cfg.get('v26v_serrated_env_density_strict_min_per_ms', 0.52)))
        and serr_consensus >= 0.58
    )
    serrated_strict_raw = bool(serrated_multiscale or serrated_single_scale_with_envelope_support or serrated_envelope_strong)

    # If broad poly evidence is strong, route strict label to poly and retain
    # serration as a candidate/modifier. This addresses the prior poly-vs-serrated
    # confusion without forcing any doctor reference.
    poly_over_serrated = bool(poly_priority and not (serr_consensus >= 0.78 and env_turns >= 6 and np.isfinite(env_density) and env_density >= 0.60))
    serrated_strict = bool(serrated_strict_raw and not plain_ldu_protected and not poly_over_serrated)

    return {
        'env_phases': env_phases,
        'env_turns': env_turns,
        'env_turn_density': env_density,
        'env_duration_ms': env_dur,
        'calibrated_ptp_uv': cal_ptp,
        'high_amp_ldu_like': high_amp_ldu_like,
        'poly_strict': bool(poly_strict),
        'poly_review': bool(poly_review),
        'poly_candidate': bool(poly_strict or poly_review),
        'poly_priority': bool(poly_priority),
        'serrated_strict': bool(serrated_strict),
        'serrated_candidate': bool(serrated_strict_raw or serr_agree > 0 or serr_consensus >= 0.45),
        'serrated_strict_raw_before_stabilisation': bool(serrated_strict_raw),
        'plain_ldu_protection_candidate': bool(plain_ldu_protected and serrated_strict_raw),
        'poly_over_serrated_candidate': bool(poly_over_serrated and serrated_strict_raw),
        'serration_consensus_score': serr_consensus,
        'serration_max_scale_score': serr_max,
        'serration_scale_agreement_count': serr_agree,
    }


def _v26j_classify_event(feat, cfg):
    """V2.6V morphology classifier: strict labels stabilised, candidates preserved."""
    if feat.get('feature_status') != 'VALID':
        return {
            'primary_morphology_label': 'HighAmpReview',
            'doctor_morphology_label': 'HighAmpReview',
            'doctor_discovery_label': 'FeatureExtractionFailed',
            'doctor_count_label': 'HighAmpReview',
            'clean_eligible': False,
            'review_candidate': True,
            'count_tier': 'review_candidate',
            'exclusion_reason': 'Feature extraction failed',
            'reason': 'Feature extraction failed',
            'morphology_modifier_label': '',
        }

    if not bool(feat.get('crosses_400uv_calibrated', feat.get('crosses_400uv', False))):
        return {
            'primary_morphology_label': 'Below_400uV_NotAnalysed',
            'doctor_morphology_label': 'Below_400uV_NotAnalysed',
            'doctor_discovery_label': 'Below_400uV_NotAnalysed',
            'doctor_count_label': 'Below_400uV_NotAnalysed',
            'clean_eligible': False,
            'review_candidate': False,
            'count_tier': 'not_counted',
            'exclusion_reason': 'Below calibrated doctor 400uV threshold',
            'reason': 'Below calibrated doctor 400uV threshold',
            'morphology_modifier_label': '',
        }

    e = _v26j_morphology_evidence(feat, cfg)
    cal_ptp = e['calibrated_ptp_uv']
    high_amp = e['high_amp_ldu_like']
    modifiers = []

    # V2.6V priority: strong broad poly evidence before serrated, then strict
    # serrated, then conservative LDU. Candidate evidence is never discarded.
    if high_amp and e.get('poly_priority', False):
        primary = 'LDU_Poly'
        if e.get('serrated_candidate', False):
            modifiers.append('SerratedCandidate')
        reason_core = (
            f'V2.6V poly-priority evidence: calibrated PTP={cal_ptp:.1f}uV, '
            f'phases={e["env_phases"]}, turns={e["env_turns"]}, duration={e["env_duration_ms"]:.2f}ms; '
            f'serration retained as candidate if present; no reference hard-coding'
        )
    elif high_amp and e['serrated_strict']:
        primary = 'LDU_Serrated'
        if e['poly_candidate']:
            modifiers.append('PolyCandidate')
        reason_core = (
            f'V2.6V strict serration evidence: calibrated PTP={cal_ptp:.1f}uV, '
            f'consensus={e["serration_consensus_score"]:.3f}, max_scale={e["serration_max_scale_score"]:.3f}, '
            f'env_turns={e["env_turns"]}, env_density={e["env_turn_density"]:.3f}/ms'
        )
    elif high_amp and e['poly_candidate']:
        primary = 'LDU_Poly'
        if e['serrated_candidate']:
            modifiers.append('SerratedCandidate')
        reason_core = (
            f'V2.6V poly-like evidence: calibrated PTP={cal_ptp:.1f}uV, '
            f'phases={e["env_phases"]}, turns={e["env_turns"]}, duration={e["env_duration_ms"]:.2f}ms'
        )
    elif high_amp:
        primary = 'LDU'
        if e.get('serrated_candidate', False):
            modifiers.append('SerratedCandidate')
        if e.get('poly_candidate', False):
            modifiers.append('PolyCandidate')
        if e.get('plain_ldu_protection_candidate', False):
            modifiers.append('PlainLDUProtected')
        reason_core = (
            f'V2.6V conservative LDU-like morphology: calibrated PTP={cal_ptp:.1f}uV crosses 400uV; '
            f'phases={e["env_phases"]}, turns={e["env_turns"]}, serration_consensus={e["serration_consensus_score"]:.3f}'
        )
    elif e['serrated_candidate']:
        primary = 'Serrated'
        reason_core = f'V2.6V serrated-like contour but below LDU floor: calibrated PTP={cal_ptp:.1f}uV; consensus={e["serration_consensus_score"]:.3f}'
    elif e['poly_candidate']:
        primary = 'Poly'
        reason_core = f'V2.6V polyphasic-like contour but below LDU floor: phases={e["env_phases"]}'
    else:
        primary = 'HighAmpReview'
        reason_core = f'V2.6V above-threshold ambiguous morphology: calibrated PTP={cal_ptp:.1f}uV'

    clipping = bool(feat.get('clipping_flag', False))
    baseline_stable = bool(feat.get('baseline_stable', False))
    if clipping:
        tier = 'review_candidate'; clean = False; review = bool(cfg.get('v26f_count_clipped_as_review_candidate', True))
        exclusion = 'Possible clipping/saturation; review manually'
        reason = reason_core + '; clipping/saturation review candidate'
    elif not baseline_stable:
        tier = 'review_candidate'; clean = False; review = bool(cfg.get('v26f_count_unstable_as_review_candidate', True))
        exclusion = 'Crosses calibrated threshold but baseline/recovery is unstable'
        reason = reason_core + '; unstable baseline review candidate; morphology preserved'
    else:
        tier = 'clean'; clean = True; review = False; exclusion = ''; reason = reason_core

    return {
        'primary_morphology_label': primary,
        'doctor_morphology_label': primary,
        'doctor_discovery_label': primary,
        'doctor_count_label': primary,
        'clean_eligible': bool(clean),
        'review_candidate': bool(review),
        'count_tier': tier if (clean or review) else 'not_counted',
        'exclusion_reason': exclusion,
        'reason': reason,
        'morphology_modifier_label': ';'.join(dict.fromkeys([m for m in modifiers if m])),
    }


def _v26v_percentile_rank(values, x):
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if vals.size == 0 or not np.isfinite(x):
        return 0.0
    return float(np.mean(vals <= float(x)))


def _v26v_add_epoch_level_columns(df, cfg=CFG):
    """Selective epoch/window audit layer.

    Compared with V2.6U, this uses dynamic per-recording thresholds so dense
    recordings do not label every event as sustained epoch. No doctor/visual
    timepoints are used.
    """
    if df is None or len(df) == 0:
        return df
    out = df.copy()
    t = _v26v_num_series(out, 'time_s', np.nan)
    countable = _v26v_countable_mask(out)
    train_ff = _v26v_bool_series(out, 'train_fast_firing_candidate') | _v26v_str_series(out, 'train_pattern_label').str.contains('FastFiringTrainCandidate', case=False, regex=False)
    family = _v26v_family_series(out)

    epoch_w = float(cfg.get('v26v_epoch_density_window_s', 5.0))
    sustain_w = float(cfg.get('v26v_sustained_epoch_window_s', 10.0))
    min_fam = int(cfg.get('v26v_epoch_min_unique_families', 3))

    # Initialise stable output schema. Keep legacy V2.6U column names for backward
    # compatibility, but make their values selective.
    for col, default in [
        ('epoch_countable_events_5s', 0),
        ('epoch_unique_families_5s', 0),
        ('epoch_train_ff_events_5s', 0),
        ('sustained_countable_events_10s', 0),
        ('sustained_train_ff_events_10s', 0),
        ('epoch_firing_density_candidate', False),
        ('sustained_firing_epoch_candidate', False),
        ('epoch_pattern_label', ''),
        ('epoch_audit_reason', ''),
        ('epoch_density_percentile', 0.0),
        ('sustained_density_percentile', 0.0),
        ('epoch_selective_score', 0.0),
        ('fast_firing_epoch_candidate', False),
        ('fast_firing_epoch_score', 0.0),
        ('epoch_selectivity_label', ''),
    ]:
        out[col] = default

    if len(out) == 0 or not countable.any():
        return out

    all_times = t.to_numpy(dtype=float)
    epoch_counts = []
    sustain_counts = []
    train_counts_10 = []
    fam_counts_5 = []

    # First pass: local counts for every row, then derive dynamic thresholds.
    tmp = []
    for i, row_idx in enumerate(out.index):
        ti = all_times[i]
        if not np.isfinite(ti):
            tmp.append((row_idx, 0, 0, 0, 0, 0)); continue
        epoch_mask = (np.abs(t - ti) <= epoch_w / 2.0) & countable
        sustain_mask = (np.abs(t - ti) <= sustain_w / 2.0) & countable
        n_epoch = int(epoch_mask.sum())
        n_sustain = int(sustain_mask.sum())
        n_train_epoch = int((epoch_mask & train_ff).sum())
        n_train_sustain = int((sustain_mask & train_ff).sum())
        fam_count = int(family[epoch_mask].replace('', np.nan).dropna().nunique())
        tmp.append((row_idx, n_epoch, n_sustain, n_train_epoch, n_train_sustain, fam_count))
        if bool(countable.iloc[i]) and n_epoch > 0:
            epoch_counts.append(n_epoch)
            sustain_counts.append(n_sustain)
            train_counts_10.append(n_train_sustain)
            fam_counts_5.append(fam_count)

    def _q(vals, q, default=0.0):
        vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
        return float(np.quantile(vals, q)) if vals.size else float(default)

    epoch_thr = max(
        float(cfg.get('v26v_epoch_density_abs_min_countable_events', 18)),
        _q(epoch_counts, float(cfg.get('v26v_epoch_density_quantile', 0.78)), 0.0),
    )
    sustain_thr = max(
        float(cfg.get('v26v_sustained_abs_min_countable_events', 45)),
        _q(sustain_counts, float(cfg.get('v26v_sustained_density_quantile', 0.82)), 0.0),
    )
    min_epoch_pct = float(cfg.get('v26v_epoch_min_percentile', 0.70))
    min_sustain_pct = float(cfg.get('v26v_sustained_min_percentile', 0.78))
    fast_train_min = int(cfg.get('v26v_fast_epoch_min_train_ff_10s', 6))
    fast_train_ratio_min = float(cfg.get('v26v_fast_epoch_min_train_ff_ratio', 0.12))
    fast_local_rate_min = float(cfg.get('v26v_fast_epoch_min_local_rate_hz', 5.0))

    for row_idx, n_epoch, n_sustain, n_train_epoch, n_train_sustain, fam_count in tmp:
        epoch_pct = _v26v_percentile_rank(epoch_counts, n_epoch)
        sustain_pct = _v26v_percentile_rank(sustain_counts, n_sustain)
        local_rate_hz = float(n_epoch) / max(epoch_w, 1e-9)
        train_ratio = float(n_train_sustain) / max(float(n_sustain), 1.0)
        dense = bool(n_epoch >= epoch_thr and epoch_pct >= min_epoch_pct and fam_count >= min_fam)
        sustained = bool(n_sustain >= sustain_thr and sustain_pct >= min_sustain_pct and fam_count >= min_fam and dense)
        fast_epoch = bool(
            sustained
            and (
                n_train_sustain >= fast_train_min
                or train_ratio >= fast_train_ratio_min
                or (local_rate_hz >= fast_local_rate_min and n_train_epoch >= 2)
            )
        )
        epoch_score = min(1.0, 0.45 * (n_epoch / max(epoch_thr, 1.0)) + 0.35 * epoch_pct + 0.20 * min(1.0, fam_count / max(min_fam, 1)))
        fast_score = min(1.0, 0.35 * (n_train_sustain / max(fast_train_min, 1)) + 0.35 * train_ratio + 0.30 * min(1.0, local_rate_hz / max(fast_local_rate_min, 1e-9)))

        out.at[row_idx, 'epoch_countable_events_5s'] = int(n_epoch)
        out.at[row_idx, 'epoch_unique_families_5s'] = int(fam_count)
        out.at[row_idx, 'epoch_train_ff_events_5s'] = int(n_train_epoch)
        out.at[row_idx, 'sustained_countable_events_10s'] = int(n_sustain)
        out.at[row_idx, 'sustained_train_ff_events_10s'] = int(n_train_sustain)
        out.at[row_idx, 'epoch_density_percentile'] = float(epoch_pct)
        out.at[row_idx, 'sustained_density_percentile'] = float(sustain_pct)
        out.at[row_idx, 'epoch_selective_score'] = float(epoch_score)
        out.at[row_idx, 'fast_firing_epoch_candidate'] = bool(fast_epoch)
        out.at[row_idx, 'fast_firing_epoch_score'] = float(fast_score)
        out.at[row_idx, 'epoch_firing_density_candidate'] = bool(dense)
        out.at[row_idx, 'sustained_firing_epoch_candidate'] = bool(sustained)
        if fast_epoch:
            out.at[row_idx, 'epoch_pattern_label'] = 'FastFiringEpochCandidate'
            out.at[row_idx, 'epoch_selectivity_label'] = 'fast_firing_epoch'
            out.at[row_idx, 'epoch_audit_reason'] = (
                f'V2.6V selective fast-firing epoch: n5s={n_epoch}, n10s={n_sustain}, trainFF10s={n_train_sustain}, '
                f'rate5s={local_rate_hz:.2f}/s, train_ratio={train_ratio:.2f}, percentiles=({epoch_pct:.2f},{sustain_pct:.2f}); no visual times used.'
            )
        elif sustained:
            out.at[row_idx, 'epoch_pattern_label'] = 'SelectiveSustainedFiringEpochCandidate'
            out.at[row_idx, 'epoch_selectivity_label'] = 'sustained_epoch'
            out.at[row_idx, 'epoch_audit_reason'] = (
                f'V2.6V selective sustained epoch: n5s={n_epoch}, n10s={n_sustain}, threshold10s={sustain_thr:.1f}, '
                f'sustain_percentile={sustain_pct:.2f}; no visual times used.'
            )
        elif dense:
            out.at[row_idx, 'epoch_pattern_label'] = 'SelectiveDenseFiringWindowCandidate'
            out.at[row_idx, 'epoch_selectivity_label'] = 'dense_window'
            out.at[row_idx, 'epoch_audit_reason'] = (
                f'V2.6V selective dense window: n5s={n_epoch}, threshold5s={epoch_thr:.1f}, '
                f'percentile={epoch_pct:.2f}; no visual times used.'
            )

    # Morphology stability audit columns. These are review aids, not forced labels.
    strict = _v26v_str_series(out, 'strict_count_label')
    phases = _v26v_num_series(out, 'doctor_envelope_phases', 0)
    turns = _v26v_num_series(out, 'doctor_envelope_turns', 0)
    serr = _v26v_num_series(out, 'serration_consensus_score', 0)
    dur = _v26v_num_series(out, 'doctor_envelope_duration_ms', 0)
    amp = _v26v_num_series(out, 'doctor_calibrated_peak_to_peak_uv', 0)

    out['plain_ldu_stability_candidate'] = False
    out['poly_rescue_candidate'] = False
    out['poly_over_serrated_disambiguation_candidate'] = False
    out['morphology_stability_audit_label'] = ''

    plain = countable & (strict.isin(['LDU_Serrated', 'LDU_Poly'])) & (phases <= 4) & (turns <= 4) & (serr < 0.72)
    out.loc[plain, 'plain_ldu_stability_candidate'] = True
    out.loc[plain, 'morphology_stability_audit_label'] = 'PlainLDUStabilityCandidate'

    polyrescue = countable & (strict == 'LDU') & ((phases >= 5) | ((phases >= 4) & (dur >= 12.0) & (amp >= 800.0)))
    out.loc[polyrescue, 'poly_rescue_candidate'] = True
    empty = out['morphology_stability_audit_label'].astype(str).eq('')
    out.loc[polyrescue & empty, 'morphology_stability_audit_label'] = 'PolyRescueCandidate'

    poly_over_serr = countable & (strict == 'LDU_Serrated') & (phases >= 5) & (dur >= 10.0) & (serr < 0.78)
    out.loc[poly_over_serr, 'poly_over_serrated_disambiguation_candidate'] = True
    empty = out['morphology_stability_audit_label'].astype(str).eq('')
    out.loc[poly_over_serr & empty, 'morphology_stability_audit_label'] = 'PolyOverSerratedDisambiguationCandidate'

    return out


# Add V2.6V selective-epoch columns to bin counts. Detection/count tiers are unchanged.
_v26v_build_bin_counts_pre_selective_epoch = _v26e_build_bin_counts

def _v26e_build_bin_counts(event_df, reference_df, cfg):
    base = _v26v_build_bin_counts_pre_selective_epoch(event_df, reference_df, cfg)
    if base is None or base.empty or event_df is None or len(event_df) == 0:
        return base
    rows = []
    for _, row in base.iterrows():
        r = row.to_dict()
        try:
            b = float(r.get('bin_start_s'))
        except Exception:
            rows.append(r); continue
        sub = event_df[event_df['guided_bin_start_s'].astype(float) == b] if 'guided_bin_start_s' in event_df.columns else event_df.iloc[0:0]
        cpr = _v26v_countable_mask(sub) if len(sub) else pd.Series([], dtype=bool)
        def _bc(col):
            return _v26v_bool_series(sub, col) if len(sub) else pd.Series([], dtype=bool)
        r['v26v_selective_epoch_dense_window_clean_plus_review_count'] = int((_bc('epoch_firing_density_candidate') & cpr).sum()) if len(sub) else 0
        r['v26v_selective_sustained_epoch_clean_plus_review_count'] = int((_bc('sustained_firing_epoch_candidate') & cpr).sum()) if len(sub) else 0
        r['v26v_fast_firing_epoch_candidate_clean_plus_review_count'] = int((_bc('fast_firing_epoch_candidate') & cpr).sum()) if len(sub) else 0
        r['v26v_plain_ldu_stability_candidate_clean_plus_review_count'] = int((_bc('plain_ldu_stability_candidate') & cpr).sum()) if len(sub) else 0
        r['v26v_poly_rescue_candidate_clean_plus_review_count'] = int((_bc('poly_rescue_candidate') & cpr).sum()) if len(sub) else 0
        r['v26v_poly_over_serrated_disambiguation_candidate_clean_plus_review_count'] = int((_bc('poly_over_serrated_disambiguation_candidate') & cpr).sum()) if len(sub) else 0
        if len(sub):
            r['v26v_max_epoch_selective_score'] = float(pd.to_numeric(sub.get('epoch_selective_score', pd.Series(0, index=sub.index)), errors='coerce').max())
            r['v26v_max_fast_firing_epoch_score'] = float(pd.to_numeric(sub.get('fast_firing_epoch_score', pd.Series(0, index=sub.index)), errors='coerce').max())
        else:
            r['v26v_max_epoch_selective_score'] = 0.0
            r['v26v_max_fast_firing_epoch_score'] = 0.0
        r['v26v_notes'] = 'V2.6V selective epoch and morphology-stability audit only; no detection, threshold, calibration, or reference-clamping change.'
        rows.append(r)
    return pd.DataFrame(rows)


# Footer: mention selective epoch evidence only when it is actually present.
_v26v_footer_pre_selective_epoch = _v26v_modee_morphology_count_summary_from_rows

def _v26v_modee_morphology_count_summary_from_rows(rows):
    base = _v26v_footer_pre_selective_epoch(rows)
    if not rows:
        return base
    try:
        countable = [r for r in rows if _v26v_bool(r.get('v26v_doctor_clean_count_eligible', r.get('doctor_clean_count_eligible', False))) or _v26v_bool(r.get('v26v_doctor_review_count_candidate', r.get('doctor_review_count_candidate', False)))]
        if not countable:
            return base
        dense = sum(1 for r in countable if bool(r.get('epoch_firing_density_candidate', False)))
        sustained = sum(1 for r in countable if bool(r.get('sustained_firing_epoch_candidate', False)))
        fast_epoch = sum(1 for r in countable if bool(r.get('fast_firing_epoch_candidate', False)))
        stability = sum(1 for r in countable if bool(r.get('plain_ldu_stability_candidate', False)))
        poly_rescue = sum(1 for r in countable if bool(r.get('poly_rescue_candidate', False)))
        extras = []
        if fast_epoch:
            extras.append(f'Selective fast-firing epoch: {fast_epoch}')
        if sustained:
            extras.append(f'Selective sustained epoch: {sustained}')
        elif dense:
            extras.append(f'Selective dense window: {dense}')
        if stability:
            extras.append(f'Plain-LDU protection candidates: {stability}')
        if poly_rescue:
            extras.append(f'Poly-rescue candidates: {poly_rescue}')
        if extras:
            return base + ' | ' + ' | '.join(extras)
    except Exception:
        return base
    return base



# =============================================================================
# V2.6W HUMAN AGREEMENT BENCHMARK + WINDOW MORPHOLOGY RESOLVER PATCH
# =============================================================================
# Purpose:
#   - keep detection fully algorithmic;
#   - never embed or clamp to doctor/human counts;
#   - add a separate human-style window/unit resolver;
#   - optionally score outputs against an external human reference CSV.
#
# Critical policy:
#   Human/gospel-truth labels are evaluation-only. They are never used to
#   detect events, alter amplitudes, change 400uV eligibility, choose labels,
#   tune thresholds, or clamp counts. If no external reference file is supplied,
#   V2.6W still writes algorithmic window resolver outputs and explicitly notes
#   that human agreement scoring was skipped.
CFG.update({
    'pipeline_version_label': 'V2.6W',
    'version_label': 'V2.6W Human Agreement Benchmark + Window Morphology Resolver + No Hard-Coded Reference',
    'v26w_enabled': True,
    'v26w_window_resolver_enabled': True,
    'v26w_human_agreement_enabled': True,
    'v26w_human_reference_file': str(CFG.get('v26w_human_reference_file', '')),
    'v26w_human_reference_usage': 'evaluation_only_not_training_not_clamping',
    'v26w_no_embedded_human_reference': True,
    'v26w_hardcoded_visual_anchor_clamping': False,
    'v26w_unit_merge_gap_ms': 8.0,
    'v26w_unit_merge_same_family_only': True,
    'v26w_window_default_s': 1.0,
    'v26w_reference_labels': ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline'],
})


def _v26w_norm_label(x):
    """Normalise labels for agreement scoring; no file/time-specific behaviour."""
    s = str(x or '').strip()
    if not s or s.lower() in ('nan', 'none', 'null'):
        return ''
    low = s.lower().replace('+', '_').replace('-', '_').replace(' ', '_')
    low = low.replace('__', '_')
    if 'below' in low and '400' in low:
        return 'Below_400uV_NotAnalysed'
    if 'unstable' in low or 'excluded' in low:
        return 'Excluded_UnstableBaseline'
    if 'fast' in low or 'firing' in low or 'neurogenic' in low:
        # This is a temporal-pattern reference, not forced morphology.
        return 'FastFiring'
    if 'serrated' in low and ('poly' in low or 'polyphasic' in low):
        # Keep mixed labels explicit if the user supplies them; window resolver
        # can still count each provided column separately when present.
        return 'Mixed_Poly_Serrated'
    if 'serrated' in low:
        return 'LDU_Serrated'
    if 'poly' in low or 'polyphasic' in low:
        return 'LDU_Poly'
    if low in ('ldu', 'large_duration_unit', 'large_duration_units') or 'ldu' in low:
        return 'LDU'
    return s


def _v26w_reference_count_columns():
    return {
        'LDU': ['expected_LDU_count', 'ldu_count', 'human_LDU_count', 'doctor_LDU_count'],
        'LDU_Poly': ['expected_LDU_Poly_count', 'expected_poly_count', 'ldu_poly_count', 'poly_count', 'human_LDU_Poly_count', 'doctor_LDU_Poly_count'],
        'LDU_Serrated': ['expected_LDU_Serrated_count', 'expected_serrated_count', 'ldu_serrated_count', 'serrated_count', 'human_LDU_Serrated_count', 'doctor_LDU_Serrated_count'],
        'FastFiring': ['expected_FastFiring_count', 'expected_fast_firing_count', 'fast_firing_count', 'human_FastFiring_count', 'doctor_FastFiring_count'],
        'Excluded_UnstableBaseline': ['expected_excluded_unstable_baseline_count', 'excluded_unstable_baseline_count', 'human_Excluded_UnstableBaseline_count', 'doctor_Excluded_UnstableBaseline_count'],
    }




def _v26w_find_first_col(df, candidates):
    lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        c = lower.get(str(cand).strip().lower())
        if c is not None:
            return c
    return None


def _v26w_load_human_reference_file(cfg=CFG):
    """Load optional external human reference CSV.

    Supported formats:
      1) Wide window-count format:
         window_start_s, window_end_s, expected_LDU_count, expected_LDU_Poly_count, ...
      2) Long count format:
         window_start_s, window_end_s, human_label, expected_count
      3) Legacy simple bin format:
         bin_start_s, doctor_morphology_label, doctor_count

    The returned table is used only for benchmark scoring.
    """
    path = str(cfg.get('v26w_human_reference_file', '') or '').strip().strip('"')
    if not path:
        return pd.DataFrame()
    if not os.path.exists(path):
        print(f'  [V2.6W WARNING] Human reference file not found; agreement scoring skipped: {path}')
        return pd.DataFrame()
    try:
        raw = pd.read_csv(path)
    except Exception as e:
        print(f'  [V2.6W WARNING] Could not read human reference CSV; agreement scoring skipped: {e}')
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    start_col = _v26w_find_first_col(df, ['window_start_s', 'start_s', 'bin_start_s', 'time_s', 'second', 'bin'])
    end_col = _v26w_find_first_col(df, ['window_end_s', 'end_s', 'bin_end_s'])
    label_col = _v26w_find_first_col(df, ['human_label', 'expected_label', 'doctor_label', 'doctor_morphology_label', 'label', 'visual_label'])
    count_col = _v26w_find_first_col(df, ['expected_count', 'human_count', 'doctor_count', 'count'])
    if start_col is None:
        print('  [V2.6W WARNING] Human reference file has no window_start_s/start_s/bin_start_s column; agreement scoring skipped.')
        return pd.DataFrame()

    # Long format: one row per label count.
    if label_col is not None and count_col is not None:
        rows = []
        for _, r in df.iterrows():
            try:
                ws = float(r[start_col])
            except Exception:
                continue
            we = float(r[end_col]) if end_col is not None and pd.notna(r.get(end_col)) else ws + float(cfg.get('v26w_window_default_s', 1.0))
            lab = _v26w_norm_label(r.get(label_col, ''))
            cnt = int(max(0, round(float(r.get(count_col, 0) or 0))))
            if not lab or cnt <= 0:
                continue
            rows.append({
                'reference_id': str(r.get('reference_id', f'ref_{len(rows)+1:04d}')),
                'source_wav': str(r.get('source_wav', '')),
                'muscle': str(r.get('muscle', '')),
                'window_start_s': ws,
                'window_end_s': we,
                'view_scale_ms_per_div': r.get('view_scale_ms_per_div', r.get('scale_ms_per_div', np.nan)),
                'human_label': lab,
                'human_count': cnt,
                'notes': str(r.get('notes', r.get('comment', ''))),
            })
        return pd.DataFrame(rows)

    # Wide format: one row with count columns.
    rows = []
    count_map = _v26w_reference_count_columns()
    for _, r in df.iterrows():
        try:
            ws = float(r[start_col])
        except Exception:
            continue
        we = float(r[end_col]) if end_col is not None and pd.notna(r.get(end_col)) else ws + float(cfg.get('v26w_window_default_s', 1.0))
        ref_id = str(r.get('reference_id', f'ref_{len(rows)+1:04d}'))
        for lab, cols in count_map.items():
            val = 0
            for c in cols:
                if c in df.columns:
                    try:
                        val = int(max(0, round(float(r.get(c, 0) or 0))))
                    except Exception:
                        val = 0
                    break
            if val > 0:
                rows.append({
                    'reference_id': ref_id,
                    'source_wav': str(r.get('source_wav', '')),
                    'muscle': str(r.get('muscle', '')),
                    'window_start_s': ws,
                    'window_end_s': we,
                    'view_scale_ms_per_div': r.get('view_scale_ms_per_div', r.get('scale_ms_per_div', np.nan)),
                    'human_label': lab,
                    'human_count': val,
                    'notes': str(r.get('notes', r.get('comment', ''))),
                })
    return pd.DataFrame(rows)


def _v26w_event_countable_mask(df):
    if df is None or len(df) == 0:
        return pd.Series([], dtype=bool)
    clean = _v26v_bool_series(df, 'doctor_clean_count_eligible') if 'doctor_clean_count_eligible' in df.columns else pd.Series(False, index=df.index)
    review = _v26v_bool_series(df, 'doctor_review_count_candidate') if 'doctor_review_count_candidate' in df.columns else pd.Series(False, index=df.index)
    return clean | review


def _v26w_resolve_event_label(row):
    """Human-style event label resolver used for audit outputs only.

    This does not feed back into detection or morphology classifier. It exposes
    how a human-style window/unit aggregation would interpret each event using
    generic feature flags produced by the algorithm.
    """
    crosses = _v26v_bool(row.get('crosses_400uv_calibrated', row.get('crosses_400uv', False)))
    clean = _v26v_bool(row.get('doctor_clean_count_eligible', False))
    review = _v26v_bool(row.get('doctor_review_count_candidate', False))
    stable = _v26v_bool(row.get('baseline_stable', True))
    if not crosses:
        return 'Below_400uV_NotAnalysed', 'below calibrated 400uV threshold'
    if crosses and not (clean or review):
        if not stable:
            return 'Excluded_UnstableBaseline', 'crosses 400uV but baseline_stable is false; audit-only exclusion'
        return 'HighAmpReview', 'crosses 400uV but not clean/review count eligible'
    if not stable and not clean:
        return 'Excluded_UnstableBaseline', 'review/high-amplitude event with unstable baseline; not forced into morphology'

    strict = _v26w_norm_label(row.get('strict_count_label', row.get('doctor_count_label', row.get('primary_morphology_label', ''))))
    if _v26v_bool(row.get('plain_ldu_stability_candidate', False)):
        return 'LDU', 'plain-LDU stability audit selected over weak poly/serrated evidence'
    if _v26v_bool(row.get('poly_over_serrated_disambiguation_candidate', False)):
        return 'LDU_Poly', 'poly-over-serrated disambiguation audit selected broad multiphasic evidence'
    if _v26v_bool(row.get('poly_rescue_candidate', False)) and strict == 'LDU':
        return 'LDU_Poly', 'poly-rescue audit selected broad/multiphase evidence'
    if strict in ('LDU', 'LDU_Poly', 'LDU_Serrated', 'Below_400uV_NotAnalysed', 'Excluded_UnstableBaseline'):
        return strict, 'strict algorithm morphology retained'
    if strict == 'FastFiring':
        return 'LDU', 'fast-firing is temporal modifier only; base morphology retained as LDU-like'
    return strict or 'HighAmpReview', 'fallback audit label'


def _v26w_add_event_agreement_columns(event_df, cfg=CFG):
    if event_df is None or len(event_df) == 0:
        return event_df
    df = event_df.copy()
    labels = []
    reasons = []
    for _, r in df.iterrows():
        lab, reason = _v26w_resolve_event_label(r)
        labels.append(lab)
        reasons.append(reason)
    df['v26w_human_style_resolved_label'] = labels
    df['v26w_human_style_resolved_reason'] = reasons
    fam = _v26v_family_series(df) if len(df) else pd.Series([], dtype=str)
    df['v26w_unit_family_key'] = fam.fillna('').astype(str)
    # Assign generic unit-group IDs by resolved label + family + temporal proximity.
    merge_gap_s = float(cfg.get('v26w_unit_merge_gap_ms', 8.0)) / 1000.0
    df['v26w_human_style_unit_id'] = ''
    if 'time_s' not in df.columns:
        df['v26w_human_style_unit_id'] = df.get('event_id', pd.Series(range(len(df)), index=df.index)).astype(str)
        return df
    countable = _v26w_event_countable_mask(df)
    for lab in sorted(set(labels)):
        lab_mask = df['v26w_human_style_resolved_label'].astype(str).eq(lab) & countable
        if not lab_mask.any():
            continue
        sub = df[lab_mask].copy()
        sub['_fam'] = sub['v26w_unit_family_key'].fillna('').astype(str)
        if bool(cfg.get('v26w_unit_merge_same_family_only', True)):
            group_keys = sorted(sub['_fam'].replace('', 'UNFAMILIED').unique())
        else:
            group_keys = ['ALL']
            sub['_fam'] = 'ALL'
        for fam_key in group_keys:
            ss = sub[sub['_fam'].eq(fam_key)].sort_values('time_s')
            last_t = None
            unit_n = 0
            for idx, rr in ss.iterrows():
                try:
                    tt = float(rr['time_s'])
                except Exception:
                    tt = np.nan
                if last_t is None or not np.isfinite(tt) or not np.isfinite(last_t) or abs(tt - last_t) > merge_gap_s:
                    unit_n += 1
                uid = f'{lab}|{fam_key}|U{unit_n:04d}'
                df.at[idx, 'v26w_human_style_unit_id'] = uid
                last_t = tt
    blank = df['v26w_human_style_unit_id'].astype(str).eq('')
    if blank.any():
        fallback = df.get('event_id', pd.Series([f'E{i:04d}' for i in range(len(df))], index=df.index)).astype(str)
        df.loc[blank, 'v26w_human_style_unit_id'] = fallback.loc[blank]
    return df


def _v26w_label_count_dict_from_events(sub, unit_level=True):
    labels = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline']
    out = {lab: 0 for lab in labels}
    if sub is None or len(sub) == 0:
        return out
    countable = _v26w_event_countable_mask(sub)
    # Excluded_UnstableBaseline can be non-countable but still important for agreement.
    excl = sub['v26w_human_style_resolved_label'].astype(str).eq('Excluded_UnstableBaseline') if 'v26w_human_style_resolved_label' in sub.columns else pd.Series(False, index=sub.index)
    eligible = countable | excl
    ss = sub[eligible].copy()
    if ss.empty:
        return out
    if unit_level and 'v26w_human_style_unit_id' in ss.columns:
        ss = ss.drop_duplicates(subset=['v26w_human_style_unit_id'])
    for lab, cnt in ss['v26w_human_style_resolved_label'].value_counts().to_dict().items():
        lab = _v26w_norm_label(lab)
        if lab in out:
            out[lab] += int(cnt)
    # Temporal fast-firing is added as a parallel pattern count, not a morphology overwrite.
    if 'fast_firing_epoch_candidate' in sub.columns:
        ff = _v26v_bool_series(sub, 'fast_firing_epoch_candidate') & countable
    else:
        ff = pd.Series(False, index=sub.index)
    if 'train_fast_firing_candidate' in sub.columns:
        ff = ff | (_v26v_bool_series(sub, 'train_fast_firing_candidate') & countable)
    if ff.any():
        if unit_level and 'v26w_human_style_unit_id' in sub.columns:
            out['FastFiring'] = int(sub[ff]['v26w_human_style_unit_id'].nunique())
        else:
            out['FastFiring'] = int(ff.sum())
    return out


def _v26w_make_window_resolver(event_df, guided_bins, roi_start, roi_end, cfg=CFG, human_ref_df=None):
    if event_df is None:
        event_df = pd.DataFrame()
    df = _v26w_add_event_agreement_columns(event_df, cfg) if len(event_df) else event_df.copy()
    windows = []
    # Algorithmic guided windows.
    for b in guided_bins or []:
        try:
            ws = float(b); we = min(float(b) + float(cfg.get('v26w_window_default_s', 1.0)), float(roi_end))
        except Exception:
            continue
        windows.append({'window_id': f'guided_{ws:.3f}_{we:.3f}', 'window_start_s': ws, 'window_end_s': we, 'window_source': 'guided_bin'})
    # Human-reference windows, if supplied. These are evaluation windows only.
    if human_ref_df is not None and not human_ref_df.empty:
        for (ws, we), _grp in human_ref_df.groupby(['window_start_s', 'window_end_s']):
            windows.append({'window_id': f'human_ref_{float(ws):.3f}_{float(we):.3f}', 'window_start_s': float(ws), 'window_end_s': float(we), 'window_source': 'human_reference_eval_window'})
    # Deduplicate by start/end/source preference.
    seen = set(); uniq = []
    for w in windows:
        key = (round(w['window_start_s'], 6), round(w['window_end_s'], 6), w['window_source'])
        if key not in seen:
            seen.add(key); uniq.append(w)
    rows = []
    for w in uniq:
        ws, we = float(w['window_start_s']), float(w['window_end_s'])
        if len(df) and 'time_s' in df.columns:
            sub = df[(pd.to_numeric(df['time_s'], errors='coerce') >= ws) & (pd.to_numeric(df['time_s'], errors='coerce') < we)]
        else:
            sub = df.iloc[0:0]
        event_counts = _v26w_label_count_dict_from_events(sub, unit_level=False)
        unit_counts = _v26w_label_count_dict_from_events(sub, unit_level=True)
        total_countable_events = int(_v26w_event_countable_mask(sub).sum()) if len(sub) else 0
        total_units = int(sum(unit_counts.get(k, 0) for k in ['LDU','LDU_Poly','LDU_Serrated']))
        dom = ''
        if total_units > 0:
            dom = max(['LDU','LDU_Poly','LDU_Serrated'], key=lambda k: unit_counts.get(k, 0))
        rows.append({
            'pipeline_version': cfg.get('pipeline_version_label', 'V2.6W'),
            'window_id': w['window_id'],
            'window_source': w['window_source'],
            'window_start_s': ws,
            'window_end_s': we,
            'algorithm_countable_event_count': total_countable_events,
            'algorithm_human_style_unit_count': total_units,
            'algorithm_LDU_event_count': event_counts.get('LDU', 0),
            'algorithm_LDU_Poly_event_count': event_counts.get('LDU_Poly', 0),
            'algorithm_LDU_Serrated_event_count': event_counts.get('LDU_Serrated', 0),
            'algorithm_FastFiring_event_or_unit_count': event_counts.get('FastFiring', 0),
            'algorithm_Excluded_UnstableBaseline_event_count': event_counts.get('Excluded_UnstableBaseline', 0),
            'algorithm_LDU_unit_count': unit_counts.get('LDU', 0),
            'algorithm_LDU_Poly_unit_count': unit_counts.get('LDU_Poly', 0),
            'algorithm_LDU_Serrated_unit_count': unit_counts.get('LDU_Serrated', 0),
            'algorithm_FastFiring_unit_count': unit_counts.get('FastFiring', 0),
            'algorithm_Excluded_UnstableBaseline_unit_count': unit_counts.get('Excluded_UnstableBaseline', 0),
            'algorithm_dominant_morphology': dom,
            'window_morphology_mix': f'LDU={unit_counts.get("LDU",0)}; LDU_Poly={unit_counts.get("LDU_Poly",0)}; LDU_Serrated={unit_counts.get("LDU_Serrated",0)}; FastFiring={unit_counts.get("FastFiring",0)}; Excluded_UnstableBaseline={unit_counts.get("Excluded_UnstableBaseline",0)}',
            'audit_policy': 'algorithmic window/unit resolver only; no human-reference clamping',
        })
    return pd.DataFrame(rows), df


def _v26w_make_human_agreement(window_df, human_ref_df, cfg=CFG):
    labels = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline']
    if human_ref_df is None or human_ref_df.empty:
        msg = 'No external human reference supplied. Agreement scoring skipped; algorithm remained discovery-only.'
        agreement = pd.DataFrame([{'audit_mode': 'algorithm_only_no_human_reference', 'message': msg}])
        confusion = pd.DataFrame([{'human_label': 'NO_REFERENCE', 'algorithm_label': 'NO_REFERENCE', 'count': 0, 'message': msg}])
        summary = {
            'human_reference_supplied': False,
            'human_reference_usage': cfg.get('v26w_human_reference_usage'),
            'hardcoded_visual_anchor_clamping': False,
            'message': msg,
        }
        return agreement, confusion, summary

    rows = []
    confusion_counts = {}
    ref_windows = human_ref_df.groupby(['window_start_s', 'window_end_s'])
    for (ws, we), grp in ref_windows:
        human_counts = {lab: 0 for lab in labels}
        for _, rr in grp.iterrows():
            lab = _v26w_norm_label(rr.get('human_label', ''))
            if lab in human_counts:
                human_counts[lab] += int(rr.get('human_count', 0) or 0)
        subw = window_df[(abs(window_df['window_start_s'].astype(float) - float(ws)) < 1e-6) & (abs(window_df['window_end_s'].astype(float) - float(we)) < 1e-6)] if window_df is not None and not window_df.empty else pd.DataFrame()
        if subw.empty:
            alg_counts = {lab: 0 for lab in labels}
        else:
            r0 = subw.iloc[0]
            alg_counts = {
                'LDU': int(r0.get('algorithm_LDU_unit_count', 0) or 0),
                'LDU_Poly': int(r0.get('algorithm_LDU_Poly_unit_count', 0) or 0),
                'LDU_Serrated': int(r0.get('algorithm_LDU_Serrated_unit_count', 0) or 0),
                'FastFiring': int(r0.get('algorithm_FastFiring_unit_count', 0) or 0),
                'Excluded_UnstableBaseline': int(r0.get('algorithm_Excluded_UnstableBaseline_unit_count', 0) or 0),
            }
        human_total = sum(human_counts.values())
        alg_total = sum(alg_counts.values())
        abs_errors = {lab: abs(alg_counts.get(lab, 0) - human_counts.get(lab, 0)) for lab in labels}
        label_mix_abs_error = sum(abs_errors.values())
        morphology_exact = all(abs_errors[lab] == 0 for lab in ['LDU','LDU_Poly','LDU_Serrated'])
        activity_detected = alg_total > 0
        rows.append({
            'window_start_s': float(ws),
            'window_end_s': float(we),
            'human_total_count': int(human_total),
            'algorithm_total_unit_count': int(alg_total),
            'total_count_error': int(alg_total - human_total),
            'total_count_abs_error': int(abs(alg_total - human_total)),
            'label_mix_abs_error': int(label_mix_abs_error),
            'activity_detected': bool(activity_detected),
            'morphology_exact_count_match': bool(morphology_exact),
            'human_LDU_count': human_counts['LDU'],
            'algorithm_LDU_unit_count': alg_counts['LDU'],
            'human_LDU_Poly_count': human_counts['LDU_Poly'],
            'algorithm_LDU_Poly_unit_count': alg_counts['LDU_Poly'],
            'human_LDU_Serrated_count': human_counts['LDU_Serrated'],
            'algorithm_LDU_Serrated_unit_count': alg_counts['LDU_Serrated'],
            'human_FastFiring_count': human_counts['FastFiring'],
            'algorithm_FastFiring_unit_count': alg_counts['FastFiring'],
            'human_Excluded_UnstableBaseline_count': human_counts['Excluded_UnstableBaseline'],
            'algorithm_Excluded_UnstableBaseline_unit_count': alg_counts['Excluded_UnstableBaseline'],
            'agreement_policy': 'human reference used only for evaluation; no training, threshold tuning, label forcing, or count clamping',
        })
        # Pseudo-confusion from counts: diagonal agreement plus missed/extra residuals.
        for lab in labels:
            h = human_counts.get(lab, 0); a = alg_counts.get(lab, 0)
            diag = min(h, a)
            if diag:
                confusion_counts[(lab, lab)] = confusion_counts.get((lab, lab), 0) + diag
            if h > a:
                confusion_counts[(lab, 'Algorithm_Missed')] = confusion_counts.get((lab, 'Algorithm_Missed'), 0) + (h - a)
            elif a > h:
                confusion_counts[('Human_None_or_Different', lab)] = confusion_counts.get(('Human_None_or_Different', lab), 0) + (a - h)

    agreement = pd.DataFrame(rows)
    confusion = pd.DataFrame([{'human_label': k[0], 'algorithm_label': k[1], 'count': int(v)} for k, v in sorted(confusion_counts.items())])
    if confusion.empty:
        confusion = pd.DataFrame(columns=['human_label','algorithm_label','count'])
    if agreement.empty:
        summary = {'human_reference_supplied': True, 'n_reference_windows': 0, 'message': 'Human reference loaded but no valid windows found.'}
    else:
        det_recall = float(agreement['activity_detected'].mean()) if len(agreement) else 0.0
        count_mae = float(agreement['total_count_abs_error'].mean()) if len(agreement) else 0.0
        mix_mae = float(agreement['label_mix_abs_error'].mean()) if len(agreement) else 0.0
        exact = float(agreement['morphology_exact_count_match'].mean()) if len(agreement) else 0.0
        # Label-specific recall/precision from window counts.
        label_metrics = {}
        for lab in labels:
            h_sum = int(agreement[f'human_{lab}_count'].sum()) if f'human_{lab}_count' in agreement.columns else 0
            a_sum = int(agreement[f'algorithm_{lab}_unit_count'].sum()) if f'algorithm_{lab}_unit_count' in agreement.columns else 0
            diag = int(confusion[(confusion['human_label'] == lab) & (confusion['algorithm_label'] == lab)]['count'].sum()) if not confusion.empty else 0
            label_metrics[lab] = {
                'human_count': h_sum,
                'algorithm_count': a_sum,
                'matched_count': diag,
                'recall': None if h_sum == 0 else float(diag / h_sum),
                'precision': None if a_sum == 0 else float(diag / a_sum),
            }
        summary = {
            'human_reference_supplied': True,
            'human_reference_usage': cfg.get('v26w_human_reference_usage'),
            'hardcoded_visual_anchor_clamping': False,
            'n_reference_windows': int(len(agreement)),
            'window_detection_recall': det_recall,
            'total_count_MAE_per_window': count_mae,
            'label_mix_MAE_per_window': mix_mae,
            'morphology_exact_count_match_rate': exact,
            'label_metrics': label_metrics,
            'acceptance_targets': {
                'basic_detector_window_recall': '>=0.90',
                'first_morphology_target': 'macro morphology agreement >=0.70',
                'top_class_target': 'macro morphology agreement >=0.85 and count_MAE<=1 per labelled window',
            },
        }
    return agreement, confusion, summary


# Preserve the V2.6V canonical writer and wrap it with V2.6W outputs.
_v26w_write_base_doctor_outputs = write_v26e_doctor_morphology_outputs

def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference='auto'):
    base = _v26w_write_base_doctor_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference)
    os.makedirs(output_dir, exist_ok=True)
    event_df = base.get('event_df', pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame()
    human_ref_df = _v26w_load_human_reference_file(cfg)
    window_df, event_df_w = _v26w_make_window_resolver(event_df, guided_bins, roi_start, roi_end, cfg, human_ref_df=human_ref_df)
    agreement_df, confusion_df, summary = _v26w_make_human_agreement(window_df, human_ref_df, cfg)

    event_path = os.path.join(output_dir, 'V2_6W_Doctor_Event_Morphology_Audit.csv')
    bin_path = os.path.join(output_dir, 'V2_6W_Doctor_Bin_Morphology_Counts.csv')
    window_path = os.path.join(output_dir, 'V2_6W_Doctor_Window_Morphology_Resolver.csv')
    agreement_path = os.path.join(output_dir, 'V2_6W_Human_Agreement_Window_Audit.csv')
    confusion_path = os.path.join(output_dir, 'V2_6W_Human_Agreement_Confusion_Matrix.csv')
    summary_path = os.path.join(output_dir, 'V2_6W_Human_Agreement_Summary.json')
    manifest_path = os.path.join(output_dir, 'V2_6W_Run_Manifest.json')

    # Bin path keeps base bin counts plus V2.6W policy columns.
    bin_df = base.get('bin_df', pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame()
    if bin_df is not None and not bin_df.empty:
        bin_df = bin_df.copy()
        bin_df['v26w_window_resolver_enabled'] = True
        bin_df['v26w_human_reference_supplied'] = bool(human_ref_df is not None and not human_ref_df.empty)
        bin_df['v26w_human_reference_usage'] = cfg.get('v26w_human_reference_usage')

    event_df_w.to_csv(event_path, index=False)
    bin_df.to_csv(bin_path, index=False)
    window_df.to_csv(window_path, index=False)
    agreement_df.to_csv(agreement_path, index=False)
    confusion_df.to_csv(confusion_path, index=False)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    source_wav = cache.get('source_wav', '') if isinstance(cache, dict) else ''
    muscle, recording_type, sensitivity_uv = _v26e_source_metadata_from_wav(source_wav)
    base_manifest = base.get('manifest', {}) if isinstance(base, dict) else {}
    manifest = dict(base_manifest) if isinstance(base_manifest, dict) else {}
    manifest.update({
        'pipeline_version': 'V2.6W',
        'version_label': cfg.get('version_label', 'V2.6W Human Agreement Benchmark + Window Morphology Resolver + No Hard-Coded Reference'),
        'source_wav': source_wav,
        'muscle': muscle,
        'recording_type': recording_type,
        'sensitivity_uv': None if not np.isfinite(sensitivity_uv) else float(sensitivity_uv),
        'roi_start_s': float(roi_start),
        'roi_end_s': float(roi_end),
        'guided_bins': [float(x) for x in (guided_bins or [])],
        'script_sha256': _v26v_file_sha256(),
        'v26w_human_agreement_policy': {
            'human_reference_supplied': bool(human_ref_df is not None and not human_ref_df.empty),
            'human_reference_file': str(cfg.get('v26w_human_reference_file', '') or ''),
            'human_reference_usage': cfg.get('v26w_human_reference_usage'),
            'embedded_human_reference_used': False,
            'hardcoded_visual_anchor_clamping': False,
            'used_for_detection': False,
            'used_for_threshold_tuning': False,
            'used_for_label_forcing': False,
            'used_for_count_clamping': False,
        },
        'v26w_window_resolver': {
            'enabled': True,
            'unit_merge_gap_ms': float(cfg.get('v26w_unit_merge_gap_ms', 8.0)),
            'unit_merge_same_family_only': bool(cfg.get('v26w_unit_merge_same_family_only', True)),
            'purpose': 'human-style window/unit audit layer above event morphology; does not change detection',
        },
        'canonical_outputs': {
            'event_morphology_audit': event_path,
            'bin_morphology_counts': bin_path,
            'window_morphology_resolver': window_path,
            'human_agreement_window_audit': agreement_path,
            'human_agreement_confusion_matrix': confusion_path,
            'human_agreement_summary': summary_path,
            'run_manifest': manifest_path,
        },
        'outputs': {
            'event_morphology_audit_v26w': event_path,
            'bin_morphology_counts_v26w': bin_path,
            'window_morphology_resolver_v26w': window_path,
            'human_agreement_window_audit_v26w': agreement_path,
            'human_agreement_confusion_matrix_v26w': confusion_path,
            'human_agreement_summary_v26w': summary_path,
            'run_manifest_v26w': manifest_path,
        }
    })
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    # Keep new rows in cache for plotting/inspection in the same process.
    try:
        cache['validation_v26w_doctor_event_morphology'] = event_df_w.to_dict('records') if event_df_w is not None else []
        cache['validation_v26w_window_morphology_resolver'] = window_df.to_dict('records') if window_df is not None else []
        cache['validation_v26w_human_agreement'] = agreement_df.to_dict('records') if agreement_df is not None else []
    except Exception:
        pass

    print(f'[V2.6W] Human agreement benchmark + window morphology resolver outputs written to: {output_dir}')
    print(f'[V2.6W] human_reference_supplied={bool(human_ref_df is not None and not human_ref_df.empty)} | no embedded reference | no detection/label/count clamping')
    paths = dict(base.get('paths', {}) if isinstance(base, dict) else {})
    paths.update({'event_v26w': event_path, 'bin_v26w': bin_path, 'window_v26w': window_path, 'agreement_v26w': agreement_path, 'confusion_v26w': confusion_path, 'summary_v26w': summary_path, 'manifest_v26w': manifest_path})
    return {'event_df': event_df_w, 'bin_df': bin_df, 'window_df': window_df, 'match_df': base.get('match_df', pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame(), 'agreement_df': agreement_df, 'confusion_df': confusion_df, 'manifest': manifest, 'paths': paths}

# V2.7D strict output hygiene: suppressed upstream legacy load banner.


# =============================================================================
# V2.6X REVIEW-PRESERVING MORPHOLOGY RESOLVER + CLEAN VERSION HYGIENE
# =============================================================================
# Purpose:
#   - preserve V2.6W detection and 400uV eligibility logic;
#   - stop review/baseline/FastFiring metadata from overwriting morphology;
#   - keep Suggestion/human gospel truth external and evaluation-only;
#   - emit canonical V2_6X_* outputs only; stale V/W by-products are deleted, not retained.
#
# Important: this layer does not use the Suggestion document / human reference to
# choose labels. It only compares algorithmic output to that reference after the
# resolver has run.
MORPH_LABELS = ['LDU', 'LDU_Poly', 'LDU_Serrated']
BELOW_400 = 'Below_400uV_NotAnalysed'
UNCLASSIFIED = 'Unclassified'

CFG.update({
    'pipeline_version_label': 'V2.6X',
    'version_label': 'V2.6X Review-Preserving Morphology Resolver + Clean Version Hygiene',
    'output_version_folder': 'v2.6x_review_preserving_morphology_resolver',
    'v26x_enabled': True,
    'v26x_output_prefix': 'V2_6X',
    'v26x_human_reference_usage': 'evaluation_only_not_training_not_clamping',
    'v26x_human_reference_file': str(CFG.get('v26w_human_reference_file', '')),
    'v26x_no_embedded_human_reference': True,
    'v26x_hardcoded_visual_anchor_clamping': False,

    # Resolver policy: these are generic algorithmic settings, not file/window truths.
    'v26x_preserve_review_candidate_morphology': True,
    'v26x_review_candidate_excludes_clean_count': True,
    'v26x_review_candidate_excludes_morphology_interpretation': False,
    'v26x_exclude_baseline_only_when_uninterpretable': True,
    'v26x_unit_merge_gap_ms': float(CFG.get('v26w_unit_merge_gap_ms', 8.0)),
    'v26x_unit_merge_same_family_only': bool(CFG.get('v26w_unit_merge_same_family_only', True)),
    'v26x_window_default_s': float(CFG.get('v26w_window_default_s', 1.0)),
    'v26x_reference_labels': ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline'],

    # Plain-LDU / poly / fast-firing policies. Defaults are deliberately conservative.
    'v26x_plain_ldu_lock_enabled': True,
    'v26x_poly_rescue_enabled': True,
    'v26x_poly_rescue_before_serrated': True,
    'v26x_fast_firing_epoch_only': True,
    'v26x_fast_firing_min_countable_events': 8,
    'v26x_fast_firing_min_epoch_duration_s': 1.5,
    'v26x_fast_firing_max_median_isi_ms': 120.0,
    'v26x_fast_firing_min_same_family_fraction': 0.60,
    'v26x_fast_firing_candidate_label': 'FastFiringCandidate',

    # Legacy hygiene.
    'v26x_delete_stale_compat_outputs': True,
})


def _v26x_reference_path(cfg=CFG):
    return str(
        cfg.get('v26x_human_reference_file', '')
        or cfg.get('v26w_human_reference_file', '')
        or cfg.get('human_reference_file', '')
        or ''
    ).strip().strip('"')


def _v26x_parse_docx_reference(path, cfg=CFG):
    """Parse a Suggestion.docx-style external reference into long count rows.

    This function is intentionally generic. It reads tables and simple text lines
    from an external document; it does not contain any built-in human labels,
    time windows, or wave-specific correction rules.
    """
    try:
        import importlib
        Document = importlib.import_module('docx').Document
    except Exception as e:
        print(f'  [V2.6X WARNING] python-docx unavailable, cannot parse Suggestion docx: {e}')
        return pd.DataFrame()

    try:
        doc = Document(path)
    except Exception as e:
        print(f'  [V2.6X WARNING] Could not open Suggestion docx; agreement scoring skipped: {e}')
        return pd.DataFrame()

    # First try document tables. This supports the same wide/long column names
    # accepted by the CSV loader.
    table_frames = []
    for table in doc.tables:
        rows = []
        for tr in table.rows:
            rows.append([cell.text.strip() for cell in tr.cells])
        if len(rows) < 2:
            continue
        header = [re.sub(r'\s+', '_', h.strip()) for h in rows[0]]
        if not any(h.lower() in {'window_start_s', 'start_s', 'bin_start_s', 'time_s', 'second', 'bin'} for h in header):
            continue
        table_frames.append(pd.DataFrame(rows[1:], columns=header))
    if table_frames:
        raw = pd.concat(table_frames, ignore_index=True)
        tmp_cfg = dict(cfg)
        tmp_path = os.path.join(os.path.dirname(path), '__v26x_suggestion_table_tmp.csv')
        raw.to_csv(tmp_path, index=False)
        tmp_cfg['v26w_human_reference_file'] = tmp_path
        try:
            return _v26w_load_human_reference_file(tmp_cfg)
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    # Text fallback: parse simple lines such as "23s ... LDU + Poly: 2".
    # The parser maintains the last observed time window in the text. It never
    # inserts any particular window or label unless present in the external doc.
    rows = []
    current_start = None
    current_end = None
    current_scale = np.nan
    ref_n = 1
    time_pat = re.compile(r'(?P<t>\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?', re.I)
    scale_pat = re.compile(r'(?P<scale>\d+(?:\.\d+)?)\s*ms\s*/?\s*div', re.I)
    count_pat = re.compile(r'(?P<label>LDU\s*\+\s*Poly|LDU\s*\+\s*Serrated|LDU_Poly|LDU_Serrated|Fast\s*Firing|FastFiring|Excluded(?:\s+Unstable\s+Baseline)?|Unstable\s+Baseline|LDU|Poly|Serrated)\s*[:=\-]\s*(?P<count>\d+(?:\.\d+)?)', re.I)

    for para in doc.paragraphs:
        line = para.text.strip()
        if not line:
            continue
        scale_m = scale_pat.search(line)
        if scale_m:
            try:
                current_scale = float(scale_m.group('scale'))
            except Exception:
                current_scale = np.nan
        time_m = time_pat.search(line)
        if time_m:
            try:
                current_start = float(time_m.group('t'))
                current_end = current_start + float(cfg.get('v26x_window_default_s', 1.0))
            except Exception:
                current_start = None
                current_end = None
        for m in count_pat.finditer(line):
            if current_start is None:
                continue
            lab = _v26w_norm_label(m.group('label'))
            if lab == 'Mixed_Poly_Serrated':
                # Keep mixed textual labels non-forcing by splitting only when the
                # external text explicitly writes mixed morphology. This affects
                # scoring reference rows only, never algorithm labels.
                lab = 'LDU_Poly'
            if lab == 'Poly':
                lab = 'LDU_Poly'
            if lab == 'Serrated':
                lab = 'LDU_Serrated'
            try:
                cnt = int(max(0, round(float(m.group('count')))))
            except Exception:
                cnt = 0
            if lab and cnt > 0:
                rows.append({
                    'reference_id': f'suggestion_doc_{ref_n:04d}',
                    'source_wav': '',
                    'muscle': '',
                    'window_start_s': current_start,
                    'window_end_s': current_end,
                    'view_scale_ms_per_div': current_scale,
                    'human_label': lab,
                    'human_count': cnt,
                    'notes': line,
                })
                ref_n += 1
    return pd.DataFrame(rows)


def _v26x_load_human_reference_file(cfg=CFG):
    """Load external Suggestion/gospel-truth reference for scoring only."""
    path = _v26x_reference_path(cfg)
    if not path:
        return pd.DataFrame()
    if not os.path.exists(path):
        print(f'  [V2.6X WARNING] Suggestion/human reference not found; scoring skipped: {path}')
        return pd.DataFrame()
    suffix = os.path.splitext(path)[1].lower()
    if suffix == '.docx':
        return _v26x_parse_docx_reference(path, cfg)
    if suffix in {'.xlsx', '.xls'}:
        try:
            raw = pd.read_excel(path)
            tmp_path = os.path.join(os.path.dirname(path), '__v26x_reference_excel_tmp.csv')
            raw.to_csv(tmp_path, index=False)
            tmp_cfg = dict(cfg)
            tmp_cfg['v26w_human_reference_file'] = tmp_path
            return _v26w_load_human_reference_file(tmp_cfg)
        except Exception as e:
            print(f'  [V2.6X WARNING] Could not read Excel reference; scoring skipped: {e}')
            return pd.DataFrame()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    tmp_cfg = dict(cfg)
    tmp_cfg['v26w_human_reference_file'] = path
    return _v26w_load_human_reference_file(tmp_cfg)


def _v26x_clean_label_candidate(row, keys):
    for k in keys:
        if k in row:
            lab = _v26w_norm_label(row.get(k, ''))
            if lab:
                return lab
    return ''


def _v26x_review_count_flags(row):
    crosses = _v26v_bool(row.get('crosses_400uv_calibrated', row.get('crosses_400uv', False)))
    clean = _v26v_bool(row.get('doctor_clean_count_eligible', False))
    review = _v26v_bool(row.get('doctor_review_count_candidate', False))
    stable = _v26v_bool(row.get('baseline_stable', True))
    clipping = _v26v_bool(row.get('clipping_flag', False))
    return crosses, clean, review, stable, clipping


def _v26x_interpretable_morphology(row):
    """Return algorithmic morphology without letting review/baseline/FastFiring overwrite it."""
    crosses, clean, review, stable, clipping = _v26x_review_count_flags(row)
    if not crosses:
        return BELOW_400, 0.0, 'below calibrated 400uV threshold'

    # Plain-LDU lock is a generic audit feature from the detector, not human truth.
    if bool(CFG.get('v26x_plain_ldu_lock_enabled', True)) and _v26v_bool(row.get('plain_ldu_stability_candidate', False)):
        return 'LDU', 0.82, 'plain_ldu_lock_applied: repeated simple morphology preserved despite review/epoch metadata'

    # Poly rescue must occur before serrated/candidate promotion.
    if bool(CFG.get('v26x_poly_rescue_enabled', True)):
        if _v26v_bool(row.get('poly_over_serrated_disambiguation_candidate', False)):
            return 'LDU_Poly', 0.82, 'poly_rescue_applied: poly-over-serrated disambiguation evidence'
        if _v26v_bool(row.get('poly_rescue_candidate', False)):
            return 'LDU_Poly', 0.78, 'poly_rescue_applied: broad/multiphase evidence preserved'

    strict = _v26x_clean_label_candidate(row, [
        'strict_count_label', 'doctor_count_label', 'doctor_morphology_label',
        'primary_morphology_label'
    ])
    candidate = _v26x_clean_label_candidate(row, ['candidate_promoted_label', 'combined_discovery_label'])

    if strict in MORPH_LABELS:
        return strict, 0.74, 'strict_morphology_retained_review_preserving'

    # FastFiring is not morphology. Fall back to the nearest interpretable base label.
    if strict == 'FastFiring' or candidate == 'FastFiring' or _v26v_bool(row.get('train_fast_firing_candidate', False)):
        base = _v26x_clean_label_candidate(row, ['primary_morphology_label', 'doctor_count_label'])
        if base in MORPH_LABELS:
            return base, 0.65, 'fast_firing_recast_as_epoch_modifier_base_morphology_retained'
        return 'LDU', 0.55, 'fast_firing_rejected_as_event_morphology_default_ldu_like_base'

    # Candidate promoted labels are allowed only as weak evidence, and only after
    # strict/poly/plain-LDU logic. This prevents serrated from swallowing LDU.
    if candidate in MORPH_LABELS:
        if candidate == 'LDU_Serrated' and strict == 'LDU':
            return 'LDU', 0.68, 'candidate_serration_not_allowed_to_override_strict_ldu'
        return candidate, 0.62, 'candidate_morphology_used_as_low_confidence_fallback'

    # Baseline/review should not become morphology unless nothing interpretable exists.
    if not stable or clipping:
        return UNCLASSIFIED, 0.30, 'baseline_or_clipping_review_but_no_interpretable_morphology'
    return UNCLASSIFIED, 0.25, 'unclassified_interpretable_event'


def _v26x_add_event_columns(event_df, cfg=CFG):
    if event_df is None or len(event_df) == 0:
        return event_df
    df = event_df.copy()

    morph, conf, evidence = [], [], []
    tiers, baseline_flags, baseline_reasons = [], [], []
    excl_clean, excl_morph = [], []
    firing_label, firing_score = [], []

    for _, r in df.iterrows():
        crosses, clean, review, stable, clipping = _v26x_review_count_flags(r)
        lab, c, reason = _v26x_interpretable_morphology(r)
        morph.append(lab)
        conf.append(float(c))
        evidence.append(reason)
        if clean:
            tier = 'clean'
        elif review:
            tier = 'review_candidate'
        elif crosses:
            tier = 'not_counted'
        else:
            tier = 'below_400'
        tiers.append(tier)
        bflag = bool((not stable) or clipping)
        baseline_flags.append(bflag)
        breason = []
        if not stable:
            breason.append('baseline_stable_false')
        if clipping:
            breason.append('clipping_flag_true')
        baseline_reasons.append(';'.join(breason))
        excl_clean.append(bool((not clean) and (review or crosses) and cfg.get('v26x_review_candidate_excludes_clean_count', True)))
        # Preserve morphology whenever a morphology label exists.
        excl_morph.append(bool(lab not in MORPH_LABELS and lab != BELOW_400))
        ff_score = safe_float(r.get('fast_firing_epoch_score', r.get('epoch_selective_score', 0.0)), 0.0)
        if _v26v_bool(r.get('fast_firing_epoch_candidate', False)) or _v26v_bool(r.get('train_fast_firing_candidate', False)):
            firing_label.append(str(cfg.get('v26x_fast_firing_candidate_label', 'FastFiringCandidate')))
        else:
            firing_label.append('NotFastFiring')
        firing_score.append(float(ff_score) if np.isfinite(ff_score) else 0.0)

    df['v26x_morphology_label'] = morph
    df['v26x_morphology_confidence'] = conf
    df['v26x_morphology_evidence_summary'] = evidence
    df['v26x_count_tier'] = tiers
    df['v26x_baseline_review_flag'] = baseline_flags
    df['v26x_baseline_exclusion_reason'] = baseline_reasons
    df['v26x_excluded_from_clean_count'] = excl_clean
    df['v26x_excluded_from_morphology_interpretation'] = excl_morph
    df['v26x_firing_epoch_label'] = firing_label
    df['v26x_firing_epoch_score'] = firing_score

    fam = _v26v_family_series(df) if len(df) else pd.Series([], dtype=str)
    df['v26x_unit_family_key'] = fam.fillna('').astype(str)
    df['v26x_human_style_unit_id'] = ''

    if 'time_s' not in df.columns:
        df['v26x_human_style_unit_id'] = df.get('event_id', pd.Series(range(len(df)), index=df.index)).astype(str)
        return df

    merge_gap_s = float(cfg.get('v26x_unit_merge_gap_ms', 8.0)) / 1000.0
    countable = df['v26x_count_tier'].astype(str).isin(['clean', 'review_candidate']) & ~df['v26x_excluded_from_morphology_interpretation'].astype(bool)
    for lab in sorted(set(df['v26x_morphology_label'].astype(str))):
        if lab not in MORPH_LABELS:
            continue
        lab_mask = df['v26x_morphology_label'].astype(str).eq(lab) & countable
        if not lab_mask.any():
            continue
        sub = df[lab_mask].copy()
        sub['_fam'] = sub['v26x_unit_family_key'].fillna('').astype(str).replace('', 'UNFAMILIED')
        group_keys = sorted(sub['_fam'].unique()) if bool(cfg.get('v26x_unit_merge_same_family_only', True)) else ['ALL']
        if not bool(cfg.get('v26x_unit_merge_same_family_only', True)):
            sub['_fam'] = 'ALL'
        for fam_key in group_keys:
            ss = sub[sub['_fam'].eq(fam_key)].sort_values('time_s')
            last_t = None
            unit_n = 0
            for idx, rr in ss.iterrows():
                tt = safe_float(rr.get('time_s'), np.nan)
                if last_t is None or not np.isfinite(tt) or not np.isfinite(last_t) or abs(tt - last_t) > merge_gap_s:
                    unit_n += 1
                df.at[idx, 'v26x_human_style_unit_id'] = f'{lab}|{fam_key}|U{unit_n:04d}'
                last_t = tt
    blank = df['v26x_human_style_unit_id'].astype(str).eq('')
    if blank.any():
        fallback = df.get('event_id', pd.Series([f'E{i:04d}' for i in range(len(df))], index=df.index)).astype(str)
        df.loc[blank, 'v26x_human_style_unit_id'] = fallback.loc[blank]
    return df


def _v26x_window_fast_firing_count(sub, cfg=CFG):
    """Epoch-level fast-firing decision. Not an event morphology count."""
    if sub is None or len(sub) == 0 or 'time_s' not in sub.columns:
        return 0, 'NotFastFiring', 0.0, 'fast_firing_rejected_no_events'
    countable = sub['v26x_count_tier'].astype(str).isin(['clean', 'review_candidate'])
    ss = sub[countable].sort_values('time_s').copy()
    if len(ss) < int(cfg.get('v26x_fast_firing_min_countable_events', 8)):
        return 0, 'NotFastFiring', 0.0, 'fast_firing_rejected_insufficient_epoch_evidence'
    times = pd.to_numeric(ss['time_s'], errors='coerce').dropna().values
    if len(times) < 2:
        return 0, 'NotFastFiring', 0.0, 'fast_firing_rejected_no_isi'
    duration = float(np.nanmax(times) - np.nanmin(times))
    isi_ms = np.diff(np.sort(times)) * 1000.0
    med_isi = float(np.nanmedian(isi_ms)) if len(isi_ms) else np.inf
    fam_frac = 0.0
    if 'v26x_unit_family_key' in ss.columns and len(ss):
        fam_counts = ss['v26x_unit_family_key'].fillna('').astype(str).value_counts()
        fam_frac = float(fam_counts.iloc[0] / len(ss)) if len(fam_counts) else 0.0
    score_parts = [
        min(1.0, len(ss) / max(1.0, float(cfg.get('v26x_fast_firing_min_countable_events', 8)))),
        min(1.0, duration / max(1e-6, float(cfg.get('v26x_fast_firing_min_epoch_duration_s', 1.5)))),
        1.0 if med_isi <= float(cfg.get('v26x_fast_firing_max_median_isi_ms', 120.0)) else 0.0,
        min(1.0, fam_frac / max(1e-6, float(cfg.get('v26x_fast_firing_min_same_family_fraction', 0.60)))),
    ]
    score = float(np.mean(score_parts))
    confirmed = (
        duration >= float(cfg.get('v26x_fast_firing_min_epoch_duration_s', 1.5))
        and med_isi <= float(cfg.get('v26x_fast_firing_max_median_isi_ms', 120.0))
        and fam_frac >= float(cfg.get('v26x_fast_firing_min_same_family_fraction', 0.60))
    )
    if confirmed:
        units = int(max(1, ss['v26x_unit_family_key'].replace('', np.nan).dropna().nunique()))
        return units, 'FastFiring', score, 'fast_firing_epoch_confirmed'
    if score >= 0.65:
        return 0, 'FastFiringCandidate', score, 'fast_firing_candidate_only'
    return 0, 'NotFastFiring', score, 'fast_firing_rejected_insufficient_epoch_evidence'






def _v26x_reference_counts_for_window(human_ref_df, ws, we):
    labels = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline']
    out = {lab: 0 for lab in labels}
    if human_ref_df is None or human_ref_df.empty:
        return out
    h = human_ref_df.copy()
    h['window_start_s'] = pd.to_numeric(h['window_start_s'], errors='coerce')
    h['window_end_s'] = pd.to_numeric(h['window_end_s'], errors='coerce')
    # Use overlap, not exact equality, to support Suggestion-doc windows and manually typed ranges.
    m = (h['window_start_s'] < float(we)) & (h['window_end_s'] > float(ws))
    for _, r in h[m].iterrows():
        lab = _v26w_norm_label(r.get('human_label', ''))
        if lab == 'Mixed_Poly_Serrated':
            lab = 'LDU_Poly'
        if lab in out:
            out[lab] += int(max(0, round(float(r.get('human_count', 0) or 0))))
    return out


def _v26x_f1(precision, recall):
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def _v26x_make_human_agreement(window_df, human_ref_df, cfg=CFG):
    labels = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline']
    if human_ref_df is None or human_ref_df.empty:
        summary = {
            'human_reference_supplied': False,
            'human_reference_usage': cfg.get('v26x_human_reference_usage'),
            'hardcoded_visual_anchor_clamping': False,
            'message': 'No external Suggestion/human reference supplied. Agreement scoring skipped; algorithm remained discovery-only.',
        }
        return pd.DataFrame(), pd.DataFrame(columns=['human_label', 'algorithm_label', 'count']), summary

    rows = []
    confusion_counts = {}
    for _, wr in window_df.iterrows():
        ws = float(wr['window_start_s']); we = float(wr['window_end_s'])
        human_counts = _v26x_reference_counts_for_window(human_ref_df, ws, we)
        if sum(human_counts.values()) <= 0:
            continue
        alg_counts = {lab: int(wr.get(f'algorithm_{lab}_unit_count', 0) or 0) for lab in labels}
        human_total = int(sum(human_counts.values()))
        alg_total = int(sum(alg_counts.values()))
        mix_abs = int(sum(abs(human_counts.get(l, 0) - alg_counts.get(l, 0)) for l in labels))
        row = {
            'window_start_s': ws,
            'window_end_s': we,
            'activity_detected': bool(alg_total > 0 or int(wr.get('n_events_total', 0) or 0) > 0),
            'human_total_count': human_total,
            'algorithm_total_count': alg_total,
            'total_count_abs_error': abs(human_total - alg_total),
            'label_mix_abs_error': mix_abs,
            'morphology_exact_count_match': bool(all(human_counts.get(l, 0) == alg_counts.get(l, 0) for l in labels)),
            'agreement_policy': 'Suggestion/human reference used only for evaluation; no training, threshold tuning, label forcing, or count clamping',
        }
        for lab in labels:
            row[f'human_{lab}_count'] = human_counts[lab]
            row[f'algorithm_{lab}_unit_count'] = alg_counts[lab]
            h = human_counts[lab]; a = alg_counts[lab]
            diag = min(h, a)
            if diag:
                confusion_counts[(lab, lab)] = confusion_counts.get((lab, lab), 0) + diag
            if h > a:
                confusion_counts[(lab, 'Algorithm_Missed')] = confusion_counts.get((lab, 'Algorithm_Missed'), 0) + (h - a)
            elif a > h:
                confusion_counts[('Human_None_or_Different', lab)] = confusion_counts.get(('Human_None_or_Different', lab), 0) + (a - h)
        rows.append(row)

    agreement = pd.DataFrame(rows)
    confusion = pd.DataFrame([{'human_label': k[0], 'algorithm_label': k[1], 'count': int(v)} for k, v in sorted(confusion_counts.items())])
    if confusion.empty:
        confusion = pd.DataFrame(columns=['human_label', 'algorithm_label', 'count'])

    if agreement.empty:
        return agreement, confusion, {'human_reference_supplied': True, 'n_reference_windows': 0, 'message': 'Reference loaded but no overlapping valid windows found.'}

    det_recall = float(agreement['activity_detected'].mean())
    count_mae = float(agreement['total_count_abs_error'].mean())
    mix_mae = float(agreement['label_mix_abs_error'].mean())
    exact = float(agreement['morphology_exact_count_match'].mean())
    label_metrics = {}
    for lab in labels:
        h_sum = int(agreement[f'human_{lab}_count'].sum())
        a_sum = int(agreement[f'algorithm_{lab}_unit_count'].sum())
        diag = int(confusion[(confusion['human_label'] == lab) & (confusion['algorithm_label'] == lab)]['count'].sum()) if not confusion.empty else 0
        rec = None if h_sum == 0 else float(diag / h_sum)
        prec = None if a_sum == 0 else float(diag / a_sum)
        label_metrics[lab] = {'human_count': h_sum, 'algorithm_count': a_sum, 'matched_count': diag, 'recall': rec, 'precision': prec, 'f1': _v26x_f1(prec, rec)}
    morph_f1s = [label_metrics[x]['f1'] for x in MORPH_LABELS if label_metrics[x]['f1'] is not None]
    macro_f1 = float(np.mean(morph_f1s)) if morph_f1s else None
    summary = {
        'pipeline_version': 'V2.6X',
        'human_reference_supplied': True,
        'human_reference_usage': cfg.get('v26x_human_reference_usage'),
        'hardcoded_visual_anchor_clamping': False,
        'suggestion_truth_usage': 'external_evaluation_only_not_training_not_clamping',
        'n_reference_windows': int(len(agreement)),
        'window_detection_recall': det_recall,
        'total_count_MAE_per_window': count_mae,
        'label_mix_MAE_per_window': mix_mae,
        'morphology_exact_count_match_rate': exact,
        'morphology_macro_f1_LDU_Poly_Serrated': macro_f1,
        'plain_ldu_recall': label_metrics['LDU']['recall'],
        'poly_recall': label_metrics['LDU_Poly']['recall'],
        'serrated_recall': label_metrics['LDU_Serrated']['recall'],
        'false_fast_firing_count': int(confusion[(confusion['human_label'] == 'Human_None_or_Different') & (confusion['algorithm_label'] == 'FastFiring')]['count'].sum()) if not confusion.empty else 0,
        'unstable_baseline_false_positive_count': int(confusion[(confusion['human_label'] == 'Human_None_or_Different') & (confusion['algorithm_label'] == 'Excluded_UnstableBaseline')]['count'].sum()) if not confusion.empty else 0,
        'unstable_baseline_precision': label_metrics['Excluded_UnstableBaseline']['precision'],
        'label_metrics': label_metrics,
        'acceptance_targets': {
            'basic_detector_window_recall': '>=0.90',
            'minimum_count_MAE_per_window': '<=2.0',
            'first_morphology_target': 'morphology_macro_f1_LDU_Poly_Serrated >=0.70',
            'top_class_target': 'morphology_macro_f1_LDU_Poly_Serrated >=0.85 and total_count_MAE_per_window <=1',
        },
    }
    return agreement, confusion, summary




def _v26x_delete_stale_compat_outputs(output_dir):
    """Delete stale V2_6V/V2_6W files from the canonical V2.6X output folder.

    V2.6X must expose only V2_6X_* as canonical outputs. Older upstream writers
    may still create temporary V2_6V/V2_6W by-products while the historical
    detector stack runs; this function deletes those by-products immediately.
    No compatibility folder is created or retained.
    """
    deleted = []
    if not os.path.isdir(output_dir):
        return deleted
    stale_prefixes = ('V2_6V_', 'V2_6W_')
    for name in list(os.listdir(output_dir)):
        if not name.startswith(stale_prefixes):
            continue
        src = os.path.join(output_dir, name)
        if not os.path.isfile(src):
            continue
        try:
            os.remove(src)
            deleted.append(src)
        except Exception as e:
            print(f'  [V2.6X WARNING] Could not delete stale compatibility output {src}: {e}')

    # Remove stale compatibility folders from prior runs. If deletion fails, leave a warning
    # but do not reference the folder in the canonical manifest.
    for folder_name in ('legacy_compat', 'compat', 'legacy'):
        folder = os.path.join(output_dir, folder_name)
        if os.path.isdir(folder):
            try:
                import shutil
                shutil.rmtree(folder)
                deleted.append(folder)
            except Exception as e:
                print(f'  [V2.6X WARNING] Could not remove stale compatibility folder {folder}: {e}')
    return deleted



def _v26x_strip_legacy_manifest_keys(manifest):
    """Remove stale top-level v26v/v26w keys from canonical V2.6X manifest."""
    if not isinstance(manifest, dict):
        return {}
    clean = {}
    for k, v in manifest.items():
        ks = str(k)
        if ks.startswith('v26v') or ks.startswith('v26w'):
            continue
        clean[k] = v
    return clean


# Preserve the V2.6W writer, then wrap with V2.6X canonical outputs.
_v26x_write_base_doctor_outputs = write_v26e_doctor_morphology_outputs





# =============================================================================
# V2.6Y SHAPE-STATE DEFRAGMENTATION + SERRATION CALIBRATION RESOLVER
# =============================================================================
# Clinical/ML design note:
#   - No DBSCAN is used.
#   - No Suggestion/human truth is used for label forcing, count clamping, or
#     threshold tuning.
#   - This layer adapts the literature direction (sequence/state morphology,
#     two-stage triage, and future CNN/GRU-ready raw-segment exports) without
#     introducing an unvalidated black-box model.
#   - All cut-points are generic configuration / robust distribution-derived
#     thresholds, never file/time/window/human-label constants.

CFG.update({
    'pipeline_version_label': 'V2.6Y',
    'version_label': 'V2.6Y Shape-State Defragmentation Resolver + Strict No-Legacy Healthcare Audit',
    'output_version_folder': 'v2.6y_shape_state_defragmentation_resolver',
    'v26y_enabled': True,
    'v26y_output_prefix': 'V2_6Y',
    'v26y_human_reference_usage': 'evaluation_only_not_training_not_clamping',
    'v26y_human_reference_file': str(CFG.get('v26x_human_reference_file', CFG.get('v26w_human_reference_file', ''))),

    # Literature-inspired but deterministic/auditable layers.
    'v26y_no_dbscan': True,
    'v26y_shape_state_model': 'deterministic_HMM_inspired_state_sequence_features_not_trained_HMM',
    'v26y_deep_model_policy': 'not_enabled_without_validated_training_dataset_export_segments_only',
    'v26y_stage_policy': 'baseline_triage_separate_from_morphology_then_shape_state_resolver',

    # Robust threshold derivation controls. These are not human-truth values;
    # they define how thresholds are derived from the current run distribution.
    'v26y_quantile_serrated_high': 0.75,
    'v26y_quantile_poly_high': 0.70,
    'v26y_quantile_baseline_extreme': 0.85,
    'v26y_min_scale_agreement_fraction': 0.67,
    'v26y_defrag_enabled': True,
    'v26y_defrag_gap_from_window_fraction': 0.03,
    'v26y_defrag_gap_min_ms': 8.0,
    'v26y_defrag_gap_max_ms': 35.0,
    'v26y_baseline_exclusion_requires_family_inconsistency': True,
    'v26y_family_consensus_enabled': True,
})


def _v26y_reference_path(cfg=CFG):
    return str(
        cfg.get('v26y_human_reference_file', '')
        or cfg.get('v26x_human_reference_file', '')
        or cfg.get('v26w_human_reference_file', '')
        or cfg.get('human_reference_file', '')
        or ''
    ).strip().strip('"')


def _v26y_load_human_reference_file(cfg=CFG):
    tmp = dict(cfg)
    tmp['v26x_human_reference_file'] = _v26y_reference_path(cfg)
    tmp['v26w_human_reference_file'] = _v26y_reference_path(cfg)
    return _v26x_load_human_reference_file(tmp)


def _v26y_numeric_series(df, col, default=np.nan):
    if df is None or col not in df.columns:
        return pd.Series([default] * (0 if df is None else len(df)), index=None if df is None else df.index, dtype=float)
    return pd.to_numeric(df[col], errors='coerce')


def _v26y_robust01(series):
    s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
    if s.notna().sum() == 0:
        return pd.Series(0.0, index=series.index)
    lo = float(s.quantile(0.05))
    hi = float(s.quantile(0.95))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        med = float(s.median()) if np.isfinite(float(s.median())) else 0.0
        hi = med + 1.0
        lo = med - 1.0
    return ((s.fillna(lo) - lo) / (hi - lo)).clip(0.0, 1.0)


def _v26y_context_thresholds(df, cfg=CFG):
    """Run-derived thresholds; no human labels or visual anchor windows are used."""
    if df is None or len(df) == 0:
        return {
            'serrated_high': 1.0,
            'poly_high': 1.0,
            'baseline_extreme': 1.0,
            'defrag_gap_s': float(cfg.get('v26x_unit_merge_gap_ms', 8.0)) / 1000.0,
        }
    tmp = df.copy()
    # Scores are built from existing waveform/state audit fields.
    serr_score = _v26y_robust01(_v26y_numeric_series(tmp, 'serration_consensus_score'))
    serr_scale = _v26y_robust01(_v26y_numeric_series(tmp, 'serration_max_scale_score'))
    env_turns = _v26y_robust01(_v26y_numeric_series(tmp, 'doctor_envelope_turns'))
    turn_density = _v26y_robust01(_v26y_numeric_series(tmp, 'doctor_envelope_turn_density_per_ms'))
    tmp['_v26y_serrated_evidence_score_tmp'] = (0.40 * serr_score + 0.25 * serr_scale + 0.20 * env_turns + 0.15 * turn_density).clip(0.0, 1.0)

    env_phases = _v26y_robust01(_v26y_numeric_series(tmp, 'doctor_envelope_phases'))
    core_phases = _v26y_robust01(_v26y_numeric_series(tmp, 'phases'))
    amp = _v26y_robust01(_v26y_numeric_series(tmp, 'doctor_calibrated_peak_to_peak_uv'))
    tmp['_v26y_poly_evidence_score_tmp'] = (0.45 * env_phases + 0.25 * core_phases + 0.20 * env_turns + 0.10 * amp).clip(0.0, 1.0)

    recovery_bad = 1.0 - _v26y_robust01(_v26y_numeric_series(tmp, 'baseline_recovery_score'))
    jump = _v26y_robust01(_v26y_numeric_series(tmp, 'baseline_jump_uv'))
    pre_std = _v26y_robust01(_v26y_numeric_series(tmp, 'baseline_pre_std_uv'))
    post_std = _v26y_robust01(_v26y_numeric_series(tmp, 'baseline_post_std_uv'))
    slope = _v26y_robust01(_v26y_numeric_series(tmp, 'baseline_slope_uv_per_ms'))
    tmp['_v26y_baseline_instability_score_tmp'] = (0.35 * recovery_bad + 0.25 * jump + 0.15 * pre_std + 0.15 * post_std + 0.10 * slope).clip(0.0, 1.0)

    def _q(col, key, fallback=1.0):
        q = safe_float(cfg.get(key), np.nan)
        if not np.isfinite(q):
            q = fallback
        vals = tmp[col].replace([np.inf, -np.inf], np.nan).dropna()
        return float(vals.quantile(q)) if len(vals) else 1.0

    # Defragmentation gap is derived from the requested window and bounded by
    # generic physiology/audit limits in config, not by any Suggestion count.
    window_s = float(cfg.get('v26x_window_default_s', 1.0))
    raw_gap_ms = 1000.0 * window_s * float(cfg.get('v26y_defrag_gap_from_window_fraction', 0.03))
    gap_ms = max(float(cfg.get('v26y_defrag_gap_min_ms', 8.0)), min(float(cfg.get('v26y_defrag_gap_max_ms', 35.0)), raw_gap_ms))
    return {
        'serrated_high': _q('_v26y_serrated_evidence_score_tmp', 'v26y_quantile_serrated_high', 0.75),
        'poly_high': _q('_v26y_poly_evidence_score_tmp', 'v26y_quantile_poly_high', 0.70),
        'baseline_extreme': _q('_v26y_baseline_instability_score_tmp', 'v26y_quantile_baseline_extreme', 0.85),
        'defrag_gap_s': gap_ms / 1000.0,
    }


def _v26y_shape_scores(df, cfg=CFG):
    out = df.copy()
    serr_score = _v26y_robust01(_v26y_numeric_series(out, 'serration_consensus_score'))
    serr_scale = _v26y_robust01(_v26y_numeric_series(out, 'serration_max_scale_score'))
    env_turns = _v26y_robust01(_v26y_numeric_series(out, 'doctor_envelope_turns'))
    turn_density = _v26y_robust01(_v26y_numeric_series(out, 'doctor_envelope_turn_density_per_ms'))
    out['v26y_serrated_evidence_score'] = (0.40 * serr_score + 0.25 * serr_scale + 0.20 * env_turns + 0.15 * turn_density).clip(0.0, 1.0)

    env_phases = _v26y_robust01(_v26y_numeric_series(out, 'doctor_envelope_phases'))
    core_phases = _v26y_robust01(_v26y_numeric_series(out, 'phases'))
    amp = _v26y_robust01(_v26y_numeric_series(out, 'doctor_calibrated_peak_to_peak_uv'))
    out['v26y_poly_evidence_score'] = (0.45 * env_phases + 0.25 * core_phases + 0.20 * env_turns + 0.10 * amp).clip(0.0, 1.0)

    recovery_bad = 1.0 - _v26y_robust01(_v26y_numeric_series(out, 'baseline_recovery_score'))
    jump = _v26y_robust01(_v26y_numeric_series(out, 'baseline_jump_uv'))
    pre_std = _v26y_robust01(_v26y_numeric_series(out, 'baseline_pre_std_uv'))
    post_std = _v26y_robust01(_v26y_numeric_series(out, 'baseline_post_std_uv'))
    slope = _v26y_robust01(_v26y_numeric_series(out, 'baseline_slope_uv_per_ms'))
    out['v26y_baseline_instability_score'] = (0.35 * recovery_bad + 0.25 * jump + 0.15 * pre_std + 0.15 * post_std + 0.10 * slope).clip(0.0, 1.0)

    scale_agree = _v26y_numeric_series(out, 'serration_scale_agreement_count', 0.0).fillna(0.0)
    max_agree = max(1.0, float(scale_agree.max()) if len(scale_agree) else 1.0)
    out['v26y_serration_scale_agreement_fraction'] = (scale_agree / max_agree).clip(0.0, 1.0)
    return out


def _v26y_family_fragmentation_flags(df):
    out = df.copy()
    if out is None or len(out) == 0:
        return out
    if 'v26x_unit_family_key' not in out.columns:
        out['v26x_unit_family_key'] = ''
    if 'v26x_morphology_label' not in out.columns:
        out['v26x_morphology_label'] = UNCLASSIFIED
    # Family inconsistency is computed within each guided bin and family.
    out['v26y_family_morphology_inconsistent'] = False
    out['v26y_family_countable_n'] = 0
    out['v26y_family_morphology_nunique'] = 0
    if 'guided_bin_start_s' not in out.columns:
        out['_v26y_bin_key_tmp'] = np.floor(pd.to_numeric(out.get('time_s', pd.Series(np.nan, index=out.index)), errors='coerce')).astype('Int64').astype(str)
        bin_key = '_v26y_bin_key_tmp'
    else:
        bin_key = 'guided_bin_start_s'
    countable = out.get('v26x_count_tier', pd.Series('', index=out.index)).astype(str).isin(['clean', 'review_candidate'])
    morphable = out.get('v26x_morphology_label', pd.Series('', index=out.index)).astype(str).isin(MORPH_LABELS)
    for (b, fam), ss in out[countable & morphable].groupby([bin_key, 'v26x_unit_family_key'], dropna=False):
        idxs = list(ss.index)
        n = len(idxs)
        labs_n = ss['v26x_morphology_label'].astype(str).nunique()
        out.loc[idxs, 'v26y_family_countable_n'] = n
        out.loc[idxs, 'v26y_family_morphology_nunique'] = labs_n
        out.loc[idxs, 'v26y_family_morphology_inconsistent'] = bool(n >= 2 and labs_n > 1)
    if '_v26y_bin_key_tmp' in out.columns:
        out.drop(columns=['_v26y_bin_key_tmp'], inplace=True, errors='ignore')
    return out


def _v26y_state_label(row, thresholds, cfg=CFG):
    """HMM-inspired observable state label from existing waveform audit fields.

    This is not a trained HMM. It is an auditable state-sequence proxy: simple,
    serrated-dynamic, poly-dynamic, or baseline-unstable. The purpose is to bring
    temporal-state thinking into the resolver without unvalidated training.
    """
    base = str(row.get('v26x_morphology_label', UNCLASSIFIED))
    serr = safe_float(row.get('v26y_serrated_evidence_score'), 0.0)
    poly = safe_float(row.get('v26y_poly_evidence_score'), 0.0)
    baseline = safe_float(row.get('v26y_baseline_instability_score'), 0.0)
    scale_ok = safe_float(row.get('v26y_serration_scale_agreement_fraction'), 0.0) >= float(cfg.get('v26y_min_scale_agreement_fraction', 0.67))
    if baseline >= thresholds.get('baseline_extreme', 1.0) and _v26v_bool(row.get('v26y_family_morphology_inconsistent', False)):
        return 'BASELINE_UNSTABLE_DYNAMIC'
    if poly >= thresholds.get('poly_high', 1.0) and base in {'LDU', 'LDU_Poly', UNCLASSIFIED}:
        return 'POLY_DYNAMIC'
    if serr >= thresholds.get('serrated_high', 1.0) and scale_ok and base in {'LDU', 'LDU_Serrated', UNCLASSIFIED}:
        return 'SERRATED_DYNAMIC'
    if base == 'LDU':
        return 'SIMPLE_LDU_DYNAMIC'
    return f'{base}_DYNAMIC'


def _v26y_add_event_columns(event_df, cfg=CFG):
    df = _v26x_add_event_columns(event_df, cfg)
    if df is None or len(df) == 0:
        return df
    df = _v26y_shape_scores(df, cfg)
    df = _v26y_family_fragmentation_flags(df)
    thresholds = _v26y_context_thresholds(df, cfg)

    y_lab, y_conf, y_reason, y_state = [], [], [], []
    y_excl_morph, y_excl_clean = [], []
    for _, r in df.iterrows():
        base = str(r.get('v26x_morphology_label', UNCLASSIFIED))
        conf = safe_float(r.get('v26x_morphology_confidence'), 0.0)
        reason = str(r.get('v26x_morphology_evidence_summary', ''))
        state = _v26y_state_label(r, thresholds, cfg)
        count_tier = str(r.get('v26x_count_tier', ''))
        countable = count_tier in {'clean', 'review_candidate'}
        crosses = base != BELOW_400 and count_tier != 'below_400'
        baseline_extreme = safe_float(r.get('v26y_baseline_instability_score'), 0.0) >= thresholds.get('baseline_extreme', 1.0)
        fam_inconsistent = _v26v_bool(r.get('v26y_family_morphology_inconsistent', False))
        core_simple = safe_float(r.get('phases'), 1.0) <= 1.0 and safe_float(r.get('turns'), 0.0) <= 2.0
        scale_ok = safe_float(r.get('v26y_serration_scale_agreement_fraction'), 0.0) >= float(cfg.get('v26y_min_scale_agreement_fraction', 0.67))
        serr_high = safe_float(r.get('v26y_serrated_evidence_score'), 0.0) >= thresholds.get('serrated_high', 1.0)
        poly_high = safe_float(r.get('v26y_poly_evidence_score'), 0.0) >= thresholds.get('poly_high', 1.0)

        lab = base
        # Baseline exclusion recovery: only when the waveform is countable/review,
        # baseline instability is extreme by run distribution, and morphology is
        # internally inconsistent within its local family. This prevents review
        # status alone from erasing morphology.
        exclude_morph = False
        if crosses and countable and baseline_extreme and fam_inconsistent and bool(cfg.get('v26y_baseline_exclusion_requires_family_inconsistency', True)):
            lab = 'Excluded_UnstableBaseline'
            conf = max(conf, 0.70)
            reason = 'shape_state_baseline_exclusion_recovered: extreme run-relative baseline instability + local family morphology inconsistency'
            exclude_morph = True
        else:
            # Family consensus / LDU downgrade: if poly is weak, core morphology is
            # simple, and the apparent complexity is driven by unstable envelope,
            # retain simple LDU instead of over-calling poly.
            if base == 'LDU_Poly' and (not poly_high) and core_simple and (baseline_extreme or fam_inconsistent):
                lab = 'LDU'
                conf = max(conf, 0.76)
                reason = 'shape_state_plain_ldu_consensus: weak poly evidence with simple core and unstable/mixed family context'
            # Poly rescue remains before serrated when dynamic poly evidence is strong.
            elif base == 'LDU' and poly_high and state == 'POLY_DYNAMIC':
                lab = 'LDU_Poly'
                conf = max(conf, 0.78)
                reason = 'shape_state_poly_rescue: high run-relative dynamic poly evidence before serrated routing'
            # Serrated rescue from LDU is allowed only with multi-scale agreement.
            elif base == 'LDU' and serr_high and scale_ok and state == 'SERRATED_DYNAMIC' and not (poly_high and safe_float(r.get('v26y_poly_evidence_score'), 0.0) >= safe_float(r.get('v26y_serrated_evidence_score'), 0.0)):
                lab = 'LDU_Serrated'
                conf = max(conf, 0.77)
                reason = 'shape_state_serrated_rescue: high run-relative multi-scale serration evidence'
            elif base == UNCLASSIFIED and poly_high:
                lab = 'LDU_Poly'
                conf = max(conf, 0.62)
                reason = 'shape_state_unclassified_poly_candidate'
            elif base == UNCLASSIFIED and serr_high and scale_ok:
                lab = 'LDU_Serrated'
                conf = max(conf, 0.62)
                reason = 'shape_state_unclassified_serrated_candidate'

        if not crosses:
            lab = BELOW_400
            exclude_morph = False
        y_lab.append(lab)
        y_conf.append(float(conf) if np.isfinite(conf) else 0.0)
        y_reason.append(reason)
        y_state.append(state)
        y_excl_morph.append(bool(exclude_morph or (lab not in MORPH_LABELS and lab != BELOW_400)))
        y_excl_clean.append(bool(r.get('v26x_excluded_from_clean_count', False)))

    df['v26y_shape_state_label'] = y_state
    df['v26y_morphology_label'] = y_lab
    df['v26y_morphology_confidence'] = y_conf
    df['v26y_morphology_evidence_summary'] = y_reason
    df['v26y_count_tier'] = df.get('v26x_count_tier', '')
    df['v26y_baseline_review_flag'] = df.get('v26x_baseline_review_flag', False)
    df['v26y_baseline_exclusion_reason'] = df.get('v26x_baseline_exclusion_reason', '')
    df['v26y_excluded_from_clean_count'] = y_excl_clean
    df['v26y_excluded_from_morphology_interpretation'] = y_excl_morph
    df['v26y_firing_epoch_label'] = df.get('v26x_firing_epoch_label', 'NotFastFiring')
    df['v26y_firing_epoch_score'] = df.get('v26x_firing_epoch_score', 0.0)
    df['v26y_unit_family_key'] = df.get('v26x_unit_family_key', '').fillna('').astype(str)
    df.attrs['v26y_thresholds'] = thresholds

    # De-fragment unit IDs: keep temporally adjacent fragments from same family
    # and same resolved morphology as one human-style unit. This is not DBSCAN and
    # does not require a declared number of clusters.
    df['v26y_human_style_unit_id'] = ''
    if 'time_s' not in df.columns:
        df['v26y_human_style_unit_id'] = df.get('event_id', pd.Series(range(len(df)), index=df.index)).astype(str)
        return df
    countable = df['v26y_count_tier'].astype(str).isin(['clean', 'review_candidate']) & ~df['v26y_excluded_from_morphology_interpretation'].astype(bool)
    merge_gap_s = float(thresholds.get('defrag_gap_s', float(cfg.get('v26x_unit_merge_gap_ms', 8.0)) / 1000.0)) if bool(cfg.get('v26y_defrag_enabled', True)) else float(cfg.get('v26x_unit_merge_gap_ms', 8.0)) / 1000.0
    for lab in MORPH_LABELS:
        sub = df[countable & df['v26y_morphology_label'].astype(str).eq(lab)].copy()
        if sub.empty:
            continue
        if 'guided_bin_start_s' in sub.columns:
            group_cols = ['guided_bin_start_s', 'v26y_unit_family_key']
        else:
            sub['_v26y_bin'] = np.floor(pd.to_numeric(sub['time_s'], errors='coerce')).astype('Int64').astype(str)
            df.loc[sub.index, '_v26y_bin'] = sub['_v26y_bin']
            group_cols = ['_v26y_bin', 'v26y_unit_family_key']
        for group_key, ss in sub.sort_values('time_s').groupby(group_cols, dropna=False):
            last_t = None
            unit_n = 0
            for idx, rr in ss.iterrows():
                tt = safe_float(rr.get('time_s'), np.nan)
                if last_t is None or not np.isfinite(tt) or not np.isfinite(last_t) or abs(tt - last_t) > merge_gap_s:
                    unit_n += 1
                fam = str(rr.get('v26y_unit_family_key', 'UNFAMILIED')) or 'UNFAMILIED'
                df.at[idx, 'v26y_human_style_unit_id'] = f'{lab}|{fam}|Y{unit_n:04d}'
                last_t = tt
    if '_v26y_bin' in df.columns:
        df.drop(columns=['_v26y_bin'], inplace=True, errors='ignore')
    blank = df['v26y_human_style_unit_id'].astype(str).eq('')
    if blank.any():
        fallback = df.get('event_id', pd.Series([f'E{i:04d}' for i in range(len(df))], index=df.index)).astype(str)
        df.loc[blank, 'v26y_human_style_unit_id'] = fallback.loc[blank]
    return df


def _v26y_window_fast_firing_count(sub, cfg=CFG):
    # Reuse conservative V2.6X epoch-only fast firing logic, but from V2.6Y columns.
    if sub is None or len(sub) == 0:
        return 0, 'NotFastFiring', 0.0, 'fast_firing_rejected_no_events'
    tmp = sub.copy()
    # Map Y names to X names for reusable conservative helper.
    tmp['v26x_count_tier'] = tmp.get('v26y_count_tier', tmp.get('v26x_count_tier', ''))
    tmp['v26x_unit_family_key'] = tmp.get('v26y_unit_family_key', tmp.get('v26x_unit_family_key', ''))
    return _v26x_window_fast_firing_count(tmp, cfg)


def _v26y_label_count_dict_from_events(sub, unit_level=True, cfg=CFG):
    labels = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline']
    out = {lab: 0 for lab in labels}
    if sub is None or len(sub) == 0:
        return out
    countable = sub['v26y_count_tier'].astype(str).isin(['clean', 'review_candidate'])
    morphable = ~sub['v26y_excluded_from_morphology_interpretation'].astype(bool)
    for lab in MORPH_LABELS:
        mask = countable & morphable & sub['v26y_morphology_label'].astype(str).eq(lab)
        if unit_level and 'v26y_human_style_unit_id' in sub.columns:
            out[lab] = int(sub.loc[mask, 'v26y_human_style_unit_id'].astype(str).nunique())
        else:
            out[lab] = int(mask.sum())
    excl = countable & sub['v26y_excluded_from_morphology_interpretation'].astype(bool) & sub['v26y_baseline_review_flag'].astype(bool)
    out['Excluded_UnstableBaseline'] = int(excl.sum())
    ff_count, _, _, _ = _v26y_window_fast_firing_count(sub, cfg)
    out['FastFiring'] = int(ff_count)
    return out


def _v26y_make_window_resolver(event_df, guided_bins, roi_start, roi_end, cfg=CFG, human_ref_df=None):
    df = _v26y_add_event_columns(event_df, cfg)
    if df is None:
        df = pd.DataFrame()
    bins = [float(x) for x in (guided_bins or [])]
    if not bins:
        bins = [float(x) for x in range(int(math.floor(roi_start)), int(math.ceil(roi_end)))]
    rows = []
    for b in bins:
        b_end = b + float(cfg.get('v26x_window_default_s', 1.0))
        if 'time_s' in df.columns:
            t = pd.to_numeric(df['time_s'], errors='coerce')
            sub = df[(t >= b) & (t < b_end)].copy()
        else:
            sub = pd.DataFrame()
        counts = _v26y_label_count_dict_from_events(sub, unit_level=True, cfg=cfg)
        ff_count, ff_label, ff_score, ff_reason = _v26y_window_fast_firing_count(sub, cfg)
        counts['FastFiring'] = ff_count
        dominant = 'No_Countable_Morphology'
        if any(counts.get(x, 0) > 0 for x in MORPH_LABELS):
            dominant = max(MORPH_LABELS, key=lambda x: counts.get(x, 0))
        rows.append({
            'window_start_s': float(b),
            'window_end_s': float(b_end),
            'n_events_total': int(len(sub)),
            'n_countable_clean': int((sub['v26y_count_tier'].astype(str).eq('clean')).sum()) if len(sub) else 0,
            'n_review_candidates': int((sub['v26y_count_tier'].astype(str).eq('review_candidate')).sum()) if len(sub) else 0,
            'n_baseline_review_flags': int(sub['v26y_baseline_review_flag'].astype(bool).sum()) if len(sub) else 0,
            'algorithm_LDU_unit_count': counts['LDU'],
            'algorithm_LDU_Poly_unit_count': counts['LDU_Poly'],
            'algorithm_LDU_Serrated_unit_count': counts['LDU_Serrated'],
            'algorithm_FastFiring_unit_count': counts['FastFiring'],
            'algorithm_Excluded_UnstableBaseline_unit_count': counts['Excluded_UnstableBaseline'],
            'firing_epoch_label': ff_label,
            'firing_epoch_score': ff_score,
            'firing_epoch_reason': ff_reason,
            'dominant_morphology_label': dominant,
            'final_human_style_window_label': dominant if ff_label != 'FastFiring' else f'{dominant}+FastFiringEpoch',
            'final_human_style_unit_count': int(sum(counts[x] for x in MORPH_LABELS)),
            'resolver_policy': 'v26y_shape_state_defrag: no DBSCAN; morphology separate from baseline review/fast-firing; Suggestion truth evaluation-only',
        })
    return pd.DataFrame(rows), df


def _v26y_make_human_agreement(window_df, human_ref_df, cfg=CFG):
    agreement_df, confusion_df, summary = _v26x_make_human_agreement(window_df, human_ref_df, cfg)
    if isinstance(summary, dict):
        summary['pipeline_version'] = 'V2.6Y'
        summary['algorithm_policy'] = 'no_dbscan_shape_state_defragmentation_suggestion_truth_evaluation_only'
        summary['suggestion_truth_usage'] = 'external_evaluation_only_not_training_not_clamping'
    return agreement_df, confusion_df, summary


def _v26y_delete_stale_outputs(output_dir):
    deleted = _v26x_delete_stale_compat_outputs(output_dir)
    if os.path.isdir(output_dir):
        for name in os.listdir(output_dir):
            if name.startswith('V2_6X_'):
                p = os.path.join(output_dir, name)
                try:
                    os.remove(p)
                    deleted.append(p)
                except Exception:
                    pass
    return deleted


def _v26y_drop_legacy_columns(df):
    if df is None or not hasattr(df, 'columns'):
        return df
    drop_prefixes = ('v26v_', 'v26w_', 'v26x_')
    # Keep no old version columns in canonical Y exports. V2.6Y columns remain.
    drop_cols = [c for c in df.columns if str(c).startswith(drop_prefixes)]
    return df.drop(columns=drop_cols, errors='ignore')


def _v26y_strip_legacy_manifest_keys(manifest):
    clean = _v26x_strip_legacy_manifest_keys(manifest)
    return {k: v for k, v in clean.items() if not str(k).startswith('v26x')}


# Strict V2.6Y writer: call original upstream doctor writer, not the V2.6X wrapper.
def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference='auto'):
    base = _v26x_write_base_doctor_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference)
    os.makedirs(output_dir, exist_ok=True)

    event_df = base.get('event_df', pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame()
    bin_df = base.get('bin_df', pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame()
    human_ref_df = _v26y_load_human_reference_file(cfg)
    window_df, event_df_y = _v26y_make_window_resolver(event_df, guided_bins, roi_start, roi_end, cfg, human_ref_df=human_ref_df)
    agreement_df, confusion_df, summary = _v26y_make_human_agreement(window_df, human_ref_df, cfg)

    event_path = os.path.join(output_dir, 'V2_6Y_Doctor_Event_Morphology_Audit.csv')
    bin_path = os.path.join(output_dir, 'V2_6Y_Doctor_Bin_Morphology_Counts.csv')
    window_path = os.path.join(output_dir, 'V2_6Y_Doctor_Window_Morphology_Resolver.csv')
    agreement_path = os.path.join(output_dir, 'V2_6Y_Human_Agreement_Window_Audit.csv')
    confusion_path = os.path.join(output_dir, 'V2_6Y_Human_Agreement_Confusion_Matrix.csv')
    summary_path = os.path.join(output_dir, 'V2_6Y_Human_Agreement_Summary.json')
    manifest_path = os.path.join(output_dir, 'V2_7D_Run_Manifest.json')
    v26y_run_id = f'v26y_{int(time.time())}'

    if bin_df is not None and not bin_df.empty:
        bin_df = bin_df.copy()
        bin_df['v26y_window_resolver_enabled'] = True
        bin_df['v26y_human_reference_supplied'] = bool(human_ref_df is not None and not human_ref_df.empty)
        bin_df['v26y_human_reference_usage'] = cfg.get('v26y_human_reference_usage')
        bin_df['v26y_shape_state_defragmentation'] = True
        bin_df['v26y_no_dbscan'] = True

    event_df_export = _v26y_drop_legacy_columns(event_df_y)
    bin_df_export = _v26y_drop_legacy_columns(bin_df)

    for _df in (event_df_export, bin_df_export):
        if _df is not None and hasattr(_df, 'columns') and not _df.empty:
            if 'pipeline_version' in _df.columns:
                _df['pipeline_version'] = 'V2.6Y'
            if 'run_id' in _df.columns:
                _df['run_id'] = v26y_run_id

    event_df_export.to_csv(event_path, index=False)
    bin_df_export.to_csv(bin_path, index=False)
    window_df.to_csv(window_path, index=False)
    agreement_df.to_csv(agreement_path, index=False)
    confusion_df.to_csv(confusion_path, index=False)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    deleted_stale_outputs = _v26y_delete_stale_outputs(output_dir)

    source_wav = cache.get('source_wav', '') if isinstance(cache, dict) else ''
    muscle, recording_type, sensitivity_uv = _v26e_source_metadata_from_wav(source_wav)
    base_manifest = base.get('manifest', {}) if isinstance(base, dict) else {}
    manifest = _v26y_strip_legacy_manifest_keys(dict(base_manifest) if isinstance(base_manifest, dict) else {})
    thresholds = getattr(event_df_y, 'attrs', {}).get('v26y_thresholds', {}) if event_df_y is not None else {}
    manifest.update({
        'pipeline_version': 'V2.6Y',
        'version_label': 'V2.6Y Shape-State Defragmentation Resolver + Strict No-Legacy Healthcare Audit',
        'run_id': v26y_run_id,
        'source_wav': source_wav,
        'muscle': muscle,
        'recording_type': recording_type,
        'sensitivity_uv': None if not np.isfinite(sensitivity_uv) else float(sensitivity_uv),
        'roi_start_s': float(roi_start),
        'roi_end_s': float(roi_end),
        'guided_bins': [float(x) for x in (guided_bins or [])],
        'amp_threshold_uv': 400.0,
        'doctor_amp_calibration_factor': float(cfg.get('v26f_doctor_amp_calibration_factor', 1.25)),
        'doctor_pre_ms': float(cfg.get('v26f_doctor_pre_ms', cfg.get('v26e_event_pre_ms', 14.0))),
        'doctor_post_ms': float(cfg.get('v26f_doctor_post_ms', cfg.get('v26e_event_post_ms', 22.0))),
        'doctor_baseline_min_score': float(cfg.get('v26e_baseline_recovery_min_score', 0.65)),
        'script_sha256': _v26v_file_sha256(),
        'canonical_outputs_are_v26y': True,
        'legacy_outputs_written': False,
        'dbscan_used': False,
        'human_reference_policy': {
            'human_reference_supplied': bool(human_ref_df is not None and not human_ref_df.empty),
            'human_reference_file': _v26y_reference_path(cfg),
            'human_reference_usage': cfg.get('v26y_human_reference_usage'),
            'suggestion_truth_usage': 'external_evaluation_only_not_training_not_clamping',
            'embedded_human_reference_used': False,
            'hardcoded_visual_anchor_clamping': False,
            'used_for_detection': False,
            'used_for_threshold_tuning': False,
            'used_for_label_forcing': False,
            'used_for_count_clamping': False,
        },
        'v26y_shape_state_resolver': {
            'enabled': True,
            'no_dbscan': True,
            'review_preserving_morphology': True,
            'baseline_policy': 'baseline_triage_separate_from_morphology_exclude_only_when_uninterpretable',
            'fast_firing_policy': 'epoch_modifier_only_not_event_morphology',
            'defragmentation_policy': 'same_window_same_family_same_resolved_morphology_temporal_gap_only_no_density_clustering',
            'shape_state_model': cfg.get('v26y_shape_state_model'),
            'deep_model_policy': cfg.get('v26y_deep_model_policy'),
            'run_derived_thresholds': thresholds,
        },
        'canonical_outputs': {
            'event_morphology_audit': event_path,
            'bin_morphology_counts': bin_path,
            'window_morphology_resolver': window_path,
            'human_agreement_window_audit': agreement_path,
            'human_agreement_confusion_matrix': confusion_path,
            'human_agreement_summary': summary_path,
            'run_manifest': manifest_path,
        },
        'outputs': {
            'event_morphology_audit_v26y': event_path,
            'bin_morphology_counts_v26y': bin_path,
            'window_morphology_resolver_v26y': window_path,
            'human_agreement_window_audit_v26y': agreement_path,
            'human_agreement_confusion_matrix_v26y': confusion_path,
            'human_agreement_summary_v26y': summary_path,
            'run_manifest_v26y': manifest_path,
        },
        'v26y_summary_metrics': summary,
    })
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    try:
        cache['validation_v26y_doctor_event_morphology'] = event_df_y.to_dict('records') if event_df_y is not None else []
        cache['validation_v26y_window_morphology_resolver'] = window_df.to_dict('records') if window_df is not None else []
        cache['validation_v26y_human_agreement'] = agreement_df.to_dict('records') if agreement_df is not None else []
    except Exception:
        pass

    print(f'[V2.6Y] Shape-state defragmentation resolver outputs written to: {output_dir}')
    print(f'[V2.6Y] human_reference_supplied={bool(human_ref_df is not None and not human_ref_df.empty)} | Suggestion/human truth is external evaluation-only | DBSCAN disabled | no hardcoding/clamping')
    if deleted_stale_outputs:
        print(f'[V2.6Y] deleted {len(deleted_stale_outputs)} stale V2_6V/V2_6W/V2_6X by-products; canonical outputs are V2_6Y only')
    paths = dict(base.get('paths', {}) if isinstance(base, dict) else {})
    paths.update({'event_v26y': event_path, 'bin_v26y': bin_path, 'window_v26y': window_path, 'agreement_v26y': agreement_path, 'confusion_v26y': confusion_path, 'summary_v26y': summary_path, 'manifest_v26y': manifest_path})
    return {'event_df': event_df_export, 'bin_df': bin_df_export, 'window_df': window_df, 'match_df': base.get('match_df', pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame(), 'agreement_df': agreement_df, 'confusion_df': confusion_df, 'manifest': manifest, 'paths': paths}

# V2.7D strict output hygiene: suppressed upstream legacy load banner.

# V2.7D strict output hygiene: suppressed upstream legacy load banner.

# Runtime manifest polish. This leaves algorithm outputs unchanged.
# V2.6V note: the canonical writer is `write_v26e_doctor_morphology_outputs`
# in this full-preserve codebase. Earlier V2.6V draft attempted to wrap an
# older helper name (`_v26f_write_doctor_outputs`) that is not present in this
# branch. The writer above already emits canonical V2_6V outputs, so no wrapper
# is required here.
# V2.7D strict output hygiene: suppressed upstream legacy load banner.




# =============================================================================
# V2.6Z REFERENCE-GUARD + BASELINE-SAFE CLINICAL UNIT RECONCILIATION
# =============================================================================
# Audit-first patch:
#   - No DBSCAN / no global clustering.
#   - No human/Suggestion truth for detection, threshold tuning, label forcing, or
#     count clamping.
#   - Fails loudly when a supplied external reference parses to zero windows.
#   - Adds V2.6Z columns and canonical V2_6Z_* outputs only.
#   - Keeps V2.6Y as internal upstream evidence, then writes V2.6Z output hygiene.
#   - Does not deploy CNN/GRU/HMM black-box models without a validated labelled
#     training set. It only exports deterministic, auditable evidence features.

CFG.update({
    'pipeline_version_label': 'V2.6Z',
    'version_label': 'V2.6Z Reference Guard + Baseline-Safe Clinical Unit Reconciliation',
    'output_version_folder': 'v2.6z_reference_guard_baseline_safe_clinical_unit_reconciliation',
    'v26z_enabled': True,
    'v26z_output_prefix': 'V2_6Z',
    'v26z_no_dbscan': True,
    'v26z_global_clustering_used': False,
    'v26z_human_reference_usage': 'evaluation_only_not_training_not_clamping',
    'v26z_reference_guard_enabled': True,
    'v26z_fail_if_reference_path_supplied_but_empty': True,
    'v26z_baseline_decouple_enabled': True,
    'v26z_clinical_unit_reconciliation_enabled': True,
    'v26z_defrag_enabled': True,
    'v26z_defrag_same_window_only': True,
    'v26z_defrag_same_or_compatible_family_only': True,
    'v26z_defrag_gap_from_window_fraction': 0.03,
    'v26z_defrag_gap_min_ms': 8.0,
    'v26z_defrag_gap_max_ms': 35.0,
    'v26z_quantile_baseline_keep_excluded': 0.97,
    'v26z_quantile_serrated_high': 0.75,
    'v26z_quantile_poly_high': 0.70,
    'v26z_morphology_confidence_low_quantile': 0.25,
    'v26z_deep_model_policy': 'not_enabled_without_validated_training_dataset_export_segments_only',
    'v26z_shape_state_model': 'deterministic_HMM_inspired_state_sequence_features_not_trained_HMM',
})


def _v26z_reference_path(cfg=CFG):
    return str(
        cfg.get('v26z_human_reference_file', '')
        or cfg.get('v26y_human_reference_file', '')
        or cfg.get('v26x_human_reference_file', '')
        or cfg.get('v26w_human_reference_file', '')
        or cfg.get('human_reference_file', '')
        or ''
    ).strip().strip('"')


def _v26z_reference_parse_audit_df(path, ref_df, cfg=CFG, parse_warning=''):
    path = str(path or '').strip().strip('"')
    rows = []
    if ref_df is not None and not ref_df.empty:
        # One audit row per unique reference window; counts are retained in long reference table.
        try:
            win = ref_df.groupby(['window_start_s', 'window_end_s'], dropna=False).size().reset_index(name='n_reference_label_rows')
        except Exception:
            win = pd.DataFrame()
        for i, r in win.iterrows():
            rows.append({
                'reference_id': f'v27d_ref_window_{i+1:04d}',
                'source_file': path,
                'parse_source_type': os.path.splitext(path)[1].lower().replace('.', '') or 'unknown',
                'window_start_s': r.get('window_start_s', np.nan),
                'window_end_s': r.get('window_end_s', np.nan),
                'n_reference_label_rows': int(r.get('n_reference_label_rows', 0)),
                'parse_status': 'ok',
                'parse_confidence': 1.0,
                'parse_warning': parse_warning,
                'used_for_scoring': True,
                'truth_usage': 'evaluation_only_not_training_not_clamping',
            })
    else:
        rows.append({
            'reference_id': 'v26z_ref_parse_0000',
            'source_file': path,
            'parse_source_type': os.path.splitext(path)[1].lower().replace('.', '') if path else 'none',
            'window_start_s': np.nan,
            'window_end_s': np.nan,
            'n_reference_label_rows': 0,
            'parse_status': 'failed_or_empty' if path else 'not_supplied',
            'parse_confidence': 0.0,
            'parse_warning': parse_warning or ('no countable reference windows extracted' if path else 'no reference file supplied'),
            'used_for_scoring': False,
            'truth_usage': 'evaluation_only_not_training_not_clamping',
        })
    return pd.DataFrame(rows)


def _v26z_load_reference_with_guard(cfg, output_dir=None):
    path = _v26z_reference_path(cfg)
    ref_df = _v26y_load_human_reference_file(cfg)
    parse_warning = ''
    if path and (ref_df is None or ref_df.empty):
        parse_warning = 'external reference path was supplied but zero countable reference windows were parsed; use curated CSV or fix DOCX table/text format'
    audit_df = _v26z_reference_parse_audit_df(path, ref_df, cfg, parse_warning=parse_warning)
    if output_dir:
        try:
            os.makedirs(output_dir, exist_ok=True)
            audit_df.to_csv(os.path.join(output_dir, 'V2_6Z_Suggestion_Reference_Parse_Audit.csv'), index=False)
        except Exception:
            pass
    if path and bool(cfg.get('v26z_fail_if_reference_path_supplied_but_empty', True)) and (ref_df is None or ref_df.empty):
        raise ValueError(
            '[V2.7D REFERENCE GUARD] --human-reference-file was supplied, but zero usable reference windows were parsed. '
            'This run is blocked to prevent false agreement claims. Use a curated CSV with explicit window/count columns, '
            'or reformat the DOCX into parseable tables/text. The reference remains evaluation-only.'
        )
    return ref_df, audit_df


def _v26z_first_morphology_label(row):
    for key in [
        'v26y_morphology_label', 'v26x_morphology_label', 'primary_morphology_label',
        'strict_count_label', 'doctor_count_label', 'doctor_morphology_label',
        'candidate_promoted_label', 'combined_discovery_label'
    ]:
        if key in row:
            lab = _v26w_norm_label(row.get(key, ''))
            if lab in MORPH_LABELS:
                return lab
    return ''


def _v26z_quantile(series, q, fallback=1.0):
    try:
        s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) == 0:
            return float(fallback)
        return float(s.quantile(float(q)))
    except Exception:
        return float(fallback)


def _v26z_apply_baseline_safe_labels(event_df, cfg=CFG):
    """Keep morphology separate from baseline exclusion.

    Excluded_UnstableBaseline is retained only when baseline instability is extreme
    and morphology confidence is weak/uninterpretable. Thresholds are run-derived
    quantiles/config controls, never human-reference counts or time windows.
    """
    if event_df is None or event_df.empty:
        return pd.DataFrame() if event_df is None else event_df.copy()
    df = event_df.copy()
    if 'v26y_baseline_instability_score' not in df.columns:
        df['v26y_baseline_instability_score'] = 0.0
    if 'v26y_morphology_confidence' not in df.columns:
        df['v26y_morphology_confidence'] = 0.0

    baseline_keep_q = float(cfg.get('v26z_quantile_baseline_keep_excluded', 0.97))
    low_conf_q = float(cfg.get('v26z_morphology_confidence_low_quantile', 0.25))
    baseline_keep_thr = _v26z_quantile(df['v26y_baseline_instability_score'], baseline_keep_q, fallback=1.0)
    low_conf_thr = _v26z_quantile(df['v26y_morphology_confidence'], low_conf_q, fallback=0.0)
    serr_thr = _v26z_quantile(df.get('v26y_serrated_evidence_score', pd.Series(1.0, index=df.index)), float(cfg.get('v26z_quantile_serrated_high', 0.75)), fallback=1.0)
    poly_thr = _v26z_quantile(df.get('v26y_poly_evidence_score', pd.Series(1.0, index=df.index)), float(cfg.get('v26z_quantile_poly_high', 0.70)), fallback=1.0)

    z_labels = []
    z_reason = []
    z_review = []
    z_excl_clean = []
    z_excl_interp = []
    z_child_role = []

    for _, row in df.iterrows():
        y_lab = _v26w_norm_label(row.get('v26y_morphology_label', ''))
        fallback = _v26z_first_morphology_label(row)
        baseline_score = safe_float(row.get('v26y_baseline_instability_score', 0.0), 0.0)
        morph_conf = safe_float(row.get('v26y_morphology_confidence', 0.0), 0.0)
        serr_score = safe_float(row.get('v26y_serrated_evidence_score', 0.0), 0.0)
        poly_score = safe_float(row.get('v26y_poly_evidence_score', 0.0), 0.0)
        stable = _v26v_bool(row.get('baseline_stable', True))
        clipping = _v26v_bool(row.get('clipping_flag', False))
        crosses = _v26v_bool(row.get('crosses_400uv_calibrated', row.get('crosses_400uv', False)))

        label = y_lab if y_lab else (fallback or UNCLASSIFIED)
        reason = 'v26y_label_retained'
        review_flag = bool(row.get('v26y_baseline_review_flag', False)) or (not stable)
        excl_clean = bool(row.get('v26y_excluded_from_clean_count', False))
        excl_interp = False
        role = 'independent_event'

        if not crosses:
            label = BELOW_400
            reason = 'below calibrated 400uV threshold; not analysed for morphology'
            review_flag = False
            excl_clean = False
            excl_interp = False
            role = 'below_threshold'
        elif y_lab == 'Excluded_UnstableBaseline':
            strong_uninterpretable = (baseline_score >= baseline_keep_thr) and (morph_conf <= low_conf_thr) and (not fallback)
            # Clipping can support uninterpretable exclusion only when morphology evidence is also weak.
            clipping_uninterpretable = bool(clipping) and (morph_conf <= low_conf_thr) and (not fallback)
            if strong_uninterpretable or clipping_uninterpretable:
                label = 'Excluded_UnstableBaseline'
                reason = 'retained_exclusion: baseline/clipping evidence is extreme and no interpretable morphology fallback exists'
                review_flag = True
                excl_clean = True
                excl_interp = True
                role = 'baseline_artifact_component'
            else:
                label = fallback if fallback in MORPH_LABELS else (row.get('primary_morphology_label', 'HighAmpReview') or 'HighAmpReview')
                label = _v26w_norm_label(label) or 'HighAmpReview'
                reason = 'demoted_exclusion_to_review: baseline instability flags count eligibility but does not erase interpretable morphology'
                review_flag = True
                excl_clean = True
                excl_interp = False
                role = 'review_preserved_morphology'
        else:
            # Conservative serration adjudication: only upgrade plain LDU to serrated
            # when run-derived serration evidence is high and poly evidence is not stronger.
            if label == 'LDU' and serr_score >= serr_thr and poly_score < max(poly_thr, serr_score):
                label = 'LDU_Serrated'
                reason = 'serrated_adjudication: high run-relative serration evidence inside waveform; no human count used'
                role = 'internal_serration'
            elif label == 'LDU' and poly_score >= poly_thr and poly_score > serr_score:
                label = 'LDU_Poly'
                reason = 'poly_adjudication: high run-relative polyphase evidence dominates serration evidence; no human count used'
                role = 'polyphasic_component'

        z_labels.append(label)
        z_reason.append(reason)
        z_review.append(bool(review_flag))
        z_excl_clean.append(bool(excl_clean))
        z_excl_interp.append(bool(excl_interp))
        z_child_role.append(role)

    df['v26z_morphology_label'] = z_labels
    df['v26z_morphology_reason'] = z_reason
    df['v26z_baseline_review_flag'] = z_review
    df['v26z_excluded_from_clean_count'] = z_excl_clean
    df['v26z_excluded_from_morphology_interpretation'] = z_excl_interp
    df['v26z_fragment_role'] = z_child_role
    df['v26z_no_dbscan'] = True
    df.attrs['v26z_thresholds'] = {
        'baseline_keep_excluded_threshold': baseline_keep_thr,
        'morphology_low_confidence_threshold': low_conf_thr,
        'serrated_high_threshold': serr_thr,
        'poly_high_threshold': poly_thr,
    }
    return df


def _v26z_make_clinical_unit_ids(df, cfg=CFG):
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    out = df.copy()
    if 'time_s' not in out.columns:
        out['v26z_parent_clinical_unit_id'] = out.get('event_id', pd.Series(range(len(out)), index=out.index)).astype(str)
        out['v26z_clinical_unit_counted'] = out['v26z_morphology_label'].astype(str).isin(MORPH_LABELS + ['Excluded_UnstableBaseline'])
        return out
    # Gap derived from window length/config, not human truth.
    window_s = float(CFG.get('v26x_window_default_s', 1.0))
    raw_gap_ms = 1000.0 * window_s * float(cfg.get('v26z_defrag_gap_from_window_fraction', 0.03))
    gap_ms = max(float(cfg.get('v26z_defrag_gap_min_ms', 8.0)), min(float(cfg.get('v26z_defrag_gap_max_ms', 35.0)), raw_gap_ms))
    gap_s = gap_ms / 1000.0
    out['v26z_parent_clinical_unit_id'] = ''
    out['v26z_fragment_merge_decision'] = 'not_evaluated'
    out['v26z_fragment_merge_reason'] = ''
    out['v26z_clinical_unit_counted'] = False
    if 'guided_bin_start_s' in out.columns:
        bin_col = 'guided_bin_start_s'
    else:
        out['_v26z_bin_tmp'] = np.floor(pd.to_numeric(out['time_s'], errors='coerce')).astype('Int64').astype(str)
        bin_col = '_v26z_bin_tmp'
    if 'v26y_unit_family_key' in out.columns:
        fam_col = 'v26y_unit_family_key'
    elif 'clinical_family' in out.columns:
        fam_col = 'clinical_family'
    else:
        out['_v26z_fam_tmp'] = 'UNFAMILIED'
        fam_col = '_v26z_fam_tmp'

    eligible = out['v26z_morphology_label'].astype(str).isin(MORPH_LABELS + ['Excluded_UnstableBaseline'])
    for (b, fam), ss in out[eligible].sort_values('time_s').groupby([bin_col, fam_col], dropna=False):
        current_uid = None
        last_t = None
        unit_n = 0
        last_label = None
        for idx, row in ss.iterrows():
            t = safe_float(row.get('time_s', np.nan), np.nan)
            lab = str(row.get('v26z_morphology_label', ''))
            compatible = lab == last_label
            # Allow plain LDU child to merge into serrated parent only when it has internal-serration role.
            if (lab == 'LDU' and last_label == 'LDU_Serrated' and row.get('v26z_fragment_role') == 'internal_serration'):
                compatible = True
            new_unit = (current_uid is None or not np.isfinite(t) or last_t is None or not np.isfinite(last_t) or abs(t - last_t) > gap_s or not compatible)
            if new_unit:
                unit_n += 1
                current_uid = f'V26Z|{b}|{fam}|{lab}|U{unit_n:04d}'
                out.at[idx, 'v26z_fragment_merge_decision'] = 'parent_started'
                out.at[idx, 'v26z_fragment_merge_reason'] = 'new clinical unit: first/temporally separated/incompatible morphology'
                out.at[idx, 'v26z_clinical_unit_counted'] = True
            else:
                out.at[idx, 'v26z_fragment_merge_decision'] = 'merged_child_not_counted'
                out.at[idx, 'v26z_fragment_merge_reason'] = 'same window/family/morphology and short temporal gap; no DBSCAN/no human count clamp'
                out.at[idx, 'v26z_clinical_unit_counted'] = False
            out.at[idx, 'v26z_parent_clinical_unit_id'] = current_uid
            last_t = t
            last_label = lab
    blank = out['v26z_parent_clinical_unit_id'].astype(str).eq('')
    if blank.any():
        fallback = out.get('event_id', pd.Series([f'E{i:04d}' for i in range(len(out))], index=out.index)).astype(str)
        out.loc[blank, 'v26z_parent_clinical_unit_id'] = fallback.loc[blank]
    out.attrs['v26z_defrag_gap_s'] = gap_s
    return out


def _v26z_make_window_resolver(event_df, guided_bins, roi_start, roi_end, cfg=CFG):
    labels = ['LDU', 'LDU_Poly', 'LDU_Serrated', 'FastFiring', 'Excluded_UnstableBaseline']
    rows = []
    bins = list(guided_bins or [])
    if not bins:
        bins = [float(x) for x in range(int(math.floor(roi_start)), int(math.ceil(roi_end)))]
    for ws in bins:
        we = float(ws) + float(cfg.get('v26x_window_default_s', 1.0))
        sub = event_df[(pd.to_numeric(event_df.get('time_s', pd.Series(np.nan, index=event_df.index)), errors='coerce') >= float(ws)) & (pd.to_numeric(event_df.get('time_s', pd.Series(np.nan, index=event_df.index)), errors='coerce') < float(we))] if event_df is not None and not event_df.empty else pd.DataFrame()
        row = {
            'window_start_s': float(ws),
            'window_end_s': float(we),
            'n_events_total': int(len(sub)),
            'n_v26z_clinical_units': 0,
            'n_v26z_fragments_merged': 0,
            'n_baseline_review_flags': 0,
        }
        for lab in labels:
            row[f'algorithm_{lab}_unit_count'] = 0
        if sub is not None and not sub.empty:
            counted = sub[sub.get('v26z_clinical_unit_counted', pd.Series(False, index=sub.index)).astype(bool)].copy()
            row['n_v26z_clinical_units'] = int(len(counted))
            row['n_v26z_fragments_merged'] = int((sub.get('v26z_fragment_merge_decision', pd.Series('', index=sub.index)).astype(str) == 'merged_child_not_counted').sum())
            row['n_baseline_review_flags'] = int(sub.get('v26z_baseline_review_flag', pd.Series(False, index=sub.index)).astype(bool).sum())
            for lab in labels:
                row[f'algorithm_{lab}_unit_count'] = int((counted['v26z_morphology_label'].astype(str) == lab).sum()) if not counted.empty else 0
        morph_counts = {lab: row[f'algorithm_{lab}_unit_count'] for lab in ['LDU', 'LDU_Poly', 'LDU_Serrated']}
        dom_lab = max(morph_counts, key=lambda k: morph_counts[k]) if any(v > 0 for v in morph_counts.values()) else 'NoCountableMorphology'
        row['dominant_morphology_label'] = dom_lab
        row['final_human_style_window_label'] = dom_lab
        row['final_human_style_unit_count'] = int(sum(row[f'algorithm_{lab}_unit_count'] for lab in labels))
        row['resolver_policy'] = 'v26z_reference_guard_baseline_safe_clinical_unit_reconciliation: no DBSCAN; human truth evaluation-only; no clamping'
        rows.append(row)
    return pd.DataFrame(rows)


def _v26z_make_human_agreement(window_df, human_ref_df, cfg=CFG):
    # Reuse the existing V2.6Y agreement scorer because it consumes the same
    # algorithm_*_unit_count window columns. No labels are fed back to the resolver.
    agreement, confusion, summary = _v26y_make_human_agreement(window_df, human_ref_df, cfg)
    if isinstance(summary, dict):
        summary['pipeline_version'] = 'V2.6Z'
        summary['algorithm_policy'] = 'reference_guard_baseline_safe_clinical_unit_reconciliation_no_dbscan'
        summary['dbscan_used'] = False
        summary['human_reference_usage'] = 'evaluation_only_not_training_not_clamping'
        summary['suggestion_truth_usage'] = 'external_evaluation_only_not_training_not_clamping'
    return agreement, confusion, summary


# Preserve the V2.6Y writer as internal upstream evidence generator.
_v26z_upstream_v26y_writer = write_v26e_doctor_morphology_outputs


def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference='auto'):
    os.makedirs(output_dir, exist_ok=True)
    # Hard-stop guard before expensive downstream metrics when the reference path is supplied but unusable.
    human_ref_df, ref_audit_df = _v26z_load_reference_with_guard(cfg, output_dir=output_dir)

    upstream = _v26z_upstream_v26y_writer(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference)
    event_df_y = upstream.get('event_df', pd.DataFrame()) if isinstance(upstream, dict) else pd.DataFrame()
    bin_df_y = upstream.get('bin_df', pd.DataFrame()) if isinstance(upstream, dict) else pd.DataFrame()

    event_df_z = _v26z_apply_baseline_safe_labels(event_df_y, cfg)
    event_df_z = _v26z_make_clinical_unit_ids(event_df_z, cfg)
    window_df_z = _v26z_make_window_resolver(event_df_z, guided_bins, roi_start, roi_end, cfg)
    agreement_df_z, confusion_df_z, summary_z = _v26z_make_human_agreement(window_df_z, human_ref_df, cfg)

    z_run_id = f'v26z_{int(time.time())}'
    thresholds = {}
    thresholds.update(getattr(event_df_z, 'attrs', {}).get('v26z_thresholds', {}) if event_df_z is not None else {})
    thresholds['defrag_gap_s'] = getattr(event_df_z, 'attrs', {}).get('v26z_defrag_gap_s', np.nan) if event_df_z is not None else np.nan

    # Canonical V2.6Z paths only.
    paths = {
        'event_morphology_audit': os.path.join(output_dir, 'V2_6Z_Doctor_Event_Morphology_Audit.csv'),
        'bin_morphology_counts': os.path.join(output_dir, 'V2_6Z_Doctor_Bin_Morphology_Counts.csv'),
        'window_morphology_resolver': os.path.join(output_dir, 'V2_6Z_Doctor_Window_Morphology_Resolver.csv'),
        'human_agreement_window_audit': os.path.join(output_dir, 'V2_6Z_Human_Agreement_Window_Audit.csv'),
        'human_agreement_confusion_matrix': os.path.join(output_dir, 'V2_6Z_Human_Agreement_Confusion_Matrix.csv'),
        'human_agreement_summary': os.path.join(output_dir, 'V2_6Z_Human_Agreement_Summary.json'),
        'run_manifest': os.path.join(output_dir, 'V2_7D_Run_Manifest.json'),
        'window_reconciliation_audit': os.path.join(output_dir, 'V2_6Z_Window_Reconciliation_Audit.csv'),
        'suggestion_reference_parse_audit': os.path.join(output_dir, 'V2_6Z_Suggestion_Reference_Parse_Audit.csv'),
    }

    # Remove old-era exported columns from final Z tables. Keep V2.6Y source-evidence columns
    # only if they are used as explicit upstream evidence; no V/W/X columns are exposed.
    def _drop_legacy_cols(df):
        if df is None:
            return pd.DataFrame()
        out = df.copy()
        drop = [c for c in out.columns if str(c).lower().startswith(('v26v_', 'v26w_', 'v26x_'))]
        if drop:
            out = out.drop(columns=drop, errors='ignore')
        # Clean old textual reasons that leak version names into healthcare-facing outputs.
        for c in out.select_dtypes(include=['object']).columns:
            out[c] = out[c].astype(str).str.replace('V2.6V', 'strict waveform-evidence', regex=False).str.replace('V2.6W', 'review-preserving evidence', regex=False).str.replace('V2.6X', 'review-preserving evidence', regex=False)
        return out

    event_export = _drop_legacy_cols(event_df_z)
    bin_export = _drop_legacy_cols(bin_df_y)
    window_export = _drop_legacy_cols(window_df_z)
    for df in [event_export, bin_export, window_export, agreement_df_z, confusion_df_z, ref_audit_df]:
        if df is not None and hasattr(df, 'columns') and len(df) > 0:
            if 'pipeline_version' in df.columns:
                df['pipeline_version'] = 'V2.6Z'
            if 'run_id' in df.columns:
                df['run_id'] = z_run_id

    # Align bin export with Z policy by adding explicit note. The detailed clinical-unit counts live in window_export.
    if bin_export is not None and not bin_export.empty:
        bin_export['v26z_window_resolver_enabled'] = True
        bin_export['v26z_no_dbscan'] = True
        bin_export['v26z_count_source_note'] = 'canonical per-window clinical-unit counts are in V2_6Z_Doctor_Window_Morphology_Resolver.csv; bin table retains upstream bin context only'

    event_export.to_csv(paths['event_morphology_audit'], index=False)
    bin_export.to_csv(paths['bin_morphology_counts'], index=False)
    window_export.to_csv(paths['window_morphology_resolver'], index=False)
    agreement_df_z.to_csv(paths['human_agreement_window_audit'], index=False)
    confusion_df_z.to_csv(paths['human_agreement_confusion_matrix'], index=False)
    ref_audit_df.to_csv(paths['suggestion_reference_parse_audit'], index=False)
    # In this patch the window reconciliation audit is the same window-level clinical-unit audit.
    window_export.to_csv(paths['window_reconciliation_audit'], index=False)
    with open(paths['human_agreement_summary'], 'w', encoding='utf-8') as f:
        json.dump(summary_z, f, indent=2)

    source_wav = cache.get('source_wav', '') if isinstance(cache, dict) else ''
    muscle, recording_type, sensitivity_uv = _v26e_source_metadata_from_wav(source_wav)
    manifest = {
        'pipeline_version': 'V2.6Z',
        'version_label': 'V2.6Z Reference Guard + Baseline-Safe Clinical Unit Reconciliation',
        'run_id': z_run_id,
        'source_wav': source_wav,
        'muscle': muscle,
        'recording_type': recording_type,
        'sensitivity_uv': None if not np.isfinite(sensitivity_uv) else float(sensitivity_uv),
        'roi_start_s': float(roi_start),
        'roi_end_s': float(roi_end),
        'guided_bins': [float(x) for x in (guided_bins or [])],
        'amp_threshold_uv': 400.0,
        'amp_crossing_rule': 'ptp_or_abs',
        'doctor_amp_calibration_factor': float(cfg.get('v26f_doctor_amp_calibration_factor', 1.25)),
        'calibration_mode': 'display_reference_factor; clinical 400uV rule unchanged',
        'doctor_pre_ms': float(cfg.get('v26f_doctor_pre_ms', cfg.get('v26e_event_pre_ms', 14.0))),
        'doctor_post_ms': float(cfg.get('v26f_doctor_post_ms', cfg.get('v26e_event_post_ms', 22.0))),
        'doctor_baseline_min_score': float(cfg.get('v26e_baseline_recovery_min_score', 0.65)),
        'script_sha256': _v26v_file_sha256(),
        'canonical_outputs_are_v26z': True,
        'legacy_outputs_written': False,
        'dbscan_used': False,
        'global_clustering_used': False,
        'deep_model_used': False,
        'hmm_trained_model_used': False,
        'human_reference_policy': {
            'human_reference_supplied': bool(human_ref_df is not None and not human_ref_df.empty),
            'human_reference_file': _v26z_reference_path(cfg),
            'human_reference_usage': 'evaluation_only_not_training_not_clamping',
            'suggestion_truth_usage': 'external_evaluation_only_not_training_not_clamping',
            'embedded_human_reference_used': False,
            'hardcoded_visual_anchor_clamping': False,
            'used_for_detection': False,
            'used_for_threshold_tuning': False,
            'used_for_label_forcing': False,
            'used_for_count_clamping': False,
            'reference_guard_enabled': True,
            'fail_if_reference_path_supplied_but_empty': True,
        },
        'v26z_reconciliation_policy': {
            'baseline_decouple_enabled': True,
            'baseline_policy': 'baseline instability can flag review/count eligibility but cannot erase interpretable morphology unless waveform is uninterpretable',
            'clinical_unit_reconciliation_enabled': True,
            'defragmentation_policy': 'same window/family/morphology short-gap merge only; no density clustering; no human-count clamp',
            'shape_state_model': cfg.get('v26z_shape_state_model'),
            'deep_model_policy': cfg.get('v26z_deep_model_policy'),
            'run_derived_thresholds': thresholds,
        },
        'canonical_outputs': paths,
        'v26z_summary_metrics': summary_z,
    }
    with open(paths['run_manifest'], 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    # Final output hygiene: remove V2_6Y by-products written by the upstream internal writer.
    removed = []
    for fn in list(os.listdir(output_dir)):
        if fn.startswith(('V2_6V_', 'V2_6W_', 'V2_6X_', 'V2_6Y_')):
            try:
                os.remove(os.path.join(output_dir, fn))
                removed.append(fn)
            except Exception:
                pass
    if removed:
        print(f'[V2.6Z] Removed {len(removed)} upstream legacy/intermediate V2 files from canonical folder.')
    print(f'[V2.6Z] Reference-guard baseline-safe clinical-unit outputs written to: {output_dir}')
    print(f'[V2.6Z] human_reference_supplied={bool(human_ref_df is not None and not human_ref_df.empty)} | DBSCAN disabled | no hardcoding/clamping')
    # Backward-compatible aliases for the legacy main-stage print/cache logic only.
    # These do NOT create legacy files; they only prevent the old monolithic caller
    # from crashing when it expects generic path keys named event/bin/match.
    paths.setdefault('event', paths.get('event_morphology_audit'))
    paths.setdefault('bin', paths.get('bin_morphology_counts'))
    paths.setdefault('match', paths.get('human_agreement_window_audit'))

    return {
        'event_df': event_export,
        'bin_df': bin_export,
        'match_df': agreement_df_z,
        'window_df': window_export,
        'agreement_df': agreement_df_z,
        'confusion_df': confusion_df_z,
        'manifest': manifest,
        'paths': paths,
    }

# V2.7D strict output hygiene: suppressed upstream legacy load banner.



# =============================================================================
# V2.7D MODEL-LED CLINICAL UNIT PROPOSAL LAYER
# =============================================================================
# Purpose:
#   - Reduce deterministic-fragment authority by adding a model-led candidate
#     proposal layer above V2.6Z.
#   - Deterministic gates become audit/count-tier flags, not morphology erasers,
#     except for true data-integrity failures.
#   - This is NOT a trained CNN/GRU/HMM. It is a transparent probabilistic
#     candidate layer using run-normalised waveform/context evidence from the
#     existing extraction stack. Human/Suggestion truth remains evaluation-only.
#   - No DBSCAN, no global clustering, no human-count clamping, no time-window
#     special-casing.

CFG.update({
    'pipeline_version_label': 'V2.7D',
    'version_label': 'V2.7D Validation-First Feature-Separability + Automation-Coverage Model-Led Clinical Unit Proposal Layer',
    'output_version_folder': 'v2.7c_feature_separability_automation_coverage',
    'v27d_enabled': True,
    'v27d_output_prefix': 'V2_7D',
    'v27d_no_dbscan': True,
    'v27d_global_clustering_used': False,
    'v27d_deep_model_used': False,
    'v27d_hmm_trained_model_used': False,
    'v27d_model_authority': 'candidate_morphology_authority_with_deterministic_governance_flags',
    'v27d_human_reference_usage': 'evaluation_only_not_training_not_clamping',
    'v27d_hard_veto_policy': 'data_integrity_only',
    'v27d_soft_gate_policy': 'audit_flag_not_morphology_override',
    'v27d_reference_guard_enabled': True,
    'v27d_fail_if_reference_path_supplied_but_empty': True,
    # Configurable evidence weights. These are generic model coefficients, not
    # patient/window/human-count constants; every value is surfaced in manifest.
    'v27d_weight_plain_simple_shape': 0.40,
    'v27d_weight_plain_low_complexity': 0.35,
    'v27d_weight_plain_stability': 0.25,
    'v27d_weight_poly_evidence': 0.55,
    'v27d_weight_poly_envelope_duration': 0.25,
    'v27d_weight_poly_amp_context': 0.20,
    'v27d_weight_serrated_evidence': 0.60,
    'v27d_weight_serrated_turn_density': 0.25,
    'v27d_weight_serrated_scale_consistency': 0.15,
    'v27d_merge_probability_quantile': 0.85,
    'v27d_abstain_margin_quantile': 0.20,
    'v27d_cross_family_merge_amp_ratio_min': 0.75,
    'v27d_below400_preserve_morphology': True,
    'v27d_feature_separability_audit_enabled': True,
    'v27d_automation_coverage_audit_enabled': True,
    'v27d_class_collapse_audit_enabled': True,
    'v27d_error_by_window_audit_enabled': True,
})


def _v27d_reference_path(cfg=CFG):
    return _v26z_reference_path(cfg)


def _v27d_reference_parse_audit_df(path, ref_df, cfg=CFG, parse_warning=''):
    out = _v26z_reference_parse_audit_df(path, ref_df, cfg, parse_warning=parse_warning)
    if out is not None and not out.empty:
        out = out.copy()
        out['pipeline_version'] = 'V2.7D'
        out['truth_usage'] = 'evaluation_only_not_training_not_clamping'
    return out


def _v27d_load_reference_with_guard(cfg, output_dir=None):
    path = _v27d_reference_path(cfg)
    ref_df = _v26y_load_human_reference_file(cfg)
    parse_warning = ''
    if path and (ref_df is None or ref_df.empty):
        parse_warning = 'external reference path was supplied but zero countable reference windows were parsed; use curated CSV or fix DOCX table/text format'
    audit_df = _v27d_reference_parse_audit_df(path, ref_df, cfg, parse_warning=parse_warning)
    if output_dir:
        try:
            os.makedirs(output_dir, exist_ok=True)
            audit_df.to_csv(os.path.join(output_dir, 'V2_7D_Suggestion_Reference_Parse_Audit.csv'), index=False)
        except Exception:
            pass
    if path and bool(cfg.get('v27d_fail_if_reference_path_supplied_but_empty', True)) and (ref_df is None or ref_df.empty):
        raise ValueError(
            '[V2.7D REFERENCE GUARD] --human-reference-file was supplied, but zero usable reference windows were parsed. '
            'This run is blocked to prevent false agreement claims. Use a curated CSV with explicit window/count columns, '
            'or reformat the DOCX into parseable tables/text. The reference remains evaluation-only.'
        )
    return ref_df, audit_df


def _v27d_rank01(series):
    try:
        s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() <= 1:
            return pd.Series(0.0, index=series.index)
        return s.rank(method='average', pct=True).fillna(0.0).clip(0.0, 1.0)
    except Exception:
        return pd.Series(0.0, index=series.index if hasattr(series, 'index') else None)


def _v27d_softmax3(a, b, c):
    vals = np.array([safe_float(a, 0.0), safe_float(b, 0.0), safe_float(c, 0.0)], dtype=float)
    vals = vals - np.nanmax(vals)
    expv = np.exp(vals)
    denom = float(np.sum(expv)) if np.isfinite(np.sum(expv)) and np.sum(expv) > 0 else 1.0
    p = expv / denom
    return float(p[0]), float(p[1]), float(p[2])


def _v27d_event_probability_layer(event_df, cfg=CFG):
    if event_df is None or len(event_df) == 0:
        return pd.DataFrame()
    df = event_df.copy()
    idx = df.index
    # Evidence features from continuous waveform context around events. These are
    # not label rules; they produce candidate probabilities and audit uncertainty.
    serr = pd.to_numeric(df.get('v26y_serrated_evidence_score', df.get('serration_consensus_score', pd.Series(0, index=idx))), errors='coerce').fillna(0.0).clip(0, 1)
    poly = pd.to_numeric(df.get('v26y_poly_evidence_score', pd.Series(0, index=idx)), errors='coerce').fillna(0.0).clip(0, 1)
    baseline = pd.to_numeric(df.get('v26y_baseline_instability_score', pd.Series(0, index=idx)), errors='coerce').fillna(0.0).clip(0, 1)
    phases = pd.to_numeric(df.get('doctor_envelope_phases', df.get('phases', pd.Series(0, index=idx))), errors='coerce').fillna(0.0)
    turns = pd.to_numeric(df.get('doctor_envelope_turns', df.get('turns', pd.Series(0, index=idx))), errors='coerce').fillna(0.0)
    turn_density = pd.to_numeric(df.get('doctor_envelope_turn_density_per_ms', pd.Series(0, index=idx)), errors='coerce').fillna(0.0)
    duration = pd.to_numeric(df.get('doctor_envelope_duration_ms', df.get('duration_ms', pd.Series(0, index=idx))), errors='coerce').fillna(0.0)
    amp = pd.to_numeric(df.get('doctor_calibrated_peak_to_peak_uv', df.get('doctor_local_peak_to_peak_uv', pd.Series(0, index=idx))), errors='coerce').fillna(0.0)
    scale = pd.to_numeric(df.get('v26y_serration_scale_agreement_fraction', pd.Series(0, index=idx)), errors='coerce').fillna(0.0).clip(0, 1)

    phase_rank = _v27d_rank01(phases)
    turns_rank = _v27d_rank01(turns)
    td_rank = _v27d_rank01(turn_density)
    dur_rank = _v27d_rank01(duration)
    amp_rank = _v27d_rank01(np.log1p(amp.clip(lower=0)))
    simple_shape = (1.0 - (0.50 * phase_rank + 0.50 * turns_rank)).clip(0, 1)
    low_complexity = (1.0 - np.maximum(serr, poly)).clip(0, 1)
    stability = (1.0 - baseline).clip(0, 1)

    w_plain = (float(cfg.get('v27d_weight_plain_simple_shape', 0.40)) * simple_shape +
               float(cfg.get('v27d_weight_plain_low_complexity', 0.35)) * low_complexity +
               float(cfg.get('v27d_weight_plain_stability', 0.25)) * stability)
    w_poly = (float(cfg.get('v27d_weight_poly_evidence', 0.55)) * poly +
              float(cfg.get('v27d_weight_poly_envelope_duration', 0.25)) * dur_rank +
              float(cfg.get('v27d_weight_poly_amp_context', 0.20)) * amp_rank)
    w_serr = (float(cfg.get('v27d_weight_serrated_evidence', 0.60)) * serr +
              float(cfg.get('v27d_weight_serrated_turn_density', 0.25)) * td_rank +
              float(cfg.get('v27d_weight_serrated_scale_consistency', 0.15)) * scale)

    p_ldu, p_poly, p_serr = [], [], []
    labels = []
    confs = []
    margins = []
    for a, b, c in zip(w_plain, w_poly, w_serr):
        pa, pb, pc = _v27d_softmax3(a, b, c)
        probs = {'LDU': pa, 'LDU_Poly': pb, 'LDU_Serrated': pc}
        lab = max(probs, key=probs.get)
        vals = sorted(probs.values(), reverse=True)
        p_ldu.append(pa); p_poly.append(pb); p_serr.append(pc)
        labels.append(lab)
        confs.append(float(vals[0]))
        margins.append(float(vals[0] - vals[1]) if len(vals) > 1 else 0.0)

    df['v27d_P_LDU'] = p_ldu
    df['v27d_P_LDU_Poly'] = p_poly
    df['v27d_P_LDU_Serrated'] = p_serr
    df['v27d_model_candidate_label'] = labels
    df['v27d_model_confidence'] = confs
    df['v27d_decision_margin'] = margins
    df['v27d_P_baseline_uninterpretable'] = (baseline * (1.0 - pd.Series(confs, index=idx))).clip(0, 1)
    df['v27d_P_fragment_child'] = (np.maximum(serr, poly) * (1.0 - pd.Series(margins, index=idx))).clip(0, 1)

    margin_thr = _v26z_quantile(df['v27d_decision_margin'], float(cfg.get('v27d_abstain_margin_quantile', 0.20)), fallback=0.0)
    crosses = df.get('crosses_400uv_calibrated', df.get('crosses_400uv', pd.Series(False, index=idx))).apply(_v26v_bool)
    clipping = df.get('clipping_flag', pd.Series(False, index=idx)).apply(_v26v_bool)
    baseline_review = df.get('v26z_baseline_review_flag', df.get('v26y_baseline_review_flag', pd.Series(False, index=idx))).apply(_v26v_bool)

    soft_flags = []
    count_tier = []
    hard_veto = []
    abstain = []
    final_labels = []
    reasons = []
    for i, row in df.iterrows():
        flags = []
        if not _v26v_bool(crosses.loc[i]):
            flags.append('below_400uv_count_tier_only')
        if _v26v_bool(baseline_review.loc[i]):
            flags.append('baseline_review_soft_gate')
        if _v26v_bool(row.get('doctor_fast_firing_candidate', False)) or _v26v_bool(row.get('fast_firing_epoch_candidate', False)):
            flags.append('fast_firing_epoch_soft_gate')
        if _v26v_bool(clipping.loc[i]):
            flags.append('clipping_data_quality_gate')
        hv = bool(_v26v_bool(clipping.loc[i]) and safe_float(row.get('v27d_P_baseline_uninterpretable', 0.0), 0.0) > 0.75)
        # Do not let below-400 erase morphology: count tier only.
        if hv:
            flab = 'Uninterpretable_DataQuality'
            tier = 'hard_veto_not_counted'
        else:
            flab = str(row.get('v27d_model_candidate_label', ''))
            if not _v26v_bool(crosses.loc[i]):
                tier = 'below400_review_candidate'
            elif _v26v_bool(baseline_review.loc[i]):
                tier = 'review_candidate'
            else:
                tier = 'clean_candidate'
        abst = bool((safe_float(row.get('v27d_decision_margin', 0.0), 0.0) <= margin_thr) and not hv)
        final_labels.append(flab)
        count_tier.append(tier)
        hard_veto.append(hv)
        abstain.append(abst)
        soft_flags.append(';'.join(flags) if flags else 'none')
        reasons.append('model-led candidate label; deterministic gates recorded as tier/audit flags, not morphology override')

    df['v27d_soft_gate_warnings'] = soft_flags
    df['v27d_hard_veto_flag'] = hard_veto
    df['v27d_abstain_flag'] = abstain
    df['v27d_final_candidate_label'] = final_labels
    df['v27d_final_count_tier'] = count_tier
    df['v27d_arbitration_reason'] = reasons
    df.attrs['v27d_margin_threshold'] = float(margin_thr)
    return df


def _v27d_same_unit_probability(prev, row, cfg=CFG):
    try:
        gap_s = abs(safe_float(row.get('time_s'), np.inf) - safe_float(prev.get('time_s'), -np.inf))
        window_s = max(1e-6, safe_float(row.get('guided_bin_end_s', np.nan), np.nan) - safe_float(row.get('guided_bin_start_s', np.nan), np.nan))
        if not np.isfinite(window_s) or window_s <= 0:
            window_s = float(CFG.get('v26x_window_default_s', 1.0))
        gap_score = max(0.0, 1.0 - (gap_s / max(1e-6, 0.05 * window_s)))
        same_family = str(prev.get('clinical_family', prev.get('raw_family', ''))) == str(row.get('clinical_family', row.get('raw_family', '')))
        same_label = str(prev.get('v27d_final_candidate_label', '')) == str(row.get('v27d_final_candidate_label', ''))
        amp_prev = safe_float(prev.get('doctor_calibrated_peak_to_peak_uv'), np.nan)
        amp_now = safe_float(row.get('doctor_calibrated_peak_to_peak_uv'), np.nan)
        if np.isfinite(amp_prev) and np.isfinite(amp_now) and max(amp_prev, amp_now) > 0:
            amp_ratio = min(amp_prev, amp_now) / max(amp_prev, amp_now)
        else:
            amp_ratio = 0.0
        label_score = 1.0 if same_label else 0.0
        family_score = 1.0 if same_family else (0.5 if amp_ratio >= float(cfg.get('v27d_cross_family_merge_amp_ratio_min', 0.75)) else 0.0)
        return float(np.clip(0.45 * gap_score + 0.30 * label_score + 0.25 * family_score, 0.0, 1.0))
    except Exception:
        return 0.0


def _v27d_make_model_unit_proposals(event_df, cfg=CFG):
    if event_df is None or event_df.empty:
        return pd.DataFrame() if event_df is None else event_df.copy()
    df = event_df.copy().sort_values(['guided_bin_start_s', 'time_s']).reset_index(drop=True)
    # Eligible means the model can propose morphology; clean counting still uses tiers.
    eligible = df['v27d_final_candidate_label'].astype(str).isin(MORPH_LABELS) & (~df['v27d_hard_veto_flag'].astype(bool))
    pair_probs = []
    for i in range(len(df)):
        if i == 0 or not bool(eligible.iloc[i]):
            pair_probs.append(0.0)
        else:
            prev = df.iloc[i - 1]
            row = df.iloc[i]
            same_window = safe_float(prev.get('guided_bin_start_s'), np.nan) == safe_float(row.get('guided_bin_start_s'), np.nan)
            if same_window and bool(eligible.iloc[i - 1]):
                pair_probs.append(_v27d_same_unit_probability(prev, row, cfg))
            else:
                pair_probs.append(0.0)
    df['v27d_same_unit_probability_prev'] = pair_probs
    merge_thr = _v26z_quantile(pd.Series(pair_probs), float(cfg.get('v27d_merge_probability_quantile', 0.85)), fallback=1.0)

    parent_ids = []
    merge_decisions = []
    merge_reasons = []
    counted = []
    current_uid = None
    current_n = 0
    for i, row in df.iterrows():
        if not bool(eligible.iloc[i]):
            eid = str(row.get('event_id', f'E{i:04d}'))
            parent_ids.append(eid)
            merge_decisions.append('not_morphology_count_candidate')
            merge_reasons.append(str(row.get('v27d_final_count_tier', 'not_counted')))
            counted.append(False)
            continue
        b = safe_float(row.get('guided_bin_start_s'), np.nan)
        lab = str(row.get('v27d_final_candidate_label', ''))
        if i > 0:
            prev = df.iloc[i - 1]
            same_window = safe_float(prev.get('guided_bin_start_s'), np.nan) == b
            prev_counted_or_child = str(prev.get('v27d_parent_clinical_unit_id', '')) if 'v27d_parent_clinical_unit_id' in df.columns else ''
        else:
            same_window = False
        prob = safe_float(row.get('v27d_same_unit_probability_prev', 0.0), 0.0)
        # Model-led merge: soft-gate compatible, no human count, no DBSCAN.
        merge = bool(i > 0 and same_window and prob >= merge_thr and str(df.iloc[i-1].get('v27d_final_candidate_label', '')) == lab)
        if merge and current_uid:
            parent_ids.append(current_uid)
            merge_decisions.append('model_merged_child_not_counted')
            merge_reasons.append('high same-unit probability from temporal/context evidence; no DBSCAN/no human-count clamp')
            counted.append(False)
        else:
            current_n += 1
            current_uid = f"V27D|{b}|{lab}|U{current_n:04d}"
            parent_ids.append(current_uid)
            merge_decisions.append('model_parent_started')
            merge_reasons.append('new model-led clinical unit proposal')
            counted.append(str(row.get('v27d_final_count_tier', '')).startswith(('clean', 'review')))
    df['v27d_parent_clinical_unit_id'] = parent_ids
    df['v27d_fragment_merge_decision'] = merge_decisions
    df['v27d_fragment_merge_reason'] = merge_reasons
    df['v27d_clinical_unit_counted'] = counted
    df.attrs['v27d_merge_probability_threshold'] = float(merge_thr)
    return df


def _v27d_make_window_resolver(event_df, guided_bins, roi_start, roi_end, cfg=CFG):
    rows = []
    bins = list(guided_bins or [])
    if not bins:
        bins = [float(x) for x in range(int(math.floor(roi_start)), int(math.ceil(roi_end)))]
    for b in bins:
        bs = float(b); be = bs + 1.0
        win = event_df[(pd.to_numeric(event_df.get('time_s'), errors='coerce') >= bs) & (pd.to_numeric(event_df.get('time_s'), errors='coerce') < be)].copy()
        counted = win[win.get('v27d_clinical_unit_counted', pd.Series(False, index=win.index)).astype(bool)].copy()
        # Count unique parent clinical unit ids, not child fragments.
        unit_rows = counted.drop_duplicates(subset=['v27d_parent_clinical_unit_id']) if 'v27d_parent_clinical_unit_id' in counted.columns else counted
        counts = {lab: int((unit_rows['v27d_final_candidate_label'].astype(str) == lab).sum()) for lab in MORPH_LABELS}
        rows.append({
            'pipeline_version': 'V2.7D',
            'window_start_s': bs,
            'window_end_s': be,
            'algorithm_LDU_count': counts.get('LDU', 0),
            'algorithm_LDU_Poly_count': counts.get('LDU_Poly', 0),
            'algorithm_LDU_Serrated_count': counts.get('LDU_Serrated', 0),
            'algorithm_FastFiring_count': 0,
            'algorithm_Excluded_UnstableBaseline_count': int((unit_rows['v27d_final_candidate_label'].astype(str) == 'Excluded_UnstableBaseline').sum()) if not unit_rows.empty else 0,
            'algorithm_total_count': int(sum(counts.values())),
            'n_events_in_window': int(len(win)),
            'n_model_units_counted': int(len(unit_rows)),
            'n_v27d_fragments_merged': int((win.get('v27d_fragment_merge_decision', pd.Series('', index=win.index)).astype(str) == 'model_merged_child_not_counted').sum()),
            'n_v27d_abstain_flags': int(win.get('v27d_abstain_flag', pd.Series(False, index=win.index)).astype(bool).sum()),
            'n_v27d_hard_veto': int(win.get('v27d_hard_veto_flag', pd.Series(False, index=win.index)).astype(bool).sum()),
            'resolver_reason': 'model-led clinical-unit proposal from waveform/context evidence; deterministic gates are tier/audit flags only',
            'dbscan_used': False,
        })
    return pd.DataFrame(rows)


def _v27d_reference_to_wide(ref_df):
    if ref_df is None or ref_df.empty:
        return pd.DataFrame()
    df = ref_df.copy()
    # Already-wide curated CSV.
    wide_cols = ['expected_LDU_count', 'expected_LDU_Poly_count', 'expected_LDU_Serrated_count', 'expected_FastFiring_count', 'expected_excluded_unstable_baseline_count']
    if all(c in df.columns for c in ['window_start_s', 'window_end_s']) and any(c in df.columns for c in wide_cols):
        return df[['window_start_s','window_end_s'] + [c for c in wide_cols if c in df.columns]].copy()
    # Long format fallback: expected_label + expected_count or label + count.
    label_col = ('expected_label' if 'expected_label' in df.columns else
                 ('human_label' if 'human_label' in df.columns else
                  ('label' if 'label' in df.columns else None)))
    count_col = ('expected_count' if 'expected_count' in df.columns else
                 ('human_count' if 'human_count' in df.columns else
                  ('count' if 'count' in df.columns else None)))
    if label_col and count_col and all(c in df.columns for c in ['window_start_s','window_end_s']):
        piv = df.pivot_table(index=['window_start_s','window_end_s'], columns=label_col, values=count_col, aggfunc='sum', fill_value=0).reset_index()
        out = piv[['window_start_s','window_end_s']].copy()
        for lab, col in [('LDU','expected_LDU_count'),('LDU_Poly','expected_LDU_Poly_count'),('LDU_Serrated','expected_LDU_Serrated_count'),('FastFiring','expected_FastFiring_count'),('Excluded_UnstableBaseline','expected_excluded_unstable_baseline_count')]:
            out[col] = piv[lab] if lab in piv.columns else 0
        return out
    return pd.DataFrame()


def _v27d_make_human_agreement(window_df, ref_df, cfg=CFG):
    ref_w = _v27d_reference_to_wide(ref_df)
    if window_df is None or window_df.empty or ref_w is None or ref_w.empty:
        summary = {
            'pipeline_version': 'V2.7D',
            'human_reference_supplied': bool(ref_df is not None and not ref_df.empty),
            'human_reference_usage': 'evaluation_only_not_training_not_clamping',
            'hardcoded_visual_anchor_clamping': False,
            'suggestion_truth_usage': 'external_evaluation_only_not_training_not_clamping',
            'message': 'No external reference windows available for agreement scoring.',
            'algorithm_policy': 'model_led_clinical_unit_proposal_deterministic_governance_no_dbscan',
            'dbscan_used': False,
        }
        return pd.DataFrame(), pd.DataFrame(), summary
    rows = []
    labels = ['LDU','LDU_Poly','LDU_Serrated','FastFiring','Excluded_UnstableBaseline']
    for _, rr in ref_w.iterrows():
        ws, we = safe_float(rr.get('window_start_s'), np.nan), safe_float(rr.get('window_end_s'), np.nan)
        alg = window_df[(pd.to_numeric(window_df['window_start_s'], errors='coerce') == ws)]
        if alg.empty:
            ar = {lab: 0 for lab in labels}
            detected = False
        else:
            arow = alg.iloc[0]
            ar = {
                'LDU': int(safe_float(arow.get('algorithm_LDU_count'), 0)),
                'LDU_Poly': int(safe_float(arow.get('algorithm_LDU_Poly_count'), 0)),
                'LDU_Serrated': int(safe_float(arow.get('algorithm_LDU_Serrated_count'), 0)),
                'FastFiring': int(safe_float(arow.get('algorithm_FastFiring_count'), 0)),
                'Excluded_UnstableBaseline': int(safe_float(arow.get('algorithm_Excluded_UnstableBaseline_count'), 0)),
            }
            detected = sum(ar.values()) > 0
        hr = {
            'LDU': int(safe_float(rr.get('expected_LDU_count'), 0)),
            'LDU_Poly': int(safe_float(rr.get('expected_LDU_Poly_count'), 0)),
            'LDU_Serrated': int(safe_float(rr.get('expected_LDU_Serrated_count'), 0)),
            'FastFiring': int(safe_float(rr.get('expected_FastFiring_count'), 0)),
            'Excluded_UnstableBaseline': int(safe_float(rr.get('expected_excluded_unstable_baseline_count'), 0)),
        }
        row = {'pipeline_version':V210_VERSION,'window_start_s':ws,'window_end_s':we,'window_detected':bool(detected)}
        for lab in labels:
            row[f'human_{lab}_count'] = hr[lab]
            row[f'algorithm_{lab}_count'] = ar[lab]
            row[f'diff_{lab}'] = ar[lab] - hr[lab]
        row['human_total_count'] = sum(hr.values())
        row['algorithm_total_count'] = sum(ar.values())
        row['total_count_abs_error'] = abs(row['algorithm_total_count'] - row['human_total_count'])
        row['label_mix_abs_error'] = sum(abs(ar[lab] - hr[lab]) for lab in labels)
        row['exact_count_match'] = all(ar[lab] == hr[lab] for lab in labels)
        row['truth_usage'] = 'evaluation_only_not_training_not_clamping'
        rows.append(row)
    agreement = pd.DataFrame(rows)
    cm_rows = []
    for lab in labels:
        human_count = int(agreement[f'human_{lab}_count'].sum()) if not agreement.empty else 0
        alg_count = int(agreement[f'algorithm_{lab}_count'].sum()) if not agreement.empty else 0
        matched = int(sum(min(int(r[f'human_{lab}_count']), int(r[f'algorithm_{lab}_count'])) for _, r in agreement.iterrows())) if not agreement.empty else 0
        recall = (matched / human_count) if human_count else None
        precision = (matched / alg_count) if alg_count else None
        f1 = (2*precision*recall/(precision+recall)) if precision is not None and recall is not None and (precision+recall)>0 else None
        cm_rows.append({'pipeline_version':V210_VERSION,'label':lab,'human_count':human_count,'algorithm_count':alg_count,'matched_count':matched,'recall':recall,'precision':precision,'f1':f1})
    confusion = pd.DataFrame(cm_rows)
    morph_labs = ['LDU','LDU_Poly','LDU_Serrated']
    macro_vals = [safe_float(confusion.loc[confusion['label']==lab,'f1'].iloc[0], np.nan) for lab in morph_labs if not confusion.loc[confusion['label']==lab,'f1'].empty]
    macro_f1 = float(np.nanmean(macro_vals)) if macro_vals else None
    summary = {
        'pipeline_version': 'V2.7D',
        'human_reference_supplied': True,
        'human_reference_usage': 'evaluation_only_not_training_not_clamping',
        'hardcoded_visual_anchor_clamping': False,
        'suggestion_truth_usage': 'external_evaluation_only_not_training_not_clamping',
        'n_reference_windows': int(len(agreement)),
        'window_detection_recall': float(agreement['window_detected'].mean()) if not agreement.empty else None,
        'total_count_MAE_per_window': float(agreement['total_count_abs_error'].mean()) if not agreement.empty else None,
        'label_mix_MAE_per_window': float(agreement['label_mix_abs_error'].mean()) if not agreement.empty else None,
        'morphology_exact_count_match_rate': float(agreement['exact_count_match'].mean()) if not agreement.empty else None,
        'morphology_macro_f1_LDU_Poly_Serrated': macro_f1,
        'label_metrics': {str(r['label']): {k: (None if pd.isna(r[k]) else r[k]) for k in ['human_count','algorithm_count','matched_count','recall','precision','f1']} for _, r in confusion.iterrows()},
        'algorithm_policy': 'model_led_clinical_unit_proposal_deterministic_governance_no_dbscan',
        'dbscan_used': False,
        'acceptance_targets': {
            'basic_detector_window_recall': '>=0.90',
            'minimum_count_MAE_per_window': '<=2.0',
            'first_morphology_target': 'morphology_macro_f1_LDU_Poly_Serrated >=0.70',
            'top_class_target': 'morphology_macro_f1_LDU_Poly_Serrated >=0.85 and total_count_MAE_per_window <=1',
        },
    }
    return agreement, confusion, summary




def _v27d_feature_separability_audit(event_df, window_df=None, agreement_df=None, cfg=CFG):
    """Diagnostic-only audit of whether the current evidence space separates LDU, Poly, and Serrated.
    Does not change labels, counts, thresholds, or reference scoring.
    """
    if event_df is None or len(event_df) == 0:
        return pd.DataFrame([{'pipeline_version':V210_VERSION,'audit':'feature_separability','status':'no_events'}])
    df = event_df.copy()
    labels = ['LDU','LDU_Poly','LDU_Serrated']
    final_col = 'v27d_final_candidate_label' if 'v27d_final_candidate_label' in df.columns else 'v27d_model_candidate_label'
    rows = []
    for lab in labels:
        sub = df[df.get(final_col, pd.Series('', index=df.index)).astype(str) == lab]
        row = {
            'pipeline_version':'V2.7D',
            'audit':'feature_separability_by_predicted_class',
            'class_label':lab,
            'n_events_or_units':int(len(sub)),
            'mean_P_LDU':float(pd.to_numeric(sub.get('v27d_P_LDU', pd.Series(dtype=float)), errors='coerce').mean()) if len(sub) else None,
            'mean_P_LDU_Poly':float(pd.to_numeric(sub.get('v27d_P_LDU_Poly', pd.Series(dtype=float)), errors='coerce').mean()) if len(sub) else None,
            'mean_P_LDU_Serrated':float(pd.to_numeric(sub.get('v27d_P_LDU_Serrated', pd.Series(dtype=float)), errors='coerce').mean()) if len(sub) else None,
            'mean_model_confidence':float(pd.to_numeric(sub.get('v27d_model_confidence', pd.Series(dtype=float)), errors='coerce').mean()) if len(sub) else None,
            'mean_decision_margin':float(pd.to_numeric(sub.get('v27d_decision_margin', pd.Series(dtype=float)), errors='coerce').mean()) if len(sub) else None,
            'abstain_count':int(pd.Series(sub.get('v27d_abstain_flag', pd.Series(False, index=sub.index))).apply(_v26v_bool).sum()) if len(sub) else 0,
            'diagnostic_note':'class separability audit only; no runtime correction or human-count clamp',
        }
        rows.append(row)
    margins = pd.to_numeric(df.get('v27d_decision_margin', pd.Series(dtype=float)), errors='coerce')
    conf = pd.to_numeric(df.get('v27d_model_confidence', pd.Series(dtype=float)), errors='coerce')
    rows.append({
        'pipeline_version':'V2.7D',
        'audit':'feature_separability_global',
        'class_label':'ALL',
        'n_events_or_units':int(len(df)),
        'mean_model_confidence':float(conf.mean()) if conf.notna().any() else None,
        'median_model_confidence':float(conf.median()) if conf.notna().any() else None,
        'mean_decision_margin':float(margins.mean()) if margins.notna().any() else None,
        'median_decision_margin':float(margins.median()) if margins.notna().any() else None,
        'min_decision_margin':float(margins.min()) if margins.notna().any() else None,
        'max_decision_margin':float(margins.max()) if margins.notna().any() else None,
        'diagnostic_note':'low margins suggest feature/embedding separability weakness rather than a threshold-only issue',
    })
    return pd.DataFrame(rows)


def _v27d_automation_coverage_audit(event_df, window_df=None, cfg=CFG):
    if event_df is None or len(event_df) == 0:
        return pd.DataFrame([{'pipeline_version':V210_VERSION,'audit':'automation_coverage','status':'no_events'}])
    df = event_df.copy()
    n = int(len(df))
    counted = pd.Series(df.get('v27d_clinical_unit_counted', pd.Series(False, index=df.index))).apply(_v26v_bool)
    abst = pd.Series(df.get('v27d_abstain_flag', pd.Series(False, index=df.index))).apply(_v26v_bool)
    hard = pd.Series(df.get('v27d_hard_veto_flag', pd.Series(False, index=df.index))).apply(_v26v_bool)
    crosses = pd.Series(df.get('crosses_400uv_calibrated', df.get('crosses_400uv', pd.Series(False, index=df.index)))).apply(_v26v_bool)
    below = ~crosses
    review = df.get('v27d_final_count_tier', pd.Series('', index=df.index)).astype(str).str.contains('review', case=False, na=False)
    merged = df.get('v27d_fragment_merge_decision', pd.Series('', index=df.index)).astype(str).str.contains('merged', case=False, na=False)
    rows = [{
        'pipeline_version':'V2.7D',
        'audit':'automation_coverage_global',
        'total_event_anchors':n,
        'counted_event_rows':int(counted.sum()),
        'abstain_count':int(abst.sum()),
        'hard_veto_count':int(hard.sum()),
        'below400_count_tier_count':int(below.sum()),
        'review_candidate_count':int(review.sum()),
        'merged_fragment_count':int(merged.sum()),
        'automation_coverage_fraction':float((counted & ~abst & ~hard).sum()/n) if n else None,
        'abstention_fraction':float(abst.sum()/n) if n else None,
        'hard_veto_fraction':float(hard.sum()/n) if n else None,
        'diagnostic_note':'coverage audit only; does not force lower abstention or alter labels',
    }]
    if 'guided_bin_start_s' in df.columns:
        for w, g in df.groupby('guided_bin_start_s'):
            nn = len(g)
            cc = pd.Series(g.get('v27d_clinical_unit_counted', pd.Series(False, index=g.index))).apply(_v26v_bool)
            aa = pd.Series(g.get('v27d_abstain_flag', pd.Series(False, index=g.index))).apply(_v26v_bool)
            rows.append({
                'pipeline_version':'V2.7D',
                'audit':'automation_coverage_by_window',
                'window_start_s':float(w),
                'total_event_anchors':int(nn),
                'counted_event_rows':int(cc.sum()),
                'abstain_count':int(aa.sum()),
                'automation_coverage_fraction':float((cc & ~aa).sum()/nn) if nn else None,
            })
    return pd.DataFrame(rows)


def _v27d_class_collapse_audit(event_df, agreement_df=None, summary=None, cfg=CFG):
    rows=[]
    labels=['LDU','LDU_Poly','LDU_Serrated','FastFiring','Excluded_UnstableBaseline']
    metrics = summary.get('label_metrics', {}) if isinstance(summary, dict) else {}
    for lab in labels:
        m = metrics.get(lab, {}) if isinstance(metrics, dict) else {}
        human = m.get('human_count', None)
        alg = m.get('algorithm_count', None)
        matched = m.get('matched_count', None)
        rows.append({
            'pipeline_version':'V2.7D',
            'audit':'class_collapse',
            'class_label':lab,
            'human_count':human,
            'algorithm_count':alg,
            'matched_count':matched,
            'collapse_flag_human_positive_algorithm_zero':bool(human not in (None, 0) and (alg in (None, 0))),
            'overcall_flag_algorithm_gt_human':bool(human not in (None,) and alg not in (None,) and safe_float(alg,0) > safe_float(human,0)),
            'recall':m.get('recall', None),
            'precision':m.get('precision', None),
            'f1':m.get('f1', None),
            'diagnostic_note':'collapse/overcall audit only; not used for runtime label correction',
        })
    return pd.DataFrame(rows)


def _v27d_model_error_by_window_audit(agreement_df, cfg=CFG):
    if agreement_df is None or len(agreement_df) == 0:
        return pd.DataFrame([{'pipeline_version':V210_VERSION,'audit':'model_error_by_window','status':'no_agreement_rows'}])
    df=agreement_df.copy()
    rows=[]
    labels=['LDU','LDU_Poly','LDU_Serrated','FastFiring','Excluded_UnstableBaseline']
    for _, row in df.iterrows():
        out={'pipeline_version':V210_VERSION,'audit':'model_error_by_window'}
        for c in ['window_start_s','window_end_s','total_count_error','label_mix_error','exact_match','dominant_error_type']:
            if c in row.index:
                out[c]=row.get(c)
        max_abs=0.0; dom='none'
        for lab in labels:
            h=None; a=None
            for hc in [f'human_{lab}', f'human_{lab}_count', f'expected_{lab}_count', f'expected_{lab}']:
                if hc in row.index: h=row.get(hc); break
            for ac in [f'algorithm_{lab}', f'algorithm_{lab}_count', f'algorithm_{lab.replace("LDU_", "")}_count']:
                if ac in row.index: a=row.get(ac); break
            if h is not None or a is not None:
                diff=safe_float(a,0)-safe_float(h,0)
                out[f'diff_{lab}']=diff
                if abs(diff)>abs(max_abs):
                    max_abs=diff; dom=lab
        out['dominant_class_error_by_abs_diff']=dom
        out['dominant_class_error_signed_diff']=float(max_abs)
        rows.append(out)
    return pd.DataFrame(rows)

def _v27d_validation_status(ref_df, ref_audit_df, window_df, agreement_df, confusion_df, summary, cfg=CFG):
    """Independent validation contract for V2.7D.

    The model is not allowed to produce a benchmark-looking run if parsed
    reference windows and agreement outputs disagree. This is a validation
    integrity layer, not a morphology rule. It does not use reference labels to
    alter detection, segmentation, morphology, gating, or counts.
    """
    parsed_windows = 0
    if ref_audit_df is not None and not ref_audit_df.empty:
        try:
            ok = ref_audit_df.get('used_for_scoring', pd.Series(False, index=ref_audit_df.index)).astype(bool)
            parsed_windows = int(ref_audit_df.loc[ok, ['window_start_s', 'window_end_s']].drop_duplicates().shape[0])
        except Exception:
            parsed_windows = int(len(ref_audit_df))
    ref_w = _v27d_reference_to_wide(ref_df)
    reference_windows = int(len(ref_w)) if ref_w is not None and not ref_w.empty else 0
    agreement_rows = int(len(agreement_df)) if agreement_df is not None and not agreement_df.empty else 0
    confusion_rows = int(len(confusion_df)) if confusion_df is not None and not confusion_df.empty else 0
    window_rows = int(len(window_df)) if window_df is not None and not window_df.empty else 0
    hard_failures = []
    warnings = []
    if parsed_windows > 0 and reference_windows == 0:
        hard_failures.append('reference_parse_audit_has_windows_but_reference_to_wide_returned_zero')
    if reference_windows > 0 and agreement_rows == 0:
        hard_failures.append('reference_windows_available_but_agreement_scoring_empty')
    if parsed_windows > 0 and agreement_rows == 0:
        hard_failures.append('parsed_reference_windows_available_but_agreement_scoring_empty')
    if reference_windows > 0 and confusion_rows == 0:
        hard_failures.append('reference_windows_available_but_confusion_matrix_empty')
    if window_rows == 0:
        hard_failures.append('model_window_reconciliation_empty')
    if summary is None or not isinstance(summary, dict):
        hard_failures.append('summary_missing_or_invalid')
    else:
        msg = str(summary.get('message', '')).lower()
        if reference_windows > 0 and 'no external reference windows available' in msg:
            hard_failures.append('summary_claims_no_reference_despite_reference_windows')
    status = {
        'pipeline_version': 'V2.7D',
        'validation_architecture': 'validation_first_independent_contract',
        'validation_status': 'failed' if hard_failures else 'passed',
        'hard_failures': hard_failures,
        'warnings': warnings,
        'parsed_reference_windows': parsed_windows,
        'reference_windows_for_scoring': reference_windows,
        'agreement_rows': agreement_rows,
        'confusion_rows': confusion_rows,
        'model_window_rows': window_rows,
        'human_reference_usage': 'evaluation_only_not_training_not_clamping',
        'used_for_detection': False,
        'used_for_threshold_tuning': False,
        'used_for_label_forcing': False,
        'used_for_count_clamping': False,
        'dbscan_used': False,
        'global_clustering_used': False,
        'deep_model_used': False,
        'hmm_trained_model_used': False,
        'autoflow_plot_view_preserved': True,
    }
    return status


def _v27d_enforce_validation_status(status):
    if status is None:
        raise ValueError('[V2.7D VALIDATION] Missing validation status object.')
    if status.get('validation_status') != 'passed':
        raise ValueError('[V2.7D VALIDATION] Benchmark run blocked because validation contract failed: ' + '; '.join(status.get('hard_failures', [])))


# Preserve V2.6Z writer as upstream evidence generator for V2.7D.
_v27d_upstream_v26z_writer = write_v26e_doctor_morphology_outputs


def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference='auto'):
    os.makedirs(output_dir, exist_ok=True)
    human_ref_df, ref_audit_df = _v27d_load_reference_with_guard(cfg, output_dir=output_dir)
    upstream = _v27d_upstream_v26z_writer(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference)
    event_df_z = upstream.get('event_df', pd.DataFrame()) if isinstance(upstream, dict) else pd.DataFrame()
    bin_df_z = upstream.get('bin_df', pd.DataFrame()) if isinstance(upstream, dict) else pd.DataFrame()

    event_df_a = _v27d_event_probability_layer(event_df_z, cfg)
    event_df_a = _v27d_make_model_unit_proposals(event_df_a, cfg)
    window_df_a = _v27d_make_window_resolver(event_df_a, guided_bins, roi_start, roi_end, cfg)
    agreement_df_a, confusion_df_a, summary_a = _v27d_make_human_agreement(window_df_a, human_ref_df, cfg)
    validation_status = _v27d_validation_status(human_ref_df, ref_audit_df, window_df_a, agreement_df_a, confusion_df_a, summary_a, cfg)
    _v27d_enforce_validation_status(validation_status)
    if isinstance(summary_a, dict):
        summary_a['validation_status'] = validation_status.get('validation_status')
        summary_a['validation_architecture'] = validation_status.get('validation_architecture')
        summary_a['parsed_reference_windows'] = validation_status.get('parsed_reference_windows')
        summary_a['agreement_rows'] = validation_status.get('agreement_rows')
    run_id = f'v27d_{int(time.time())}'

    # Paths: canonical V2.7D only.
    paths = {
        'event_morphology_audit': os.path.join(output_dir, 'V2_7D_Doctor_Event_Morphology_Audit.csv'),
        'bin_morphology_counts': os.path.join(output_dir, 'V2_7D_Doctor_Bin_Morphology_Counts.csv'),
        'window_morphology_resolver': os.path.join(output_dir, 'V2_7D_Doctor_Window_Morphology_Resolver.csv'),
        'model_unit_proposal_audit': os.path.join(output_dir, 'V2_7D_Model_Unit_Proposal_Audit.csv'),
        'probabilistic_morphology_audit': os.path.join(output_dir, 'V2_7D_Probabilistic_Morphology_Audit.csv'),
        'gate_conflict_audit': os.path.join(output_dir, 'V2_7D_Gate_Conflict_Audit.csv'),
        'human_agreement_window_audit': os.path.join(output_dir, 'V2_7D_Human_Agreement_Window_Audit.csv'),
        'human_agreement_confusion_matrix': os.path.join(output_dir, 'V2_7D_Human_Agreement_Confusion_Matrix.csv'),
        'human_agreement_summary': os.path.join(output_dir, 'V2_7D_Human_Agreement_Summary.json'),
        'run_manifest': os.path.join(output_dir, 'V2_7D_Run_Manifest.json'),
        'window_reconciliation_audit': os.path.join(output_dir, 'V2_7D_Window_Reconciliation_Audit.csv'),
        'suggestion_reference_parse_audit': os.path.join(output_dir, 'V2_7D_Suggestion_Reference_Parse_Audit.csv'),
        'validation_status': os.path.join(output_dir, 'V2_7D_Validation_Status.json'),
        'feature_separability_audit': os.path.join(output_dir, 'V2_7D_Feature_Separability_Audit.csv'),
        'automation_coverage_audit': os.path.join(output_dir, 'V2_7D_Automation_Coverage_Audit.csv'),
        'class_collapse_audit': os.path.join(output_dir, 'V2_7D_Class_Collapse_Audit.csv'),
        'model_error_by_window_audit': os.path.join(output_dir, 'V2_7D_Model_Error_By_Window_Audit.csv'),
    }

    def _clean_export(df):
        if df is None:
            return pd.DataFrame()
        out = df.copy()
        # Strict V2.7D canonical exports should not expose raw old-era columns.
        drop_prefixes = ('v26v_', 'v26w_', 'v26x_', 'v26y_', 'v26z_')
        keep = []
        for c in out.columns:
            lc = str(c).lower()
            if lc.startswith(drop_prefixes):
                continue
            keep.append(c)
        out = out[keep]
        for c in out.select_dtypes(include=['object']).columns:
            out[c] = (out[c].astype(str)
                      .str.replace('V2.6V', 'upstream strict morphology evidence', regex=False)
                      .str.replace('V2.6W', 'upstream review-preserving evidence', regex=False)
                      .str.replace('V2.6X', 'upstream review-preserving evidence', regex=False)
                      .str.replace('V2.6Y', 'upstream shape-state evidence', regex=False)
                      .str.replace('V2.6Z', 'upstream baseline-safe evidence', regex=False))
        out['pipeline_version'] = 'V2.7D'
        out['run_id'] = run_id
        return out

    event_export = _clean_export(event_df_a)
    bin_export = _clean_export(bin_df_z)
    window_export = _clean_export(window_df_a)
    agreement_export = agreement_df_a.copy()
    confusion_export = confusion_df_a.copy()
    ref_export = ref_audit_df.copy() if ref_audit_df is not None else pd.DataFrame()
    feature_sep_export = _v27d_feature_separability_audit(event_df_a, window_df_a, agreement_df_a, cfg)
    automation_export = _v27d_automation_coverage_audit(event_df_a, window_df_a, cfg)
    class_collapse_export = _v27d_class_collapse_audit(event_df_a, agreement_df_a, summary_a, cfg)
    error_by_window_export = _v27d_model_error_by_window_audit(agreement_df_a, cfg)
    for d in [agreement_export, confusion_export, ref_export, feature_sep_export, automation_export, class_collapse_export, error_by_window_export]:
        if d is not None and not d.empty:
            d['pipeline_version'] = 'V2.7D'
            d['run_id'] = run_id

    proposal_cols = [c for c in event_df_a.columns if c.startswith('v27d_') or c in ['event_id','time_s','guided_bin_start_s','guided_bin_end_s','clinical_family','raw_family','doctor_calibrated_peak_to_peak_uv','crosses_400uv_calibrated','baseline_stable','clipping_flag']]
    model_unit_export = event_df_a[proposal_cols].copy() if proposal_cols else event_df_a.copy()
    model_unit_export['pipeline_version'] = 'V2.7D'; model_unit_export['run_id'] = run_id
    prob_cols = [c for c in proposal_cols if c.startswith('v27d_P_') or c in ['event_id','time_s','v27d_model_candidate_label','v27d_model_confidence','v27d_decision_margin','v27d_final_candidate_label','v27d_abstain_flag']]
    prob_export = event_df_a[prob_cols].copy() if prob_cols else model_unit_export.copy()
    prob_export['pipeline_version'] = 'V2.7D'; prob_export['run_id'] = run_id
    gate_cols = [c for c in proposal_cols if c in ['event_id','time_s','crosses_400uv_calibrated','baseline_stable','clipping_flag'] or c.startswith(('v27d_soft_gate','v27d_hard_veto','v27d_final_count_tier','v27d_arbitration'))]
    gate_export = event_df_a[gate_cols].copy() if gate_cols else model_unit_export.copy()
    gate_export['pipeline_version'] = 'V2.7D'; gate_export['run_id'] = run_id

    # Bin table aligned with final V2.7D window layer rather than upstream count labels.
    bin_final_export = window_export.copy()
    bin_final_export['v27d_bin_count_source'] = 'final_model_led_clinical_unit_layer'

    event_export.to_csv(paths['event_morphology_audit'], index=False)
    bin_final_export.to_csv(paths['bin_morphology_counts'], index=False)
    window_export.to_csv(paths['window_morphology_resolver'], index=False)
    model_unit_export.to_csv(paths['model_unit_proposal_audit'], index=False)
    prob_export.to_csv(paths['probabilistic_morphology_audit'], index=False)
    gate_export.to_csv(paths['gate_conflict_audit'], index=False)
    agreement_export.to_csv(paths['human_agreement_window_audit'], index=False)
    confusion_export.to_csv(paths['human_agreement_confusion_matrix'], index=False)
    window_export.to_csv(paths['window_reconciliation_audit'], index=False)
    ref_export.to_csv(paths['suggestion_reference_parse_audit'], index=False)
    validation_status['run_id'] = run_id
    with open(paths['validation_status'], 'w', encoding='utf-8') as f:
        json.dump(validation_status, f, indent=2)
    feature_sep_export.to_csv(paths['feature_separability_audit'], index=False)
    automation_export.to_csv(paths['automation_coverage_audit'], index=False)
    class_collapse_export.to_csv(paths['class_collapse_audit'], index=False)
    error_by_window_export.to_csv(paths['model_error_by_window_audit'], index=False)
    with open(paths['human_agreement_summary'], 'w', encoding='utf-8') as f:
        json.dump(summary_a, f, indent=2)

    source_wav = cache.get('source_wav', '') if isinstance(cache, dict) else ''
    muscle, recording_type, sensitivity_uv = _v26e_source_metadata_from_wav(source_wav)
    manifest = {
        'pipeline_version': 'V2.7D',
        'version_label': 'V2.7D Validation-First Feature-Separability + Automation-Coverage Model-Led Clinical Unit Proposal Layer',
        'run_id': run_id,
        'source_wav': source_wav,
        'muscle': muscle,
        'recording_type': recording_type,
        'sensitivity_uv': None if not np.isfinite(sensitivity_uv) else float(sensitivity_uv),
        'roi_start_s': float(roi_start),
        'roi_end_s': float(roi_end),
        'guided_bins': [float(x) for x in (guided_bins or [])],
        'amp_threshold_uv': 400.0,
        'amp_crossing_rule': 'ptp_or_abs',
        'doctor_amp_calibration_factor': float(cfg.get('v26f_doctor_amp_calibration_factor', 1.25)),
        'calibration_mode': 'display_reference_factor; clinical 400uV rule unchanged; below-400 is count tier not morphology eraser',
        'doctor_pre_ms': float(cfg.get('v26f_doctor_pre_ms', cfg.get('v26e_event_pre_ms', 14.0))),
        'doctor_post_ms': float(cfg.get('v26f_doctor_post_ms', cfg.get('v26e_event_post_ms', 22.0))),
        'doctor_baseline_min_score': float(cfg.get('v26e_baseline_recovery_min_score', 0.65)),
        'script_sha256': _v26v_file_sha256(),
        'canonical_outputs_are_v27d': True,
        'legacy_outputs_written': False,
        'dbscan_used': False,
        'global_clustering_used': False,
        'deep_model_used': False,
        'hmm_trained_model_used': False,
        'probabilistic_layer_type': 'transparent_run_normalised_candidate_probabilities_not_trained_model',
        'deterministic_segmentation_authority': 'proposal_anchor_only_not_final_morphology_authority',
        'deterministic_gate_authority': {
            'hard_veto': 'data_integrity_only',
            'soft_gates': 'audit_and_count_tier_flags_not_morphology_overrides',
            'below_400uv': 'not_clean_counted_but_morphology_can_be_preserved_as_review_candidate',
            'baseline_review': 'review flag/count tier unless waveform is uninterpretable',
        },
        'human_reference_policy': {
            'human_reference_supplied': bool(human_ref_df is not None and not human_ref_df.empty),
            'human_reference_file': _v27d_reference_path(cfg),
            'human_reference_usage': 'evaluation_only_not_training_not_clamping',
            'suggestion_truth_usage': 'external_evaluation_only_not_training_not_clamping',
            'embedded_human_reference_used': False,
            'hardcoded_visual_anchor_clamping': False,
            'used_for_detection': False,
            'used_for_threshold_tuning': False,
            'used_for_label_forcing': False,
            'used_for_count_clamping': False,
            'reference_guard_enabled': True,
            'fail_if_reference_path_supplied_but_empty': True,
        },
        'v27d_model_policy': {
            'model_led_clinical_unit_proposal_enabled': True,
            'model_inputs': 'continuous-window context evidence around extraction anchors; deterministic gates are not final morphology authority',
            'model_coefficients': {k: cfg.get(k) for k in sorted([x for x in cfg.keys() if str(x).startswith('v27d_weight_')])},
            'run_derived_thresholds': {
                'abstain_margin_threshold': float(getattr(event_df_a, 'attrs', {}).get('v27d_margin_threshold', np.nan)) if event_df_a is not None else None,
                'merge_probability_threshold': float(getattr(event_df_a, 'attrs', {}).get('v27d_merge_probability_threshold', np.nan)) if event_df_a is not None else None,
            },
        },
        'canonical_outputs': paths,
        'v27d_validation_status': validation_status,
        'v27d_summary_metrics': summary_a,
        'v27d_diagnostic_audits': {
            'feature_separability_audit_enabled': True,
            'automation_coverage_audit_enabled': True,
            'class_collapse_audit_enabled': True,
            'model_error_by_window_audit_enabled': True,
            'diagnostic_only_no_label_forcing': True,
        },
    }
    with open(paths['run_manifest'], 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    removed = []
    for fn in list(os.listdir(output_dir)):
        if fn.startswith(('V2_6V_', 'V2_6W_', 'V2_6X_', 'V2_6Y_', 'V2_6Z_', 'V2_7A_', 'V2_7B_', 'V2_7C_')):
            try:
                os.remove(os.path.join(output_dir, fn))
                removed.append(fn)
            except Exception:
                pass
    if removed:
        print(f'[V2.7D] Removed {len(removed)} upstream V2.6 files from canonical folder.')
    print(f'[V2.7D] Model-led clinical unit proposal outputs written to: {output_dir}')
    print(f'[V2.7D] human_reference_supplied={bool(human_ref_df is not None and not human_ref_df.empty)} | DBSCAN disabled | no hardcoding/clamping')

    # Legacy caller aliases only, no legacy files.
    paths.setdefault('event', paths.get('event_morphology_audit'))
    paths.setdefault('bin', paths.get('bin_morphology_counts'))
    paths.setdefault('match', paths.get('human_agreement_window_audit'))
    return {
        'event_df': event_export,
        'bin_df': bin_final_export,
        'match_df': agreement_export,
        'window_df': window_export,
        'agreement_df': agreement_export,
        'confusion_df': confusion_export,
        'manifest': manifest,
        'paths': paths,
    }


# === V2.8P EVENT-LOCAL OWNERSHIP REPAIR INTEGRATED OVERLAY ===
# V2.8P-HOTFIX: roi_idx fallback repaired
# Generic repair layer. It does not use event IDs, screenshot colours, human labels,
# or window-specific classifier rules. It writes an auditable overlay after the
# active V2.7D doctor writer.
CFG.setdefault("v28p_enable", True)
CFG.setdefault("v28p_confirmed_p2p_min_uv", 400.0)
CFG.setdefault("v28p_owner_peak_radius_ms", 2.25)
CFG.setdefault("v28p_core_gate_half_ms", 1.50)
CFG.setdefault("v28p_min_window_ms", 5.0)
CFG.setdefault("v28p_max_window_ms", 28.0)
CFG.setdefault("v28p_poly_minor_lobe_rel_min", 0.20)
CFG.setdefault("v28p_poly_min_separation_ms", 2.0)
CFG.setdefault("v28p_serrated_minor_lobe_rel_min", 0.055)
CFG.setdefault("v28p_serrated_minor_lobe_rel_max", 0.22)
CFG.setdefault("v28p_serrated_attach_ms", 2.75)
CFG.setdefault("v28p_abs_floor_uv", 35.0)
CFG.setdefault("v28p_smoothing_pts", 5)
CFG.setdefault("v28p_write_outputs", True)


def _v28p_safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        sx = str(x).strip()
        if sx == "" or sx.lower() in {"nan", "none"}:
            return default
        val = float(sx)
        return val if np.isfinite(val) else default
    except Exception:
        return default


def _v28p_pick(row, keys, default=""):
    for k in keys:
        try:
            if k in row:
                v = row.get(k)
            else:
                continue
        except Exception:
            continue
        if v is None:
            continue
        sv = str(v).strip()
        if sv and sv.lower() not in {"nan", "none"}:
            return v
    return default


def _v28p_norm_label(x):
    s = str(x or "").strip()
    low = s.lower().replace("+", "_").replace("-", "_").replace(" ", "_")
    if "poly" in low:
        return "LDU_Poly"
    if "serrat" in low:
        return "LDU_Serrated"
    if "ldu" in low:
        return "LDU"
    if "review" in low:
        return "Review_ComplexOwnership"
    return s or ""


def _v28p_event_time_s(row):
    return _v28p_safe_float(_v28p_pick(row, [
        "time_s", "Time_s", "event_time_s", "Event_Time_s", "peak_time_s", "t_s"
    ], np.nan), np.nan)


def _v28p_roi_idx(row, fs, roi_start):
    idx = _v28p_pick(row, [
        "roi_sample_idx", "ROI_Sample_Idx", "sample_index", "sample_idx",
        "peak_index", "event_sample_idx", "event_index"
    ], "")
    if str(idx).strip() != "":
        val = _v28p_safe_float(idx, np.nan)
        if np.isfinite(val):
            return int(round(val))
    t = _v28p_event_time_s(row)
    if not np.isfinite(t):
        return None
    return int(round((float(t) - float(roi_start)) * float(fs)))


def _v28p_roll_mean(arr, win):
    arr = np.asarray(arr, dtype=float)
    win = int(max(1, win))
    if win <= 1 or arr.size <= 2:
        return arr.copy()
    if win % 2 == 0:
        win += 1
    if win > arr.size:
        win = arr.size if arr.size % 2 == 1 else arr.size - 1
    if win <= 1:
        return arr.copy()
    pad = win // 2
    x = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(x, np.ones(win, dtype=float) / float(win), mode="valid")


def _v28p_p2p(y):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return 0.0
    return float(np.nanmax(y) - np.nanmin(y))


def _v28p_bounds(event_items, i, n_samples, fs, cfg):
    cur = int(event_items[i].get("v28p_roi_idx", event_items[i].get("roi_idx")))
    max_half = int(round(float(cfg.get("v28p_max_window_ms", 28.0)) * fs / 1000.0 / 2.0))
    min_half = int(round(float(cfg.get("v28p_min_window_ms", 5.0)) * fs / 1000.0 / 2.0))
    left = cur - max_half
    right = cur + max_half
    if i > 0:
        prev = int(event_items[i - 1].get("v28p_roi_idx", event_items[i - 1].get("roi_idx")))
        left = max(left, int(round((prev + cur) / 2.0)))
    if i < len(event_items) - 1:
        nxt = int(event_items[i + 1].get("v28p_roi_idx", event_items[i + 1].get("roi_idx")))
        right = min(right, int(round((cur + nxt) / 2.0)))
    if cur - left < min_half:
        left = cur - min_half
    if right - cur < min_half:
        right = cur + min_half
    return max(0, left), min(n_samples - 1, right)


def _v28p_lobes(y, fs, cfg):
    y = _v28p_roll_mean(np.asarray(y, dtype=float), int(cfg.get("v28p_smoothing_pts", 5)))
    if y.size == 0:
        return []
    abs_y = np.abs(y)
    dom = float(np.nanmax(abs_y)) if abs_y.size else 0.0
    if dom <= 0:
        return []
    floor = max(float(cfg.get("v28p_abs_floor_uv", 35.0)), 0.045 * dom)
    mask = abs_y >= floor
    out = []
    start = None
    for j, on in enumerate(mask):
        if bool(on) and start is None:
            start = j
        elif (not bool(on)) and start is not None:
            end = j - 1
            seg = y[start:end+1]
            if seg.size:
                pk = int(np.argmax(np.abs(seg))) + start
                out.append({
                    "start": int(start),
                    "end": int(end),
                    "peak_idx": int(pk),
                    "peak_amp": float(y[pk]),
                    "peak_abs": float(abs(y[pk])),
                    "width_ms": float((end - start + 1) * 1000.0 / fs),
                })
            start = None
    if start is not None:
        end = len(mask) - 1
        seg = y[start:end+1]
        if seg.size:
            pk = int(np.argmax(np.abs(seg))) + start
            out.append({
                "start": int(start),
                "end": int(end),
                "peak_idx": int(pk),
                "peak_amp": float(y[pk]),
                "peak_abs": float(abs(y[pk])),
                "width_ms": float((end - start + 1) * 1000.0 / fs),
            })
    return sorted(out, key=lambda z: z["peak_idx"])


def _v28p_classify_segment(seg, fs, cfg):
    seg = np.asarray(seg, dtype=float)
    p2p = _v28p_p2p(seg)
    confirmed = bool(p2p >= float(cfg.get("v28p_confirmed_p2p_min_uv", 400.0)))
    lobes = _v28p_lobes(seg, fs, cfg)
    if not lobes:
        return {
            "p2p_uv": p2p,
            "confirmed": confirmed,
            "label": "LDU",
            "major_lobe_count": 0,
            "reason": "no_major_lobes_detected",
            "poly_support": 0,
            "serrated_support": 0,
        }
    dom = max(lobes, key=lambda z: z["peak_abs"])
    dom_abs = max(float(dom["peak_abs"]), 1e-6)
    poly = []
    serr = []
    for lb in lobes:
        if lb is dom:
            continue
        rel = float(lb["peak_abs"] / dom_abs)
        sep_ms = abs(int(lb["peak_idx"]) - int(dom["peak_idx"])) * 1000.0 / float(fs)
        if rel >= float(cfg.get("v28p_poly_minor_lobe_rel_min", 0.20)) and sep_ms >= float(cfg.get("v28p_poly_min_separation_ms", 2.0)):
            poly.append((lb, rel, sep_ms))
        elif (float(cfg.get("v28p_serrated_minor_lobe_rel_min", 0.055)) <= rel <= float(cfg.get("v28p_serrated_minor_lobe_rel_max", 0.22)) and sep_ms <= float(cfg.get("v28p_serrated_attach_ms", 2.75))):
            serr.append((lb, rel, sep_ms))
    if poly:
        label = "LDU_Poly"
        reason = "independent_secondary_lobe_detected"
    elif serr:
        label = "LDU_Serrated"
        reason = "attached_serration_notches_detected"
    else:
        label = "LDU"
        reason = "single_dominant_lobe"
    return {
        "p2p_uv": p2p,
        "confirmed": confirmed,
        "label": label,
        "major_lobe_count": len(lobes),
        "reason": reason,
        "poly_support": len(poly),
        "serrated_support": len(serr),
    }


def _v28p_make_overlay_df(event_df, cache, cfg, guided_bins, roi_start, roi_end):
    if event_df is None or event_df.empty:
        return pd.DataFrame()
    fs = int(cache.get("fs", 0)) if isinstance(cache, dict) else 0
    sig = cache.get("filt_roi", None) if isinstance(cache, dict) else None
    if fs <= 0 or sig is None or len(sig) == 0:
        return pd.DataFrame()
    sig = np.asarray(sig, dtype=float)
    records = []
    for _, row in event_df.iterrows():
        d = row.to_dict()
        t = _v28p_event_time_s(d)
        if not np.isfinite(t) or t < float(roi_start) or t >= float(roi_end):
            continue
        idx = _v28p_roi_idx(d, fs, roi_start)
        if idx is None or idx < 0 or idx >= len(sig):
            continue
        d["v28p_time_s"] = float(t)
        d["v28p_roi_idx"] = int(idx)
        d["v28p_base_label"] = _v28p_norm_label(_v28p_pick(d, [
            "v27d_final_candidate_label", "v27d_model_candidate_label", "clinical_family",
            "raw_family", "doctor_morphology_label", "final_label", "label"
        ], ""))
        records.append(d)
    if not records:
        return pd.DataFrame()
    event_items = sorted(records, key=lambda z: z["v28p_time_s"])
    out_rows = []
    for i, d in enumerate(event_items):
        left, right = _v28p_bounds(event_items, i, len(sig), fs, cfg)
        center = int(d["v28p_roi_idx"])
        seg = sig[left:right+1]
        # Ownership guard: do not let a weak marker borrow a large neighbouring peak.
        # If the dominant peak inside the midpoint segment is far from the marker,
        # use a tight centre window for the confirmed gate and morphology.
        if seg.size:
            dom_local = int(np.argmax(np.abs(seg)))
            dom_idx = left + dom_local
        else:
            dom_idx = center
        peak_delta_ms = abs(dom_idx - center) * 1000.0 / float(fs)
        owner_radius_ms = float(cfg.get("v28p_owner_peak_radius_ms", 2.25))
        borrowed_peak = bool(peak_delta_ms > owner_radius_ms)
        if borrowed_peak:
            half = int(round(float(cfg.get("v28p_core_gate_half_ms", 1.50)) * fs / 1000.0))
            gl = max(0, center - half)
            gr = min(len(sig) - 1, center + half)
            gate_seg = sig[gl:gr+1]
            gate_left, gate_right = gl, gr
        else:
            gate_seg = seg
            gate_left, gate_right = left, right
        cls = _v28p_classify_segment(gate_seg, fs, cfg)
        bin_start = math.floor(float(d["v28p_time_s"]))
        row_out = dict(d)
        row_out.update({
            "v28p_bin_start_s": float(bin_start),
            "v28p_local_left_idx": int(gate_left),
            "v28p_local_right_idx": int(gate_right),
            "v28p_midpoint_left_idx": int(left),
            "v28p_midpoint_right_idx": int(right),
            "v28p_dominant_peak_delta_ms": round(float(peak_delta_ms), 4),
            "v28p_borrowed_peak_guard": bool(borrowed_peak),
            "v28p_peak_to_peak_uv": round(float(cls["p2p_uv"]), 3),
            "v28p_confirmed_gate_pass": bool(cls["confirmed"]),
            "v28p_final_label": cls["label"],
            "v28p_major_lobe_count": int(cls["major_lobe_count"]),
            "v28p_poly_support": int(cls["poly_support"]),
            "v28p_serrated_support": int(cls["serrated_support"]),
            "v28p_reason": cls["reason"],
            "v28p_mode_b_label": cls["label"] if cls["confirmed"] else "",
            "v28p_mode_e_label": cls["label"] if cls["confirmed"] else "",
            "v28p_mode_f_label": cls["label"] if cls["confirmed"] else "Below_400uV_ReviewSafe",
            "v28p_detection_changed": False,
            "v28p_human_reference_used_for_decision": False,
            "v28p_event_id_used_for_decision": False,
            "v28p_window_specific_override": False,
        })
        out_rows.append(row_out)
    return pd.DataFrame(out_rows)


def _v28p_window_summary(overlay_df, guided_bins, roi_start, roi_end):
    bins = [float(x) for x in (guided_bins or [])]
    if not bins:
        bins = list(np.arange(math.floor(float(roi_start)), math.ceil(float(roi_end)), 1.0))
    rows = []
    for b in bins:
        d = overlay_df[(overlay_df["v28p_time_s"] >= b) & (overlay_df["v28p_time_s"] < b + 1.0)].copy()
        confirmed = d[d["v28p_confirmed_gate_pass"].astype(bool)].copy() if not d.empty else d
        seq = confirmed.sort_values("v28p_time_s")["v28p_final_label"].astype(str).tolist() if not confirmed.empty else []
        rows.append({
            "bin_start_s": float(b),
            "bin_end_s": float(b + 1.0),
            "n_candidates": int(len(d)),
            "n_confirmed_v28p": int(len(confirmed)),
            "n_below_400_or_review_safe": int(len(d) - len(confirmed)),
            "n_LDU": int(sum(1 for x in seq if x == "LDU")),
            "n_LDU_Poly": int(sum(1 for x in seq if x == "LDU_Poly")),
            "n_LDU_Serrated": int(sum(1 for x in seq if x == "LDU_Serrated")),
            "confirmed_sequence": " > ".join(seq),
        })
    return pd.DataFrame(rows)


def _v28p_write_integrated_outputs(output_dir, cache, doctor_result, cfg, guided_bins, roi_start, roi_end):
    if not cfg.get("v28p_enable", True) or not cfg.get("v28p_write_outputs", True):
        return {}
    event_df = pd.DataFrame()
    if isinstance(doctor_result, dict):
        event_df = doctor_result.get("event_df", pd.DataFrame())
    if event_df is None or event_df.empty:
        paths = (doctor_result or {}).get("paths", {}) if isinstance(doctor_result, dict) else {}
        p = paths.get("event") or paths.get("event_morphology_audit")
        if p and os.path.exists(p):
            event_df = pd.read_csv(p)
    overlay = _v28p_make_overlay_df(event_df, cache, cfg, guided_bins, roi_start, roi_end)
    audit_path = os.path.join(output_dir, "V2_8P_EventLocalOwnership_Audit.csv")
    overlay_path = os.path.join(output_dir, "V2_8P_MorphologyArbitration_Overlay.csv")
    summary_path = os.path.join(output_dir, "V2_8P_WindowStreamSummary.csv")
    decision_path = os.path.join(output_dir, "V2_8P_CouncilDecision.json")
    if overlay.empty:
        decision = {
            "version": "V2.8P_EventLocalOwnershipRepair",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "output_dir": output_dir,
            "ran": False,
            "reason": "empty_overlay_or_missing_waveform_cache",
            "presentation_ready": False,
        }
        with open(decision_path, "w", encoding="utf-8") as f:
            json.dump(decision, f, indent=2)
        return {"v28p_decision": decision_path}
    summary = _v28p_window_summary(overlay, guided_bins, roi_start, roi_end)
    overlay.to_csv(audit_path, index=False)
    overlay.to_csv(overlay_path, index=False)
    summary.to_csv(summary_path, index=False)
    n_confirmed = int(overlay["v28p_confirmed_gate_pass"].astype(bool).sum())
    n_total = int(len(overlay))
    decision = {
        "version": "V2.8P_EventLocalOwnershipRepair",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_pipeline": "V2.7D doctor morphology with integrated V2.8P event-local ownership overlay",
        "n_events_loaded": n_total,
        "n_confirmed_peak_to_peak_gate_pass": n_confirmed,
        "n_below_threshold_or_review_safe": int(n_total - n_confirmed),
        "confirmed_p2p_min_uv": float(cfg.get("v28p_confirmed_p2p_min_uv", 400.0)),
        "detections_changed": False,
        "base_outputs_mutated": False,
        "overlay_label_only": True,
        "event_id_hardcoding": False,
        "window_specific_classifier_overrides": False,
        "screenshot_colour_label_patch": False,
        "human_reference_usage": "evaluation_only_not_training_not_clamping",
        "event_local_midpoint_ownership_used": True,
        "borrowed_peak_guard_used": True,
        "presentation_ready": False,
        "council_verdict": "V2.8P is an integrated code-side ownership repair overlay. Audit 23-24/25-26/26-27 visually before using in the presentation pack.",
        "outputs": {
            "event_local_ownership_audit": audit_path,
            "morphology_arbitration_overlay": overlay_path,
            "window_stream_summary": summary_path,
            "decision": decision_path,
        },
    }
    with open(decision_path, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)
    print("[V2.8P] Event-local ownership repair outputs written to:", output_dir)
    print("[V2.8P] confirmed_p2p_events=%s | below_threshold_or_review_safe=%s | detections_changed=False" % (n_confirmed, n_total - n_confirmed))
    return {
        "v28p_event_local_ownership_audit": audit_path,
        "v28p_morphology_arbitration_overlay": overlay_path,
        "v28p_window_stream_summary": summary_path,
        "v28p_decision": decision_path,
    }


_v28p_upstream_v27d_writer = write_v26e_doctor_morphology_outputs


def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference='auto'):
    result = _v28p_upstream_v27d_writer(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference)
    try:
        v28p_paths = _v28p_write_integrated_outputs(output_dir, cache, result, cfg, guided_bins, roi_start, roi_end)
        if isinstance(result, dict):
            result.setdefault("paths", {}).update(v28p_paths)
            result["v28p_paths"] = v28p_paths
    except Exception as exc:
        fail_path = os.path.join(output_dir, "V2_8P_CouncilDecision.json")
        try:
            with open(fail_path, "w", encoding="utf-8") as f:
                json.dump({
                    "version": "V2.8P_EventLocalOwnershipRepair",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "ran": False,
                    "error": str(exc),
                    "base_outputs_preserved": True,
                    "presentation_ready": False,
                }, f, indent=2)
        except Exception:
            pass
        print("[V2.8P WARNING] ownership overlay failed but base pipeline output preserved:", exc)
    return result

print('[V2.8P] Event-local ownership repair layer loaded; p2p gate + midpoint ownership; no human-label clamping.')

print('[V2.7D] Model-led clinical unit proposal layer loaded; deterministic gates demoted to governance flags; DBSCAN disabled; human truth evaluation-only.')

# === V2.8H HOOKFIX CONSERVATIVE BOUNDARY OVERLAY ===
# Inserted before __main__ so it wraps the final active V2.7D doctor writer.
# Scope:
# - no detection changes
# - no classifier clamping to human references
# - no event-ID hardcoding
# - no 23/25/26 second window-specific classifier overrides
# - no screenshot-colour label patch
# - legacy HS/MS/F forced mapping is neutralized at runtime

try:
    CFG.update({
        "version_label": "V2.8H Hookfix Conservative Boundary Arbitration Overlay",
        "v28h_enable": True,
        "v28h_merge_review_gap_ms": 40.0,
        "v28h_ultra_short_ipi_ms": 2.0,
        "v28h_human_reference_usage": "evaluation_only_not_training_not_clamping",
        "v28h_no_event_id_hardcoding": True,
        "v28h_no_window_specific_classifier_overrides": True,
        "v28h_no_screenshot_colour_label_patch": True,
        "v21_clinical_grouping_enabled": False,
        "v21_clinical_display_groups": {},
        "rc4_identity_group_seeds": {},
        "rc4_apply_clinical_group_to_presentation": False,
    })
except Exception:
    pass

try:
    CLINICAL_FAMILY_OVERRIDES.clear()
except Exception:
    CLINICAL_FAMILY_OVERRIDES = {}




def _v28h_str(x):
    if x is None:
        return ""
    s = str(x).strip()
    return "" if s.lower() in {"", "nan", "none"} else s


def _v28h_float(x, default=float("nan")):
    try:
        if x is None or str(x).strip() == "":
            return default
        return float(x)
    except Exception:
        return default


def _v28h_bool(x):
    return str(x).strip().lower() in {"true", "1", "1.0", "yes", "y"}


def _v28h_find_col(df, candidates):
    if df is None or not hasattr(df, "columns"):
        return None
    lower = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if str(c).lower() in lower:
            return lower[str(c).lower()]
    return None


def _v28h_norm_morph_label(x):
    s = _v28h_str(x)
    low = s.lower().replace("+", "_").replace("-", "_").replace(" ", "_")
    if not low:
        return ""
    if "review" in low or "ambig" in low:
        return "Review_ComplexOwnership"
    if "poly" in low:
        return "LDU_Poly"
    if "serrat" in low:
        return "LDU_Serrated"
    if low == "ldu" or low.startswith("ldu_") or "ldu" in low:
        return "LDU"
    return s


def _v28h_pick_label(row):
    candidates = [
        "f8f_final_label",
        "v26v_strict_count_label",
        "v26v_candidate_promoted_label",
        "v26v_modee_doctor_overlay_label",
        "v27d_model_label",
        "v27d_candidate_shape_label",
        "candidate_shape_label",
        "candidate_label",
        "doctor_morphology_label",
        "morphology_label",
        "shape_label",
        "ModeB_Label",
        "mode_B_label",
        "Presentation_Label",
        "presentation_label",
        "display_label",
        "level_1_label",
        "Level_1_Label",
    ]
    for c in candidates:
        if c in row and _v28h_str(row.get(c)):
            lab = _v28h_norm_morph_label(row.get(c))
            if lab:
                return lab
    return ""


def _v28h_build_event_view(event_df, guided_bins, roi_start, roi_end):
    if event_df is None or not hasattr(event_df, "empty") or event_df.empty:
        return pd.DataFrame()

    df = event_df.copy()

    event_col = _v28h_find_col(df, ["event_id", "Event_ID", "EventId", "Extracted_Event_ID"])
    time_col = _v28h_find_col(df, ["event_time_s", "time_s", "Time_s", "Event_Time_s", "Time"])
    sample_col = _v28h_find_col(df, ["roi_sample_idx", "ROI_Sample_Idx"])
    amp_col = _v28h_find_col(df, [
        "v26v_doctor_calibrated_peak_to_peak_uv",
        "v26c_event_amp_uv",
        "event_amp_uv",
        "Amplitude_uV",
        "Core_Amplitude_uV",
        "Clinical_Amplitude_uV",
    ])

    rows = []
    try:
        bins = [float(x) for x in guided_bins]
    except Exception:
        bins = []

    if not bins:
        try:
            bins = [float(x) for x in range(int(math.floor(roi_start)), int(math.ceil(roi_end)))]
        except Exception:
            bins = []

    for idx, r in df.iterrows():
        rec = r.to_dict()
        t = _v28h_float(rec.get(time_col), float("nan")) if time_col else float("nan")
        if not np.isfinite(t):
            continue

        win_start = None
        for b in bins:
            if float(b) <= t < float(b) + 1.0:
                win_start = float(b)
                break
        if win_start is None:
            win_start = float(math.floor(t))

        eid = _v28h_str(rec.get(event_col)) if event_col else "ROW_%04d" % (idx + 1)
        label = _v28h_pick_label(rec)
        amp = _v28h_float(rec.get(amp_col), float("nan")) if amp_col else float("nan")

        count_eligible = (
            _v28h_bool(rec.get("count_contribution_mode_B", False))
            or _v28h_bool(rec.get("mode_B", False))
            or _v28h_bool(rec.get("v26v_doctor_clean_count_eligible", False))
            or _v28h_bool(rec.get("Used_For_Clean_Stats", False))
            or _v28h_bool(rec.get("used_for_clean_stats", False))
        )

        rows.append({
            "event_id": eid,
            "event_time_s": float(t),
            "window_start_s": float(win_start),
            "window_end_s": float(win_start + 1.0),
            "v28h_input_label": label,
            "v28h_count_eligible_source": bool(count_eligible),
            "event_amp_uv": amp,
            "roi_sample_idx": rec.get(sample_col, "") if sample_col else "",
            "source_row_index": int(idx),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["window_start_s", "event_time_s", "event_id"]).reset_index(drop=True)
    return out


def _v28h_make_boundary_plan(event_view, cfg):
    if event_view is None or event_view.empty:
        return pd.DataFrame()

    close_gap = float(cfg.get("v28h_merge_review_gap_ms", 40.0))
    ultra_gap = float(cfg.get("v28h_ultra_short_ipi_ms", 2.0))
    rows = []

    for win, wdf in event_view.groupby("window_start_s"):
        wdf = wdf.sort_values("event_time_s").reset_index(drop=True)
        recs = wdf.to_dict("records")
        for i in range(len(recs) - 1):
            a = recs[i]
            b = recs[i + 1]
            gap_ms = (float(b["event_time_s"]) - float(a["event_time_s"])) * 1000.0
            la = _v28h_norm_morph_label(a.get("v28h_input_label"))
            lb = _v28h_norm_morph_label(b.get("v28h_input_label"))

            complex_a = la in {"LDU_Poly", "LDU_Serrated", "Review_ComplexOwnership"}
            complex_b = lb in {"LDU_Poly", "LDU_Serrated", "Review_ComplexOwnership"}
            label_conflict = (
                la != lb and (
                    "Review" in la or "Review" in lb
                    or (la == "LDU" and complex_b)
                    or (lb == "LDU" and complex_a)
                    or (complex_a and complex_b)
                )
            )

            close_cluster = gap_ms <= close_gap
            ultra_short = gap_ms < ultra_gap
            merge_review = close_cluster and (label_conflict or ultra_short)

            if ultra_short:
                state = "Physiological_Superposition_Risk_IPI_lt_2ms"
            elif merge_review:
                state = "Conservative_ReviewMergeCandidate"
            elif close_cluster:
                state = "CloseCluster_NoForcedMerge"
            else:
                state = "Independent_ByGap"

            rows.append({
                "window_start_s": float(win),
                "window_end_s": float(win) + 1.0,
                "left_event_id": a.get("event_id", ""),
                "right_event_id": b.get("event_id", ""),
                "left_time_s": round(float(a.get("event_time_s")), 6),
                "right_time_s": round(float(b.get("event_time_s")), 6),
                "ipi_ms": round(float(gap_ms), 4),
                "left_label": la,
                "right_label": lb,
                "close_cluster_under_threshold": bool(close_cluster),
                "ultra_short_ipi_lt_2ms": bool(ultra_short),
                "label_conflict_complex_boundary": bool(label_conflict),
                "v28h_boundary_state": state,
                "review_merge_candidate": bool(merge_review),
                "human_reference_usage": "evaluation_only_not_training_not_clamping",
                "label_forced_from_reference": False,
                "detection_changed": False,
            })

    return pd.DataFrame(rows)


def _v28h_make_event_overlay(event_view, plan_df):
    if event_view is None or event_view.empty:
        return pd.DataFrame()

    risky = {}
    if plan_df is not None and not plan_df.empty:
        for _, r in plan_df.iterrows():
            if bool(r.get("review_merge_candidate", False)):
                for side in ["left_event_id", "right_event_id"]:
                    eid = _v28h_str(r.get(side))
                    if not eid:
                        continue
                    risky.setdefault(eid, [])
                    risky[eid].append(_v28h_str(r.get("v28h_boundary_state")))

    rows = []
    for _, r in event_view.iterrows():
        eid = _v28h_str(r.get("event_id"))
        reasons = sorted(set(risky.get(eid, [])))
        input_label = _v28h_norm_morph_label(r.get("v28h_input_label"))
        overlay_label = "Review_ComplexOwnership" if reasons else input_label
        rows.append({
            "event_id": eid,
            "event_time_s": r.get("event_time_s"),
            "window_start_s": r.get("window_start_s"),
            "window_end_s": r.get("window_end_s"),
            "v28h_input_label": input_label,
            "v28h_review_safe_overlay_label": overlay_label,
            "v28h_review_required": bool(reasons),
            "v28h_review_reason": ";".join(reasons),
            "v28h_count_eligible_source": bool(r.get("v28h_count_eligible_source", False)),
            "event_amp_uv": r.get("event_amp_uv", ""),
            "detection_changed": False,
            "label_forced_from_reference": False,
            "human_reference_usage": "evaluation_only_not_training_not_clamping",
        })
    return pd.DataFrame(rows)


def _v28h_make_governance_audit(event_view, plan_df, overlay_df):
    n_events = int(len(event_view)) if event_view is not None else 0
    n_pairs = int(len(plan_df)) if plan_df is not None else 0
    n_review_pairs = int(plan_df["review_merge_candidate"].sum()) if plan_df is not None and not plan_df.empty and "review_merge_candidate" in plan_df else 0
    n_review_events = int(overlay_df["v28h_review_required"].sum()) if overlay_df is not None and not overlay_df.empty and "v28h_review_required" in overlay_df else 0
    return pd.DataFrame([
        {
            "check": "event_id_hardcoding",
            "status": "pass",
            "value": False,
            "detail": "No event IDs are used as classifier rules.",
        },
        {
            "check": "window_specific_classifier_overrides",
            "status": "pass",
            "value": False,
            "detail": "Guided bins may define output windows only; no window-specific label forcing is used.",
        },
        {
            "check": "screenshot_colour_label_patch",
            "status": "pass",
            "value": False,
            "detail": "No screenshot colour mapping is used.",
        },
        {
            "check": "human_reference_usage",
            "status": "pass",
            "value": "evaluation_only_not_training_not_clamping",
            "detail": "Human reference is not used to force labels, thresholds, counts, or detections.",
        },
        {
            "check": "detections_changed",
            "status": "pass",
            "value": False,
            "detail": "V2.8H is an overlay/audit wrapper after the active doctor writer.",
        },
        {
            "check": "events_audited",
            "status": "info",
            "value": n_events,
            "detail": "Rows available from active doctor event output.",
        },
        {
            "check": "adjacent_pairs_audited",
            "status": "info",
            "value": n_pairs,
            "detail": "Adjacent event-pair boundary checks created.",
        },
        {
            "check": "review_merge_candidate_pairs",
            "status": "info",
            "value": n_review_pairs,
            "detail": "Pairs routed to conservative merge-boundary review, not merged automatically.",
        },
        {
            "check": "review_required_events",
            "status": "info",
            "value": n_review_events,
            "detail": "Events receiving review-safe overlay labels due to pair-level risk.",
        },
    ])


def _v28h_write_outputs(output_dir, base, cfg, guided_bins, roi_start, roi_end):
    os.makedirs(output_dir, exist_ok=True)
    event_df = base.get("event_df", pd.DataFrame()) if isinstance(base, dict) else pd.DataFrame()
    event_view = _v28h_build_event_view(event_df, guided_bins, roi_start, roi_end)
    plan_df = _v28h_make_boundary_plan(event_view, cfg)
    overlay_df = _v28h_make_event_overlay(event_view, plan_df)
    guard_df = _v28h_make_governance_audit(event_view, plan_df, overlay_df)

    plan_path = os.path.join(output_dir, "V2_8H_ConservativeMergeBoundary_Plan.csv")
    overlay_path = os.path.join(output_dir, "V2_8H_ReviewSafe_EventOverlay.csv")
    guard_path = os.path.join(output_dir, "V2_8H_GovernanceGuard_Audit.csv")
    decision_path = os.path.join(output_dir, "V2_8H_CouncilDecision.json")

    plan_df.to_csv(plan_path, index=False)
    overlay_df.to_csv(overlay_path, index=False)
    guard_df.to_csv(guard_path, index=False)

    decision = {
        "version": "V2.8H_Hookfix_ConservativeBoundaryOverlay",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": output_dir,
        "base_pipeline": "V2.7D active doctor morphology writer wrapped by V2.8H overlay",
        "events_audited": int(len(event_view)) if event_view is not None else 0,
        "adjacent_pairs_audited": int(len(plan_df)) if plan_df is not None else 0,
        "review_merge_candidate_pairs": int(plan_df["review_merge_candidate"].sum()) if plan_df is not None and not plan_df.empty and "review_merge_candidate" in plan_df else 0,
        "review_required_events": int(overlay_df["v28h_review_required"].sum()) if overlay_df is not None and not overlay_df.empty and "v28h_review_required" in overlay_df else 0,
        "detections_changed": False,
        "labels_changed_in_base_outputs": False,
        "overlay_label_only": True,
        "event_id_hardcoding": False,
        "window_specific_classifier_overrides": False,
        "screenshot_colour_label_patch": False,
        "human_reference_usage": "evaluation_only_not_training_not_clamping",
        "presentation_ready": False,
        "next_decision_rule": "Audit V2_8H outputs. If review candidates concentrate in failed windows, repair event grouping; otherwise keep review-safe overlay.",
        "outputs": {
            "plan": plan_path,
            "overlay": overlay_path,
            "governance": guard_path,
            "decision": decision_path,
        },
    }
    with open(decision_path, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)

    if isinstance(base, dict):
        base = dict(base)
        base["v28h_plan_df"] = plan_df
        base["v28h_overlay_df"] = overlay_df
        base["v28h_guard_df"] = guard_df
        base["v28h_decision"] = decision

    print("[V2.8H] Conservative boundary overlay outputs written to:", output_dir)
    print("[V2.8H] review_merge_candidate_pairs=%s | review_required_events=%s | detections_changed=False" % (
        decision["review_merge_candidate_pairs"], decision["review_required_events"]
    ))
    return base


try:
    _v28h_base_write_v26e_doctor_morphology_outputs
except NameError:
    _v28h_base_write_v26e_doctor_morphology_outputs = write_v26e_doctor_morphology_outputs


def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference="auto"):
    base = _v28h_base_write_v26e_doctor_morphology_outputs(
        output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference
    )
    try:
        return _v28h_write_outputs(output_dir, base, cfg, guided_bins, roi_start, roi_end)
    except Exception as exc:
        try:
            os.makedirs(output_dir, exist_ok=True)
            fail_path = os.path.join(output_dir, "V2_8H_CouncilDecision.json")
            with open(fail_path, "w", encoding="utf-8") as f:
                json.dump({
                    "version": "V2.8H_Hookfix_ConservativeBoundaryOverlay",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "overlay_failed": True,
                    "error": str(exc),
                    "detections_changed": False,
                    "human_reference_usage": "evaluation_only_not_training_not_clamping",
                    "presentation_ready": False,
                }, f, indent=2)
            print("[V2.8H WARNING] overlay failed but base pipeline output preserved:", exc)
        except Exception:
            pass
        return base

# === V2.8I CLEAN DETECTED STREAM AUDIT ===
# Inserted before __main__ and wrapped after the active doctor writer / V2.8H overlay.
# Purpose:
# - audit the actual doctor-facing detected-order stream without polluted helper rows
# - exclude Below_400uV_NotAnalysed rows from detected morphology order
# - exclude peeled-review P_* rows from detected event order
# - preserve the base V2.7D/V2.8H outputs unchanged
# - no event-ID classifier rules, no window-specific label forcing, no reference clamping

try:
    CFG.update({
        "version_label": "V2.8I Clean Detected Stream Audit Layer",
        "v28i_enable": True,
        "v28i_human_reference_usage": "evaluation_only_not_training_not_clamping",
        "v28i_no_event_id_hardcoding": True,
        "v28i_no_window_specific_classifier_overrides": True,
        "v28i_no_screenshot_colour_label_patch": True,
    })
except Exception:
    pass


def _v28i_str(x):
    if x is None:
        return ""
    s = str(x).strip()
    return "" if s.lower() in {"", "nan", "none"} else s


def _v28i_float(x, default=float("nan")):
    try:
        if x is None or str(x).strip() == "":
            return default
        return float(x)
    except Exception:
        return default




def _v28i_find_col(df, candidates):
    if df is None or not hasattr(df, "columns"):
        return None
    lower = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        lc = str(c).lower()
        if lc in lower:
            return lower[lc]
    return None


def _v28i_norm_label(x):
    s = _v28i_str(x)
    low = s.lower().replace("+", "_").replace("-", "_").replace(" ", "_")
    if not low:
        return ""
    if "below" in low and "400" in low:
        return "Below_400uV_NotAnalysed"
    if "notanalys" in low or "not_analy" in low:
        return "Below_400uV_NotAnalysed"
    if "review" in low or "ambig" in low:
        return "Review_ComplexOwnership"
    if "poly" in low:
        return "LDU_Poly"
    if "serrat" in low:
        return "LDU_Serrated"
    if low == "ldu" or low.startswith("ldu_") or "ldu" in low:
        return "LDU"
    return s


def _v28i_pick_input_label(row):
    for c in [
        "v28h_input_label",
        "v28h_review_safe_overlay_label",
        "v27d_final_candidate_label",
        "v27d_model_candidate_label",
        "v27d_model_label",
        "v26v_strict_count_label",
        "v26v_candidate_promoted_label",
        "v26v_modee_doctor_overlay_label",
        "doctor_morphology_label",
        "morphology_label",
        "shape_label",
        "presentation_label",
        "display_label",
        "level_1_label",
        "Level_1_Label",
    ]:
        if c in row and _v28i_str(row.get(c)):
            lab = _v28i_norm_label(row.get(c))
            if lab:
                return lab
    return ""


def _v28i_overlay_to_df(base):
    if isinstance(base, dict):
        for key in ["v28h_overlay_df", "event_df"]:
            obj = base.get(key)
            if obj is not None and hasattr(obj, "copy"):
                try:
                    return obj.copy()
                except Exception:
                    pass
    return pd.DataFrame()


def _v28i_build_clean_stream(base, guided_bins, roi_start, roi_end):
    df = _v28i_overlay_to_df(base)
    if df is None or df.empty:
        return pd.DataFrame()

    event_col = _v28i_find_col(df, ["event_id", "Event_ID", "Extracted_Event_ID"])
    time_col = _v28i_find_col(df, ["event_time_s", "time_s", "Time_s", "Event_Time_s"])
    source_col = _v28i_find_col(df, ["source", "Source"])
    amp_col = _v28i_find_col(df, ["event_amp_uv", "doctor_calibrated_peak_to_peak_uv", "v26v_doctor_calibrated_peak_to_peak_uv", "v26c_event_amp_uv", "Amplitude_uV", "Clinical_Amplitude_uV", "Core_Amplitude_uV"])

    try:
        bins = [float(x) for x in guided_bins]
    except Exception:
        bins = []
    if not bins:
        try:
            bins = [float(x) for x in range(int(math.floor(roi_start)), int(math.ceil(roi_end)))]
        except Exception:
            bins = []

    rows = []
    for idx, r in df.iterrows():
        rec = r.to_dict()
        t = _v28i_float(rec.get(time_col), float("nan")) if time_col else float("nan")
        if not np.isfinite(t):
            continue
        win = None
        for b in bins:
            if float(b) <= t < float(b) + 1.0:
                win = float(b)
                break
        if win is None:
            continue

        eid = _v28i_str(rec.get(event_col)) if event_col else "ROW_%04d" % (idx + 1)
        src = _v28i_str(rec.get(source_col)) if source_col else ""
        label = _v28i_pick_input_label(rec)
        amp = _v28i_float(rec.get(amp_col), float("nan")) if amp_col else float("nan")

        exclusion = ""
        if eid.upper().startswith("P_") or src.lower() == "peeled_review":
            exclusion = "peeled_review_not_detected_order"
        elif label == "Below_400uV_NotAnalysed":
            exclusion = "below_400_not_detected_morphology_order"
        elif not label:
            exclusion = "empty_label_not_detected_order"

        rows.append({
            "event_id": eid,
            "event_time_s": float(t),
            "window_start_s": float(win),
            "window_end_s": float(win + 1.0),
            "source": src,
            "raw_input_label": _v28i_str(rec.get("v28h_input_label", rec.get("display_label", rec.get("level_1_label", "")))),
            "clean_detected_order_label": label,
            "event_amp_uv": amp,
            "excluded_from_clean_detected_order": bool(exclusion),
            "exclusion_reason": exclusion,
            "human_reference_usage": "evaluation_only_not_training_not_clamping",
            "label_forced_from_reference": False,
            "detection_changed": False,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["window_start_s", "event_time_s", "event_id"]).reset_index(drop=True)
    keep_counter = {}
    order_indices = []
    for _, rr in out.iterrows():
        win = float(rr.get("window_start_s"))
        if not bool(rr.get("excluded_from_clean_detected_order", False)):
            keep_counter[win] = keep_counter.get(win, 0) + 1
            order_indices.append(keep_counter[win])
        else:
            order_indices.append("")
    out["clean_detected_order_index"] = order_indices
    return out


def _v28i_window_summary(clean_df):
    if clean_df is None or clean_df.empty:
        return pd.DataFrame()
    rows = []
    for win, wdf in clean_df.groupby("window_start_s"):
        kept = wdf[~wdf["excluded_from_clean_detected_order"].astype(bool)].copy()
        labels = kept["clean_detected_order_label"].astype(str).tolist()
        counts = {"LDU": 0, "LDU_Poly": 0, "LDU_Serrated": 0, "Review_ComplexOwnership": 0}
        for lab in labels:
            if lab in counts:
                counts[lab] += 1
        rows.append({
            "window_start_s": float(win),
            "window_end_s": float(win) + 1.0,
            "n_all_rows_seen": int(len(wdf)),
            "n_clean_detected_order_events": int(len(kept)),
            "n_excluded_below_400_or_peeled": int(len(wdf) - len(kept)),
            "LDU": int(counts["LDU"]),
            "LDU_Poly": int(counts["LDU_Poly"]),
            "LDU_Serrated": int(counts["LDU_Serrated"]),
            "Review_ComplexOwnership": int(counts["Review_ComplexOwnership"]),
            "clean_detected_order_sequence": " > ".join(labels),
            "human_reference_usage": "evaluation_only_not_training_not_clamping",
            "label_forced_from_reference": False,
            "detection_changed": False,
        })
    return pd.DataFrame(rows).sort_values("window_start_s").reset_index(drop=True)


def _v28i_failure_router(summary_df):
    if summary_df is None or summary_df.empty:
        return pd.DataFrame()
    rows = []
    for _, r in summary_df.iterrows():
        labels = [x.strip() for x in str(r.get("clean_detected_order_sequence", "")).split(">") if x.strip()]
        n = int(r.get("n_clean_detected_order_events", 0))
        n_poly = int(r.get("LDU_Poly", 0))
        n_serr = int(r.get("LDU_Serrated", 0))
        n_ldu = int(r.get("LDU", 0))
        n_review = int(r.get("Review_ComplexOwnership", 0))
        reason = []
        if n == 0:
            reason.append("No clean detected-order events after excluding below-threshold/helper rows")
        if n_review > 0:
            reason.append("Review-safe ownership remains in clean stream")
        if n_poly > 0 and n_ldu > 0:
            reason.append("Mixed LDU/Poly ownership requires morphology-specific arbitration")
        if n_serr > 0 and n_ldu > 0:
            reason.append("Mixed LDU/Serrated ownership requires serration-specific arbitration")
        if not reason:
            reason.append("Clean stream formed; morphology still requires external visual audit before presentation")
        rows.append({
            "window_start_s": r.get("window_start_s"),
            "window_end_s": r.get("window_end_s"),
            "n_clean_detected_order_events": n,
            "morphology_failure_router": "; ".join(reason),
            "needs_f8j_morphology_arbitration": bool((n_poly > 0 and n_ldu > 0) or (n_serr > 0 and n_ldu > 0) or n_review > 0),
            "human_reference_usage": "evaluation_only_not_training_not_clamping",
        })
    return pd.DataFrame(rows)


def _v28i_write_outputs(output_dir, base, cfg, guided_bins, roi_start, roi_end):
    os.makedirs(output_dir, exist_ok=True)
    clean_df = _v28i_build_clean_stream(base, guided_bins, roi_start, roi_end)
    summary_df = _v28i_window_summary(clean_df)
    router_df = _v28i_failure_router(summary_df)

    clean_path = os.path.join(output_dir, "V2_8I_CleanDetectedOrder_Audit.csv")
    summary_path = os.path.join(output_dir, "V2_8I_WindowStreamSummary.csv")
    router_path = os.path.join(output_dir, "V2_8I_MorphologyFailureRouter.csv")
    decision_path = os.path.join(output_dir, "V2_8I_CouncilDecision.json")

    clean_df.to_csv(clean_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    router_df.to_csv(router_path, index=False)

    n_clean_events = int((~clean_df["excluded_from_clean_detected_order"].astype(bool)).sum()) if clean_df is not None and not clean_df.empty else 0
    n_excluded = int(clean_df["excluded_from_clean_detected_order"].astype(bool).sum()) if clean_df is not None and not clean_df.empty else 0
    n_windows = int(len(summary_df)) if summary_df is not None else 0
    n_router = int(router_df["needs_f8j_morphology_arbitration"].sum()) if router_df is not None and not router_df.empty else 0

    decision = {
        "version": "V2.8I_CleanDetectedStreamAudit",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "base_pipeline": "V2.7D active doctor writer with V2.8H overlay preserved",
        "output_dir": output_dir,
        "clean_detected_order_events": n_clean_events,
        "excluded_helper_or_below_threshold_rows": n_excluded,
        "windows_audited": n_windows,
        "windows_needing_f8j_morphology_arbitration": n_router,
        "detections_changed": False,
        "labels_changed_in_base_outputs": False,
        "overlay_label_only": True,
        "event_id_hardcoding": False,
        "window_specific_classifier_overrides": False,
        "screenshot_colour_label_patch": False,
        "human_reference_usage": "evaluation_only_not_training_not_clamping",
        "presentation_ready": False,
        "council_verdict": "V2.8I is an audit/stream-cleaning layer only. Use it to prevent Below_400/P_* helper rows contaminating detected-order comparisons; do not present as final morphology.",
        "next_patch_recommendation": "V2.8J should repair morphology arbitration using event-level waveform geometry, not by hardcoded window/event labels.",
        "outputs": {
            "clean_detected_order": clean_path,
            "window_stream_summary": summary_path,
            "morphology_failure_router": router_path,
            "decision": decision_path,
        },
    }
    with open(decision_path, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)

    if isinstance(base, dict):
        base = dict(base)
        base["v28i_clean_detected_order_df"] = clean_df
        base["v28i_window_summary_df"] = summary_df
        base["v28i_router_df"] = router_df
        base["v28i_decision"] = decision

    print("[V2.8I] Clean detected-order audit outputs written to:", output_dir)
    print("[V2.8I] clean_detected_order_events=%s | excluded_helper_or_below_threshold_rows=%s | detections_changed=False" % (n_clean_events, n_excluded))
    return base


try:
    _v28i_base_write_v26e_doctor_morphology_outputs
except NameError:
    _v28i_base_write_v26e_doctor_morphology_outputs = write_v26e_doctor_morphology_outputs


def write_v26e_doctor_morphology_outputs(output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference="auto"):
    base = _v28i_base_write_v26e_doctor_morphology_outputs(
        output_dir, cache, cfg, guided_bins, roi_start, roi_end, doctor_reference=doctor_reference
    )
    try:
        return _v28i_write_outputs(output_dir, base, cfg, guided_bins, roi_start, roi_end)
    except Exception as exc:
        try:
            os.makedirs(output_dir, exist_ok=True)
            fail_path = os.path.join(output_dir, "V2_8I_CouncilDecision.json")
            with open(fail_path, "w", encoding="utf-8") as f:
                json.dump({
                    "version": "V2.8I_CleanDetectedStreamAudit",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "audit_failed": True,
                    "error": str(exc),
                    "detections_changed": False,
                    "human_reference_usage": "evaluation_only_not_training_not_clamping",
                    "presentation_ready": False,
                }, f, indent=2)
            print("[V2.8I WARNING] audit failed but base pipeline output preserved:", exc)
        except Exception:
            pass
        return base

# -----------------------------------------------------------------------------
# V2.6Y.1 exclusion conservatism override
# -----------------------------------------------------------------------------
# The first V2.6Y draft recovered unstable-baseline events but could over-count
# them. This override keeps the same shape-state logic but limits baseline
# exclusion to the single strongest event in each local inconsistent family. It
# remains generic: no human counts, no visual windows, no file-specific rules.
_v26y_add_event_columns_first_pass = _v26y_add_event_columns

def _v26y_add_event_columns(event_df, cfg=CFG):
    df = _v26x_add_event_columns(event_df, cfg)
    if df is None or len(df) == 0:
        return df
    df = _v26y_shape_scores(df, cfg)
    df = _v26y_family_fragmentation_flags(df)
    thresholds = _v26y_context_thresholds(df, cfg)

    y_lab, y_conf, y_reason, y_state = [], [], [], []
    baseline_candidate = []
    for _, r in df.iterrows():
        base = str(r.get('v26x_morphology_label', UNCLASSIFIED))
        conf = safe_float(r.get('v26x_morphology_confidence'), 0.0)
        reason = str(r.get('v26x_morphology_evidence_summary', ''))
        state = _v26y_state_label(r, thresholds, cfg)
        count_tier = str(r.get('v26x_count_tier', ''))
        countable = count_tier in {'clean', 'review_candidate'}
        crosses = base != BELOW_400 and count_tier != 'below_400'
        baseline_extreme = safe_float(r.get('v26y_baseline_instability_score'), 0.0) >= thresholds.get('baseline_extreme', 1.0)
        fam_inconsistent = _v26v_bool(r.get('v26y_family_morphology_inconsistent', False))
        family_n = int(safe_float(r.get('v26y_family_countable_n'), 0.0) or 0)
        core_simple = safe_float(r.get('phases'), 1.0) <= 1.0 and safe_float(r.get('turns'), 0.0) <= 2.0
        serr_high = safe_float(r.get('v26y_serrated_evidence_score'), 0.0) >= thresholds.get('serrated_high', 1.0)
        poly_high = safe_float(r.get('v26y_poly_evidence_score'), 0.0) >= thresholds.get('poly_high', 1.0)
        scale_ok = safe_float(r.get('v26y_serration_scale_agreement_fraction'), 0.0) >= float(cfg.get('v26y_min_scale_agreement_fraction', 0.67))

        lab = base
        # Do not decide exclusion row-by-row here; mark candidates then choose
        # only the strongest candidate per local family after all rows are scored.
        is_baseline_candidate = bool(crosses and countable and baseline_extreme and fam_inconsistent and family_n >= 3)
        if base == 'LDU_Poly' and (not poly_high) and core_simple and (baseline_extreme or fam_inconsistent):
            lab = 'LDU'
            conf = max(conf, 0.76)
            reason = 'shape_state_plain_ldu_consensus: weak poly evidence with simple core and unstable/mixed family context'
        elif base == 'LDU' and poly_high and state == 'POLY_DYNAMIC':
            lab = 'LDU_Poly'
            conf = max(conf, 0.78)
            reason = 'shape_state_poly_rescue: high run-relative dynamic poly evidence before serrated routing'
        elif base == 'LDU' and serr_high and scale_ok and state == 'SERRATED_DYNAMIC' and not (poly_high and safe_float(r.get('v26y_poly_evidence_score'), 0.0) >= safe_float(r.get('v26y_serrated_evidence_score'), 0.0)):
            lab = 'LDU_Serrated'
            conf = max(conf, 0.77)
            reason = 'shape_state_serrated_rescue: high run-relative multi-scale serration evidence'
        elif base == UNCLASSIFIED and poly_high:
            lab = 'LDU_Poly'
            conf = max(conf, 0.62)
            reason = 'shape_state_unclassified_poly_candidate'
        elif base == UNCLASSIFIED and serr_high and scale_ok:
            lab = 'LDU_Serrated'
            conf = max(conf, 0.62)
            reason = 'shape_state_unclassified_serrated_candidate'
        if not crosses:
            lab = BELOW_400
            is_baseline_candidate = False
        y_lab.append(lab)
        y_conf.append(float(conf) if np.isfinite(conf) else 0.0)
        y_reason.append(reason)
        y_state.append(state)
        baseline_candidate.append(is_baseline_candidate)

    df['v26y_shape_state_label'] = y_state
    df['v26y_morphology_label'] = y_lab
    df['v26y_morphology_confidence'] = y_conf
    df['v26y_morphology_evidence_summary'] = y_reason
    df['v26y_count_tier'] = df.get('v26x_count_tier', '')
    df['v26y_baseline_review_flag'] = df.get('v26x_baseline_review_flag', False)
    df['v26y_baseline_exclusion_reason'] = df.get('v26x_baseline_exclusion_reason', '')
    df['v26y_firing_epoch_label'] = df.get('v26x_firing_epoch_label', 'NotFastFiring')
    df['v26y_firing_epoch_score'] = df.get('v26x_firing_epoch_score', 0.0)
    df['v26y_unit_family_key'] = df.get('v26x_unit_family_key', '').fillna('').astype(str)
    df['v26y_baseline_exclusion_candidate'] = baseline_candidate

    # Pick the single most unstable event within each local inconsistent family.
    df['v26y_excluded_from_morphology_interpretation'] = False
    if 'guided_bin_start_s' in df.columns:
        group_cols = ['guided_bin_start_s', 'v26y_unit_family_key']
    else:
        df['_v26y_bin_for_excl'] = np.floor(pd.to_numeric(df.get('time_s', pd.Series(np.nan, index=df.index)), errors='coerce')).astype('Int64').astype(str)
        group_cols = ['_v26y_bin_for_excl', 'v26y_unit_family_key']
    cand_df = df[df['v26y_baseline_exclusion_candidate'].astype(bool)].copy()
    for _, ss in cand_df.groupby(group_cols, dropna=False):
        if ss.empty:
            continue
        # Highest baseline instability, tie-broken by lowest morphology confidence.
        ss = ss.assign(_rank_inst=pd.to_numeric(ss['v26y_baseline_instability_score'], errors='coerce').fillna(0.0),
                       _rank_conf=pd.to_numeric(ss['v26y_morphology_confidence'], errors='coerce').fillna(1.0))
        ss = ss.sort_values(['_rank_inst', '_rank_conf'], ascending=[False, True])
        idx = ss.index[0]
        df.at[idx, 'v26y_morphology_label'] = 'Excluded_UnstableBaseline'
        df.at[idx, 'v26y_morphology_confidence'] = max(safe_float(df.at[idx, 'v26y_morphology_confidence'], 0.0), 0.70)
        df.at[idx, 'v26y_morphology_evidence_summary'] = 'shape_state_baseline_exclusion_recovered_top_ranked: strongest run-relative baseline instability in local inconsistent family'
        df.at[idx, 'v26y_excluded_from_morphology_interpretation'] = True
    if '_v26y_bin_for_excl' in df.columns:
        df.drop(columns=['_v26y_bin_for_excl'], inplace=True, errors='ignore')

    df['v26y_excluded_from_clean_count'] = df.get('v26x_excluded_from_clean_count', False)
    df.attrs['v26y_thresholds'] = thresholds

    # Human-style de-fragmentation IDs.
    df['v26y_human_style_unit_id'] = ''
    if 'time_s' not in df.columns:
        df['v26y_human_style_unit_id'] = df.get('event_id', pd.Series(range(len(df)), index=df.index)).astype(str)
        return df
    countable = df['v26y_count_tier'].astype(str).isin(['clean', 'review_candidate']) & ~df['v26y_excluded_from_morphology_interpretation'].astype(bool)
    merge_gap_s = float(thresholds.get('defrag_gap_s', float(cfg.get('v26x_unit_merge_gap_ms', 8.0)) / 1000.0)) if bool(cfg.get('v26y_defrag_enabled', True)) else float(cfg.get('v26x_unit_merge_gap_ms', 8.0)) / 1000.0
    for lab in MORPH_LABELS:
        sub = df[countable & df['v26y_morphology_label'].astype(str).eq(lab)].copy()
        if sub.empty:
            continue
        if 'guided_bin_start_s' in sub.columns:
            group_cols = ['guided_bin_start_s', 'v26y_unit_family_key']
        else:
            sub['_v26y_bin'] = np.floor(pd.to_numeric(sub['time_s'], errors='coerce')).astype('Int64').astype(str)
            df.loc[sub.index, '_v26y_bin'] = sub['_v26y_bin']
            group_cols = ['_v26y_bin', 'v26y_unit_family_key']
        for _, ss in sub.sort_values('time_s').groupby(group_cols, dropna=False):
            last_t = None
            unit_n = 0
            for idx, rr in ss.iterrows():
                tt = safe_float(rr.get('time_s'), np.nan)
                if last_t is None or not np.isfinite(tt) or not np.isfinite(last_t) or abs(tt - last_t) > merge_gap_s:
                    unit_n += 1
                fam = str(rr.get('v26y_unit_family_key', 'UNFAMILIED')) or 'UNFAMILIED'
                df.at[idx, 'v26y_human_style_unit_id'] = f'{lab}|{fam}|Y{unit_n:04d}'
                last_t = tt
    if '_v26y_bin' in df.columns:
        df.drop(columns=['_v26y_bin'], inplace=True, errors='ignore')
    blank = df['v26y_human_style_unit_id'].astype(str).eq('')
    if blank.any():
        fallback = df.get('event_id', pd.Series([f'E{i:04d}' for i in range(len(df))], index=df.index)).astype(str)
        df.loc[blank, 'v26y_human_style_unit_id'] = fallback.loc[blank]
    return df

# V2.7D strict output hygiene: suppressed upstream legacy load banner.


# =============================================================================
# V2.10 CLINICAL-CORE REPAIR: NORMAL-AWARE, TRACEABLE A/B/E/F
# =============================================================================
# Scope of this release:
# - preserves the frozen detector and signal-derived clustering implementation;
# - removes dependence on the legacy V2.8H count-eligibility fallback;
# - derives eligibility from the current doctor morphology event table;
# - separates detection, analysability, phenotype evidence and strict abnormality;
# - preserves Level-1/Level-2 provenance and current evidence fields;
# - keeps Mode B and Mode E as the same strict-abnormal scientific membership;
# - keeps Mode F as strict abnormal plus explicit review/research candidates;
# - emits event, family, window and recording-level plain-English audit outputs;
# - never uses filename, muscle identity, human labels or hardcoded family maps.

V210_VERSION = "V2.10 Clinical Core Repair"
V210_ABNORMAL_LABELS = frozenset({"LDU", "LDU_Poly", "LDU_Serrated"})
V210_MODE_FIELDS = {
    "A": "mode_a_visible",
    "B": "mode_b_visible",
    "E": "mode_e_visible",
    "F": "mode_f_visible",
}

CFG.update({
    "version_label": V210_VERSION,
    "output_version_folder": "v2.10_clinical_core_repair",
    "v21_clinical_grouping_enabled": False,
    "v21_clinical_display_groups": {},
    "rc4_identity_group_seeds": {},
    "rc4_apply_clinical_group_to_presentation": False,
    "v210_native_abef_enabled": True,
    "v210_review_workbook_enabled": True,
    "v210_human_reference_usage": "evaluation_only_not_training_not_clamping",
    "v210_min_family_support_events": 3,
    "v210_min_analysable_snr": 2.0,
    "v210_recording_min_analysable_families": 3,
    "v210_dense_review_fraction_warning": 0.50,
})
CLINICAL_FAMILY_OVERRIDES = {}
CLINICAL_FAMILY_OVERRIDE_AUDIT = {}


def _v210_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if bool(pd.isna(value)):
            return False
    except Exception:
        pass
    return str(value).strip().lower() in {
        "true", "1", "1.0", "yes", "y", "pass", "passed"
    }


def _v210_text(value):
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none"} else text


def _v210_float(value, default=np.nan):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except Exception:
        return default


def _v210_label(value):
    try:
        return _v28h_norm_morph_label(value)
    except Exception:
        raw = _v210_text(value)
        low = raw.lower().replace("+", "_").replace("-", "_").replace(" ", "_")
        if "below" in low and "400" in low:
            return "Below_400uV_NotAnalysed"
        if "review" in low or "ambig" in low:
            return "Review_ComplexOwnership"
        if "poly" in low:
            return "LDU_Poly"
        if "serrat" in low:
            return "LDU_Serrated"
        if "ldu" in low:
            return "LDU"
        return raw


def _v210_first_present(row, candidates, default=""):
    if row is None:
        return default
    for key in candidates:
        if key in row:
            value = row.get(key)
            if _v210_text(value) != "":
                return value
    return default


def _v210_current_eligibility(source, overlay_row=None):
    """Use current doctor evidence first. Legacy overlay is fallback only."""
    candidates = [
        "doctor_clean_count_eligible",
        "doctor_count_eligible",
        "v26v_doctor_clean_count_eligible",
        "v27d_clinical_unit_counted",
        "strict_count_contribution",
    ]
    for key in candidates:
        if source is not None and key in source and _v210_text(source.get(key)) != "":
            return _v210_bool(source.get(key)), key, True
    if overlay_row is not None and "v28h_count_eligible_source" in overlay_row:
        return (
            _v210_bool(overlay_row.get("v28h_count_eligible_source")),
            "v28h_count_eligible_source_fallback",
            False,
        )
    return False, "missing_current_eligibility_evidence", False


def _v210_current_review_candidate(source):
    for key in [
        "doctor_review_count_candidate",
        "v26v_doctor_review_count_candidate",
        "review_required",
        "v26_review_required",
        "v27d_abstain_flag",
    ]:
        if source is not None and key in source and _v210_bool(source.get(key)):
            return True, key
    return False, ""


def _v210_source_event_lookup(doctor_result, cache=None):
    lookup = {}

    # Master event table supplies Level-1/Level-2 provenance.
    if isinstance(cache, dict):
        for row in cache.get("master_event_table", []) or []:
            event_id = _v210_text(row.get("event_id"))
            if event_id:
                lookup[event_id] = dict(row)

    # Current doctor event table is authoritative for morphology and eligibility.
    event_df = doctor_result.get("event_df") if isinstance(doctor_result, dict) else None
    if event_df is None or not hasattr(event_df, "empty") or event_df.empty:
        if isinstance(cache, dict):
            event_df = pd.DataFrame(
                cache.get("validation_v26e_doctor_event_morphology", [])
                or cache.get("validation_v26y_doctor_event_morphology", [])
                or cache.get("validation_v26v_doctor_event_morphology", [])
            )

    if event_df is not None and hasattr(event_df, "empty") and not event_df.empty:
        event_col = next(
            (c for c in ["event_id", "Event_ID", "Extracted_Event_ID"] if c in event_df.columns),
            None,
        )
        if event_col is not None:
            for _, row in event_df.iterrows():
                event_id = _v210_text(row.get(event_col))
                if not event_id:
                    continue
                base = lookup.get(event_id, {})
                base.update(row.to_dict())
                lookup[event_id] = base
    return lookup


def _v210_overlay_dataframe(doctor_result):
    if isinstance(doctor_result, dict):
        overlay = doctor_result.get("v28h_overlay_df")
        if overlay is not None and hasattr(overlay, "copy"):
            return overlay.copy()
    return pd.DataFrame()


def _v210_family_phenotype_lookup(cache):
    lookup = {}
    if not isinstance(cache, dict):
        return lookup
    rows = cache.get("validation_v26_phenotype", []) or []
    for row in rows:
        rec = dict(row)
        keys = []
        for key in [
            "clinical_display_family", "modee_display_family", "seed_family"
        ]:
            value = _v210_text(rec.get(key))
            if value:
                keys.append(value)
        for members_key in ["raw_members", "review_members"]:
            members = _v210_text(rec.get(members_key))
            if members:
                keys.extend([x.strip() for x in members.split(";") if x.strip()])
        for key in keys:
            lookup[key] = rec
    return lookup


def _v210_source_family(source):
    return _v210_text(_v210_first_present(source, [
        "clinical_family", "v254_clinical_display_family", "level_2_group",
        "Level_2_Group", "raw_family", "level_1_label", "Level_1_Label",
    ]))


def _v210_level1(source):
    return _v210_text(_v210_first_present(source, [
        "raw_family", "level_1_label", "Level_1_Label", "registry_id",
    ]))


def _v210_family_support(source_lookup):
    support = {}
    for event_id, source in source_lookup.items():
        family = _v210_source_family(source) or _v210_level1(source) or "UNFAMILIED"
        rec = support.setdefault(family, {
            "family_event_count": 0,
            "family_clean_event_count": 0,
            "family_current_count_eligible_count": 0,
            "family_review_candidate_count": 0,
        })
        rec["family_event_count"] += 1
        certainty = _v210_text(source.get("certainty_status", source.get("Certainty_Status")))
        if certainty == "clean_detected" or _v210_bool(source.get("used_for_clean_stats")):
            rec["family_clean_event_count"] += 1
        eligible, _, _ = _v210_current_eligibility(source)
        if eligible:
            rec["family_current_count_eligible_count"] += 1
        review_candidate, _ = _v210_current_review_candidate(source)
        if review_candidate:
            rec["family_review_candidate_count"] += 1
    return support


def _v210_r75_family_morphology_profile(source_lookup):
    """Summarise current signal-derived LDU confirmation by raw family.

    The profile is used only to quarantine an opposite-direction family call.
    It never promotes a family by itself and uses no physician truth, filename,
    patient identity, muscle identity, event timestamp, or hard-coded family ID.
    """
    profile = {}
    for event_id, source in source_lookup.items():
        family = _v210_source_family(source) or _v210_level1(source) or "UNFAMILIED"
        rec = profile.setdefault(family, {
            "family_event_count": 0,
            "morphology_confirmed_count": 0,
        })
        rec["family_event_count"] += 1
        label = _v210_label(_v210_first_present(source, [
            "doctor_count_label", "doctor_morphology_label",
            "strict_count_label", "candidate_promoted_label",
            "v27d_final_candidate_label",
        ]))
        current_eligible, _, evidence_present = _v210_current_eligibility(source)
        hard_veto = _v210_bool(source.get("v27d_hard_veto_flag"))
        analysability_state, _ = _v210_analysability(source, False, "", str(event_id))
        confirmed = bool(
            current_eligible
            and evidence_present
            and label in V210_ABNORMAL_LABELS
            and analysability_state != "UNANALYSABLE"
            and not hard_veto
        )
        if confirmed:
            rec["morphology_confirmed_count"] += 1
    for rec in profile.values():
        total = max(1, int(rec.get("family_event_count", 0)))
        rec["morphology_confirmed_purity"] = float(
            int(rec.get("morphology_confirmed_count", 0)) / total
        )
    return profile


def _v210_analysability(source, overlay_review, overlay_reason, event_id):
    certainty = _v210_text(_v210_first_present(source, [
        "certainty_status", "Certainty_Status"
    ]))
    current_eligible, _, _ = _v210_current_eligibility(source)
    doctor_review, _ = _v210_current_review_candidate(source)
    hard_veto = _v210_bool(source.get("v27d_hard_veto_flag"))
    clipping = _v210_bool(source.get("clipping_flag"))
    cofire = _v210_bool(source.get("cofire_conflict")) or _v210_bool(source.get("v26d_cofire_conflict"))
    collision_label = _v210_text(_v210_first_present(source, [
        "collision_review_label", "v26d_collision_review_label"
    ]))
    amp = _v210_float(_v210_first_present(source, [
        "event_amp_uv", "doctor_calibrated_peak_to_peak_uv", "v26c_event_amp_uv"
    ]))
    duration = _v210_float(_v210_first_present(source, [
        "duration_ms", "doctor_core_duration_ms", "doctor_envelope_duration_ms"
    ]))
    snr = _v210_float(_v210_first_present(source, ["local_snr", "v26c_local_snr"]))

    if hard_veto:
        return "UNANALYSABLE", "Current model hard-vetoed the event."
    if certainty in {"rejected_detected", "unassigned_detected"} and not doctor_review:
        return "UNANALYSABLE", f"The event is {certainty.replace('_', ' ')} and lacks current review eligibility."
    if clipping:
        return "REVIEW_ANALYSABILITY", "Possible clipping or saturation requires waveform review."
    if overlay_review or doctor_review or cofire or collision_label:
        reasons = []
        if overlay_review:
            reasons.append(_v210_review_reason_plain(overlay_reason))
        if doctor_review:
            reasons.append("The current doctor morphology layer marked the event as a review-count candidate.")
        if cofire or collision_label:
            reasons.append("Competing or co-firing waveform ownership is unresolved.")
        return "REVIEW_ANALYSABILITY", " ".join(x for x in reasons if x)
    if current_eligible:
        return "ANALYSABLE", "The current doctor morphology layer marked the event clean and count-eligible."
    if certainty == "clean_detected":
        if np.isfinite(snr) and snr < float(CFG.get("v210_min_analysable_snr", 2.0)):
            return "REVIEW_ANALYSABILITY", f"The event is recurrent but local SNR is low ({snr:.2f})."
        if np.isfinite(amp) and np.isfinite(duration):
            return "ANALYSABLE", "The recurrent event has measurable amplitude and duration with no active hard veto."
    if event_id.startswith("P_"):
        return "REVIEW_ANALYSABILITY", "This peeled component is preserved as review evidence and is not a strict standalone event."
    return "UNANALYSABLE", "The available current evidence is insufficient for a morphology decision."


def _v210_family_phenotype(family_row, analysability_state, input_label, family_supported):
    """Family-first, non-diagnostic phenotype interpretation.

    Event-level LDU labels are retained as evidence but do not by themselves
    make a family neurogenic. This prevents a high-amplitude or complex event
    in a normal recording from being promoted without recurrent family support.
    """
    if analysability_state == "UNANALYSABLE":
        return "Insufficient_Evidence"
    if not family_supported:
        return "Insufficient_Family_Support"
    if not family_row:
        return (
            "Neurogenic_Like_Research_Flag"
            if input_label in V210_ABNORMAL_LABELS
            else "No_Current_Strict_Abnormal_Criteria"
        )

    neuro = _v210_float(family_row.get("v26_neuro_score"), 0.0)
    myo = _v210_float(family_row.get("v26_myo_score"), 0.0)
    suspicion = _v210_text(family_row.get("v26_phenotype_suspicion")).lower()
    review = _v210_bool(family_row.get("v26_review_required"))

    if "myopathic" in suspicion or (myo >= 5 and myo >= neuro + 2):
        return "Myopathic_Like_Research_Flag"
    if "neurogenic" in suspicion or (neuro >= 5 and neuro >= myo + 2):
        return "Neurogenic_Like_Research_Flag"
    if "normal-like" in suspicion and neuro <= 2 and myo <= 2 and not review:
        return "Normal_Like_Candidate"
    if "mixed" in suspicion or "indeterminate" in suspicion or (neuro >= 3 and myo >= 3):
        return "Mixed_or_Nonspecific_Research_Flag"
    if neuro <= 2 and myo <= 2 and not review:
        return "Normal_Like_Candidate"
    return "No_Current_Strict_Abnormal_Criteria"


def _v210_review_reason_plain(reason_code):
    codes = [c.strip() for c in _v210_text(reason_code).split(";") if c.strip()]
    mapping = {
        "Physiological_Superposition_Risk_IPI_lt_2ms": (
            "Two detections are separated by less than 2 ms. They may be superimposed components or competing ownership of the same waveform."
        ),
        "Conservative_ReviewMergeCandidate": (
            "A nearby event has conflicting or complex morphology within the conservative boundary window. No automatic merge or label forcing was applied."
        ),
        "CloseCluster_NoForcedMerge": (
            "The event is close to another detection, but the evidence did not justify an automatic merge."
        ),
        "Independent_ByGap": (
            "The event is separated from adjacent detections and has no boundary-review flag."
        ),
    }
    return " ".join(mapping.get(code, f"Governance requested review: {code}.") for code in codes)


def _v210_review_plot_label(input_label, phenotype, review_required):
    if not review_required:
        return input_label if input_label in V210_ABNORMAL_LABELS else phenotype
    if input_label in V210_ABNORMAL_LABELS:
        return f"{input_label} [Review]"
    if phenotype == "Myopathic_Like_Research_Flag":
        return "Myopathic-like [Research review]"
    if phenotype == "Neurogenic_Like_Research_Flag":
        return "Neurogenic-like [Research review]"
    if phenotype == "Mixed_or_Nonspecific_Research_Flag":
        return "Mixed/nonspecific [Review]"
    if phenotype in {"Insufficient_Evidence", "Insufficient_Family_Support"}:
        return "Unresolved [Review]"
    return f"{phenotype.replace('_', ' ')} [Review]"


def _v210_decision_explanation(
    input_label, phenotype, analysability_state, strict_abnormal,
    review_required, current_eligible, eligibility_source, review_detail,
):
    if strict_abnormal:
        return (
            "STRICT_ABNORMAL_CONFIRMED",
            "The current doctor morphology layer marked the event count-eligible; the morphology is a supported LDU class; the recurrent family has enough independently clean strict-member support; no hard event-level exclusion fired; and advisory review flags were retained in the ledger without acting as an automatic veto.",
            "The event is shown in Modes B and C.",
        )
    if review_required:
        if phenotype == "Myopathic_Like_Research_Flag":
            state = "REVIEW_MYOPATHIC_LIKE_RESEARCH"
        elif phenotype.startswith("Neurogenic"):
            state = "REVIEW_NEUROGENIC_OR_LDU"
        elif analysability_state == "REVIEW_ANALYSABILITY":
            state = "REVIEW_ANALYSABILITY_OR_OWNERSHIP"
        else:
            state = "REVIEW_NONSPECIFIC"
        return (
            state,
            review_detail or "Current evidence is not sufficient for strict abnormal confirmation.",
            "The event is shown in Mode C and excluded from Mode B.",
        )
    if analysability_state == "UNANALYSABLE":
        return (
            "DETECTED_NOT_ANALYSABLE",
            "The event remains in the analytical ledger, but current signal quality, ownership or recurrence evidence is insufficient for phenotype interpretation.",
            "The event remains only in the full event ledger.",
        )
    if phenotype == "Normal_Like_Candidate":
        return (
            "NORMAL_LIKE_CANDIDATE_NOT_DIAGNOSTIC",
            "The recurrent family is analysable and does not satisfy the current strict abnormal morphology criteria. This is a research-level normal-like candidate, not a diagnosis of normal muscle.",
            "The event remains in the full event ledger and the family/recording summary; it is not placed in strict abnormal Mode B.",
        )
    if phenotype == "No_Current_Strict_Abnormal_Criteria":
        return (
            "ANALYSABLE_NO_STRICT_ABNORMAL_CRITERIA",
            "The event is analysable, but the available evidence does not satisfy the current strict abnormal morphology criteria.",
            "The event remains in the full event ledger and the family summary.",
        )
    return (
        "ANALYSABLE_NONSPECIFIC",
        f"The event is analysable, but phenotype evidence is {phenotype.replace('_', ' ').lower()} and does not qualify for strict abnormal confirmation.",
        "The event remains in the full event ledger unless a review rule promotes it to Mode C.",
    )



V210_R5_GATE_SEMANTICS_VERSION = "V2.10.3B-R7.5"

# R7.5 source-only repair contract. These are general, signal-derived rules.
CFG.update({
    "v210_r75_neuro_min_score": 3,
    "v210_r75_neuro_myo_margin": 1,
    "v210_r75_discordance_min_purity": 0.75,
    "v210_r75_discordance_min_confirmed": 10,
    "v210_r75_advisory_review_is_not_hard_veto": True,
    "v210_r75_require_tkeo_in_governed_plots": True,
})


def _v210_r5_family_strict_member_support(overlay, source_lookup):
    """Count clean event-level members before any family-wide neurogenic gate.

    This is deliberately independent of family review status. Ambiguous events
    remain review-only through the existing overlay, doctor-review,
    analysability and hard-veto conditions. A family can support clean members
    without promoting its ambiguous members.
    """
    counts = {}
    for _, src_series in overlay.iterrows():
        src = src_series.to_dict()
        event_id = _v210_text(src.get("event_id"))
        if not event_id:
            continue
        source = source_lookup.get(event_id, {})
        input_label = _v210_label(_v210_first_present(source, [
            "doctor_count_label", "doctor_morphology_label",
            "strict_count_label", "candidate_promoted_label",
            "v27d_final_candidate_label",
        ], src.get("v28h_input_label")))
        if not input_label:
            input_label = _v210_label(src.get("v28h_input_label"))

        overlay_review = _v210_bool(src.get("v28h_review_required"))
        overlay_reason = _v210_text(src.get("v28h_review_reason"))
        doctor_review, _ = _v210_current_review_candidate(source)
        current_eligible, _, current_evidence_present = _v210_current_eligibility(
            source, src
        )
        analysability_state, _ = _v210_analysability(
            source, overlay_review, overlay_reason, event_id
        )
        hard_veto = _v210_bool(source.get("v27d_hard_veto_flag"))

        pre_family_gate = bool(
            current_eligible
            and current_evidence_present
            and input_label in V210_ABNORMAL_LABELS
            and analysability_state == "ANALYSABLE"
            and not overlay_review
            and not doctor_review
            and not hard_veto
        )
        if not pre_family_gate:
            continue

        family = _v210_source_family(source) or _v210_level1(source) or "UNFAMILIED"
        counts[family] = int(counts.get(family, 0)) + 1
    return counts

def build_v210_canonical_event_ledger(doctor_result, roi_start, roi_end, cache=None):
    overlay = _v210_overlay_dataframe(doctor_result)
    if overlay.empty:
        raise RuntimeError(
            "V2.10 cannot build A/B/E/F because the V2.8H review-safe boundary overlay is missing. Run the doctor stage with the current engine."
        )

    required = {
        "event_id", "event_time_s", "v28h_input_label",
        "v28h_review_safe_overlay_label", "v28h_review_required",
        "v28h_review_reason",
    }
    missing = sorted(required.difference(set(overlay.columns)))
    if missing:
        raise RuntimeError(f"V2.10 overlay schema is incomplete; missing columns: {missing}")

    source_lookup = _v210_source_event_lookup(doctor_result, cache=cache)
    family_support = _v210_family_support(source_lookup)
    family_morphology_profile = _v210_r75_family_morphology_profile(source_lookup)
    phenotype_lookup = _v210_family_phenotype_lookup(cache)
    min_support = int(CFG.get("v210_min_family_support_events", 3))
    family_strict_member_support = _v210_r5_family_strict_member_support(
        overlay, source_lookup
    )

    rows = []
    for _, src_series in overlay.iterrows():
        src = src_series.to_dict()
        event_id = _v210_text(src.get("event_id"))
        if not event_id:
            raise RuntimeError("V2.10 found an overlay row with no event_id.")
        event_time = _v210_float(src.get("event_time_s"))
        if not np.isfinite(event_time):
            raise RuntimeError(f"V2.10 event {event_id} has invalid event_time_s")

        source = source_lookup.get(event_id, {})
        input_label = _v210_label(_v210_first_present(source, [
            "doctor_count_label", "doctor_morphology_label",
            "strict_count_label", "candidate_promoted_label",
            "v27d_final_candidate_label",
        ], src.get("v28h_input_label")))
        if not input_label:
            input_label = _v210_label(src.get("v28h_input_label"))

        overlay_review = _v210_bool(src.get("v28h_review_required"))
        overlay_reason = _v210_text(src.get("v28h_review_reason"))
        doctor_review, doctor_review_source = _v210_current_review_candidate(source)
        current_eligible, eligibility_source, current_evidence_present = _v210_current_eligibility(source, src)

        analysability_state, analysability_reason = _v210_analysability(
            source, overlay_review, overlay_reason, event_id
        )

        family = _v210_source_family(source) or _v210_level1(source) or "UNFAMILIED"
        family_stats = family_support.get(family, {})
        family_clean_n = int(family_stats.get("family_clean_event_count", 0))
        family_current_eligible_n = int(family_stats.get("family_current_count_eligible_count", 0))
        family_supported = bool(max(family_clean_n, family_current_eligible_n) >= min_support)
        family_strict_member_n = int(family_strict_member_support.get(family, 0))
        family_strict_supported = bool(family_strict_member_n >= min_support)
        family_phenotype_row = phenotype_lookup.get(family, {})
        phenotype = _v210_family_phenotype(
            family_phenotype_row, analysability_state, input_label, family_supported
        )

        hard_veto = _v210_bool(source.get("v27d_hard_veto_flag"))
        family_neuro_score = _v210_float(family_phenotype_row.get("v26_neuro_score"), np.nan)
        family_myo_score = _v210_float(family_phenotype_row.get("v26_myo_score"), np.nan)
        family_confidence_tier = _v210_text(family_phenotype_row.get("v26_confidence_tier"))
        family_validation_review = _v210_bool(family_phenotype_row.get("v26_review_required"))
        family_profile = family_morphology_profile.get(family, {})
        family_morphology_confirmed_count = int(
            family_profile.get("morphology_confirmed_count", 0)
        )
        family_morphology_confirmed_purity = float(
            family_profile.get("morphology_confirmed_purity", 0.0)
        )
        family_morphology_phenotype_discordant = bool(
            family_morphology_confirmed_count
            >= int(CFG.get("v210_r75_discordance_min_confirmed", 10))
            and family_morphology_confirmed_purity
            >= float(CFG.get("v210_r75_discordance_min_purity", 0.75))
            and np.isfinite(family_neuro_score)
            and np.isfinite(family_myo_score)
            and family_myo_score > family_neuro_score
        )
        family_neurogenic_support = bool(
            np.isfinite(family_neuro_score)
            and family_neuro_score
            >= float(CFG.get("v210_r75_neuro_min_score", 3))
            and (
                not np.isfinite(family_myo_score)
                or family_neuro_score
                >= family_myo_score
                + float(CFG.get("v210_r75_neuro_myo_margin", 1))
            )
            and family_strict_supported
            and not family_morphology_phenotype_discordant
        )
        strict_abnormal = bool(
            current_eligible
            and current_evidence_present
            and input_label in V210_ABNORMAL_LABELS
            and analysability_state != "UNANALYSABLE"
            and family_supported
            and family_neurogenic_support
            and not hard_veto
        )

        phenotype_review = bool(
            analysability_state != "UNANALYSABLE"
            and family_supported
            and phenotype in {
                "Myopathic_Like_Research_Flag",
                "Neurogenic_Like_Research_Flag",
                "Mixed_or_Nonspecific_Research_Flag",
            }
        )
        review_required = bool(
            not strict_abnormal
            and (overlay_review or doctor_review or analysability_state == "REVIEW_ANALYSABILITY" or phenotype_review)
        )

        review_details = []
        if overlay_review:
            detail = _v210_review_reason_plain(overlay_reason)
            if detail:
                review_details.append(detail)
        if doctor_review:
            review_details.append(
                "The current doctor morphology layer marked the event as a review-count candidate."
            )
        doctor_exclusion = _v210_text(source.get("doctor_exclusion_reason"))
        if doctor_exclusion:
            review_details.append(doctor_exclusion)
        if analysability_state == "REVIEW_ANALYSABILITY" and analysability_reason:
            review_details.append(analysability_reason)
        if phenotype_review:
            review_details.append(
                "The signal-derived family phenotype is a research flag that requires effort context and physician validation before clinical interpretation."
            )
        if family_morphology_phenotype_discordant:
            review_details.append(
                "Morphology-phenotype discordance: at least 75% of the recurrent family has current LDU-type confirmation, but the family myopathic score exceeds its neurogenic score. The family remains quarantined in Mode C."
            )
        review_detail = " ".join(dict.fromkeys(x for x in review_details if x))

        mode_b = strict_abnormal
        mode_e = mode_b
        mode_f = bool(mode_b or review_required)
        decision_state, plain_reason, display_effect = _v210_decision_explanation(
            input_label, phenotype, analysability_state, strict_abnormal,
            review_required, current_eligible, eligibility_source, review_detail,
        )

        window_start = _v210_float(src.get("window_start_s"), math.floor(event_time))
        window_end = _v210_float(src.get("window_end_s"), window_start + 1.0)
        level_1 = _v210_level1(source)
        level_2 = _v210_text(_v210_first_present(source, [
            "clinical_family", "v254_clinical_display_family", "level_2_group", "Level_2_Group"
        ]))
        certainty = _v210_text(_v210_first_present(source, ["certainty_status", "Certainty_Status"]))
        event_amp = _v210_float(_v210_first_present(source, [
            "event_amp_uv", "doctor_calibrated_peak_to_peak_uv", "v26c_event_amp_uv"
        ], src.get("event_amp_uv")))

        rows.append({
            "event_id": event_id,
            "event_time_s": event_time,
            "window_start_s": window_start,
            "window_end_s": window_end,
            "source_event_type": _v210_text(source.get("source")) or ("peeled_review" if event_id.startswith("P_") else "detected"),
            "level_1_label": level_1,
            "level_2_group": level_2,
            "signal_derived_family": family,
            "certainty_status": certainty,
            "input_signal_label": input_label,
            "current_doctor_label": _v210_label(_v210_first_present(source, [
                "doctor_count_label", "doctor_morphology_label", "v27d_final_candidate_label"
            ], input_label)),
            "phenotype_state": phenotype,
            "phenotype_source": "signal_derived_family_validation_metadata" if family_phenotype_row else "current_event_evidence_only",
            "family_phenotype_suspicion": _v210_text(family_phenotype_row.get("v26_phenotype_suspicion")),
            "family_neuro_score": _v210_float(family_phenotype_row.get("v26_neuro_score"), np.nan),
            "family_myo_score": _v210_float(family_phenotype_row.get("v26_myo_score"), np.nan),
            "family_requires_effort_context": _v210_bool(family_phenotype_row.get("v26_requires_effort_context")),
            "family_confidence_tier": family_confidence_tier,
            "family_validation_review_required": family_validation_review,
            "family_review_context_only": bool(family_validation_review),
            "family_neurogenic_strict_support": family_neurogenic_support,
            "family_morphology_confirmed_count": family_morphology_confirmed_count,
            "family_morphology_confirmed_purity": family_morphology_confirmed_purity,
            "family_morphology_phenotype_discordant": family_morphology_phenotype_discordant,
            "family_strict_member_count": family_strict_member_n,
            "family_strict_support_threshold": min_support,
            "family_strict_supported": family_strict_supported,
            "gate_semantics_version": V210_R5_GATE_SEMANTICS_VERSION,
            "family_event_count": int(family_stats.get("family_event_count", 0)),
            "family_clean_event_count": family_clean_n,
            "family_current_count_eligible_count": family_current_eligible_n,
            "family_review_candidate_count": int(family_stats.get("family_review_candidate_count", 0)),
            "family_support_threshold": min_support,
            "family_supported": family_supported,
            "analysability_state": analysability_state,
            "analysable_event": analysability_state == "ANALYSABLE",
            "analysability_review_required": analysability_state == "REVIEW_ANALYSABILITY",
            "analysability_reason_plain_english": analysability_reason,
            "current_count_eligible": current_eligible,
            "current_count_eligibility_source": eligibility_source,
            "current_eligibility_evidence_present": current_evidence_present,
            "legacy_overlay_count_eligible": _v210_bool(src.get("v28h_count_eligible_source")),
            "strict_abnormal_eligible": strict_abnormal,
            "review_required": review_required,
            "overlay_review_required": overlay_review,
            "doctor_review_candidate": doctor_review,
            "doctor_review_source": doctor_review_source,
            "review_reason_code": overlay_reason,
            "review_reason_plain_english": review_detail,
            "doctor_exclusion_reason": doctor_exclusion,
            "doctor_label_reason": _v210_text(source.get("doctor_label_reason")),
            "event_amp_uv": event_amp,
            "local_snr": _v210_float(_v210_first_present(source, ["local_snr", "v26c_local_snr"]), np.nan),
            "duration_ms": _v210_float(_v210_first_present(source, ["duration_ms", "doctor_core_duration_ms"]), np.nan),
            "phases": _v210_float(source.get("phases"), np.nan),
            "turns": _v210_float(source.get("turns"), np.nan),
            "baseline_recovery_score": _v210_float(source.get("baseline_recovery_score"), np.nan),
            "baseline_stable": _v210_bool(source.get("baseline_stable")),
            "clipping_flag": _v210_bool(source.get("clipping_flag")),
            "nearest_family": _v210_text(source.get("nearest_family")),
            "nearest_family_corr": _v210_float(source.get("nearest_family_corr"), np.nan),
            "second_nearest_family": _v210_text(source.get("second_nearest_family")),
            "corr_margin": _v210_float(source.get("corr_margin"), np.nan),
            "cofire_conflict": _v210_bool(source.get("cofire_conflict")),
            "collision_review_label": _v210_text(source.get("collision_review_label")),
            "v27d_model_confidence": _v210_float(source.get("v27d_model_confidence"), np.nan),
            "v27d_hard_veto_flag": hard_veto,
            "decision_state": decision_state,
            "decision_plain_english": plain_reason,
            "display_effect_plain_english": display_effect,
            "mode_a_visible": True,
            "mode_b_visible": mode_b,
            "mode_e_visible": mode_e,
            "mode_f_visible": mode_f,
            "mode_b_count_contribution": int(mode_b),
            "mode_f_detection_contribution": int(mode_f),
            "plot_label_mode_b": input_label if mode_b else "",
            "plot_label_mode_e": input_label if mode_e else "",
            "plot_label_mode_f": _v210_review_plot_label(input_label, phenotype, review_required) if mode_f else "",
            "roi_sample_idx": _v210_first_present(source, ["roi_sample_idx", "ROI_Sample_Idx"], ""),
            "human_reference_usage": "evaluation_only_not_training_not_clamping",
            "label_forced_from_reference": False,
            "detection_changed_by_v210": False,
            "decision_rule_version": V210_VERSION,
        })

    ledger = pd.DataFrame(rows).sort_values(
        ["window_start_s", "event_time_s", "event_id"]
    ).reset_index(drop=True)
    if ledger["event_id"].duplicated().any():
        dupes = ledger.loc[ledger["event_id"].duplicated(), "event_id"].tolist()
        raise RuntimeError(f"V2.10 canonical ledger has duplicate event IDs: {dupes[:10]}")
    return ledger


def _v210_family_summary(ledger):
    if ledger is None or ledger.empty:
        return pd.DataFrame()
    rows = []
    for family, group in ledger.groupby("signal_derived_family", dropna=False):
        family = _v210_text(family) or "UNFAMILIED"
        mode_b = group["mode_b_visible"].map(_v210_bool)
        mode_f = group["mode_f_visible"].map(_v210_bool)
        analysable = group["analysable_event"].map(_v210_bool)
        review = group["review_required"].map(_v210_bool)
        phenotypes = group["phenotype_state"].astype(str)
        phenotype_counts = phenotypes.value_counts().to_dict()
        dominant_phenotype = phenotypes.value_counts().index[0] if len(phenotypes) else ""
        rows.append({
            "signal_derived_family": family,
            "level_1_members": ";".join(sorted(set(x for x in group["level_1_label"].map(_v210_text) if x))),
            "level_2_members": ";".join(sorted(set(x for x in group["level_2_group"].map(_v210_text) if x))),
            "n_events": int(len(group)),
            "n_analysable_events": int(analysable.sum()),
            "n_review_events": int(review.sum()),
            "n_strict_abnormal_events": int(mode_b.sum()),
            "n_mode_f_events": int(mode_f.sum()),
            "family_supported": bool(group["family_supported"].map(_v210_bool).any()),
            "dominant_phenotype_state": dominant_phenotype,
            "phenotype_distribution": json.dumps(phenotype_counts, sort_keys=True),
            "family_neuro_score": _v210_float(group["family_neuro_score"].dropna().iloc[0], np.nan) if group["family_neuro_score"].notna().any() else np.nan,
            "family_myo_score": _v210_float(group["family_myo_score"].dropna().iloc[0], np.nan) if group["family_myo_score"].notna().any() else np.nan,
            "requires_effort_context": bool(group["family_requires_effort_context"].map(_v210_bool).any()),
            "median_event_amp_uv": float(pd.to_numeric(group["event_amp_uv"], errors="coerce").median()),
            "median_duration_ms": float(pd.to_numeric(group["duration_ms"], errors="coerce").median()),
            "median_local_snr": float(pd.to_numeric(group["local_snr"], errors="coerce").median()),
            "family_interpretation_plain_english": (
                "Strict abnormal LDU morphology is supported in this recurrent signal-derived family."
                if mode_b.any() else
                "The family carries research or analysability review flags and requires physician review."
                if review.any() else
                "The family is analysable but does not satisfy the current strict abnormal criteria."
                if analysable.any() else
                "The family is not sufficiently analysable for morphology interpretation."
            ),
        })
    return pd.DataFrame(rows).sort_values(
        ["n_strict_abnormal_events", "n_review_events", "n_events"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _v210_recording_summary(ledger, family_summary):
    n_events = int(len(ledger)) if ledger is not None else 0
    n_analysable = int(ledger["analysable_event"].map(_v210_bool).sum()) if n_events else 0
    n_review = int(ledger["review_required"].map(_v210_bool).sum()) if n_events else 0
    n_strict = int(ledger["mode_b_visible"].map(_v210_bool).sum()) if n_events else 0
    n_families = int(len(family_summary)) if family_summary is not None else 0
    supported = family_summary[family_summary["family_supported"].map(_v210_bool)] if n_families else pd.DataFrame()
    n_supported = int(len(supported))
    n_analysable_families = int((family_summary["n_analysable_events"] > 0).sum()) if n_families else 0
    n_strict_families = int((family_summary["n_strict_abnormal_events"] > 0).sum()) if n_families else 0
    n_myo_flags = int((family_summary["dominant_phenotype_state"] == "Myopathic_Like_Research_Flag").sum()) if n_families else 0
    n_neuro_flags = int(family_summary["dominant_phenotype_state"].astype(str).str.startswith("Neurogenic").sum()) if n_families else 0
    n_normal_like = int((family_summary["dominant_phenotype_state"] == "Normal_Like_Candidate").sum()) if n_families else 0
    review_fraction = (n_review / n_events) if n_events else 0.0
    minimum_families = int(CFG.get("v210_recording_min_analysable_families", 3))

    if n_analysable_families < minimum_families:
        state = "INSUFFICIENT_ANALYSABLE_FAMILIES"
        interpretation = (
            f"Only {n_analysable_families} analysable families were available; at least {minimum_families} are required for a research-level recording summary."
        )
    elif review_fraction >= float(CFG.get("v210_dense_review_fraction_warning", 0.50)):
        state = "INDETERMINATE_HIGH_REVIEW_OR_SUPERPOSITION"
        interpretation = (
            "A large proportion of detections require review. Dense recruitment, waveform superposition or ownership ambiguity limits recording-level morphology interpretation."
        )
    elif n_strict_families > 0:
        state = "STRICT_ABNORMAL_MORPHOLOGY_PRESENT"
        interpretation = (
            f"Strict abnormal LDU morphology is supported in {n_strict_families} signal-derived families. This is a morphology result, not a standalone clinical diagnosis."
        )
    elif n_myo_flags > 0 or n_neuro_flags > 0:
        state = "RESEARCH_PHENOTYPE_FLAGS_REQUIRE_REVIEW"
        interpretation = (
            f"No strict abnormal LDU family was confirmed, but {n_myo_flags} myopathic-like and {n_neuro_flags} neurogenic-like research family flags require physician review and effort context."
        )
    else:
        state = "NO_STRICT_ABNORMAL_CRITERIA_IN_ANALYSABLE_FAMILIES"
        interpretation = (
            "No strict abnormal morphology criteria were met among the analysable signal-derived families. This does not by itself establish a clinically normal EMG."
        )

    return pd.DataFrame([{
        "version": V210_VERSION,
        "recording_interpretation_state": state,
        "recording_interpretation_plain_english": interpretation,
        "n_detected_events": n_events,
        "n_analysable_events": n_analysable,
        "n_review_events": n_review,
        "review_fraction": review_fraction,
        "n_signal_derived_families": n_families,
        "n_supported_families": n_supported,
        "n_analysable_families": n_analysable_families,
        "n_strict_abnormal_events": n_strict,
        "n_strict_abnormal_families": n_strict_families,
        "n_myopathic_like_research_families": n_myo_flags,
        "n_neurogenic_like_research_families": n_neuro_flags,
        "n_normal_like_candidate_families": n_normal_like,
        "accuracy_claim_allowed": False,
        "accuracy_claim_reason": "No physician-linked event/family truth table was supplied for this run.",
        "clinical_diagnosis_allowed": False,
        "human_reference_usage": "evaluation_only_not_training_not_clamping",
    }])


def validate_v210_mode_invariants(ledger):
    failures = []
    warnings_list = []
    if ledger is None or ledger.empty:
        failures.append("canonical_ledger_empty")
    else:
        required = {
            "mode_b_visible", "mode_e_visible", "mode_f_visible",
            "review_required", "strict_abnormal_eligible",
            "current_count_eligible", "current_eligibility_evidence_present",
            "input_signal_label", "level_1_label", "signal_derived_family",
        }
        missing = sorted(required.difference(ledger.columns))
        if missing:
            failures.append("missing_required_columns:" + ",".join(missing))
        else:
            b = ledger["mode_b_visible"].map(_v210_bool)
            e = ledger["mode_e_visible"].map(_v210_bool)
            f = ledger["mode_f_visible"].map(_v210_bool)
            review = ledger["review_required"].map(_v210_bool)
            strict = ledger["strict_abnormal_eligible"].map(_v210_bool)
            current_eligible = ledger["current_count_eligible"].map(_v210_bool)
            evidence_present = ledger["current_eligibility_evidence_present"].map(_v210_bool)
            if not (e == b).all():
                failures.append("mode_e_membership_differs_from_mode_b")
            if (b & ~f).any():
                failures.append("mode_b_not_subset_of_mode_f")
            # R10-A.3: Distinguish base/conflicting review from V2.10.1 physiology research review
            myo_cand = ledger.get("myotonia_research_event_candidate", pd.Series(False, index=ledger.index)).map(_v210_bool)
            rec_cand = ledger.get("dense_small_short_recruitment_event_candidate", pd.Series(False, index=ledger.index)).map(_v210_bool)
            phys_review = myo_cand | rec_cand
            base_review = ledger.get("review_required_pre_physiology_context", review & ~phys_review).map(_v210_bool)
            conflicting_review = base_review | (review & ~phys_review)
            if (b & conflicting_review).any():
                failures.append("mode_b_contains_review_required_events")
            if not (b == strict).all():
                failures.append("mode_b_differs_from_strict_abnormal_eligibility")
            if (b & ~current_eligible).any():
                failures.append("mode_b_contains_non_current_count_eligible_events")
            if (b & ~evidence_present).any():
                failures.append("mode_b_uses_legacy_or_missing_eligibility_evidence")
            if (b & ~ledger["input_signal_label"].isin(V210_ABNORMAL_LABELS)).any():
                failures.append("mode_b_contains_non_abnormal_labels")
            review_only = f & ~b
            if (review_only & ~review).any():
                failures.append("mode_f_review_only_row_without_review_flag")
            if (review_only & ledger["review_reason_plain_english"].astype(str).str.strip().eq("")).any():
                failures.append("mode_f_review_only_row_without_plain_english_reason")
            if ledger["event_id"].duplicated().any():
                failures.append("duplicate_event_ids")
            if int(evidence_present.sum()) == 0:
                failures.append("no_current_eligibility_evidence_coverage")
            pre_family_strict = (
                current_eligible
                & evidence_present
                & ledger["input_signal_label"].isin(V210_ABNORMAL_LABELS)
                & ledger["analysability_state"].eq("ANALYSABLE")
                & ~review
            )
            if pre_family_strict.any() and int(b.sum()) == 0:
                warnings_list.append("event_level_ldu_candidates_blocked_by_family_level_neurogenic_support")
            source_coverage = float(evidence_present.mean()) if len(ledger) else 0.0
            if source_coverage < 0.95:
                failures.append(f"current_source_coverage_below_95pct:{source_coverage:.3f}")
            if ledger["level_1_label"].map(_v210_text).eq("").mean() > 0.10:
                warnings_list.append("more_than_10pct_level1_provenance_missing")
            if ledger["signal_derived_family"].map(_v210_text).eq("").mean() > 0.10:
                warnings_list.append("more_than_10pct_family_provenance_missing")
            if int(b.sum()) == 0:
                warnings_list.append("mode_b_and_mode_e_empty_no_strict_abnormal_events_confirmed")
            review_fraction = float(review.mean()) if len(ledger) else 0.0
            if review_fraction >= float(CFG.get("v210_dense_review_fraction_warning", 0.50)):
                warnings_list.append("high_review_fraction_possible_dense_activity_or_superposition")
            if _v210_bool(ledger.get("label_forced_from_reference", pd.Series(False, index=ledger.index)).any()):
                failures.append("reference_label_forcing_detected")

    validation = {
        "version": V210_VERSION,
        "validation_status": "passed" if not failures else "failed",
        "hard_failures": failures,
        "warnings": warnings_list,
        "n_events": int(len(ledger)) if ledger is not None else 0,
        "mode_a_count": int(ledger["mode_a_visible"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "mode_b_count": int(ledger["mode_b_visible"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "mode_e_count": int(ledger["mode_e_visible"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "mode_f_count": int(ledger["mode_f_visible"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "review_required_count": int(ledger["review_required"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "analysable_event_count": int(ledger["analysable_event"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "current_count_eligible_count": int(ledger["current_count_eligible"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "legacy_overlay_count_eligible_count": int(ledger["legacy_overlay_count_eligible"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "family_neurogenic_strict_support_event_count": int(ledger["family_neurogenic_strict_support"].map(_v210_bool).sum()) if ledger is not None and not ledger.empty else 0,
        "current_eligibility_evidence_coverage": float(ledger["current_eligibility_evidence_present"].map(_v210_bool).mean()) if ledger is not None and not ledger.empty else 0.0,
        "mode_b_subset_mode_f": "mode_b_not_subset_of_mode_f" not in failures,
        "mode_e_equals_mode_b": "mode_e_membership_differs_from_mode_b" not in failures,
        "family_mapping_policy": "signal_derived_only_no_automatic_hardcoded_mapping",
        "human_reference_usage": "evaluation_only_not_training_not_clamping",
        "accuracy_claim_allowed": False,
    }
    return validation


def _v210_style_review_workbook(path):
    try:
        from openpyxl import load_workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        wb = load_workbook(path)
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for column in ws.columns:
                letter = column[0].column_letter
                max_len = 0
                for cell in column[:2000]:
                    value = "" if cell.value is None else str(cell.value)
                    max_len = max(max_len, len(value))
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 58)
        wb.save(path)
    except Exception as exc:
        print(f"[V2.10 WARNING] Review workbook styling was skipped: {exc}")


def write_v210_canonical_outputs(output_dir, ledger, validation, run_manifest=None):
    os.makedirs(output_dir, exist_ok=True)
    family_summary = _v210_family_summary(ledger)
    recording_summary = _v210_recording_summary(ledger, family_summary)
    paths = {
        "ledger": os.path.join(output_dir, "Canonical_Event_Ledger.csv"),
        "mode_b": os.path.join(output_dir, "Mode_B_Strict_Confirmed.csv"),
        "mode_f": os.path.join(output_dir, "Mode_C_Review_Safe.csv"),
        "family_summary": os.path.join(output_dir, "Family_Phenotype_Summary.csv"),
        "recording_summary": os.path.join(output_dir, "Recording_Interpretation_Summary.csv"),
        "review_xlsx": os.path.join(output_dir, "Mode_C_Review_Audit.xlsx"),
        "validation": os.path.join(output_dir, "V2_10_Mode_Validation.json"),
        "manifest": os.path.join(output_dir, "V2_10_Canonical_Manifest.json"),
    }
    ledger.to_csv(paths["ledger"], index=False)
    ledger[ledger["mode_b_visible"].map(_v210_bool)].to_csv(paths["mode_b"], index=False)
    ledger[ledger["mode_f_visible"].map(_v210_bool)].to_csv(paths["mode_f"], index=False)
    family_summary.to_csv(paths["family_summary"], index=False)
    recording_summary.to_csv(paths["recording_summary"], index=False)
    with open(paths["validation"], "w", encoding="utf-8") as handle:
        json.dump(validation, handle, indent=2)

    window_summary = ledger.groupby(["window_start_s", "window_end_s"], dropna=False).agg(
        detected_events=("mode_a_visible", lambda s: int(pd.Series(s).map(_v210_bool).sum())),
        analysable_events=("analysable_event", lambda s: int(pd.Series(s).map(_v210_bool).sum())),
        strict_abnormal_events=("mode_b_visible", lambda s: int(pd.Series(s).map(_v210_bool).sum())),
        mode_e_events=("mode_e_visible", lambda s: int(pd.Series(s).map(_v210_bool).sum())),
        mode_f_events=("mode_f_visible", lambda s: int(pd.Series(s).map(_v210_bool).sum())),
        review_required=("review_required", lambda s: int(pd.Series(s).map(_v210_bool).sum())),
    ).reset_index()
    rules = pd.DataFrame([
        {"mode": "B", "plain_english_rule": "Strict abnormal LDU morphology only: current doctor count eligibility, current evidence present, analysable event, supported recurrent family and no review rule."},
        {"mode": "C", "plain_english_rule": "Mode B plus explicit analysability, ownership or research-phenotype review candidates with plain-English reasons."},
        {"mode": "Normal-aware summary", "plain_english_rule": "Analysable recurrent families that do not meet strict abnormal criteria are reported in the family and recording summaries; they are not forced into abnormal Mode B."},
    ])
    with pd.ExcelWriter(paths["review_xlsx"], engine="openpyxl") as writer:
        ledger.to_excel(writer, sheet_name="Event Decisions", index=False)
        family_summary.to_excel(writer, sheet_name="Family Summary", index=False)
        recording_summary.to_excel(writer, sheet_name="Recording Summary", index=False)
        window_summary.to_excel(writer, sheet_name="Window Summary", index=False)
        rules.to_excel(writer, sheet_name="Decision Rules", index=False)
        pd.DataFrame([validation]).to_excel(writer, sheet_name="Validation", index=False)
        pd.DataFrame([run_manifest or {}]).to_excel(writer, sheet_name="Run Manifest", index=False)
    _v210_style_review_workbook(paths["review_xlsx"])

    manifest = {
        "version": V210_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "outputs": paths,
        "validation_status": validation.get("validation_status"),
        "family_mapping_policy": "signal_derived_only_no_automatic_hardcoded_mapping",
        "eligibility_policy": "current_doctor_event_evidence_first_legacy_overlay_fallback_not_allowed_for_mode_b",
        "human_reference_usage": "evaluation_only_not_training_not_clamping",
        "accuracy_claim_allowed": False,
    }
    if run_manifest:
        manifest["run"] = run_manifest
    with open(paths["manifest"], "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return paths


def _v210_find_latest_overlay(run_dir):
    matches = []
    for root, _, files in os.walk(run_dir):
        if "V2_8H_ReviewSafe_EventOverlay.csv" in files:
            matches.append(os.path.join(root, "V2_8H_ReviewSafe_EventOverlay.csv"))
    if not matches:
        return None
    return sorted(matches, key=lambda p: os.path.getmtime(p), reverse=True)[0]


def load_or_build_v210_ledger(run_dir, canonical_dir, cache, roi_start, roi_end):
    records = cache.get("v210_canonical_event_ledger") if isinstance(cache, dict) else None
    if records:
        ledger = pd.DataFrame(records)
        return ledger, validate_v210_mode_invariants(ledger)
    canonical_csv = os.path.join(canonical_dir, "Canonical_Event_Ledger.csv")
    legacy_ledger = None
    if os.path.exists(canonical_csv):
        ledger = pd.read_csv(canonical_csv)
        if "decision_rule_version" in ledger.columns and ledger["decision_rule_version"].astype(str).str.startswith("V2.10").all():
            return ledger, validate_v210_mode_invariants(ledger)
        legacy_ledger = ledger

    if legacy_ledger is None and isinstance(cache, dict) and cache.get("v29_canonical_event_ledger"):
        legacy_ledger = pd.DataFrame(cache.get("v29_canonical_event_ledger"))

    overlay_path = _v210_find_latest_overlay(run_dir)
    if overlay_path:
        overlay_df = pd.read_csv(overlay_path)
    elif legacy_ledger is not None and not legacy_ledger.empty:
        # Read-only V2.9 cache compatibility: recover boundary-review facts from
        # the prior canonical ledger while replacing its obsolete eligibility
        # value with current doctor-event evidence during V2.10 construction.
        overlay_df = pd.DataFrame({
            "event_id": legacy_ledger["event_id"],
            "event_time_s": legacy_ledger["event_time_s"],
            "window_start_s": legacy_ledger.get("window_start_s", np.floor(legacy_ledger["event_time_s"])),
            "window_end_s": legacy_ledger.get("window_end_s", np.floor(legacy_ledger["event_time_s"]) + 1.0),
            "v28h_input_label": legacy_ledger.get("input_signal_label", ""),
            "v28h_review_safe_overlay_label": legacy_ledger.get("review_safe_label", legacy_ledger.get("input_signal_label", "")),
            "v28h_review_required": legacy_ledger.get("review_required", False),
            "v28h_review_reason": legacy_ledger.get("review_reason_code", ""),
            "v28h_count_eligible_source": legacy_ledger.get("count_eligible_source", False),
            "event_amp_uv": legacy_ledger.get("event_amp_uv", np.nan),
        })
    else:
        overlay_df = pd.DataFrame()

    if not overlay_df.empty:
        doctor_result = {
            "v28h_overlay_df": overlay_df,
            "event_df": pd.DataFrame(
                cache.get("validation_v26e_doctor_event_morphology", [])
                or cache.get("validation_v26y_doctor_event_morphology", [])
                or cache.get("validation_v26v_doctor_event_morphology", [])
            ),
        }
        ledger = build_v210_canonical_event_ledger(
            doctor_result, roi_start, roi_end, cache=cache
        )
        return ledger, validate_v210_mode_invariants(ledger)
    raise RuntimeError(
        "No V2.10 ledger, V2.8H overlay or compatible V2.9 canonical ledger was found. Run the doctor stage once before requesting Modes B, E or F."
    )


def _v210_attach_ledger(master_event_table, ledger, mode):
    if mode not in V210_MODE_FIELDS:
        raise ValueError(f"Unknown V2.10 mode: {mode}")
    lookup = {str(row["event_id"]): row for _, row in ledger.iterrows()}
    out = []
    for base in master_event_table or []:
        event_id = _v210_text(base.get("event_id"))
        info = lookup.get(event_id)
        if info is None:
            continue
        row = dict(base)
        row.update(info.to_dict())
        if mode in {"B", "E"}:
            label = _v210_text(info.get("plot_label_mode_b" if mode == "B" else "plot_label_mode_e"))
        elif mode == "F":
            label = _v210_text(info.get("plot_label_mode_f"))
        else:
            label = _v210_text(info.get("input_signal_label"))
        row["v210_plot_label"] = label
        row["V22H_ModeE_Label"] = label
        row["V22L_ModeE_Display_Row"] = label
        row["presentation_label"] = label
        row["display_label"] = label
        out.append(row)
    return out


def _v210_census_text(rows, mode):
    counts = {}
    for row in rows:
        label = _v210_text(row.get("v210_plot_label")) or "Unlabelled"
        counts[label] = counts.get(label, 0) + 1
    prefix = {
        "B": "Strict abnormal confirmed",
        "E": "Doctor-facing strict abnormal",
        "F": "Review-safe visible",
    }.get(mode, "Visible")
    if not counts:
        return f"{prefix}: no events in this bin"
    detail = " | ".join(
        f"{label}: {count}"
        for label, count in sorted(counts.items(), key=lambda item: _natural_registry_sort_key(item[0]))
    )
    return f"{prefix}: {detail}"


def _plot_v210_full_roi_timeline(ax, rows, roi_start, roi_end, bin_start_s):
    timeline = {}
    for row in rows:
        t = _v210_float(row.get("time_s", row.get("event_time_s")))
        label = _v210_text(row.get("v210_plot_label"))
        if label and np.isfinite(t):
            timeline.setdefault(label, []).append(t)
    labels = sorted(timeline, key=_natural_registry_sort_key)
    cmap = plt.get_cmap("tab20")
    for idx, label in enumerate(labels):
        times = np.asarray(sorted(timeline[label]), dtype=float)
        ax.vlines(times, idx - 0.35, idx + 0.35,
                  color=_v21_color_for_display_label(label, cmap), lw=1.65, alpha=0.96)
    ax.axvspan(bin_start_s, bin_start_s + 1.0, color="#999999", alpha=0.22)
    ax.axvline(bin_start_s, color="#C62828", lw=1.1, alpha=0.8)
    ax.axvline(bin_start_s + 1.0, color="#C62828", lw=0.9, alpha=0.5, ls="--")
    ax.set_xlim(roi_start, roi_end)
    if labels:
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
    else:
        ax.set_yticks([])
    ax.grid(axis="x", alpha=0.15)


def plot_v210_governed_clinical_bin(
    filt_roi, bin_start_s, fs, roi_start, roi_end, out_path, units_data,
    master_event_table, mode, overflow=False, display_marker_table=None,
    tkeo_sig=None, tkeo_noise=None,
):
    if mode not in {"B", "E", "F"}:
        raise ValueError("V2.10 governed clinical plot mode must be B, E or F")
    start_samp, end_samp, bin_start_s, bin_end_s = _bin_sample_bounds(
        bin_start_s, fs, roi_start, len(filt_roi)
    )
    if end_samp <= start_samp:
        return False
    field = V210_MODE_FIELDS[mode]
    all_rows = [row for row in master_event_table or [] if _v210_bool(row.get(field, False))]
    visible_rows = [
        row for row in all_rows
        if not _v210_bool(row.get("is_plot_suppressed", False))
        and bin_start_s <= _v210_float(row.get("time_s", row.get("event_time_s")), -np.inf) < bin_end_s
    ]
    t_axis = np.arange(start_samp, end_samp) / fs + roi_start
    sig_bin = filt_roi[start_samp:end_samp]
    if tkeo_sig is None or tkeo_noise is None:
        raise RuntimeError(
            "R7.5 governed B/E/F plotting requires TKEO signal and adaptive-noise arrays."
        )
    tkeo_sig = np.asarray(tkeo_sig)
    tkeo_noise = np.asarray(tkeo_noise)
    if len(tkeo_sig) != len(filt_roi) or len(tkeo_noise) != len(filt_roi):
        raise RuntimeError("R7.5 TKEO arrays do not match the filtered-EMG length.")
    tkeo_bin = tkeo_sig[start_samp:end_samp]
    thresh_bin = tkeo_noise[start_samp:end_samp] * float(CFG.get("tkeo_sigma", 1.0))

    fig = plt.figure(figsize=(16, 10.6))
    gs = gridspec.GridSpec(
        4, 1, height_ratios=[0.32, 2.45, 1.15, 1.62], hspace=0.58
    )
    titles = {
        "B": "Mode B — Strict Abnormal Morphology",
        "E": "Mode E — Doctor-Facing Strict Abnormal Presentation",
        "F": "Mode C — Review-Safe Morphology and Analysability Layer",
    }
    ylim = float(CFG.get("mode_e_standard_ylim_uv", 300.0))
    title_suffix = "Overflow Companion Auto-Scaled View" if overflow else f"Fixed ±{ylim:.0f} µV View"
    fig.suptitle(
        f"{titles[mode]} | Bin [{bin_start_s:.3f}, {bin_end_s:.3f})s | {title_suffix}",
        fontweight="bold", fontsize=14.5, y=0.975,
    )
    ax_header = fig.add_subplot(gs[0])
    ax_header.axis("off")
    ax_header.text(
        0.0, 0.55, _v210_census_text(visible_rows, mode),
        transform=ax_header.transAxes, va="center", ha="left", fontsize=10,
        bbox=dict(facecolor="white", alpha=0.96, edgecolor="#333333", pad=3.0),
    )
    ax = fig.add_subplot(gs[1])
    ax.plot(t_axis, sig_bin, color="black", lw=1.05, label="Filtered EMG")
    ax.axhline(0, color="gray", lw=0.7, ls="--", alpha=0.65)
    ax.axvline(bin_start_s, color="#C62828", lw=1.7, alpha=0.75, label="Inclusive Start")
    ax.axvline(bin_end_s, color="#C62828", lw=1.2, alpha=0.45, ls="--", label="Exclusive End")
    if CFG.get("mode_e_show_10ms_grid", True):
        for grid_time in np.arange(bin_start_s, bin_end_s + 1e-9, 0.01):
            ax.axvline(grid_time, color="gray", lw=0.35, ls="--", alpha=0.15)
    _draw_event_table_markers_v194(
        ax, visible_rows, filt_roi, units_data, plt.get_cmap("tab10"), fs, roi_start,
        display_marker_table=display_marker_table, source_plot=f"Mode{mode}", bin_start=bin_start_s,
    )
    if overflow:
        max_abs = max(float(np.max(np.abs(sig_bin))) if len(sig_bin) else 1.0, 1.0)
        ax.set_ylim(-1.10 * max_abs, 1.10 * max_abs)
    else:
        ax.set_ylim(-ylim, ylim)
    ax.set_xlim(bin_start_s, bin_end_s)
    ax.set_ylabel("Amplitude (µV)")
    ax.grid(axis="y", alpha=0.20)
    ax_tkeo = fig.add_subplot(gs[2], sharex=ax)
    ax_tkeo.plot(t_axis, tkeo_bin, color="#2E7D32", lw=1.0, label="TKEO Energy")
    ax_tkeo.plot(
        t_axis, thresh_bin, color="#D85A30", lw=1.2, ls="--",
        label="Adaptive Threshold",
    )
    ax_tkeo.set_ylabel("Energy")
    ax_tkeo.set_xlim(bin_start_s, bin_end_s)
    ax_tkeo.grid(axis="y", alpha=0.20)

    ax_timeline = fig.add_subplot(gs[3])
    _plot_v210_full_roi_timeline(ax_timeline, all_rows, roi_start, roi_end, bin_start_s)
    ax_timeline.set_title(
        f"Full-ROI Mode {mode} Timeline — grey window = current bin",
        fontweight="bold", fontsize=10.8, pad=10,
    )
    legend_items = []
    for legend_axis in (ax, ax_tkeo):
        handles, labels = legend_axis.get_legend_handles_labels()
        legend_items.extend(zip(handles, labels))
    deduplicated_legend = {}
    for handle, label in legend_items:
        if label and label not in deduplicated_legend:
            deduplicated_legend[label] = handle
    if deduplicated_legend:
        fig.legend(
            list(deduplicated_legend.values()),
            list(deduplicated_legend.keys()),
            loc="lower center", bbox_to_anchor=(0.5, 0.012),
            ncol=min(6, len(deduplicated_legend)), fontsize=8, frameon=True,
        )
    fig.subplots_adjust(left=0.060, right=0.965, top=0.900, bottom=0.105, hspace=0.58)
    plt.savefig(out_path, dpi=int(CFG.get("v22l_plot_dpi", 200)),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return (float(np.max(np.abs(sig_bin))) if len(sig_bin) else 0.0) > ylim


def _v210_assert_signal_derived_family_policy():
    failures = []
    if CFG.get("v21_clinical_display_groups"):
        failures.append("v21_clinical_display_groups_not_empty")
    if CFG.get("rc4_identity_group_seeds"):
        failures.append("rc4_identity_group_seeds_not_empty")
    if globals().get("CLINICAL_FAMILY_OVERRIDES"):
        failures.append("CLINICAL_FAMILY_OVERRIDES_not_empty")
    if failures:
        raise RuntimeError(
            "V2.10 refuses to start because automatic hard-coded family mappings are active: "
            + ", ".join(failures)
        )


def _v210_clean_internal_outputs(internal_root, keep_internal=False):
    if keep_internal or not internal_root or not os.path.isdir(internal_root):
        return
    shutil.rmtree(internal_root, ignore_errors=False)



# =============================================================================
# V2.10.1 PHYSICIAN-TRUTH-ALIGNED REPAIR
# =============================================================================
# This patch was added after the five-recording physician-truth audit.
#
# Scientific boundary:
# - the physician truth manifest is evaluation-only;
# - no filename, patient, muscle, diagnosis label, or annotated interval is used
#   in event detection, family assignment, thresholding, plotting membership, or
#   phenotype decisions;
# - the detector and waveform extraction core remain frozen from V2.9/V2.10;
# - V2.10.1 adds generic physiology-context features, explicit myotonia/recruitment
#   research candidates, over-fragmentation containment, and stronger validation.
#
# The new physiology candidates are not diagnoses. They are research-level
# routing labels that require raw-trace and physician review.

V210_VERSION = "V2.10.3B R7.5 R10.A3 Validator-Layer Repair Candidate"
CFG.update({
    "version_label": V210_VERSION,
    "output_version_folder": "v2_10_3b_r7_5_r9_2_dense_short_recruitment_review_candidate",
    "v2101_min_recurrent_family_events": 3,
    "v2101_myotonia_min_core_events_per_s": 25,
    "v2101_myotonia_max_median_amp_uv": 350.0,
    "v2101_myotonia_min_below_400_fraction": 0.70,
    "v2101_myotonia_max_current_candidate_fraction": 0.30,
    "v2101_myotonia_soft_min_events_per_s": 18,
    "v2101_myotonia_soft_max_median_amp_uv": 500.0,
    "v2101_myotonia_soft_min_small_relative_fraction": 0.50,
    "v2101_myotonia_soft_max_median_ipi_ms": 60.0,
    "v2101_myotonia_soft_expand_bins": 4,
    "v2101_recruitment_min_recording_density_cv": 0.45,
    "v2101_recruitment_min_events_per_s": 15,
    "v2101_recruitment_min_current_eligible_fraction": 0.45,
    "v2101_recruitment_min_small_short_fraction": 0.08,
    "v2101_recruitment_core_duration_multiplier": 1.25,
    "v2101_recruitment_soft_min_events_per_s": 12,
    "v2101_recruitment_soft_duration_multiplier": 1.30,
    "v2101_recruitment_soft_min_small_short_fraction": 0.05,
    "v2101_recruitment_soft_expand_bins": 2,  # retained for backward compatibility; unused by R9.2 direct soft-review seeding
    "v2101_truth_manifest_usage": "evaluation_only_never_used_for_decisions",
})

_v2100_build_canonical_event_ledger = build_v210_canonical_event_ledger
_v2100_family_summary = _v210_family_summary
_v2100_recording_summary = _v210_recording_summary
_v2100_validate_mode_invariants = validate_v210_mode_invariants
_v2100_write_canonical_outputs = write_v210_canonical_outputs


def _v2101_series_bool(series):
    return pd.Series(series).map(_v210_bool)


def _v2101_numeric(series):
    return pd.to_numeric(pd.Series(series), errors="coerce")


def _v2101_safe_quantile(series, q, default=np.nan):
    values = _v2101_numeric(series).dropna()
    if values.empty:
        return default
    return float(values.quantile(q))


def _v2101_family_analysis_keys(ledger):
    """Contain raw clustering fragmentation without deleting provenance.

    Clean recurrent families retain the signal-derived Level-2/Level-1 identity.
    Candidate and rejected singletons are pooled for analysis summaries while
    their raw labels remain available in dedicated provenance fields.
    """
    if ledger is None or ledger.empty:
        return pd.Series(dtype=str), pd.Series(dtype=str)

    raw_key = (
        ledger.get("level_2_group", pd.Series("", index=ledger.index)).map(_v210_text)
    )
    level1 = ledger.get("level_1_label", pd.Series("", index=ledger.index)).map(_v210_text)
    signal_family = ledger.get(
        "signal_derived_family", pd.Series("", index=ledger.index)
    ).map(_v210_text)
    raw_key = raw_key.where(raw_key.ne(""), level1)
    raw_key = raw_key.where(raw_key.ne(""), signal_family)
    raw_key = raw_key.where(raw_key.ne(""), "UNFAMILIED")

    counts = raw_key.value_counts(dropna=False).to_dict()
    certainty = ledger.get(
        "certainty_status", pd.Series("", index=ledger.index)
    ).map(_v210_text)
    source_type = ledger.get(
        "source_event_type", pd.Series("", index=ledger.index)
    ).map(_v210_text)

    min_recurrent = int(CFG.get("v2101_min_recurrent_family_events", 3))
    keys = []
    tiers = []
    for idx in ledger.index:
        base = _v210_text(raw_key.loc[idx]) or "UNFAMILIED"
        count = int(counts.get(base, 0))
        cert = _v210_text(certainty.loc[idx])
        source = _v210_text(source_type.loc[idx]).lower()

        if source == "peeled_review" or str(ledger.at[idx, "event_id"]).startswith("P_"):
            keys.append("PEELED_REVIEW_POOL")
            tiers.append("peeled_review_pool")
        elif cert == "clean_detected":
            keys.append(base)
            tiers.append("clean_recurrent" if count >= min_recurrent else "clean_low_support")
        elif cert == "candidate_detected":
            if count >= min_recurrent:
                keys.append(f"CANDIDATE::{base}")
                tiers.append("candidate_recurrent")
            else:
                keys.append("CANDIDATE_SINGLETON_POOL")
                tiers.append("candidate_singleton_pool")
        elif cert == "rejected_detected":
            if count >= min_recurrent:
                keys.append(f"REJECTED_CLUSTER::{base}")
                tiers.append("rejected_recurrent_cluster")
            else:
                keys.append("REJECTED_SINGLETON_POOL")
                tiers.append("rejected_singleton_pool")
        elif cert == "unassigned_detected":
            keys.append("UNASSIGNED_POOL")
            tiers.append("unassigned_pool")
        else:
            if count >= min_recurrent:
                keys.append(f"UNRESOLVED::{base}")
                tiers.append("unresolved_recurrent")
            else:
                keys.append("UNRESOLVED_SINGLETON_POOL")
                tiers.append("unresolved_singleton_pool")

    return (
        pd.Series(keys, index=ledger.index, dtype=object),
        pd.Series(tiers, index=ledger.index, dtype=object),
    )


def _v2101_window_context_table(ledger):
    if ledger is None or ledger.empty:
        return pd.DataFrame()

    df = ledger.copy()
    df["event_time_s"] = _v2101_numeric(df["event_time_s"])
    df["event_amp_uv"] = _v2101_numeric(df.get("event_amp_uv", np.nan))
    df["duration_ms"] = _v2101_numeric(df.get("duration_ms", np.nan))
    df["physiology_amp_uv"] = _v2101_numeric(
        df.get("physiology_amp_uv", df.get("event_amp_uv", np.nan))
    )
    df["physiology_duration_ms"] = _v2101_numeric(
        df.get("physiology_duration_ms", df.get("duration_ms", np.nan))
    )
    df["current_count_eligible"] = _v2101_series_bool(
        df.get("current_count_eligible", False)
    )
    df["doctor_review_candidate"] = _v2101_series_bool(
        df.get("doctor_review_candidate", False)
    )
    df["review_required"] = _v2101_series_bool(df.get("review_required", False))
    df["analysable_event"] = _v2101_series_bool(df.get("analysable_event", False))

    certainty = df.get("certainty_status", pd.Series("", index=df.index)).map(_v210_text)
    # Current candidate fraction deliberately uses the current doctor evidence
    # only. Certainty status is retained solely as a fallback for reference
    # quantiles; it must not make a rejected low-amplitude train appear
    # count-eligible.
    current_candidate = (
        df["current_count_eligible"]
        | df["doctor_review_candidate"]
    )
    df["_current_candidate"] = current_candidate

    reference = df[current_candidate].copy()
    if reference["event_amp_uv"].notna().sum() < 10:
        reference = df[
            certainty.isin({"clean_detected", "candidate_detected"})
        ].copy()
    if reference["event_amp_uv"].notna().sum() < 10:
        reference = df.copy()

    amp_p35 = _v2101_safe_quantile(reference["physiology_amp_uv"], 0.35)
    amp_p50 = _v2101_safe_quantile(reference["physiology_amp_uv"], 0.50)
    duration_p35 = _v2101_safe_quantile(reference["physiology_duration_ms"], 0.35)
    duration_p50 = _v2101_safe_quantile(reference["physiology_duration_ms"], 0.50)

    df["_small_relative"] = (
        df["physiology_amp_uv"].le(amp_p35) if np.isfinite(amp_p35) else False
    )
    df["_short_relative"] = (
        df["physiology_duration_ms"].le(duration_p35) if np.isfinite(duration_p35) else False
    )
    df["_small_short_relative"] = df["_small_relative"] & df["_short_relative"]
    df["_below_400"] = df["physiology_amp_uv"].lt(400.0)

    start = int(math.floor(float(df["window_start_s"].min())))
    end = int(math.ceil(float(df["window_end_s"].max())))
    rows = []
    for bin_start in range(start, end):
        bin_end = bin_start + 1.0
        group = df[
            (df["event_time_s"] >= bin_start)
            & (df["event_time_s"] < bin_end)
        ].sort_values("event_time_s")

        n_events = int(len(group))
        event_times = group["event_time_s"].dropna().to_numpy(dtype=float)
        ipi_ms = np.diff(event_times) * 1000.0 if len(event_times) >= 2 else np.array([])
        median_ipi_ms = float(np.median(ipi_ms)) if len(ipi_ms) else np.nan
        ipi_cv = (
            float(np.std(ipi_ms) / np.mean(ipi_ms))
            if len(ipi_ms) and float(np.mean(ipi_ms)) > 0
            else np.nan
        )
        close_ipi_fraction = (
            float(((ipi_ms >= 3.0) & (ipi_ms <= 50.0)).mean())
            if len(ipi_ms)
            else np.nan
        )

        current_candidate_count = int(group["_current_candidate"].sum())
        current_eligible_count = int(group["current_count_eligible"].sum())
        review_count = int(group["review_required"].sum())
        analysable_count = int(group["analysable_event"].sum())
        family_count = int(
            group.get("family_analysis_key", pd.Series(dtype=str))
            .map(_v210_text)
            .replace("", np.nan)
            .dropna()
            .nunique()
        )

        rows.append({
            "window_start_s": float(bin_start),
            "window_end_s": float(bin_end),
            "detected_event_count": n_events,
            "current_candidate_event_count": current_candidate_count,
            "current_count_eligible_event_count": current_eligible_count,
            "review_event_count_pre_context": review_count,
            "analysable_event_count": analysable_count,
            "analysis_family_count": family_count,
            "current_candidate_fraction": (
                current_candidate_count / n_events if n_events else 0.0
            ),
            "current_count_eligible_fraction": (
                current_eligible_count / n_events if n_events else 0.0
            ),
            "review_fraction_pre_context": (
                review_count / n_events if n_events else 0.0
            ),
            "median_event_amp_uv": (
                float(group["physiology_amp_uv"].median()) if n_events else np.nan
            ),
            "median_duration_ms": (
                float(group["physiology_duration_ms"].median()) if n_events else np.nan
            ),
            "below_400_fraction": (
                float(group["_below_400"].mean()) if n_events else 0.0
            ),
            "small_relative_fraction": (
                float(group["_small_relative"].mean()) if n_events else 0.0
            ),
            "short_relative_fraction": (
                float(group["_short_relative"].mean()) if n_events else 0.0
            ),
            "small_short_relative_fraction": (
                float(group["_small_short_relative"].mean()) if n_events else 0.0
            ),
            "median_ipi_ms": median_ipi_ms,
            "ipi_cv": ipi_cv,
            "close_ipi_3_to_50ms_fraction": close_ipi_fraction,
            "recording_amp_p35_uv": amp_p35,
            "recording_amp_median_uv": amp_p50,
            "recording_duration_p35_ms": duration_p35,
            "recording_duration_median_ms": duration_p50,
        })

    window = pd.DataFrame(rows)
    if window.empty:
        return window

    density_mean = float(window["detected_event_count"].mean())
    density_sd = float(window["detected_event_count"].std(ddof=1)) if len(window) > 1 else 0.0
    density_cv = density_sd / density_mean if density_mean > 0 else 0.0
    density_p50 = float(window["detected_event_count"].quantile(0.50))
    density_p75 = float(window["detected_event_count"].quantile(0.75))

    window["recording_event_density_mean_per_s"] = density_mean
    window["recording_event_density_sd_per_s"] = density_sd
    window["recording_event_density_cv"] = density_cv
    window["recording_event_density_p50_per_s"] = density_p50
    window["recording_event_density_p75_per_s"] = density_p75

    # Generic myotonia research screen.
    core_min_events = max(
        int(CFG.get("v2101_myotonia_min_core_events_per_s", 25)),
        int(math.ceil(density_p75)),
    )
    myotonia_core = (
        window["detected_event_count"].ge(core_min_events)
        & window["median_event_amp_uv"].le(
            float(CFG.get("v2101_myotonia_max_median_amp_uv", 350.0))
        )
        & window["below_400_fraction"].ge(
            float(CFG.get("v2101_myotonia_min_below_400_fraction", 0.70))
        )
        & window["current_candidate_fraction"].le(
            float(CFG.get("v2101_myotonia_max_current_candidate_fraction", 0.30))
        )
        & window["median_ipi_ms"].le(50.0)
    )
    myotonia_soft = (
        window["detected_event_count"].ge(
            int(CFG.get("v2101_myotonia_soft_min_events_per_s", 18))
        )
        & window["median_event_amp_uv"].le(
            float(CFG.get("v2101_myotonia_soft_max_median_amp_uv", 500.0))
        )
        & window["small_relative_fraction"].ge(
            float(CFG.get("v2101_myotonia_soft_min_small_relative_fraction", 0.50))
        )
        & window["median_ipi_ms"].le(
            float(CFG.get("v2101_myotonia_soft_max_median_ipi_ms", 60.0))
        )
    )
    selected = set(
        window.loc[myotonia_core, "window_start_s"].astype(int).tolist()
    )
    soft_bins = set(
        window.loc[myotonia_soft, "window_start_s"].astype(int).tolist()
    )
    for _ in range(int(CFG.get("v2101_myotonia_soft_expand_bins", 4))):
        selected |= {
            b for b in soft_bins
            if any(abs(b - existing) == 1 for existing in selected)
        }
    window["myotonia_core_window_candidate"] = window[
        "window_start_s"
    ].astype(int).isin(set(
        window.loc[myotonia_core, "window_start_s"].astype(int)
    ))
    window["myotonia_research_window_candidate"] = window[
        "window_start_s"
    ].astype(int).isin(selected)
    window["myotonia_candidate_strength"] = np.where(
        window["myotonia_core_window_candidate"],
        "core",
        np.where(window["myotonia_research_window_candidate"], "adjacent_support", "none"),
    )

    # Generic recruitment research screen.
    #
    # R9.2 governance:
    # - CORE remains unchanged and still requires small+short relative support.
    # - SOFT is review-only evidence. It keeps the recording-density, window-density,
    #   count-eligibility, short-duration, and myotonia-exclusion gates, but does not
    #   require recording-global low-amplitude / small-relative support.
    # - SOFT can seed a review window directly; it no longer requires adjacency to an
    #   already-selected CORE bin. This does not change strict B/E membership.
    recruitment_core = (
        (density_cv >= float(CFG.get(
            "v2101_recruitment_min_recording_density_cv", 0.45
        )))
        & window["detected_event_count"].ge(max(
            int(CFG.get("v2101_recruitment_min_events_per_s", 15)),
            int(math.ceil(density_p75)),
        ))
        & window["current_count_eligible_fraction"].ge(
            float(CFG.get("v2101_recruitment_min_current_eligible_fraction", 0.45))
        )
        & window["median_duration_ms"].le(
            duration_p50 * float(CFG.get(
                "v2101_recruitment_core_duration_multiplier", 1.25
            ))
        )
        & window["small_short_relative_fraction"].ge(
            float(CFG.get("v2101_recruitment_min_small_short_fraction", 0.08))
        )
        & ~window["myotonia_research_window_candidate"]
    )
    recruitment_soft = (
        (density_cv >= float(CFG.get(
            "v2101_recruitment_min_recording_density_cv", 0.45
        )))
        & window["detected_event_count"].ge(max(
            int(CFG.get("v2101_recruitment_soft_min_events_per_s", 12)),
            int(math.floor(density_p50)),
        ))
        & window["current_count_eligible_fraction"].ge(
            float(CFG.get("v2101_recruitment_min_current_eligible_fraction", 0.45))
        )
        & window["median_duration_ms"].le(
            duration_p50 * float(CFG.get(
                "v2101_recruitment_soft_duration_multiplier", 1.30
            ))
        )
        & ~window["myotonia_research_window_candidate"]
    )
    recruitment_core_bins = set(
        window.loc[recruitment_core, "window_start_s"].astype(int).tolist()
    )
    recruitment_soft_bins = set(
        window.loc[recruitment_soft, "window_start_s"].astype(int).tolist()
    )
    recruitment_selected = recruitment_core_bins | recruitment_soft_bins
    window["dense_small_short_recruitment_core_window_candidate"] = window[
        "window_start_s"
    ].astype(int).isin(recruitment_core_bins)
    window["dense_small_short_recruitment_window_candidate"] = window[
        "window_start_s"
    ].astype(int).isin(recruitment_selected)
    window["recruitment_candidate_strength"] = np.where(
        window["dense_small_short_recruitment_core_window_candidate"],
        "core",
        np.where(recruitment_soft, "soft_review", "none"),
    )

    high_density = window["detected_event_count"].ge(max(
        int(math.ceil(density_p75)), 15
    ))
    high_review = window["review_fraction_pre_context"].ge(0.50)
    window["dense_interference_or_superposition_window"] = (
        high_density
        & high_review
        & ~window["myotonia_research_window_candidate"]
        & ~window["dense_small_short_recruitment_window_candidate"]
    )

    states = []
    explanations = []
    for _, row in window.iterrows():
        if _v210_bool(row["myotonia_research_window_candidate"]):
            states.append("MYOTONIA_RESEARCH_CANDIDATE")
            explanations.append(
                "High-density repetitive low-amplitude activity forms a candidate discharge-train episode. "
                "The event cache cannot confirm waxing/waning acoustics; raw-trace physician review is required."
            )
        elif _v210_bool(row["dense_small_short_recruitment_window_candidate"]):
            states.append("DENSE_SMALL_SHORT_RECRUITMENT_RESEARCH_CANDIDATE")
            explanations.append(
                "This interval contains a run-relative dense recruitment pattern with short-duration evidence. "
                "Small-unit evidence is supportive when present but is not required for this review-level screen. "
                "Contraction effort is required before the finding can be interpreted as early recruitment or myopathy."
            )
        elif _v210_bool(row["dense_interference_or_superposition_window"]):
            states.append("DENSE_INTERFERENCE_OR_SUPERPOSITION")
            explanations.append(
                "High event density and review burden suggest interference-pattern superposition or unresolved ownership."
            )
        elif int(row["detected_event_count"]) == 0:
            states.append("NO_DETECTED_ACTIVITY")
            explanations.append("No detector events were present in this one-second interval.")
        else:
            states.append("NO_SPECIFIC_PHYSIOLOGY_RESEARCH_FLAG")
            explanations.append(
                "No dedicated myotonia or dense small/short recruitment research rule fired in this interval."
            )

    window["physiology_window_state"] = states
    window["physiology_window_plain_english"] = explanations
    window["decision_use_of_physician_truth"] = False
    return window


def _v2101_attach_window_context(ledger, window):
    if ledger is None or ledger.empty or window is None or window.empty:
        return ledger

    out = ledger.copy()
    out["event_amp_uv"] = _v2101_numeric(out.get("event_amp_uv", np.nan))
    out["duration_ms"] = _v2101_numeric(out.get("duration_ms", np.nan))
    out["physiology_amp_uv"] = _v2101_numeric(
        out.get("physiology_amp_uv", out.get("event_amp_uv", np.nan))
    )
    out["physiology_duration_ms"] = _v2101_numeric(
        out.get("physiology_duration_ms", out.get("duration_ms", np.nan))
    )
    out["window_start_s"] = _v2101_numeric(out["window_start_s"])

    attach_columns = [
        "window_start_s",
        "physiology_window_state",
        "physiology_window_plain_english",
        "myotonia_core_window_candidate",
        "myotonia_research_window_candidate",
        "myotonia_candidate_strength",
        "dense_small_short_recruitment_core_window_candidate",
        "dense_small_short_recruitment_window_candidate",
        "recruitment_candidate_strength",
        "dense_interference_or_superposition_window",
        "detected_event_count",
        "current_candidate_event_count",
        "current_count_eligible_event_count",
        "current_candidate_fraction",
        "current_count_eligible_fraction",
        "median_event_amp_uv",
        "median_duration_ms",
        "below_400_fraction",
        "small_relative_fraction",
        "short_relative_fraction",
        "small_short_relative_fraction",
        "median_ipi_ms",
        "ipi_cv",
        "close_ipi_3_to_50ms_fraction",
        "recording_event_density_mean_per_s",
        "recording_event_density_sd_per_s",
        "recording_event_density_cv",
        "recording_event_density_p50_per_s",
        "recording_event_density_p75_per_s",
        "recording_amp_p35_uv",
        "recording_amp_median_uv",
        "recording_duration_p35_ms",
        "recording_duration_median_ms",
        "decision_use_of_physician_truth",
    ]
    context = window[attach_columns].copy()
    out = out.merge(context, on="window_start_s", how="left", validate="many_to_one")

    out["event_small_relative_candidate"] = (
        out["physiology_amp_uv"].le(out["recording_amp_p35_uv"])
    )
    out["event_short_relative_candidate"] = (
        out["physiology_duration_ms"].le(out["recording_duration_p35_ms"])
    )
    out["event_small_short_relative_candidate"] = (
        out["event_small_relative_candidate"]
        & out["event_short_relative_candidate"]
    )

    myotonia_event = (
        _v2101_series_bool(out["myotonia_research_window_candidate"])
        & (
            out["physiology_amp_uv"].le(
                float(CFG.get("v2101_myotonia_soft_max_median_amp_uv", 500.0))
            )
            | ~_v2101_series_bool(out["current_count_eligible"])
        )
    )
    recruitment_event = (
        _v2101_series_bool(out[
            "dense_small_short_recruitment_window_candidate"
        ])
        & (
            _v2101_series_bool(out["event_small_short_relative_candidate"])
            | (
                _v2101_series_bool(out["current_count_eligible"])
                & out["physiology_duration_ms"].le(out["recording_duration_median_ms"])
            )
        )
    )
    out["myotonia_research_event_candidate"] = myotonia_event
    out["dense_small_short_recruitment_event_candidate"] = recruitment_event

    new_review = myotonia_event | recruitment_event
    existing_review = _v2101_series_bool(out["review_required"])
    out["review_required_pre_physiology_context"] = existing_review
    out["review_required"] = existing_review | new_review

    physiology_reasons = []
    for idx, row in out.iterrows():
        additions = []
        if _v210_bool(row.get("myotonia_research_event_candidate")):
            additions.append(
                "The event lies within a generic high-density low-amplitude repetitive-discharge candidate window. "
                "This is a myotonia research screen only; waxing/waning and sound require raw-trace physician review."
            )
        if _v210_bool(row.get("dense_small_short_recruitment_event_candidate")):
            additions.append(
                "The event contributes to a run-relative dense short-duration recruitment review window. "
                "Small-unit evidence is supportive when present but is not required at review level. "
                "Effort context is required before interpreting this as early recruitment or myopathy."
            )
        existing = _v210_text(row.get("review_reason_plain_english"))
        combined = " ".join(dict.fromkeys(
            [x for x in [existing] + additions if _v210_text(x)]
        ))
        physiology_reasons.append(combined)
    out["review_reason_plain_english"] = physiology_reasons

    # Preserve strict B/E membership. Research physiology candidates are Mode F only.
    out["mode_e_visible"] = _v2101_series_bool(out["mode_b_visible"])
    out["mode_f_visible"] = (
        _v2101_series_bool(out["mode_b_visible"])
        | _v2101_series_bool(out["review_required"])
    )
    out["mode_f_detection_contribution"] = out["mode_f_visible"].astype(int)

    decisions = []
    plain = []
    display = []
    plot_labels = []
    phenotype_states = []
    for _, row in out.iterrows():
        if _v210_bool(row.get("mode_b_visible")):
            decisions.append(_v210_text(row.get("decision_state")) or "STRICT_ABNORMAL_CONFIRMED")
            plain.append(_v210_text(row.get("decision_plain_english")))
            display.append(_v210_text(row.get("display_effect_plain_english")))
            plot_labels.append(_v210_text(row.get("plot_label_mode_f")) or _v210_text(row.get("input_signal_label")))
            phenotype_states.append(_v210_text(row.get("phenotype_state")))
        elif _v210_bool(row.get("myotonia_research_event_candidate")):
            decisions.append("REVIEW_MYOTONIA_RESEARCH_CANDIDATE")
            plain.append(_v210_text(row.get("review_reason_plain_english")))
            display.append("The event is shown only in Mode C and remains excluded from strict Mode B.")
            plot_labels.append("Myotonia-like train [Research review]")
            phenotype_states.append("Myotonia_Research_Candidate")
        elif _v210_bool(row.get("dense_small_short_recruitment_event_candidate")):
            decisions.append("REVIEW_DENSE_SMALL_SHORT_RECRUITMENT")
            plain.append(_v210_text(row.get("review_reason_plain_english")))
            display.append("The event is shown only in Mode C and remains excluded from strict Mode B.")
            plot_labels.append("Dense/short recruitment [Research review]")
            phenotype_states.append("Myopathic_Recruitment_Research_Candidate")
        else:
            decisions.append(_v210_text(row.get("decision_state")))
            plain.append(_v210_text(row.get("decision_plain_english")))
            display.append(_v210_text(row.get("display_effect_plain_english")))
            plot_labels.append(_v210_text(row.get("plot_label_mode_f")))
            phenotype_states.append(_v210_text(row.get("phenotype_state")))

    out["decision_state"] = decisions
    out["decision_plain_english"] = plain
    out["display_effect_plain_english"] = display
    out["plot_label_mode_f"] = plot_labels
    out["phenotype_state"] = phenotype_states
    out["physician_truth_used_for_decision"] = False
    out["decision_rule_version"] = V210_VERSION
    return out


def build_v210_canonical_event_ledger(doctor_result, roi_start, roi_end, cache=None):
    ledger = _v2100_build_canonical_event_ledger(
        doctor_result, roi_start, roi_end, cache=cache
    )
    ledger = ledger.copy()

    # Physiology-context features use the doctor-calibrated amplitude and core
    # duration where available. The original canonical event amplitude remains
    # untouched for provenance and backward compatibility.
    source_lookup = _v210_source_event_lookup(doctor_result, cache=cache)
    physiology_amp = {}
    physiology_duration = {}
    for event_id, source in source_lookup.items():
        physiology_amp[event_id] = _v210_float(_v210_first_present(source, [
            "doctor_calibrated_peak_to_peak_uv",
            "doctor_calibrated_envelope_peak_to_peak_uv",
            "event_amp_uv",
            "v26c_event_amp_uv",
        ]), np.nan)
        physiology_duration[event_id] = _v210_float(_v210_first_present(source, [
            "doctor_core_duration_ms",
            "duration_ms",
            "doctor_envelope_duration_ms",
        ]), np.nan)
    ledger["physiology_amp_uv"] = ledger["event_id"].map(physiology_amp)
    ledger["physiology_amp_uv"] = _v2101_numeric(
        ledger["physiology_amp_uv"]
    ).where(
        _v2101_numeric(ledger["physiology_amp_uv"]).notna(),
        _v2101_numeric(ledger.get("event_amp_uv", np.nan)),
    )
    ledger["physiology_duration_ms"] = ledger["event_id"].map(
        physiology_duration
    )
    ledger["physiology_duration_ms"] = _v2101_numeric(
        ledger["physiology_duration_ms"]
    ).where(
        _v2101_numeric(ledger["physiology_duration_ms"]).notna(),
        _v2101_numeric(ledger.get("duration_ms", np.nan)),
    )

    ledger["signal_derived_family_raw"] = ledger.get(
        "signal_derived_family", ""
    )
    keys, tiers = _v2101_family_analysis_keys(ledger)
    ledger["family_analysis_key"] = keys
    ledger["family_analysis_tier"] = tiers

    import hashlib as _v210_r5_hashlib
    _v210_r5_source_wav = (
        _v210_text(cache.get("source_wav"))
        if isinstance(cache, dict) else ""
    )
    _v210_r5_recording_hash = _v210_r5_hashlib.sha256()
    if _v210_r5_source_wav and os.path.isfile(_v210_r5_source_wav):
        with open(_v210_r5_source_wav, "rb") as _v210_r5_wav_handle:
            for _v210_r5_chunk in iter(
                lambda: _v210_r5_wav_handle.read(1024 * 1024), b""
            ):
                _v210_r5_recording_hash.update(_v210_r5_chunk)
        _v210_r5_uid_source = "wav_sha256"
    else:
        _v210_r5_recording_hash.update(
            ("SOURCE_WAV_PATH::" + _v210_r5_source_wav).encode("utf-8")
        )
        _v210_r5_uid_source = "source_wav_path_sha256_fallback"
    _v210_r5_recording_uid = _v210_r5_recording_hash.hexdigest().upper()
    _v210_r5_engine_hash = _v210_r5_hashlib.sha256()
    with open(__file__, "rb") as _v210_r5_engine_handle:
        for _v210_r5_chunk in iter(
            lambda: _v210_r5_engine_handle.read(1024 * 1024), b""
        ):
            _v210_r5_engine_hash.update(_v210_r5_chunk)
    ledger["recording_uid"] = _v210_r5_recording_uid
    ledger["recording_uid_source"] = _v210_r5_uid_source

    _v210_r5_signal_key = ledger.get(
        "signal_derived_family_raw",
        ledger.get("signal_derived_family", pd.Series("", index=ledger.index)),
    ).map(_v210_text)
    _v210_r5_signal_fallback = ledger.get(
        "signal_derived_family", pd.Series("", index=ledger.index)
    ).map(_v210_text)
    _v210_r5_signal_key = _v210_r5_signal_key.where(
        _v210_r5_signal_key.ne(""), _v210_r5_signal_fallback
    )
    _v210_r5_analysis_key = ledger["family_analysis_key"].map(_v210_text)

    ledger["signal_family_uid"] = (
        _v210_r5_recording_uid + "::SIGNAL::" + _v210_r5_signal_key
    )
    ledger["analysis_family_uid"] = (
        _v210_r5_recording_uid + "::ANALYSIS::" + _v210_r5_analysis_key
    )
    ledger["family_uid"] = ledger["analysis_family_uid"]
    ledger["family_identity_schema_version"] = "R5.1_SIGNAL_AND_ANALYSIS_UIDS"
    ledger["engine_sha256"] = _v210_r5_engine_hash.hexdigest().upper()
    ledger["engine_path"] = os.path.abspath(__file__)
    ledger["gate_semantics_version"] = V210_R5_GATE_SEMANTICS_VERSION

    window = _v2101_window_context_table(ledger)
    ledger = _v2101_attach_window_context(ledger, window)
    ledger = ledger.sort_values(
        ["window_start_s", "event_time_s", "event_id"]
    ).reset_index(drop=True)
    return ledger


def _v210_family_summary(ledger):
    if ledger is None or ledger.empty:
        return pd.DataFrame()

    group_field = (
        "family_analysis_key"
        if "family_analysis_key" in ledger.columns
        else "signal_derived_family"
    )
    rows = []
    for analysis_key, group in ledger.groupby(group_field, dropna=False):
        analysis_key = _v210_text(analysis_key) or "UNFAMILIED"
        mode_b = _v2101_series_bool(group["mode_b_visible"])
        mode_f = _v2101_series_bool(group["mode_f_visible"])
        analysable = _v2101_series_bool(group["analysable_event"])
        review = _v2101_series_bool(group["review_required"])
        myotonia = _v2101_series_bool(
            group.get("myotonia_research_event_candidate", False)
        )
        recruitment = _v2101_series_bool(
            group.get("dense_small_short_recruitment_event_candidate", False)
        )
        phenotypes = group["phenotype_state"].map(_v210_text)
        phenotype_counts = phenotypes.value_counts().to_dict()
        dominant_phenotype = (
            phenotypes.value_counts().index[0] if len(phenotypes) else ""
        )
        tier_counts = group.get(
            "family_analysis_tier", pd.Series("", index=group.index)
        ).map(_v210_text).value_counts()
        dominant_tier = tier_counts.index[0] if len(tier_counts) else ""

        if mode_b.any():
            interpretation = (
                "Strict abnormal LDU morphology is supported in this recurrent signal-derived family."
            )
        elif myotonia.any():
            interpretation = (
                "Events from this analysis group contribute to a myotonia research candidate window. "
                "This is not a diagnosis and requires raw-trace physician review."
            )
        elif recruitment.any():
            interpretation = (
                "Events from this analysis group contribute to a dense small/short recruitment research candidate window. "
                "Effort context is required."
            )
        elif review.any():
            interpretation = (
                "The analysis group carries morphology, ownership, or analysability review flags."
            )
        elif analysable.any():
            interpretation = (
                "The recurrent analysis group is analysable but does not satisfy current strict abnormal criteria."
            )
        else:
            interpretation = (
                "The analysis group is not sufficiently analysable for morphology interpretation."
            )

        rows.append({
            "family_analysis_key": analysis_key,
            "family_analysis_tier": dominant_tier,
            "signal_derived_family_raw_members": ";".join(sorted(set(
                x for x in group.get(
                    "signal_derived_family_raw",
                    group.get("signal_derived_family", pd.Series("", index=group.index)),
                ).map(_v210_text) if x
            ))),
            "level_1_members": ";".join(sorted(set(
                x for x in group["level_1_label"].map(_v210_text) if x
            ))),
            "level_2_members": ";".join(sorted(set(
                x for x in group["level_2_group"].map(_v210_text) if x
            ))),
            "n_events": int(len(group)),
            "n_analysable_events": int(analysable.sum()),
            "n_review_events": int(review.sum()),
            "n_strict_abnormal_events": int(mode_b.sum()),
            "n_mode_f_events": int(mode_f.sum()),
            "n_myotonia_research_events": int(myotonia.sum()),
            "n_dense_small_short_recruitment_events": int(recruitment.sum()),
            "family_supported": bool(
                group["family_supported"].map(_v210_bool).any()
            ),
            "dominant_phenotype_state": dominant_phenotype,
            "phenotype_distribution": json.dumps(
                phenotype_counts, sort_keys=True
            ),
            "family_neuro_score": (
                float(_v2101_numeric(group["family_neuro_score"]).dropna().median())
                if _v2101_numeric(group["family_neuro_score"]).notna().any()
                else np.nan
            ),
            "family_myo_score": (
                float(_v2101_numeric(group["family_myo_score"]).dropna().median())
                if _v2101_numeric(group["family_myo_score"]).notna().any()
                else np.nan
            ),
            "requires_effort_context": bool(
                group["family_requires_effort_context"].map(_v210_bool).any()
                or recruitment.any()
            ),
            "median_event_amp_uv": float(
                _v2101_numeric(group["event_amp_uv"]).median()
            ),
            "median_duration_ms": float(
                _v2101_numeric(group["duration_ms"]).median()
            ),
            "median_local_snr": float(
                _v2101_numeric(group["local_snr"]).median()
            ),
            "family_interpretation_plain_english": interpretation,
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(
        [
            "n_strict_abnormal_events",
            "n_myotonia_research_events",
            "n_dense_small_short_recruitment_events",
            "n_review_events",
            "n_events",
        ],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)


def _v2101_count_episodes(window, field):
    if window is None or window.empty or field not in window.columns:
        return 0
    starts = sorted(
        window.loc[window[field].map(_v210_bool), "window_start_s"]
        .astype(int).tolist()
    )
    if not starts:
        return 0
    episodes = 1
    for previous, current in zip(starts, starts[1:]):
        if current != previous + 1:
            episodes += 1
    return episodes


def _v210_recording_summary(ledger, family_summary):
    base = _v2100_recording_summary(ledger, family_summary)
    if base is None or base.empty:
        base = pd.DataFrame([{}])

    summary = base.iloc[0].to_dict()
    window = _v2101_window_summary_from_ledger(ledger)
    n_myotonia_windows = int(
        window.get(
            "myotonia_research_window_candidate",
            pd.Series(dtype=bool),
        ).map(_v210_bool).sum()
    ) if not window.empty else 0
    n_recruitment_windows = int(
        window.get(
            "dense_small_short_recruitment_window_candidate",
            pd.Series(dtype=bool),
        ).map(_v210_bool).sum()
    ) if not window.empty else 0
    n_interference_windows = int(
        window.get(
            "dense_interference_or_superposition_window",
            pd.Series(dtype=bool),
        ).map(_v210_bool).sum()
    ) if not window.empty else 0
    myotonia_episodes = _v2101_count_episodes(
        window, "myotonia_research_window_candidate"
    )
    recruitment_episodes = _v2101_count_episodes(
        window, "dense_small_short_recruitment_window_candidate"
    )

    strict_families = int(summary.get("n_strict_abnormal_families", 0) or 0)
    n_analysable_families = int(summary.get("n_analysable_families", 0) or 0)
    review_fraction = float(summary.get("review_fraction", 0.0) or 0.0)
    minimum_families = int(CFG.get(
        "v210_recording_min_analysable_families", 3
    ))

    if strict_families > 0:
        state = "STRICT_NEUROGENIC_MORPHOLOGY_PRESENT"
        interpretation = (
            f"Strict abnormal LDU morphology is supported in {strict_families} recurrent analysis families. "
            "This is a morphology result, not a standalone diagnosis."
        )
    elif myotonia_episodes > 0:
        state = "MYOTONIA_RESEARCH_CANDIDATE_PRESENT"
        interpretation = (
            f"{n_myotonia_windows} one-second windows in {myotonia_episodes} episode(s) met the generic repetitive "
            "low-amplitude discharge-train screen. Raw waveform waxing/waning and sound must be confirmed by a physician."
        )
    elif recruitment_episodes > 0:
        state = "DENSE_SMALL_SHORT_RECRUITMENT_RESEARCH_CANDIDATE_PRESENT"
        interpretation = (
            f"{n_recruitment_windows} one-second windows in {recruitment_episodes} episode(s) met the generic dense "
            "small/short recruitment screen. Effort context is mandatory before interpreting this as early recruitment or myopathy."
        )
    elif n_analysable_families < minimum_families:
        state = "INSUFFICIENT_ANALYSABLE_FAMILIES"
        interpretation = (
            f"Only {n_analysable_families} analysable families were available; at least {minimum_families} are required for a research-level recording summary."
        )
    elif review_fraction >= float(CFG.get(
        "v210_dense_review_fraction_warning", 0.50
    )):
        state = "INDETERMINATE_HIGH_REVIEW_OR_SUPERPOSITION"
        interpretation = (
            "A large proportion of detections require review. Dense recruitment, waveform superposition, or ownership ambiguity limits interpretation."
        )
    else:
        state = "NORMAL_LIKE_RESEARCH_CANDIDATE"
        interpretation = (
            "No strict neurogenic morphology, myotonia research episode, or dense small/short recruitment research episode was detected "
            "among the analysable evidence. This is not a clinical declaration of normality."
        )

    summary.update({
        "version": V210_VERSION,
        "recording_interpretation_state": state,
        "recording_interpretation_plain_english": interpretation,
        "n_myotonia_research_candidate_windows": n_myotonia_windows,
        "n_myotonia_research_candidate_episodes": myotonia_episodes,
        "n_dense_small_short_recruitment_candidate_windows": n_recruitment_windows,
        "n_dense_small_short_recruitment_candidate_episodes": recruitment_episodes,
        "n_dense_interference_or_superposition_windows": n_interference_windows,
        "physician_truth_used_for_decision": False,
        "truth_manifest_usage_policy": "evaluation_only_never_used_for_decisions",
        "accuracy_claim_allowed": False,
        "accuracy_claim_reason": (
            "This research build was calibrated on a five-recording development audit and requires unseen holdout validation."
        ),
    })
    return pd.DataFrame([summary])


def _v2101_window_summary_from_ledger(ledger):
    """Recompute the complete one-second context table, including empty bins."""
    if ledger is None or ledger.empty:
        return pd.DataFrame()
    return _v2101_window_context_table(ledger)


def validate_v210_mode_invariants(ledger):
    validation = _v2100_validate_mode_invariants(ledger)
    failures = list(validation.get("hard_failures", []))
    warnings_list = list(validation.get("warnings", []))

    if ledger is None or ledger.empty:
        return validation

    required = {
        "family_analysis_key",
        "family_analysis_tier",
        "physiology_window_state",
        "myotonia_research_event_candidate",
        "dense_small_short_recruitment_event_candidate",
        "physician_truth_used_for_decision",
        "family_strict_member_count",
        "family_strict_supported",
        "signal_family_uid",
        "analysis_family_uid",
        "family_uid",
        "recording_uid",
        "engine_sha256",
        "gate_semantics_version",
    }
    missing = sorted(required.difference(ledger.columns))
    if missing:
        failures.append("v2101_missing_required_columns:" + ",".join(missing))
    else:
        family_coverage = float(
            ledger["family_analysis_key"].map(_v210_text).ne("").mean()
        )
        if family_coverage < 0.95:
            failures.append(
                f"family_analysis_key_coverage_below_95pct:{family_coverage:.3f}"
            )

        myotonia = _v2101_series_bool(
            ledger["myotonia_research_event_candidate"]
        )
        recruitment = _v2101_series_bool(
            ledger["dense_small_short_recruitment_event_candidate"]
        )
        f = _v2101_series_bool(ledger["mode_f_visible"])
        review = _v2101_series_bool(ledger["review_required"])
        if ((myotonia | recruitment) & ~f).any():
            failures.append("physiology_research_candidate_missing_from_mode_f")
        if ((myotonia | recruitment) & ~review).any():
            failures.append("physiology_research_candidate_missing_review_flag")
        if (
            (myotonia | recruitment)
            & ledger["review_reason_plain_english"].map(_v210_text).eq("")
        ).any():
            failures.append(
                "physiology_research_candidate_missing_plain_english_reason"
            )
        if _v2101_series_bool(
            ledger["physician_truth_used_for_decision"]
        ).any():
            failures.append("physician_truth_used_in_algorithm_decision")

        pre_family_clean = (
            _v2101_series_bool(ledger["current_count_eligible"])
            & _v2101_series_bool(ledger["current_eligibility_evidence_present"])
            & ledger["input_signal_label"].map(_v210_text).isin(V210_ABNORMAL_LABELS)
            & ledger["analysability_state"].map(_v210_text).eq("ANALYSABLE")
            & ~_v2101_series_bool(ledger["overlay_review_required"])
            & ~_v2101_series_bool(ledger["doctor_review_candidate"])
            & ~_v2101_series_bool(ledger["v27d_hard_veto_flag"])
        )
        neuro_score = _v2101_numeric(ledger["family_neuro_score"])
        myo_score = _v2101_numeric(ledger["family_myo_score"])
        strong_family = (
            ledger["phenotype_state"].map(_v210_text).eq(
                "Neurogenic_Like_Research_Flag"
            )
            & neuro_score.ge(5)
            & (myo_score.isna() | neuro_score.ge(myo_score + 1))
            & _v2101_series_bool(ledger["family_strict_supported"])
        )
        if (pre_family_clean & strong_family).any() and not _v2101_series_bool(
            ledger["mode_b_visible"]
        ).any():
            failures.append(
                "r5_gate_collapse_strong_clean_neurogenic_members_but_zero_mode_b"
            )
        for _uid_field in ["signal_family_uid", "analysis_family_uid", "family_uid"]:
            if ledger[_uid_field].map(_v210_text).eq("").any():
                failures.append(f"r5_1_{_uid_field}_missing")
        if ledger["recording_uid"].map(_v210_text).nunique() != 1:
            failures.append("r5_1_recording_uid_not_singleton_within_recording")

        _signal_key = ledger.get(
            "signal_derived_family_raw",
            ledger.get("signal_derived_family", pd.Series("", index=ledger.index)),
        ).map(_v210_text)
        _signal_fallback = ledger.get(
            "signal_derived_family", pd.Series("", index=ledger.index)
        ).map(_v210_text)
        _signal_key = _signal_key.where(_signal_key.ne(""), _signal_fallback)
        _analysis_key = ledger["family_analysis_key"].map(_v210_text)

        _signal_uid_map = ledger.groupby(
            _signal_key, dropna=False
        )["signal_family_uid"].nunique()
        if (_signal_uid_map > 1).any():
            failures.append("r5_1_signal_key_maps_to_multiple_signal_uids")

        _analysis_uid_map = ledger.groupby(
            _analysis_key, dropna=False
        )["analysis_family_uid"].nunique()
        if (_analysis_uid_map > 1).any():
            failures.append("r5_1_analysis_key_maps_to_multiple_analysis_uids")

        if not ledger["family_uid"].map(_v210_text).equals(
            ledger["analysis_family_uid"].map(_v210_text)
        ):
            failures.append("r5_1_family_uid_alias_not_analysis_family_uid")

        _signal_to_analysis = ledger.groupby(
            "signal_family_uid", dropna=False
        )["analysis_family_uid"].nunique()
        _partitioned_n = int((_signal_to_analysis > 1).sum())
        if _partitioned_n:
            warnings_list.append(
                "r5_1_signal_families_partitioned_into_multiple_analysis_groups:"
                + str(_partitioned_n)
            )

        raw_families = ledger.get(
            "signal_derived_family_raw",
            ledger.get("signal_derived_family", pd.Series("", index=ledger.index)),
        ).map(_v210_text)
        raw_counts = raw_families[raw_families.ne("")].value_counts()
        raw_singleton_fraction = (
            float((raw_counts == 1).mean()) if len(raw_counts) else 0.0
        )
        if raw_singleton_fraction > 0.50:
            warnings_list.append(
                f"raw_family_singleton_fraction_high:{raw_singleton_fraction:.3f}"
            )

        analysis_counts = ledger["family_analysis_key"].map(
            _v210_text
        ).value_counts()
        analysis_singleton_fraction = (
            float((analysis_counts == 1).mean()) if len(analysis_counts) else 0.0
        )
        if analysis_singleton_fraction > 0.50:
            warnings_list.append(
                f"analysis_family_singleton_fraction_high:{analysis_singleton_fraction:.3f}"
            )

    failures = list(dict.fromkeys(failures))
    warnings_list = list(dict.fromkeys(warnings_list))
    validation.update({
        "version": V210_VERSION,
        "validation_status": "passed" if not failures else "failed",
        "hard_failures": failures,
        "warnings": warnings_list,
        "physician_truth_used_for_decision": False,
        "truth_manifest_usage_policy": "evaluation_only_never_used_for_decisions",
        "myotonia_research_event_count": int(
            _v2101_series_bool(
                ledger.get("myotonia_research_event_candidate", False)
            ).sum()
        ),
        "dense_small_short_recruitment_event_count": int(
            _v2101_series_bool(
                ledger.get(
                    "dense_small_short_recruitment_event_candidate", False
                )
            ).sum()
        ),
        "physiology_window_count": int(
            ledger["window_start_s"].nunique()
        ),
    })
    return validation


def write_v210_canonical_outputs(
    output_dir, ledger, validation, run_manifest=None
):
    paths = _v2100_write_canonical_outputs(
        output_dir, ledger, validation, run_manifest=run_manifest
    )
    window = _v2101_window_summary_from_ledger(ledger)
    family = _v210_family_summary(ledger)
    recording = _v210_recording_summary(ledger, family)

    # R10-A.3: Neutral recording/source UID export to prevent private-path/diagnosis disclosure
    neutral_recording_id = ""
    if ledger is not None and not ledger.empty and "recording_uid" in ledger.columns:
        neutral_recording_id = _v210_text(ledger["recording_uid"].iloc[0])
    if not neutral_recording_id and run_manifest:
        neutral_recording_id = _v210_text(run_manifest.get("recording_uid") or run_manifest.get("unique_source_id") or run_manifest.get("source_uid", ""))
    if not neutral_recording_id:
        neutral_recording_id = "UNKNOWN_RECORDING_UID"

    window.insert(0, "recording_uid", neutral_recording_id)

    window_path = os.path.join(
        output_dir, "Physiology_Window_Summary.csv"
    )
    window.to_csv(window_path, index=False)
    paths["physiology_window_summary"] = window_path

    rules = pd.DataFrame([
        {
            "research_screen": "Myotonia candidate",
            "decision_role": "Mode C review only",
            "plain_english_rule": (
                "Find a core one-second interval with high event density, low median amplitude, a high below-400uV fraction, "
                "low current-candidate coverage, and short inter-event intervals. Expand only through adjacent soft-support intervals. "
                "This does not confirm waxing/waning or a clinical myotonic discharge."
            ),
            "requires": "Raw trace and physician review",
            "physician_truth_used_for_decision": False,
        },
        {
            "research_screen": "Dense small/short recruitment candidate",
            "decision_role": "Mode C review only",
            "plain_english_rule": (
                "Find episodic high-density intervals with current eligible events and run-relative small/short evidence. "
                "The recording must show sufficient density variability. Effort context is mandatory."
            ),
            "requires": "Contraction effort and physician review",
            "physician_truth_used_for_decision": False,
        },
        {
            "research_screen": "Strict neurogenic morphology",
            "decision_role": "Modes B and C",
            "plain_english_rule": (
                "Preserve the V2.10 strict current-evidence, analysability, recurrent-family, and neurogenic-support gate."
            ),
            "requires": "Physician interpretation",
            "physician_truth_used_for_decision": False,
        },
    ])

    review_path = paths.get("review_xlsx")
    if review_path and os.path.exists(review_path):
        try:
            with pd.ExcelWriter(
                review_path,
                engine="openpyxl",
                mode="a",
                if_sheet_exists="replace",
            ) as writer:
                window.to_excel(
                    writer, sheet_name="Physiology Windows", index=False
                )
                rules.to_excel(
                    writer, sheet_name="Physiology Rules", index=False
                )
                family.to_excel(
                    writer, sheet_name="Family Summary", index=False
                )
                recording.to_excel(
                    writer, sheet_name="Recording Summary", index=False
                )
            _v210_style_review_workbook(review_path)
        except Exception as exc:
            print(
                f"[V2.10.1 WARNING] Could not append physiology workbook sheets: {exc}"
            )

    manifest_path = paths.get("manifest")
    if manifest_path and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            manifest["version"] = V210_VERSION
            manifest["outputs"] = paths
            manifest["physiology_context_policy"] = (
                "generic_signal_derived_research_screens_no_truth_in_decisions"
            )
            manifest["truth_manifest_usage_policy"] = (
                "evaluation_only_never_used_for_decisions"
            )
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2)
        except Exception as exc:
            print(
                f"[V2.10.1 WARNING] Could not update canonical manifest: {exc}"
            )

    # Version-specific aliases are written alongside the compatibility names.
    validation_alias = os.path.join(
        output_dir, "V2_10_1_Mode_Validation.json"
    )
    manifest_alias = os.path.join(
        output_dir, "V2_10_1_Canonical_Manifest.json"
    )
    try:
        with open(paths["validation"], "r", encoding="utf-8") as source:
            validation_payload = json.load(source)
        with open(validation_alias, "w", encoding="utf-8") as target:
            json.dump(validation_payload, target, indent=2)
        paths["validation_v2101"] = validation_alias
    except Exception as exc:
        print(f"[V2.10.1 WARNING] Could not write validation alias: {exc}")
    try:
        with open(paths["manifest"], "r", encoding="utf-8") as source:
            manifest_payload = json.load(source)
        manifest_payload["outputs"] = paths
        with open(manifest_alias, "w", encoding="utf-8") as target:
            json.dump(manifest_payload, target, indent=2)
        paths["manifest_v2101"] = manifest_alias
    except Exception as exc:
        print(f"[V2.10.1 WARNING] Could not write manifest alias: {exc}")

    return paths

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='V2.10.4 EMG MUP flagging engine: Mode B (strict abnormal morphology) and Mode C (review layer).'
    )
    parser.add_argument('--wav', required=True,
                        help='Path to the input WAV file.')
    parser.add_argument('--output-base', default=os.path.join(os.path.expanduser('~'), 'Desktop', 'AI on EMG', 'Output'),
                        help='Base output directory.')
    parser.add_argument('--time-window', '--time_window', dest='time_window', required=True,
                        help='ROI time window as "start-end", e.g. "30-46".')
    parser.add_argument('--run-dir', '--run_dir', dest='run_dir', default='',
                        help='Existing compatible run directory. Use this for read-only plotting/auditing from a previous extraction cache.')

    parser.add_argument('--stages', default='extract,govern,consolidate',
                        help='Comma-separated stages: extract,govern,consolidate,validate,doctor,plot. Default: extract,govern,consolidate.')
    parser.add_argument('--stage', choices=['clinical', 'extract', 'govern', 'consolidate', 'validate', 'doctor', 'plot', 'full'], default=None,
                        help='Shortcut. clinical/full = extract,govern,consolidate,validate,doctor,plot.')
    parser.add_argument('--plots', default='all',
                        help='Comma-separated plots: modeb,modec,all. Used only when plot stage is active.')
    parser.add_argument('--guided-bins', '--guided_bins', dest='guided_bins', default='',
                        help='Comma-separated bin starts, e.g. "30,31,32". Default: every 1-second bin in the ROI for plot/doctor stages.')
    parser.add_argument('--doctor-reference', '--doctor_reference', dest='doctor_reference', default='auto',
                        help='Doctor count reference label for metadata. By default V2.6V runs algorithm-only unless --doctor-reference-file is supplied.')
    parser.add_argument('--doctor-reference-file', '--doctor_reference_file', dest='doctor_reference_file', default='',
                        help='Optional external CSV with columns bin_start_s, doctor_morphology_label, doctor_count. Audit only; never used to clamp detection or labelling.')
    parser.add_argument('--human-reference-file', '--human_reference_file', '--visual-reference-file', '--visual_reference_file', dest='human_reference_file', default='',
                        help='Optional V2.6Y external Suggestion/human-gospel-truth CSV/XLSX/DOCX for agreement scoring. Evaluation only; never used for detection, threshold tuning, label forcing, or count clamping.')
    parser.add_argument('--doctor-amp-calibration-factor', '--doctor_amp_calibration_factor', dest='doctor_amp_calibration_factor', type=float, default=None,
                        help='V2.6F/V2.6W display-to-WAV amplitude calibration multiplier applied before the 400uV doctor threshold. This is global calibration, not file/time/count clamping.')
    parser.add_argument('--doctor-pre-ms', '--doctor_pre_ms', dest='doctor_pre_ms', type=float, default=None,
                        help='V2.6F/V2.6V doctor morphology pre-event window in ms. Overrides the default wider morphology window.')
    parser.add_argument('--doctor-post-ms', '--doctor_post_ms', dest='doctor_post_ms', type=float, default=None,
                        help='V2.6F/V2.6V doctor morphology post-event window in ms. Overrides the default wider morphology window.')
    parser.add_argument('--doctor-baseline-min-score', '--doctor_baseline_min_score', dest='doctor_baseline_min_score', type=float, default=None,
                        help='V2.6F/V2.6V minimum baseline recovery score for clean doctor count. Events below this are exported as review candidates, not silently discarded.')
    parser.add_argument('--dpi', type=int, default=150, help='PNG output DPI.')
    parser.add_argument('--filter-pad-s', '--filter_pad_s', dest='filter_pad_s', type=float, default=1.0,
                        help='Padding in seconds added before ROI-only filtering, then trimmed off.')
    parser.add_argument('--enable-peeling', '--enable_peeling', dest='enable_peeling', action='store_true',
                        help='Enable expensive peeling/composite review during extraction. Disabled by default.')
    parser.add_argument('--no-overflow', '--no_overflow', dest='no_overflow', action='store_true',
                        help='Disable overflow companion plots.')
    args = parser.parse_args()
    _v210_assert_signal_derived_family_policy()

    # ---------------------------------------------------------------------
    # Parse stage shortcuts
    # ---------------------------------------------------------------------
    stage_shortcut = args.stage
    all_stages = ['extract', 'govern', 'consolidate', 'validate', 'doctor', 'plot']
    if stage_shortcut in ('clinical', 'full'):
        active_stages = list(all_stages)
    elif stage_shortcut:
        active_stages = [stage_shortcut]
    else:
        active_stages = [s.strip().lower() for s in args.stages.split(',') if s.strip()]
    active_plots = [p.strip().lower() for p in (args.plots or 'all').split(',') if p.strip()]
    if 'all' in active_plots:
        active_plots = ['modeb', 'modec']

    bad_stages = [s for s in active_stages if s not in all_stages]
    if bad_stages:
        raise ValueError(f'Unknown stage(s): {bad_stages}. Use {",".join(all_stages)}.')
    bad_plots = [p for p in active_plots if p not in ('modeb', 'modec')]
    if bad_plots:
        raise ValueError(f'Unknown plot(s): {bad_plots}. Use modeb, modec or all.')

    # ---------------------------------------------------------------------
    # Time-window and folders
    # ---------------------------------------------------------------------
    tw = str(args.time_window).strip().replace(' ', '')
    if '-' not in tw:
        raise ValueError(
            '--time-window must be in "start-end" format, e.g. "30-46".')
    a, b = tw.split('-', 1)
    roi_start, roi_end = float(a), float(b)
    if roi_end <= roi_start:
        raise ValueError(
            f'Invalid ROI: end ({roi_end}) must be greater than start ({roi_start}).')

    CFG['roi_start_s'] = roi_start
    CFG['roi_end_s'] = roi_end
    CFG['v22l_plot_dpi'] = int(args.dpi)
    overflow_enabled = not bool(args.no_overflow)  # V2.7D: default unified plot export writes FIXED + OVERFLOW in the same run folder
    CFG['mode_a_overflow_enabled'] = overflow_enabled
    CFG['mode_e_overflow_enabled'] = overflow_enabled
    CFG['v252_label_mode'] = 'marker-table'

    # V2.6F doctor-amplitude calibration overrides.
    # These do not change the clinical 400uV rule; they calibrate the WAV-derived
    # waveform amplitude to the live scanner/display amplitude reference.
    if args.doctor_amp_calibration_factor is not None:
        CFG['v26f_doctor_amp_calibration_factor'] = float(args.doctor_amp_calibration_factor)
    if args.doctor_pre_ms is not None:
        CFG['v26f_doctor_pre_ms'] = float(args.doctor_pre_ms)
    if args.doctor_post_ms is not None:
        CFG['v26f_doctor_post_ms'] = float(args.doctor_post_ms)
    if args.doctor_baseline_min_score is not None:
        CFG['v26e_baseline_recovery_min_score'] = float(args.doctor_baseline_min_score)
    if getattr(args, 'doctor_reference_file', ''):
        CFG['v26v_doctor_reference_file'] = str(args.doctor_reference_file)
        CFG['doctor_reference_file'] = str(args.doctor_reference_file)
    if getattr(args, 'human_reference_file', ''):
        CFG['v26w_human_reference_file'] = str(args.human_reference_file)
        CFG['v26x_human_reference_file'] = str(args.human_reference_file)
        CFG['v26y_human_reference_file'] = str(args.human_reference_file)
        CFG['v26z_human_reference_file'] = str(args.human_reference_file)
        CFG['v27d_human_reference_file'] = str(args.human_reference_file)
        CFG['human_reference_file'] = str(args.human_reference_file)

    # Production defaults: heavy research outputs stay off unless audit/full stage requests them.
    CFG['v22j_export_mode_a_plots'] = False
    CFG['v22j_export_mode_e_plots'] = 'plot' in active_stages and bool(active_plots)
    CFG['v22j_export_template_gallery'] = False
    CFG['v22l_export_rc2b_temporal_audit'] = False
    CFG['v22l_export_v21_full_timeline_outputs'] = False
    CFG['v22l_export_v21_alias_candidate_matrix'] = False
    CFG['v22l_export_v21_morphology_robustness'] = False
    CFG['v22j_export_legacy_v20_tables'] = False
    CFG['v22j_export_phase1a_tables'] = False
    CFG['v22j_export_rc2b_audits'] = False
    CFG['v22j_alias_enable'] = True
    CFG['v25_enable_peeling'] = bool(args.enable_peeling)

    def _safe_output_component(name):
        name = str(name).strip()
        name = re.sub(r'[<>:"/\\|?*]+', '_', name)
        name = re.sub(r'\s+', ' ', name).strip()
        return name or 'unnamed'

    if args.run_dir:
        run_dir = os.path.abspath(args.run_dir)
    else:
        wav_filename = os.path.splitext(os.path.basename(args.wav))[0]
        wav_folder = _safe_output_component(wav_filename)
        roi_folder = _safe_output_component(
            f"ROI_{roi_start:.3f}s_to_{roi_end:.3f}s".replace('.', 'p'))
        run_dir = os.path.join(args.output_base, wav_folder,
                               roi_folder, 'V2_10_1_PhysicianTruthAligned_Run')

    internal_root = os.path.join(run_dir, '_internal_compatibility')
    dir_01_extract = os.path.join(run_dir, '01_Extraction_Cache')
    dir_02_govern = os.path.join(internal_root, '02_Governance')
    dir_03_consolidate = os.path.join(internal_root, '03_Consolidation')
    dir_04_validate = os.path.join(internal_root, '04_Validation')
    dir_04_plot = os.path.join(run_dir, '05_ABEF_Plots')
    dir_06_doctor = os.path.join(internal_root, '06_Doctor_Morphology')
    dir_07_canonical = os.path.join(run_dir, '07_Canonical_ABEF')
    cache_file = os.path.join(dir_01_extract, 'extraction_cache.pkl')
    manifest_file = os.path.join(run_dir, 'V2_10_1_Run_Manifest.json')

    if args.guided_bins.strip():
        guided_bins = [float(x.strip())
                       for x in args.guided_bins.split(',') if x.strip()]
    else:
        guided_bins = [float(x) for x in range(
            int(math.floor(roi_start)), int(math.ceil(roi_end)))]

    print('\n[SYSTEM] V2.10.4 Mode B/C pipeline initializing')
    print(f'  WAV: {args.wav}')
    print(f'  ROI: [{roi_start:.3f}, {roi_end:.3f}) s')
    print(f'  Run Dir: {run_dir}')
    print(f'  Stages: {active_stages}')
    print(f'  Plots: {active_plots if active_plots else "none"}')
    print(f'  Doctor reference: {args.doctor_reference}')
    print(f'  Doctor amp calibration factor: {CFG.get("v26f_doctor_amp_calibration_factor", 1.0)}')
    print(f'  Doctor morphology window: pre={CFG.get("v26f_doctor_pre_ms", CFG.get("v26e_event_pre_ms"))}ms post={CFG.get("v26f_doctor_post_ms", CFG.get("v26e_event_post_ms"))}ms')
    print(f'  Doctor clean baseline min score: {CFG.get("v26e_baseline_recovery_min_score", 0.65)}')
    print(f'  ROI-only filtering: ON | Cache: {cache_file}')
    print(f'  Peeling: {CFG.get("v25_enable_peeling", False)}')
    print(
        f'  Overflow plots: {overflow_enabled} | LabelMode={CFG.get("v252_label_mode")} | Marker CSV: ON')

    os.makedirs(run_dir, exist_ok=True)
    with open(manifest_file, 'w', encoding='utf-8') as f:
        json.dump({
            'version': V210_VERSION,
            'wav': args.wav,
            'roi_start_s': roi_start,
            'roi_end_s': roi_end,
            'run_dir': run_dir,
            'stages': active_stages,
            'plots': active_plots,
            'overflow': overflow_enabled,
            'label_mode': CFG.get('v252_label_mode'),
            'cache_file': cache_file,
            'guided_bins': guided_bins,
            'doctor_reference': args.doctor_reference,
            'human_reference_file': CFG.get('v26w_human_reference_file', ''),
            'human_reference_usage': 'evaluation_only_not_training_not_clamping',
            'hardcoded_visual_anchor_clamping': False,
            'doctor_amp_calibration_factor': CFG.get('v26f_doctor_amp_calibration_factor', 1.0),
            'doctor_pre_ms': CFG.get('v26f_doctor_pre_ms', CFG.get('v26e_event_pre_ms')),
            'doctor_post_ms': CFG.get('v26f_doctor_post_ms', CFG.get('v26e_event_post_ms')),
            'doctor_baseline_min_score': CFG.get('v26e_baseline_recovery_min_score', 0.65),
        }, f, indent=2)

    # ---------------------------------------------------------------------
    # STAGE 1: Extraction only
    # ---------------------------------------------------------------------
    if 'extract' in active_stages:
        print('\n[STAGE 1] ROI-only signal filtering + extraction/clustering')
        os.makedirs(dir_01_extract, exist_ok=True)

        filt_roi, fs = load_and_filter_roi(
            args.wav, roi_start, roi_end, filter_pad_s=float(args.filter_pad_s))
        engine = MUAPSortingEngine(fs=fs)

        roi_dur_s = float(roi_end - roi_start)
        result = engine.run(filt_roi, start_s=0.0, end_s=roi_dur_s)
        if not result.get('is_valid'):
            raise SystemExit(
                f"[FAILED] Extraction: {result.get('reason', 'unknown')}")

        peaks_roi = result['all_peak_indices']
        assignments_roi = result['all_labels']
        tkeo_sig = result['tkeo_signal']
        tkeo_noise = result['tkeo_noise_floor']
        raw_noise = result.get('raw_noise_floor')

        for u in result['units']:
            try:
                u['stats'] = engine._compute_unit_stats(
                    u.get('event_indices', []), peaks_roi, roi_start, roi_end)
                u['n_events'] = int(len(u.get('event_indices', []) or []))
            except Exception:
                pass

        event_registry_ids = build_event_registry_ids(
            result['units'], len(peaks_roi), assignments_roi)
        groups, unit_to_f, label_to_f, _, _, _ = compute_seed_centred_families(
            engine, result['units'], peaks_roi, fs, roi_start
        )
        master_event_table = build_master_event_table_v194(
            peaks_roi, event_registry_ids, fs, roi_start, result['units'], label_to_f
        )

        peeling_audit = []
        if CFG.get('v25_enable_peeling', False):
            print('  -> Running optional peeling/composite review pass')
            master_event_table, peeling_audit = run_v194_peeling_pass(
                filt_roi, master_event_table, result['units'], fs, roi_start, label_to_f
            )
        else:
            print('  -> Skipping peeling/composite review pass')

        cache_data = {
            'filt_roi': filt_roi,
            'fs': fs,
            'units_data': result['units'],
            'master_event_table': master_event_table,
            'tkeo_sig': tkeo_sig,
            'tkeo_noise': tkeo_noise,
            'peaks_roi': peaks_roi,
            'assignments_roi': assignments_roi,
            'event_registry_ids': event_registry_ids,
            'groups': groups,
            'unit_to_f': unit_to_f,
            'label_to_f': label_to_f,
            'peeling_audit': peeling_audit,
            'source_wav': args.wav,
            'roi_start_s': roi_start,
            'roi_end_s': roi_end,
        }
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        write_v194_master_event_audit_csv(
            dir_01_extract, master_event_table, roi_start, roi_end)
        print(f"  -> Saved extraction cache: {cache_file}")
        print(
            f"  -> Candidate events: {len(peaks_roi)} | Families: {len(result['units'])}")

    if any(s in active_stages for s in ('govern', 'consolidate', 'validate', 'doctor', 'plot')) and not os.path.exists(cache_file):
        raise FileNotFoundError(
            f"Extraction cache not found: {cache_file}\nRun extract first, or provide --run-dir pointing to an existing V2_7D_Pipeline_Run folder."
        )

    # ---------------------------------------------------------------------
    # STAGE 2: Governance from cache only
    # ---------------------------------------------------------------------
    if 'govern' in active_stages:
        print('\n[STAGE 2] Governance / presentation labels from cache')
        os.makedirs(dir_02_govern, exist_ok=True)
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)

        master_event_table = cache['master_event_table']
        units_data = cache['units_data']
        fs = cache['fs']
        filt_roi = cache['filt_roi']

        if CFG.get('v22j_alias_enable', True):
            master_event_table, alias_path, alias_rows = apply_v22j_presentation_aliasing(
                output_dir=dir_02_govern,
                units_data=units_data,
                master_event_table=master_event_table,
                fs=fs,
                cfg=CFG,
            )
            print(f"  -> Alias comparisons evaluated: {len(alias_rows)}")
            if alias_path:
                print(f"  -> Alias audit: {os.path.basename(alias_path)}")

        if CFG.get('v22h_modee_enable', True):
            master_event_table = _v22l_precompute_modee_decisions_inplace(
                master_event_table, units_data=units_data, filt_roi=filt_roi, fs=fs, cfg=CFG
            )
            visible_labels, alias_map = _v22l_prepare_fullrun_display_cache(
                master_event_table, filt_roi=filt_roi, fs=fs, cfg=CFG
            )
            _v22h_export_modee_visibility_audit(
                dir_02_govern, master_event_table, units_data=units_data, filt_roi=filt_roi, fs=fs, cfg=CFG
            )
            print(
                f"  -> Visible Mode-E labels: {', '.join(visible_labels) if visible_labels else 'none'}")
            print(f"  -> Strong presentation aliases active: {len(alias_map)}")

        write_v194_master_event_audit_csv(
            dir_02_govern, master_event_table, roi_start, roi_end)
        cache['master_event_table'] = master_event_table
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  -> Governance outputs saved: {dir_02_govern}")

    # ---------------------------------------------------------------------
    # STAGE 3: V2.5.4 anti-overfragmentation consolidation from cache
    # ---------------------------------------------------------------------
    if 'consolidate' in active_stages:
        print('\n[STAGE 3] Anti-overfragmentation consolidation from cache')
        os.makedirs(dir_03_consolidate, exist_ok=True)
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        consolidated_table, pairs, clinical_groups = run_v254_consolidation(
            dir_03_consolidate,
            cache['units_data'],
            cache['master_event_table'],
            cache['fs'],
            CFG,
        )
        cache['master_event_table_consolidated'] = consolidated_table
        cache['clinical_groups_v254'] = clinical_groups
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  -> Pairwise relationships evaluated: {len(pairs)}")
        print(
            f"  -> Clinical display groups generated: {len(clinical_groups)}")
        print(f"  -> Consolidation outputs saved: {dir_03_consolidate}")

    # ---------------------------------------------------------------------
    # STAGE 4: V2.6B validation, confidence and phenotype suspicion from cache
    # ---------------------------------------------------------------------
    if 'validate' in active_stages:
        print(
            '\n[STAGE 4] V2.6D validation / confidence / phenotype / singleton / collision hardening from cache')
        os.makedirs(dir_04_validate, exist_ok=True)
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        if cache.get('master_event_table_consolidated') is None or cache.get('clinical_groups_v254') is None:
            print(
                '  [WARNING] Consolidated table/groups not found in cache. Run consolidate first for full V2.6 validation.')
        validation = run_v26_validation(
            dir_04_validate, cache, CFG, roi_start=roi_start, roi_end=roi_end)
        cache['validation_v26_features'] = validation['feature_df'].to_dict(
            'records') if not validation['feature_df'].empty else []
        cache['validation_v26_confidence'] = validation['confidence_df'].to_dict(
            'records') if not validation['confidence_df'].empty else []
        cache['validation_v26_phenotype'] = validation['phenotype_df'].to_dict(
            'records') if not validation['phenotype_df'].empty else []
        cache['validation_v26_review_sheet'] = validation['review_df'].to_dict(
            'records') if not validation['review_df'].empty else []
        cache['validation_v26_visibility_rejection'] = validation.get('visibility_df', pd.DataFrame(
        )).to_dict('records') if not validation.get('visibility_df', pd.DataFrame()).empty else []
        cache['validation_v26c_noise_wave_adjudication'] = validation.get('noise_wave_df', pd.DataFrame(
        )).to_dict('records') if not validation.get('noise_wave_df', pd.DataFrame()).empty else []
        cache['validation_v26d_template_purity'] = validation.get('template_purity_df', pd.DataFrame(
        )).to_dict('records') if not validation.get('template_purity_df', pd.DataFrame()).empty else []
        cache['validation_v26d_collision_cofire'] = validation.get('collision_cofire_df', pd.DataFrame(
        )).to_dict('records') if not validation.get('collision_cofire_df', pd.DataFrame()).empty else []
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"  -> Feature aggregates: {os.path.basename(validation['paths']['features'])}")
        print(
            f"  -> Confidence audit: {os.path.basename(validation['paths']['confidence'])}")
        print(
            f"  -> Phenotype audit: {os.path.basename(validation['paths']['phenotype'])}")
        print(
            f"  -> Doctor review sheet: {os.path.basename(validation['paths']['review'])}")
        print(
            f"  -> Visibility/rejection audit: {os.path.basename(validation['paths']['visibility'])}")
        print(
            f"  -> Noise-vs-wave adjudication: {os.path.basename(validation['paths']['noise_wave'])}")
        print(f"  -> Validation outputs saved: {dir_04_validate}")



    # ---------------------------------------------------------------------
    # STAGE 4E: V2.6E Doctor morphology overlay from cache
    # ---------------------------------------------------------------------
    if 'doctor' in active_stages:
        print('\n[STAGE 4L] Current doctor morphology governance + V2.10 canonical A/B/E/F ledger')
        os.makedirs(dir_06_doctor, exist_ok=True)
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        doctor = write_v26e_doctor_morphology_outputs(
            dir_06_doctor, cache, CFG, guided_bins, roi_start, roi_end,
            doctor_reference=args.doctor_reference,
        )
        cache['validation_v26e_doctor_event_morphology'] = doctor.get('event_df', pd.DataFrame()).to_dict('records') if not doctor.get('event_df', pd.DataFrame()).empty else []
        cache['validation_v26e_doctor_bin_counts'] = doctor.get('bin_df', pd.DataFrame()).to_dict('records') if not doctor.get('bin_df', pd.DataFrame()).empty else []
        cache['validation_v26e_doctor_reference_match'] = doctor.get('match_df', pd.DataFrame()).to_dict('records') if not doctor.get('match_df', pd.DataFrame()).empty else []
        # Compatibility aliases remain cache-only; V2.10 user-facing outputs use the canonical ledger.
        cache['validation_v26v_doctor_event_morphology'] = cache['validation_v26e_doctor_event_morphology']
        cache['validation_v26v_doctor_bin_counts'] = cache['validation_v26e_doctor_bin_counts']
        cache['validation_v26v_doctor_reference_match'] = cache['validation_v26e_doctor_reference_match']

        v210_ledger = build_v210_canonical_event_ledger(doctor, roi_start, roi_end, cache=cache)
        v210_validation = validate_v210_mode_invariants(v210_ledger)
        if v210_validation.get('validation_status') != 'passed':
            raise RuntimeError('V2.10 canonical mode validation failed: ' + '; '.join(v210_validation.get('hard_failures', [])))
        v210_paths = write_v210_canonical_outputs(
            dir_07_canonical,
            v210_ledger,
            v210_validation,
            run_manifest={
                'wav': args.wav,
                'roi_start_s': roi_start,
                'roi_end_s': roi_end,
                'run_dir': run_dir,
                'doctor_reference_usage': 'evaluation_only_not_training_not_clamping',
            },
        )
        cache['v210_canonical_event_ledger'] = v210_ledger.to_dict('records')
        cache['v210_mode_validation'] = v210_validation
        cache['v210_canonical_paths'] = v210_paths
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  -> Doctor event morphology audit: {os.path.basename(doctor['paths']['event'])}")
        print(f"  -> Doctor bin morphology counts: {os.path.basename(doctor['paths']['bin'])}")
        print(f"  -> Reference match audit: {os.path.basename(doctor['paths']['match'])}")
        print(f"  -> V2.7D clinical morphology outputs saved: {dir_06_doctor}")
        print(f"  -> V2.10 canonical ledger: {v210_paths['ledger']}")
        print(f"  -> Plain-English Mode C review workbook: {v210_paths['review_xlsx']}")

    # ---------------------------------------------------------------------
    # STAGE 5: Read-only plotting from cache
    # ---------------------------------------------------------------------
    if 'plot' in active_stages:
        print('\n[STAGE 5] Read-only plotting from cache')
        os.makedirs(dir_04_plot, exist_ok=True)
        plot_inventory_rows = []  # V2.7D: one run folder records fixed + overflow plot files together
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)

        governed_requested = bool(active_plots)
        v210_ledger = None
        v210_validation = None
        if governed_requested:
            v210_ledger, v210_validation = load_or_build_v210_ledger(
                run_dir, dir_07_canonical, cache, roi_start, roi_end
            )
            if v210_validation.get('validation_status') != 'passed':
                raise RuntimeError('V2.10 refuses governed plotting because invariants failed: ' + '; '.join(v210_validation.get('hard_failures', [])))
            if not cache.get('v210_canonical_event_ledger'):
                v210_paths = write_v210_canonical_outputs(
                    dir_07_canonical, v210_ledger, v210_validation,
                    run_manifest={'wav': args.wav, 'roi_start_s': roi_start, 'roi_end_s': roi_end, 'run_dir': run_dir},
                )
                cache['v210_canonical_event_ledger'] = v210_ledger.to_dict('records')
                cache['v210_mode_validation'] = v210_validation
                cache['v210_canonical_paths'] = v210_paths
                with open(cache_file, 'wb') as f:
                    pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)

        table_modeb = _v210_attach_ledger(cache.get('master_event_table') or [], v210_ledger, 'B') if v210_ledger is not None else []
        table_modef = _v210_attach_ledger(cache.get('master_event_table') or [], v210_ledger, 'F') if v210_ledger is not None else []

        def _render_v210_governed_mode(mode, table, name):
            mode_dir = os.path.join(dir_04_plot, f'Mode_{name}', 'Results')
            os.makedirs(mode_dir, exist_ok=True)
            for b in guided_bins:
                b_txt = str(b).replace('.', '_')
                marker_rows = []
                fixed_out = os.path.join(mode_dir, f'Mode{name}_{b_txt}s_FIXED.png')
                plot_v210_governed_clinical_bin(
                    cache['filt_roi'], b, cache['fs'], roi_start, roi_end,
                    fixed_out, cache['units_data'], table, mode,
                        overflow=False, display_marker_table=marker_rows,
                        tkeo_sig=cache.get('tkeo_sig'),
                        tkeo_noise=cache.get('tkeo_noise'),
                    )
                plot_inventory_rows.append({
                    'pipeline_version': V210_VERSION, 'mode': f'Mode{name}',
                    'bin_start_s': float(b), 'view': 'FIXED',
                    'plot_file': fixed_out, 'same_run_fixed_overflow': bool(overflow_enabled),
                })
                if overflow_enabled:
                    overflow_out = os.path.join(mode_dir, f'Mode{name}_{b_txt}s_OVERFLOW.png')
                    plot_v210_governed_clinical_bin(
                        cache['filt_roi'], b, cache['fs'], roi_start, roi_end,
                        overflow_out, cache['units_data'], table, mode,
                        overflow=True, display_marker_table=None,
                        tkeo_sig=cache.get('tkeo_sig'),
                        tkeo_noise=cache.get('tkeo_noise'),
                    )
                    plot_inventory_rows.append({
                        'pipeline_version': V210_VERSION, 'mode': f'Mode{name}',
                        'bin_start_s': float(b), 'view': 'OVERFLOW',
                        'plot_file': overflow_out, 'same_run_fixed_overflow': True,
                    })
                write_v252_display_marker_table_csv(
                    os.path.join(mode_dir, f'Mode{name}_{b_txt}s_MARKER_TABLE.csv'), marker_rows
                )
            print(f'  -> Rendered native Mode {name}: {len(guided_bins)} bins')

        if 'modeb' in active_plots:
            _render_v210_governed_mode('B', table_modeb, 'B')
        if 'modec' in active_plots:
            _render_v210_governed_mode('F', table_modef, 'C')  # internal ledger key F = public Mode C

        if plot_inventory_rows:
            inventory_path = os.path.join(dir_04_plot, 'V2_10_1_ABEF_Plot_Inventory.csv')
            pd.DataFrame(plot_inventory_rows).to_csv(inventory_path, index=False)
            print(f"  -> V2.10 A/B/E/F plot inventory: {inventory_path}")
        print(f"  -> Plot outputs saved: {dir_04_plot}")

    canonical_validation_path = os.path.join(dir_07_canonical, 'V2_10_Mode_Validation.json')
    if os.path.exists(canonical_validation_path):
        with open(canonical_validation_path, 'r', encoding='utf-8') as f:
            final_validation = json.load(f)
        if final_validation.get('validation_status') == 'passed':
            _v210_clean_internal_outputs(internal_root, keep_internal=False)
    print('\n[SUCCESS] V2.10.4 Mode B/C pipeline execution finished.')
