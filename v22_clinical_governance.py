"""
V2.2 Clinical Governance Layer for EMG MUAP extraction.

Design rules:
- No hardcoded HS/MS/PC -> F family mapping inside the algorithm.
- External governance rules can relabel presentation only.
- Level-1 labels, unit_id, qEMG measurements and clustering provenance are never mutated.
- Mode E should read v22_display_row / v22_governed_presentation_label as final authority.
- Firing-rate exports are bout-aware and guard against long tracking gaps and short duplicate/collision intervals.

Expected rule schema, JSON or CSV:
{
    "rule_id": "doctor_rule_001",
    "time_start": 15.0,
    "time_end": 17.0,
    "source_labels": ["HS1", "HS2", "MS1", "MS2"],
    "target_label": "F1",
    "display_row": "F1",
    "visibility": true,
    "source": "doctor_review",
    "reason": "same_motor_unit_family_by_clinical_review"
}
"""

from __future__ import annotations

import csv
import json
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


def as_bool(x: Any) -> bool:
    return str(x).strip().lower() in {"true", "1", "1.0", "yes", "y"}


def _safe_float(x: Any, default: float = np.nan) -> float:
    try:
        val = float(x)
        return val if np.isfinite(val) else default
    except Exception:
        return default


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s.lower() == "nan":
        return ""
    return s


def _clean_unit_label(label: Any) -> str:
    s = _safe_str(label)
    if not s:
        return ""
    s = re.sub(r"[-_ ]review$", "", s, flags=re.IGNORECASE)
    return s.replace("*", "").replace("?", "").replace("†", "").strip()


def _natural_registry_sort_key(label: Any):
    s = _clean_unit_label(label)
    for prefix_rank, prefix in enumerate(("F", "HS", "MS", "PC", "LSR", "R")):
        if s.startswith(prefix):
            tail = s[len(prefix):]
            if tail.isdigit():
                return (prefix_rank, int(tail))
            if prefix == "R" and s == "R":
                return (prefix_rank, 9999)
    return (99, s)


# -----------------------------------------------------------------------------
# V2.2 config extension
# -----------------------------------------------------------------------------

V22_DEFAULT_CONFIG: Dict[str, Any] = {
    "v22_enable": True,
    "v22_run_mode": "clinical_fast",

    # Export/latency switches.
    "v22_export_mode_a": False,
    "v22_export_mode_e": True,
    "v22_export_mode_d": False,
    "v22_export_overflow": False,
    "v22_export_full_qemg": False,
    "v22_export_cross_template_audit": False,
    "v22_plot_dpi": 120,

    # Generic external governance. Empty by default: no clinical family mapping is hardcoded.
    "v22_governance_rules_path": None,
    "v22_governance_rules": [],
    "v22_mode_e_uses_governed_rows_only": True,

    # Bout-aware firing limits.
    "v22_min_valid_isi_ms": 40.0,
    "v22_max_within_bout_isi_ms": 300.0,

    # Display semantics.
    "v22_review_row_label": "Review",
    "v22_hidden_audit_label": "Hidden_AuditOnly",

    # High-amplitude review escalation: visibility only, not identity.
    "v22_har_amp_absolute_uv": 500.0,
    "v22_har_amp_noise_mult": 10.0,
    "v22_har_core_amp_absolute_uv": 300.0,
    "v22_har_core_amp_noise_mult": 8.0,

    # Visibility fallback if no governance rule applies.
    "v22_min_visible_confidence": 0.65,
    "v22_hide_prefixes_clinical": ("R", "U", "LSR", "PC"),
}


def install_v22_defaults(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Update an existing CFG dict without overwriting explicitly supplied values."""
    for k, v in V22_DEFAULT_CONFIG.items():
        cfg.setdefault(k, v)
    return cfg


def v22_should_export(name: str, cfg: Mapping[str, Any]) -> bool:
    """Run-mode gate to reduce latency during development."""
    mode = str(cfg.get("v22_run_mode", "clinical_fast"))

    if mode == "no_plots":
        return name in {"csv_core"}
    if mode == "clinical_fast":
        return name in {"csv_core", "mode_e"}
    if mode == "debug_single_bin":
        return name in {"csv_core", "mode_e", "mode_a"}
    if mode == "forensic_spikes":
        return name in {"csv_core", "forensic"}
    if mode == "audit_full":
        return True
    return True


# -----------------------------------------------------------------------------
# Governance rule loading
# -----------------------------------------------------------------------------

def _split_source_labels(raw: Any) -> List[str]:
    if isinstance(raw, (list, tuple, set)):
        return [_clean_unit_label(x) for x in raw if _clean_unit_label(x)]
    return [_clean_unit_label(x) for x in re.split(r"[;,|]", _safe_str(raw)) if _clean_unit_label(x)]


def _normalise_rule(rule: Mapping[str, Any], idx: int = 0) -> Dict[str, Any]:
    source_labels = _split_source_labels(rule.get("source_labels", rule.get("members", [])))
    target = _clean_unit_label(rule.get("target_label", rule.get("target_family", "")))
    display_row = _clean_unit_label(rule.get("display_row", target)) or target

    return {
        "rule_id": _safe_str(rule.get("rule_id")) or f"v22_rule_{idx:03d}",
        "time_start": _safe_float(rule.get("time_start"), np.nan),
        "time_end": _safe_float(rule.get("time_end"), np.nan),
        "source_labels": source_labels,
        "target_label": target,
        "display_row": display_row,
        "visibility": as_bool(rule.get("visibility", True)),
        "source": _safe_str(rule.get("source")) or _safe_str(rule.get("override_source")) or "external_review",
        "reason": _safe_str(rule.get("reason")) or "clinical_governance_rule",
    }


def load_v22_governance_rules(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Load external clinical governance rules from CFG and/or JSON/CSV. No hardcoded family mapping."""
    rules: List[Dict[str, Any]] = []

    cfg_rules = cfg.get("v22_governance_rules", []) or []
    if isinstance(cfg_rules, list):
        for i, rule in enumerate(cfg_rules):
            if isinstance(rule, Mapping):
                rules.append(_normalise_rule(rule, i))

    path = cfg.get("v22_governance_rules_path")
    if not path:
        return rules

    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"V2.2 governance rules file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            loaded = loaded.get("rules", [])
        if not isinstance(loaded, list):
            raise ValueError("V2.2 JSON governance file must contain a list or {'rules': list}.")
        start_idx = len(rules)
        rules.extend(_normalise_rule(r, start_idx + i) for i, r in enumerate(loaded) if isinstance(r, Mapping))
    elif ext == ".csv":
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            start_idx = len(rules)
            for i, row in enumerate(reader):
                rules.append(_normalise_rule(row, start_idx + i))
    else:
        raise ValueError(f"Unsupported V2.2 governance rule format: {ext}")

    return rules


# -----------------------------------------------------------------------------
# Event-row accessors
# -----------------------------------------------------------------------------

def v22_level1_label(row: Mapping[str, Any]) -> str:
    return _clean_unit_label(
        row.get("original_level_1_label")
        or row.get("level_1_label")
        or row.get("Level_1_Label")
        or row.get("Registry_ID")
        or row.get("registry_id")
        or ""
    )


def v22_time_s(row: Mapping[str, Any]) -> float:
    return _safe_float(row.get("time_s", row.get("Time_s", np.nan)), np.nan)


def v22_base_presentation_label(row: Mapping[str, Any]) -> str:
    candidates = [
        row.get("presentation_label"),
        row.get("Presentation_Label"),
        row.get("display_label"),
        row.get("Display_Label"),
        row.get("level_2_group"),
        row.get("Level_2_Group"),
        row.get("level_1_label"),
        row.get("Level_1_Label"),
        row.get("original_level_1_label"),
    ]
    for x in candidates:
        s = _clean_unit_label(x)
        if s:
            return s
    return "UNKNOWN"


def _label_prefix(label: Any) -> str:
    s = _clean_unit_label(label)
    m = re.match(r"^([A-Za-z]+)", s)
    return m.group(1).upper() if m else ""


def _event_id(row: Mapping[str, Any]) -> str:
    return _safe_str(row.get("event_id", row.get("Event_ID", "")))


def _event_peak_abs_uv(row: Mapping[str, Any], filt_roi: Optional[Sequence[float]] = None) -> float:
    for key in ("Event_Amplitude_uV", "Clinical_Amplitude_uV", "Core_Amplitude_uV", "Amplitude_uV", "amp_uv", "fitted_amp_uv"):
        val = _safe_float(row.get(key), np.nan)
        if np.isfinite(val):
            return abs(float(val))
    if filt_roi is not None:
        idx = row.get("roi_sample_idx", row.get("ROI_Sample_Idx", None))
        try:
            idx = int(idx)
            if 0 <= idx < len(filt_roi):
                return abs(float(filt_roi[idx]))
        except Exception:
            pass
    return np.nan


def _event_local_noise_uv(row: Mapping[str, Any]) -> float:
    for key in ("Local_Noise_uV", "local_noise_uv", "noise_level_uv", "Noise_uV"):
        val = _safe_float(row.get(key), np.nan)
        if np.isfinite(val):
            return float(val)
    return np.nan


def _event_assignment_confidence(row: Mapping[str, Any], unit_by_id: Optional[Mapping[int, Mapping[str, Any]]] = None) -> float:
    for key in ("v21_assignment_confidence", "assignment_confidence", "confidence", "Confidence", "composite_score"):
        val = _safe_float(row.get(key), np.nan)
        if np.isfinite(val):
            return float(max(0.0, min(1.0, val)))

    if unit_by_id is not None:
        uid = row.get("unit_id", row.get("Unit_ID", None))
        try:
            unit = unit_by_id.get(int(float(uid)))
        except Exception:
            unit = None
        if unit is not None:
            val = _safe_float(unit.get("confidence"), np.nan)
            if np.isfinite(val):
                return float(max(0.0, min(1.0, val)))
            cls = _safe_str(unit.get("class"))
            if cls == "High-Confidence Stable":
                return 0.90
            if cls == "Moderate-Confidence Stable":
                return 0.72
            if cls == "Pathological Candidate":
                return 0.60
            if cls == "Low-SNR Recurrent Candidate":
                return 0.55

    cert = _safe_str(row.get("certainty_status", row.get("Certainty_Status", "")))
    if cert == "clean_detected":
        return 0.80
    if cert == "candidate_detected":
        return 0.60
    if cert == "low_snr_recurrent":
        return 0.55
    if cert == "peeled_review":
        return 0.60
    if cert == "rejected_detected":
        return 0.20
    return 0.0


def _high_amp_review_override(row: Mapping[str, Any], cfg: Mapping[str, Any], filt_roi: Optional[Sequence[float]] = None) -> bool:
    amp = _event_peak_abs_uv(row, filt_roi=filt_roi)
    if np.isfinite(amp) and amp >= float(cfg.get("v22_har_amp_absolute_uv", 500.0)):
        return True
    noise = _event_local_noise_uv(row)
    if np.isfinite(amp) and np.isfinite(noise) and noise > 0:
        return amp >= float(cfg.get("v22_har_amp_noise_mult", 10.0)) * noise
    return False


# -----------------------------------------------------------------------------
# Governance application
# -----------------------------------------------------------------------------

def _rule_matches(row: Mapping[str, Any], rule: Mapping[str, Any]) -> bool:
    t = v22_time_s(row)
    if not np.isfinite(t):
        return False

    t0 = _safe_float(rule.get("time_start"), np.nan)
    t1 = _safe_float(rule.get("time_end"), np.nan)
    if not np.isfinite(t0) or not np.isfinite(t1):
        return False
    if not (t0 <= t < t1):
        return False

    level1 = v22_level1_label(row)
    return level1 in set(_clean_unit_label(x) for x in rule.get("source_labels", []))


def apply_v22_governed_display_layer(
    master_event_table: Sequence[Mapping[str, Any]],
    cfg: Dict[str, Any],
    filt_roi: Optional[Sequence[float]] = None,
    units_data: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Generic V2.2 clinical governance layer.

    Adds final display fields for every event. Does NOT mutate Level-1 identity or qEMG stats.
    """
    install_v22_defaults(cfg)
    rules = load_v22_governance_rules(cfg)
    unit_by_id: Dict[int, Mapping[str, Any]] = {}
    for u in units_data or []:
        try:
            unit_by_id[int(u["unit_id"])] = u
        except Exception:
            pass

    governed: List[Dict[str, Any]] = []
    for row in master_event_table:
        rr = dict(row)
        level1 = v22_level1_label(rr)
        original_label = v22_base_presentation_label(rr)

        rr["v22_original_presentation_label"] = original_label
        rr["v22_governed_presentation_label"] = original_label
        rr["v22_display_row"] = original_label
        rr["v22_clinical_visibility"] = False
        rr["v22_display_reason"] = "default_visibility_policy"
        rr["v22_provenance_label"] = original_label
        rr["v22_governance_rule_id"] = ""
        rr["v22_governance_source"] = "none"
        rr["v22_override_applied"] = False
        rr["v22_high_amp_review"] = False

        matched_rule = next((rule for rule in rules if _rule_matches(rr, rule)), None)
        if matched_rule is not None:
            target = _clean_unit_label(matched_rule.get("target_label")) or original_label
            display_row = _clean_unit_label(matched_rule.get("display_row")) or target

            rr["v22_governed_presentation_label"] = target
            rr["v22_display_row"] = display_row
            rr["v22_clinical_visibility"] = bool(matched_rule.get("visibility", True))
            rr["v22_display_reason"] = matched_rule.get("reason", "clinical_governance_rule")
            rr["v22_governance_rule_id"] = matched_rule.get("rule_id", "")
            rr["v22_governance_source"] = matched_rule.get("source", "external_review")
            rr["v22_override_applied"] = True
            rr["v22_provenance_label"] = f"{target} via {level1} [{rr['v22_governance_source']}]"
        else:
            if _high_amp_review_override(rr, cfg=cfg, filt_roi=filt_roi):
                review_label = cfg.get("v22_review_row_label", "Review")
                rr["v22_governed_presentation_label"] = review_label
                rr["v22_display_row"] = review_label
                rr["v22_clinical_visibility"] = True
                rr["v22_display_reason"] = "large_amplitude_review_escalation"
                rr["v22_provenance_label"] = f"{review_label} via {level1}"
                rr["v22_high_amp_review"] = True
            else:
                conf = _event_assignment_confidence(rr, unit_by_id=unit_by_id)
                hidden = as_bool(rr.get("is_plot_suppressed", False))
                prefix = _label_prefix(original_label)
                debug_prefixes = set(cfg.get("v22_hide_prefixes_clinical", ("R", "U", "LSR", "PC")))

                visible = (
                    not hidden
                    and prefix not in debug_prefixes
                    and conf >= float(cfg.get("v22_min_visible_confidence", 0.65))
                )
                rr["v22_clinical_visibility"] = bool(visible)
                rr["v22_display_reason"] = "moderate_or_above_visible" if visible else "hidden_by_v22_visibility_policy"

        governed.append(rr)

    return governed


def validate_v22_governance_integrity(before_table: Sequence[Mapping[str, Any]], after_table: Sequence[Mapping[str, Any]]) -> bool:
    """Fail loudly if governance deletes/duplicates events or mutates Level-1 identity."""
    if len(before_table) != len(after_table):
        raise RuntimeError(f"V2.2 governance changed event count: before={len(before_table)}, after={len(after_table)}")

    for before, after in zip(before_table, after_table):
        b_id = _event_id(before)
        a_id = _event_id(after)
        if b_id != a_id:
            raise RuntimeError(f"V2.2 governance changed event order/ID: {b_id} -> {a_id}")

        b_l1 = v22_level1_label(before)
        a_l1 = v22_level1_label(after)
        if b_l1 != a_l1:
            raise RuntimeError(f"V2.2 governance mutated Level-1 label for {b_id}: {b_l1} -> {a_l1}")

    return True


# -----------------------------------------------------------------------------
# Mode E final label/visibility functions
# -----------------------------------------------------------------------------

def v22_plot_label_for_row(row: Mapping[str, Any], clinical_mode: bool = False) -> str:
    """Use this inside _plot_label_for_row() before legacy V2.1/RC3B fallback."""
    if row is None:
        return ""
    if clinical_mode:
        lab = _safe_str(row.get("v22_display_row") or row.get("v22_governed_presentation_label"))
        if lab:
            return lab.replace("-review", "").replace("_review", "")
    return ""


def v22_visible_in_clinical(row: Mapping[str, Any]) -> Optional[bool]:
    """Return V2.2 final visibility if present, else None so legacy code can fallback."""
    if row is not None and "v22_clinical_visibility" in row:
        return as_bool(row.get("v22_clinical_visibility", False))
    return None


# -----------------------------------------------------------------------------
# CSV exports
# -----------------------------------------------------------------------------

def write_v22_governed_event_audit_csv(output_dir: str, master_event_table: Sequence[Mapping[str, Any]]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "V2_2_Governed_Event_Audit.csv")

    fieldnames = [
        "Event_ID", "Time_s", "Level_1_Label", "Original_Presentation_Label",
        "Governed_Presentation_Label", "V22_Display_Row", "V22_Clinical_Visibility",
        "V22_Display_Reason", "V22_Provenance_Label", "V22_Governance_Rule_ID",
        "V22_Governance_Source", "V22_Override_Applied", "V22_High_Amp_Review",
        "Is_Plot_Suppressed", "Suppressed_By", "Certainty_Status", "Source",
    ]

    rows = []
    for r in master_event_table:
        t = v22_time_s(r)
        rows.append({
            "Event_ID": _event_id(r),
            "Time_s": f"{t:.5f}" if np.isfinite(t) else "",
            "Level_1_Label": v22_level1_label(r),
            "Original_Presentation_Label": r.get("v22_original_presentation_label", ""),
            "Governed_Presentation_Label": r.get("v22_governed_presentation_label", ""),
            "V22_Display_Row": r.get("v22_display_row", ""),
            "V22_Clinical_Visibility": str(as_bool(r.get("v22_clinical_visibility", False))),
            "V22_Display_Reason": r.get("v22_display_reason", ""),
            "V22_Provenance_Label": r.get("v22_provenance_label", ""),
            "V22_Governance_Rule_ID": r.get("v22_governance_rule_id", ""),
            "V22_Governance_Source": r.get("v22_governance_source", ""),
            "V22_Override_Applied": str(as_bool(r.get("v22_override_applied", False))),
            "V22_High_Amp_Review": str(as_bool(r.get("v22_high_amp_review", False))),
            "Is_Plot_Suppressed": str(as_bool(r.get("is_plot_suppressed", False))),
            "Suppressed_By": r.get("suppressed_by", ""),
            "Certainty_Status": r.get("certainty_status", r.get("Certainty_Status", "")),
            "Source": r.get("source", r.get("Source", "")),
        })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_v22_bout_aware_ifr_table(
    output_dir: str,
    master_event_table: Sequence[Mapping[str, Any]],
    output_name: str,
    label_getter: Callable[[Mapping[str, Any]], Any],
    cfg: Mapping[str, Any],
) -> str:
    """Generic bout-aware IFR table used for both Level-1 and governed labels."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, output_name)

    min_isi_ms = float(cfg.get("v22_min_valid_isi_ms", cfg.get("v21_standard_isi_min_ms", 40.0)))
    max_isi_ms = float(cfg.get("v22_max_within_bout_isi_ms", cfg.get("v21_standard_isi_max_ms", 300.0)))
    include_suppressed = bool(cfg.get("timeline_include_suppressed", False))

    usable: List[Dict[str, Any]] = []
    hidden_label = cfg.get("v22_hidden_audit_label", "Hidden_AuditOnly")
    for r in master_event_table:
        t = v22_time_s(r)
        if not np.isfinite(t):
            continue
        if (not include_suppressed) and as_bool(r.get("is_plot_suppressed", False)):
            if not as_bool(r.get("v22_clinical_visibility", False)):
                continue
        label = _clean_unit_label(label_getter(r))
        if not label or label in {"R?", "UNKNOWN", hidden_label}:
            continue
        rr = dict(r)
        rr["_ifr_label"] = label
        rr["_time_s"] = t
        rr["_level1"] = v22_level1_label(rr)
        usable.append(rr)

    labels = sorted({r["_ifr_label"] for r in usable}, key=_natural_registry_sort_key)

    fieldnames = [
        "IFR_Label", "Event_ID", "Bout_ID", "Current_Event_Time_s", "Previous_Event_Time_s",
        "ISI_ms", "IFR_Hz", "Timing_Status", "Current_Level1_Label", "Previous_Level1_Label",
        "Is_Cross_Level1_Group_ISI", "Original_Level_1_Label", "Governed_Presentation_Label",
        "V22_Display_Row", "V22_Display_Reason",
    ]
    rows_out: List[Dict[str, Any]] = []

    for label in labels:
        lbl_rows = sorted((r for r in usable if r["_ifr_label"] == label), key=lambda x: x["_time_s"])
        prev: Optional[Dict[str, Any]] = None
        bout_id = 0
        for r in lbl_rows:
            curr_t = r["_time_s"]
            curr_l1 = r["_level1"]
            event_id = _event_id(r)
            if prev is None:
                bout_id += 1
                rows_out.append({
                    "IFR_Label": label,
                    "Event_ID": event_id,
                    "Bout_ID": f"{label}_Bout_{bout_id}",
                    "Current_Event_Time_s": f"{curr_t:.5f}",
                    "Previous_Event_Time_s": "",
                    "ISI_ms": "",
                    "IFR_Hz": "",
                    "Timing_Status": "first_event_in_group",
                    "Current_Level1_Label": curr_l1,
                    "Previous_Level1_Label": "",
                    "Is_Cross_Level1_Group_ISI": "False",
                    "Original_Level_1_Label": curr_l1,
                    "Governed_Presentation_Label": r.get("v22_governed_presentation_label", ""),
                    "V22_Display_Row": r.get("v22_display_row", ""),
                    "V22_Display_Reason": r.get("v22_display_reason", ""),
                })
                prev = r
                continue

            prev_t = prev["_time_s"]
            prev_l1 = prev["_level1"]
            isi_ms = (curr_t - prev_t) * 1000.0
            cross_l1 = curr_l1 != prev_l1

            if isi_ms < min_isi_ms:
                status = "collision_or_duplicate_short_isi"
                ifr = np.nan
            elif isi_ms > max_isi_ms:
                status = "first_event_after_bout_break"
                ifr = np.nan
                bout_id += 1
            elif cross_l1:
                status = "valid_time_but_cross_level1_transition"
                ifr = 1000.0 / isi_ms
            else:
                status = "valid_within_bout"
                ifr = 1000.0 / isi_ms

            rows_out.append({
                "IFR_Label": label,
                "Event_ID": event_id,
                "Bout_ID": f"{label}_Bout_{bout_id}",
                "Current_Event_Time_s": f"{curr_t:.5f}",
                "Previous_Event_Time_s": f"{prev_t:.5f}",
                "ISI_ms": f"{isi_ms:.1f}",
                "IFR_Hz": "" if not np.isfinite(ifr) else f"{ifr:.2f}",
                "Timing_Status": status,
                "Current_Level1_Label": curr_l1,
                "Previous_Level1_Label": prev_l1,
                "Is_Cross_Level1_Group_ISI": str(bool(cross_l1)),
                "Original_Level_1_Label": curr_l1,
                "Governed_Presentation_Label": r.get("v22_governed_presentation_label", ""),
                "V22_Display_Row": r.get("v22_display_row", ""),
                "V22_Display_Reason": r.get("v22_display_reason", ""),
            })
            prev = r

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    return path


# -----------------------------------------------------------------------------
# Main-pipeline convenience hook
# -----------------------------------------------------------------------------

def apply_and_export_v22_governance(
    specific_output_dir: str,
    master_event_table: Sequence[Mapping[str, Any]],
    cfg: Dict[str, Any],
    filt_roi: Optional[Sequence[float]] = None,
    units_data: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Convenience hook for insertion into Extraction.py after existing V2.2 scoring/audit layer."""
    install_v22_defaults(cfg)
    before = [dict(r) for r in master_event_table]
    governed = apply_v22_governed_display_layer(before, cfg, filt_roi=filt_roi, units_data=units_data)
    validate_v22_governance_integrity(before, governed)

    write_v22_governed_event_audit_csv(specific_output_dir, governed)
    write_v22_bout_aware_ifr_table(
        specific_output_dir,
        governed,
        "V2_2_Level1_Bout_Aware_IFR_Table.csv",
        label_getter=lambda r: v22_level1_label(r),
        cfg=cfg,
    )
    write_v22_bout_aware_ifr_table(
        specific_output_dir,
        governed,
        "V2_2_Governed_Bout_Aware_IFR_Table.csv",
        label_getter=lambda r: r.get("v22_display_row") or r.get("v22_governed_presentation_label", ""),
        cfg=cfg,
    )
    return governed
