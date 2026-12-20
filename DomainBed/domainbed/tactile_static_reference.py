"""Static quasi-static reference objects shared by Stage 1 and Stage 2.

Definitions follow ``z_notes/实验文档`` (2026-12 update):

    B_{l i} = Mean_{t in J} F_{l i}(t),    s = sum_{l,i} B_{l i} > 0

A reference fragment ``J`` is selected only when the *entire dual-foot field*
has sufficiently small first- and second-order temporal differences over the
configured check range, the reference amplitude is positive and observations
are valid.  All candidate duration / check-margin / statistic / threshold
parameters are explicit configuration values -- this module never invents
hidden numeric defaults.  If no fragment qualifies, a ``missing_reference``
record is returned (no forced selection and no zero fill).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
from collections import OrderedDict

import numpy as np

from domainbed import tactile_components as TC


MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STATIC_REFERENCE_CONFIG = os.path.join(
    MODULE_DIR, "configs", "tactile_references.json")
DEFAULT_PROJECT_ROOT = os.path.abspath(os.path.join(MODULE_DIR, "..", ".."))

# Protocol labels for the two cross-subject reference-availability settings.
SETTING_DIRECT_LOSO = "direct_loso_no_target_reference"
SETTING_WITH_TARGET_REFERENCE = "cross_subject_with_static_reference"

REQUIRED_SELECTION_KEYS = (
    "candidate_duration_sec",
    "pre_check_sec",
    "post_check_sec",
    "step_sec",
    "selection_rule",
    "min_valid_fraction",
    "require_positive_s",
    "require_all_cells_valid",
    "stability_stats",
    "thresholds",
)

# Whole-field temporal-difference statistic names produced by
# stability_metrics().  ``total_*`` diagnostics are deliberately excluded:
# they cannot substitute for the required whole dual-foot field first- and
# second-order checks.
WHOLE_FIELD_D1_STATS = (
    "max_abs_d1", "rms_d1", "mean_abs_d1",
    "max_abs_d1_rel_s", "rms_d1_rel_s", "mean_abs_d1_rel_s",
    "max_abs_d1_rel_cellmean", "rms_d1_rel_cellmean",
    "mean_abs_d1_rel_cellmean",
)
WHOLE_FIELD_D2_STATS = (
    "max_abs_d2", "rms_d2", "mean_abs_d2",
    "max_abs_d2_rel_s", "rms_d2_rel_s", "mean_abs_d2_rel_s",
    "max_abs_d2_rel_cellmean", "rms_d2_rel_cellmean",
    "mean_abs_d2_rel_cellmean",
)
TOTAL_DIAGNOSTIC_STATS = (
    "total_max_abs_d1_rel_s", "total_max_abs_d2_rel_s",
)

# Version of the checked reference->sample binding/non-overlap mapping schema.
CHECKED_REFERENCE_MAPPING_VERSION = 3
CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION = 1
CHECKED_REFERENCE_MAPPING_STATUS = "checked_non_overlap_mapping"
CHECKED_REFERENCE_MAPPING_STATUS_INVALID = "invalid_checked_mapping"


def load_reference_config(path=None):
    path = path or DEFAULT_STATIC_REFERENCE_CONFIG
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_selection_params(params, require_thresholds=True):
    """Validate explicit reference-selection configuration.

    Every key listed in ``REQUIRED_SELECTION_KEYS`` must be present; numeric
    thresholds are never filled with hidden defaults.  With
    ``require_thresholds=False`` (diagnostic scan only) thresholds may be
    ``None`` / empty, in which case candidates are reported with statistics
    but not selected.
    """
    if not isinstance(params, dict):
        raise TypeError("selection params must be a dict")
    missing = [k for k in REQUIRED_SELECTION_KEYS if k not in params]
    if missing:
        raise ValueError(
            "Static reference selection params must be explicit; missing "
            f"keys: {missing}. No hidden defaults are provided.")
    for key in ("candidate_duration_sec", "pre_check_sec", "post_check_sec",
                "step_sec", "min_valid_fraction"):
        v = params[key]
        if v is None:
            raise ValueError(
                f"Explicit selection parameter {key!r} is required "
                "(null is not replaced by a default).")
        if key == "min_valid_fraction":
            if not (0.0 <= float(v) <= 1.0):
                raise ValueError("min_valid_fraction must be in [0, 1]")
        elif key in ("pre_check_sec", "post_check_sec"):
            if float(v) < 0:
                raise ValueError(f"{key} must be >= 0")
        elif float(v) <= 0:
            raise ValueError(f"{key} must be > 0")
    if params["selection_rule"] is None:
        raise ValueError("Explicit selection_rule is required")
    if params["selection_rule"] not in ("first_qualifying", "most_stable"):
        raise ValueError(
            "selection_rule must be 'first_qualifying' or 'most_stable', got "
            f"{params['selection_rule']!r}")
    for key in ("require_positive_s", "require_all_cells_valid"):
        if params[key] is None:
            raise ValueError(f"Explicit {key} is required")
    stats = params["stability_stats"]
    if stats is None or not isinstance(stats, (list, tuple)):
        raise ValueError(
            "stability_stats must be an explicit list of statistic names")
    if len(stats) == 0 and require_thresholds:
        raise ValueError("stability_stats must not be empty")
    stats = [str(s) for s in stats]
    if require_thresholds:
        has_d1 = any(s in WHOLE_FIELD_D1_STATS for s in stats)
        has_d2 = any(s in WHOLE_FIELD_D2_STATS for s in stats)
        if not has_d1 or not has_d2:
            raise ValueError(
                "Formal static-reference selection requires at least one "
                "whole-field first-order (d1) statistic and at least one "
                "whole-field second-order (d2) statistic in stability_stats "
                "with finite thresholds; total_* diagnostics alone cannot "
                "qualify a reference. Got stability_stats="
                f"{stats!r}")
    thr = params["thresholds"]
    if thr is None:
        if require_thresholds:
            raise ValueError("Explicit thresholds dict is required")
        thr = {}
    if not isinstance(thr, dict):
        raise ValueError("thresholds must be a dict")
    if require_thresholds:
        for stat in stats:
            if stat not in thr or thr[stat] is None:
                raise ValueError(
                    f"Missing explicit threshold for stability statistic "
                    f"{stat!r}")
            v = float(thr[stat])
            if not np.isfinite(v):
                raise ValueError(f"threshold for {stat!r} must be finite")
    return True


def _valid_field(V, shape):
    V = np.asarray(V, dtype=bool)
    if V.shape != shape:
        if V.ndim == 4 and V.shape[0] == shape[0] and \
                V.shape[1:] == shape[2:]:
            V = np.broadcast_to(V[:, None, :, :], shape)
        else:
            try:
                V = np.broadcast_to(V, shape)
            except ValueError as exc:
                raise ValueError(
                    f"validity shape {np.shape(V)} cannot broadcast to "
                    f"reference field shape {shape}") from exc
    return V


def stability_metrics(F, V=None, hz=None, ref_s=None):
    """Field-wide first/second temporal difference statistics.

    ``F`` has shape ``[T, 2, H, W]`` (whole dual-foot field).  Differences
    are computed over *every* foot/cell element, not only over the summed
    total; total-only diagnostics are reported separately under ``total_*``
    keys so a constant total with left/right or AP redistribution movement
    cannot masquerade as static.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 4 or F.shape[1] != 2:
        raise ValueError(f"Expected F[T,2,H,W], got {F.shape}")
    T, C, H, W = F.shape
    V = np.ones_like(F, dtype=bool) if V is None else _valid_field(V, F.shape)
    Fv = np.where(V, F, np.nan)

    ref_s = (float(ref_s) if ref_s is not None
             else float(np.nansum(np.nanmean(Fv, axis=0))))
    eff_cells = 2 * H * W
    cellmean = ref_s / max(eff_cells, 1)

    def _stats_from_diff(D, Dv, prefix):
        out = {}
        if Dv.size == 0 or not bool(Dv.any()):
            for nm in ("max_abs", "rms", "mean_abs"):
                out[f"{nm}_{prefix}"] = float("nan")
            return out, 0
        vals = np.abs(D[Dv])
        out[f"max_abs_{prefix}"] = float(vals.max())
        out[f"rms_{prefix}"] = float(np.sqrt(np.mean(vals ** 2)))
        out[f"mean_abs_{prefix}"] = float(vals.mean())
        return out, int(Dv.size)

    if T >= 2:
        d1 = Fv[1:] - Fv[:-1]
        V1 = V[1:] & V[:-1]
        s1, n1 = _stats_from_diff(d1, V1, "d1")
    else:
        d1 = np.zeros((0,) + F.shape[1:])
        V1 = np.zeros((0,) + F.shape[1:], dtype=bool)
        s1, n1 = _stats_from_diff(d1, V1, "d1")

    if T >= 3:
        d2 = Fv[2:] - 2.0 * Fv[1:-1] + Fv[:-2]
        V2 = V[2:] & V[1:-1] & V[:-2]
        s2, n2 = _stats_from_diff(d2, V2, "d2")
    else:
        d2 = np.zeros((0,) + F.shape[1:])
        V2 = np.zeros((0,) + F.shape[1:], dtype=bool)
        s2, n2 = _stats_from_diff(d2, V2, "d2")

    out = {
        "n_frames": int(T),
        "valid_fraction": float(V.mean()) if V.size else float("nan"),
        "s": ref_s,
        "cell_mean_s": cellmean,
        "n_valid_d1": n1,
        "n_valid_d2": n2,
    }
    for k, v in s1.items():
        out[k] = v
    for k, v in s2.items():
        out[k] = v

    def _rel(prefix):
        for nm in ("max_abs", "rms", "mean_abs"):
            val = out.get(f"{nm}_{prefix}", float("nan"))
            key_s = f"{nm}_{prefix}_rel_s"
            key_cm = f"{nm}_{prefix}_rel_cellmean"
            out[key_s] = (float(val / ref_s)
                          if ref_s not in (0.0,) and np.isfinite(ref_s) and
                          ref_s > 0 else float("nan"))
            out[key_cm] = (float(val / cellmean)
                           if cellmean > 0 and np.isfinite(cellmean)
                           else float("nan"))
    _rel("d1")
    _rel("d2")

    # Total-only diagnostics (explicitly labelled; not whole-field checks).
    total = np.where(V, F, 0.0).sum(axis=(1, 2, 3)) / np.maximum(
        V.sum(axis=(1, 2, 3)), 1)
    td1 = np.abs(np.diff(total)) if T >= 2 else np.zeros((0,))
    td2 = np.abs(total[2:] - 2 * total[1:-1] + total[:-2]) \
        if T >= 3 else np.zeros((0,))
    out["total_max_abs_d1_rel_s"] = (
        float(td1.max() / ref_s) if td1.size and ref_s > 0 else
        (0.0 if td1.size == 0 and ref_s > 0 else float("nan")))
    out["total_max_abs_d2_rel_s"] = (
        float(td2.max() / ref_s) if td2.size and ref_s > 0 else
        (0.0 if td2.size == 0 and ref_s > 0 else float("nan")))
    if hz is not None and float(hz) > 0:
        out["dt_s"] = float(1.0 / float(hz))
    return out


def _threshold_failures(metrics, params):
    failures = []
    for stat in params["stability_stats"]:
        thr = params["thresholds"].get(stat)
        if thr is None:
            failures.append(f"missing_threshold:{stat}")
            continue
        val = metrics.get(stat)
        if val is None or not np.isfinite(val):
            failures.append(f"nonfinite_stat:{stat}")
            continue
        if float(val) > float(thr):
            failures.append(f"{stat}={float(val):.6g}>{float(thr):.6g}")
    return failures


def scan_candidate_segments(F, V, hz, params,
                            require_thresholds=True, source_meta=None):
    """Scan all candidate reference segments in one recording.

    The check range is ``[start - pre, start + L + post)`` clipped to the
    recording bounds; the check range and selected segment are both written
    into the result.  Returns a dict with ``status`` in
    ``{"selected", "missing_reference", "diagnostic_only"}``.
    """
    validate_selection_params(params, require_thresholds=require_thresholds)
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 4 or F.shape[1] != 2:
        raise ValueError(f"Expected F[T,2,H,W], got {F.shape}")
    V = _valid_field(V, F.shape)
    T = F.shape[0]
    hz = float(hz)
    if hz <= 0:
        raise ValueError("hz must be positive")
    L = int(round(float(params["candidate_duration_sec"]) * hz))
    pre = int(round(float(params["pre_check_sec"]) * hz))
    post = int(round(float(params["post_check_sec"]) * hz))
    step = max(1, int(round(float(params["step_sec"]) * hz)))
    if L <= 0:
        raise ValueError("candidate_duration_sec yields zero frames")
    min_vf = float(params["min_valid_fraction"])
    require_all = bool(params["require_all_cells_valid"])
    require_pos = bool(params["require_positive_s"])

    if T < L:
        return {
            "valid": False, "status": "missing_reference",
            "reason": f"recording_too_short:T={T}<L={L}",
            "n_candidates": 0, "n_passing": 0, "candidates": [],
            "selection_params": params, "source": source_meta or {},
            "B": None, "s": None, "V_B": None,
        }

    candidates = []
    for start in range(0, T - L + 1, step):
        end = start + L
        c0 = max(0, start - pre)
        c1 = min(T, end + post)
        seg_V = V[start:end]
        seg_vf = float(seg_V.mean()) if seg_V.size else 0.0
        B = np.where(seg_V, F[start:end], 0.0)
        counts = seg_V.sum(axis=0)
        B = np.where(counts > 0, B.sum(axis=0) / np.maximum(counts, 1), 0.0)
        V_B = counts > 0
        s = float(B.sum())
        metrics = stability_metrics(F[c0:c1], V[c0:c1], hz=hz, ref_s=s)
        metrics["segment_valid_fraction"] = seg_vf
        metrics["check_valid_fraction"] = float(
            V[c0:c1].mean()) if V[c0:c1].size else 0.0
        failures = []
        if seg_vf < min_vf:
            failures.append(f"segment_valid_fraction={seg_vf:.6g}<{min_vf:.6g}")
        if metrics["check_valid_fraction"] < min_vf:
            failures.append(
                "check_valid_fraction="
                f"{metrics['check_valid_fraction']:.6g}<{min_vf:.6g}")
        if require_all and not bool(seg_V.all()):
            failures.append("segment_contains_invalid_observations")
        if not np.isfinite(s):
            failures.append("nonfinite_s")
        if require_pos and (not np.isfinite(s) or s <= 0):
            failures.append(f"nonpositive_s={s}")
        if require_thresholds:
            failures.extend(_threshold_failures(metrics, params))
        else:
            failures.append("thresholds_not_configured_diagnostic_only")
        passes = (len(failures) == 0) if require_thresholds else None
        candidates.append({
            "frame_start": int(start),
            "frame_end": int(end),
            "check_frame_start": int(c0),
            "check_frame_end": int(c1),
            "time_start_s": float(start / hz),
            "time_end_s": float(end / hz),
            "check_time_start_s": float(c0 / hz),
            "check_time_end_s": float(c1 / hz),
            "s": s,
            "metrics": metrics,
            "passes": passes,
            "failures": failures,
            "B": B.astype(np.float32),
            "V_B": V_B,
        })

    passing = [c for c in candidates
               if c["passes"] is True] if require_thresholds else []
    result = {
        "valid": False,
        "status": ("diagnostic_only" if not require_thresholds else
                   "missing_reference"),
        "reason": None,
        "n_candidates": len(candidates),
        "n_passing": len(passing),
        "candidates": candidates,
        "selection_params": params,
        "source": source_meta or {},
        "hz": hz,
        "L_frames": L,
        "pre_frames": pre,
        "post_frames": post,
        "step_frames": step,
        "B": None, "s": None, "V_B": None,
    }
    if not require_thresholds:
        result["reason"] = ("thresholds/selection not configured: diagnostic "
                            "statistics only; no reference selected")
        return result
    if not passing:
        result["reason"] = (
            "no candidate segment passed explicit stability/validity/positive-s "
            "criteria")
        # keep compact candidate summary without large arrays
        result["candidate_summary"] = [
            {k: v for k, v in c.items() if k not in ("B", "V_B")}
            for c in candidates]
        result["candidates"] = result["candidate_summary"]
        return result

    if params["selection_rule"] == "first_qualifying":
        chosen = passing[0]
    else:
        def _score(c):
            score = 0.0
            for stat in params["stability_stats"]:
                thr = float(params["thresholds"][stat])
                val = float(c["metrics"][stat])
                score += val / thr if thr != 0 else val
            return score
        chosen = min(passing, key=_score)
    B = chosen["B"]
    dict_update = {k: v for k, v in chosen.items() if k not in ("B", "V_B")}
    dict_update.update({
        "valid": True,
        "status": "selected",
        "reason": "passed_explicit_stability_validity_positive_s_criteria",
        "B": B,
        "B_selected": B,
        "s": float(chosen["s"]),
        "V_B": chosen["V_B"].astype(bool),
        "candidate_summary": [
            {k: v for k, v in c.items() if k not in ("B", "V_B")}
            for c in candidates],
    })
    result.update(dict_update)
    result["candidates"] = result["candidate_summary"]
    return result


def select_quasi_static_segment(F, V, hz, params, source_meta=None):
    """Select a qualifying quasi-static segment with explicit thresholds."""
    res = scan_candidate_segments(F, V, hz, params, require_thresholds=True,
                                  source_meta=source_meta)
    return res


def _reference_geometry(B, sensor):
    """Per-foot distribution and geometry references derived from B [2,H,W]."""
    B = np.asarray(B, dtype=np.float64)
    per_foot_sum = B.sum(axis=(1, 2))
    q_B = np.zeros_like(B)
    good = per_foot_sum > 0
    for f in range(2):
        if good[f]:
            q_B[f] = B[f] / per_foot_sum[f]
    c_B = None
    K_B = None
    if sensor is not None and "coords" in sensor:
        coords = np.asarray(sensor["coords"], dtype=np.float64)
        # sensor coords shape [2,H,W,2]
        if coords.shape[:3] == B.shape and coords.shape[-1] == 2:
            c_B = np.zeros((2, 2), dtype=np.float64)
            K_B = np.zeros((2, 2, 2), dtype=np.float64)
            for f in range(2):
                if not good[f]:
                    c_B[f] = np.nan
                    K_B[f] = np.nan
                    continue
                c = np.einsum("hw,hwc->c", q_B[f], coords[f])
                diff = coords[f] - c[None, None, :]
                K = np.einsum("hw,hwc,hwd->cd", q_B[f], diff, diff)
                c_B[f] = c
                K_B[f] = K
    return {
        "per_foot_sum": per_foot_sum.astype(np.float32),
        "per_foot_sum_valid": good,
        "q_B": q_B.astype(np.float32),
        "q_B_valid": good,
        "c_B": None if c_B is None else c_B.astype(np.float32),
        "K_B": None if K_B is None else K_B.astype(np.float32),
        "c_B_valid": None if c_B is None else good.copy(),
        "K_B_valid": None if K_B is None else good.copy(),
    }


def build_reference_object(B, V_B=None, source=None, sensor=None,
                           condition=None, hz=None, units=None):
    """Create a canonical static reference object record.

    Required objects: ``B`` [2,H,W], positive scalar ``s = sum B``,
    ``F_over_s = B/s``, per-foot distribution/geometry references
    ``q_B,c_B,K_B``.  If invalid (non-finite, non-positive s, invalid cells)
    returns a record with ``valid=False, status='missing_reference'`` and no
    fabricated zero reference.
    """
    B = np.asarray(B, dtype=np.float64) if B is not None else None
    meta = {
        "source": source or {},
        "condition": condition or {},
        "hz": None if hz is None else float(hz),
        "units": units or {},
    }
    if B is None or B.ndim != 3 or B.shape[0] != 2:
        rec = dict(meta)
        rec.update({"valid": False, "status": "missing_reference",
                    "reason": "B missing or not [2,H,W]", "B": None,
                    "s": None})
        return rec
    V_B = np.ones(B.shape, dtype=bool) if V_B is None else \
        np.asarray(V_B, dtype=bool)
    if V_B.shape != B.shape:
        rec = dict(meta)
        rec.update({"valid": False, "status": "missing_reference",
                    "reason": f"V_B shape {V_B.shape} != B shape {B.shape}",
                    "B": None, "s": None})
        return rec
    if not np.isfinite(B).all() or not bool(V_B.all()):
        rec = dict(meta)
        rec.update({"valid": False, "status": "missing_reference",
                    "reason": "B contains non-finite or invalid observations",
                    "B": None, "s": None})
        return rec
    s = float(B.sum())
    if not np.isfinite(s) or s <= 0:
        rec = dict(meta)
        rec.update({"valid": False, "status": "missing_reference",
                    "reason": f"reference amplitude s={s} is not positive",
                    "B": None, "s": s})
        return rec
    geom = _reference_geometry(B, sensor)
    rec = dict(meta)
    rec.update({
        "valid": True,
        "status": "selected",
        "reason": "positive_valid_static_field",
        "B": B.astype(np.float32),
        "V_B": V_B.astype(bool),
        "s": s,
        "F_over_s": (B / s).astype(np.float32),
        "s_l": geom["per_foot_sum"],
        "s_l_valid": geom["per_foot_sum_valid"],
        "q_B": geom["q_B"],
        "q_B_valid": geom["q_B_valid"],
        "c_B": geom["c_B"],
        "K_B": geom["K_B"],
        "c_B_valid": geom["c_B_valid"],
        "K_B_valid": geom["K_B_valid"],
        "definition": {
            "B": "Mean_{t in J} F_{l i}(t)",
            "s": "sum_{l,i} B_{l i} > 0 (shared scalar across both feet)",
            "F_over_s": "B / s",
            "q_B": "B_{l i} / sum_i B_{l i} (per-foot static distribution)",
            "c_B": "sum_i q_{B,l i} r_{l i}",
            "K_B": "sum_i q_{B,l i} (r_{l i}-c_{B,l})(.)^T",
        },
        "source_objects_recorded_separately": True,
        "duplicate_copies_are_not_independent_static_samples": True,
    })
    return rec


def reference_from_recording(F, V, hz, params, source_meta=None,
                             sensor=None, condition=None, require_thresholds=True,
                             recording_id=None, subject=None,
                             wear_condition=None):
    """Run candidate scan on one recording and build a reference object.

    Includes source recording id, selected frame/time indices, validity,
    subject/wear condition, B/s and selection config in one record.  Missing
    qualification produces ``status='missing_reference'`` (no selection).
    """
    scan = scan_candidate_segments(
        F, V, hz, params, require_thresholds=require_thresholds,
        source_meta=source_meta)
    meta_cond = dict(condition or {})
    if subject is not None:
        meta_cond["subject"] = subject
    if wear_condition is not None:
        meta_cond["wear_condition"] = wear_condition
    rec = {
        "recording_id": recording_id,
        "source": source_meta or {},
        "condition": meta_cond,
        "subject": subject,
        "wear_condition": wear_condition,
        "hz": float(hz),
        "selection_params": params,
        "n_candidates": scan.get("n_candidates", 0),
        "n_passing": scan.get("n_passing", 0),
        "candidate_summary": scan.get("candidate_summary",
                                      scan.get("candidates", [])),
        "scan_status": scan.get("status"),
        "scan_reason": scan.get("reason"),
        "units": {"field": (source_meta or {}).get("field_unit"),
                  "s": (source_meta or {}).get("field_unit")},
    }
    if scan["status"] != "selected":
        rec.update({
            "valid": False,
            "status": ("diagnostic_only"
                       if scan["status"] == "diagnostic_only"
                       else "missing_reference"),
            "reason": scan.get("reason"),
            "B": None, "s": None,
        })
        return rec
    obj = build_reference_object(
        scan["B"], scan.get("V_B"), source=source_meta, sensor=sensor,
        condition=meta_cond, hz=hz,
        units={"field": (source_meta or {}).get("field_unit"),
               "s": (source_meta or {}).get("field_unit")})
    rec.update({
        "valid": obj["valid"],
        "status": obj["status"],
        "reason": obj["reason"],
        "frame_start": int(scan["frame_start"]),
        "frame_end": int(scan["frame_end"]),
        "check_frame_start": int(scan["check_frame_start"]),
        "check_frame_end": int(scan["check_frame_end"]),
        "time_start_s": float(scan["time_start_s"]),
        "time_end_s": float(scan["time_end_s"]),
        "check_time_start_s": float(scan["check_time_start_s"]),
        "check_time_end_s": float(scan["check_time_end_s"]),
        "metrics": scan.get("metrics", {}),
        "selection_failures": scan.get("failures", []),
        "B": obj.get("B"), "V_B": obj.get("V_B"), "s": obj.get("s"),
        "F_over_s": obj.get("F_over_s"),
        "s_l": obj.get("s_l"), "s_l_valid": obj.get("s_l_valid"),
        "q_B": obj.get("q_B"), "c_B": obj.get("c_B"), "K_B": obj.get("K_B"),
        "q_B_valid": obj.get("q_B_valid"),
        "c_B_valid": obj.get("c_B_valid"),
        "K_B_valid": obj.get("K_B_valid"),
        "definition": obj.get("definition"),
        "source_objects_recorded_separately": True,
        "duplicate_copies_are_not_independent_static_samples": True,
    })
    return rec


# ---------------------------------------------------------------------------
# Recording-identity normalization, strict (subject, wear) reference binding
# and checked non-overlap mapping
# ---------------------------------------------------------------------------
def _clean_id_token(v):
    if v is None:
        return None
    if isinstance(v, bytes):
        try:
            v = v.decode("utf-8")
        except Exception:
            v = str(v)
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v.item()
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "null", "nan"):
        return None
    return s


def _looks_subject_token(s):
    if not s:
        return False
    return len(s) >= 2 and s[0] in ("S", "s") and s[1:].isdigit()


def _looks_date_token(s):
    if not s:
        return False
    return s.isdigit() and len(s) in (6, 8)


def parse_recording_identity(recording_id=None, condition=None,
                             subject=None, wear_condition=None,
                             session=None):
    """Normalize a recording identifier into subject/date/code tokens.

    Supports known source formats:
    * self-collected composite ``S5:20260804:S5011`` and session code ``S5011``;
    * MovePort ``S1:still:ips_1.csv`` / UnderPressure ``S1:Sequence``;
    * arbitrary explicit ids such as ``recA`` (kept as raw token).

    ``reliable`` is False when no non-empty recording identifier is available;
    callers must not treat an unreliable key as proof of different recordings.
    """
    cond = condition if isinstance(condition, dict) else {}
    raw = _clean_id_token(recording_id)
    if raw is None:
        raw = _clean_id_token(session)
    subj = _clean_id_token(subject)
    if subj is None:
        subj = _clean_id_token(cond.get("subject"))
    wear = _clean_id_token(wear_condition)
    if wear is None:
        wear = _clean_id_token(cond.get("wear_condition"))
    date = _clean_id_token(cond.get("date"))
    if wear is None and date is not None:
        wear = date
    code = None
    if raw is not None:
        parts = raw.split(":")
        if len(parts) == 3:
            p0, p1, p2 = parts
            if _looks_subject_token(p0):
                if subj is None:
                    subj = p0
                if _looks_date_token(p1):
                    if date is None:
                        date = p1
                    if wear is None:
                        wear = date
                    code = p2
                else:
                    # e.g. S1:still:ips_1.csv: raw itself is the exact key;
                    # the trailing part is kept as an additional code token.
                    code = _clean_id_token(cond.get("code")) or p2
            else:
                code = _clean_id_token(cond.get("code")) or parts[-1]
        elif len(parts) == 2:
            p0, p1 = parts
            if _looks_subject_token(p0):
                if subj is None:
                    subj = p0
                if _looks_date_token(p1):
                    if date is None:
                        date = p1
                    if wear is None:
                        wear = date
                else:
                    code = _clean_id_token(cond.get("code")) or p1
            else:
                code = _clean_id_token(cond.get("code")) or parts[-1]
        else:
            code = _clean_id_token(cond.get("code")) or raw
    else:
        code = _clean_id_token(cond.get("code"))
        if code is None:
            code = _clean_id_token(cond.get("file"))
        if code is None:
            code = _clean_id_token(cond.get("sequence"))
    if subj is None:
        subj = _clean_id_token(cond.get("subject"))
    reliable = bool(raw is not None or code is not None)
    full_key = None
    if subj and date and code:
        full_key = f"{subj}:{date}:{code}"
    elif subj and code:
        full_key = f"{subj}:{code}"
    elif raw:
        full_key = raw
    elif code:
        full_key = code
    return {
        "raw": raw,
        "subject": subj,
        "wear_condition": wear,
        "date": date,
        "code": code,
        "canonical_key": full_key,
        "reliable": reliable,
        "condition_present": bool(cond),
    }


def recording_identities_match(a, b):
    """True only when two normalized identities can denote the same recording.

    Exact raw equality matches; otherwise code equality matches when subject
    and date (when present on both sides) are compatible.  Unreliable
    identifiers never match as same-recording evidence.
    """
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if not a.get("reliable") or not b.get("reliable"):
        return False
    if a.get("raw") is not None and b.get("raw") is not None and \
            a.get("raw") == b.get("raw"):
        return True
    ca, cb = a.get("code"), b.get("code")
    if ca is not None and cb is not None and ca == cb:
        sa, sb = a.get("subject"), b.get("subject")
        if sa is not None and sb is not None and sa != sb:
            return False
        da, db = a.get("date"), b.get("date")
        if da is not None and db is not None and da != db:
            return False
        return True
    return False


def recording_identities_provably_different(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if not a.get("reliable") or not b.get("reliable"):
        return False
    return not recording_identities_match(a, b)


def reference_subject(reference):
    if not isinstance(reference, dict):
        return None
    s = _clean_id_token(reference.get("subject"))
    if s is None:
        s = _clean_id_token((reference.get("condition") or {}).get("subject"))
    if s is None:
        s = parse_recording_identity(
            reference.get("recording_id"),
            condition=reference.get("condition"))["subject"]
    return s


def reference_wear_condition(reference):
    if not isinstance(reference, dict):
        return None
    w = _clean_id_token(reference.get("wear_condition"))
    cond = reference.get("condition") or {}
    if w is None:
        w = _clean_id_token(cond.get("wear_condition"))
    if w is None:
        w = _clean_id_token(cond.get("date"))
    return w


def reference_recording_identity(reference):
    if not isinstance(reference, dict):
        return parse_recording_identity(None)
    cond = reference.get("condition") or {}
    rid = reference.get("recording_id")
    if rid is None:
        rid = cond.get("code") or cond.get("file") or cond.get("sequence")
    return parse_recording_identity(
        rid, condition=cond, subject=reference_subject(reference),
        wear_condition=reference_wear_condition(reference))


def reference_binding_key(reference):
    return (reference_subject(reference), reference_wear_condition(reference))


def validate_reference_sample_binding(reference, sample_subject, sample_wear,
                                      wear_condition_source="sample_meta"):
    """Validate that a bound reference subject/wear matches the actual sample.

    Explicit sample wear_condition is never ignored: a reference with another
    or missing wear condition is rejected.  When the sample lacks wear
    metadata, a reference with explicit wear is accepted only if
    ``wear_condition_source`` records that it was derived from a matched
    recording identifier (``"matched_recording_id"``).
    """
    rs = reference_subject(reference)
    rw = reference_wear_condition(reference)
    ss = _clean_id_token(sample_subject)
    sw = _clean_id_token(sample_wear)
    reasons = []
    if rs is None or ss is None or rs != ss:
        reasons.append(
            f"subject_mismatch(reference={rs!r},sample={ss!r})")
    if sw is not None:
        if rw != sw:
            reasons.append(
                f"wear_condition_mismatch(reference={rw!r},sample={sw!r})")
    else:
        if rw is not None and wear_condition_source != "matched_recording_id":
            reasons.append(
                "reference_explicit_wear_condition_cannot_be_bound_without_"
                f"sample_wear_or_recording_match(reference_wear={rw!r})")
    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "reference_subject": rs,
        "sample_subject": ss,
        "reference_wear_condition": rw,
        "sample_wear_condition": sw,
        "wear_condition_source": wear_condition_source,
    }


def _extract_time_interval(record, start_key="frame_start",
                           end_key="frame_end", time_start_key="time_start_s",
                           time_end_key="time_end_s", inclusive_end=False):
    if not isinstance(record, dict):
        return None
    for sk, ek, unit in (
            (start_key, end_key, "frame_or_custom"),
            (time_start_key, time_end_key, "seconds"),
            ("time_start", "time_end", "seconds")):
        sv = record.get(sk)
        ev = record.get(ek)
        if sv is None or ev is None:
            continue
        try:
            s = float(sv)
            e = float(ev)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(s) and np.isfinite(e)) or e < s:
            return None
        return {"start": s, "end": e, "unit": unit, "start_key": sk,
                "end_key": ek, "inclusive_end": bool(inclusive_end)}
    return None


def intervals_overlap(a, b, inclusive_end=False):
    if a is None or b is None:
        return None
    if a["unit"] != b["unit"]:
        return None
    inc = bool(inclusive_end or a.get("inclusive_end") or
               b.get("inclusive_end"))
    if inc:
        return not (a["end"] < b["start"] or b["end"] < a["start"])
    return (a["start"] < b["end"]) and (b["start"] < a["end"])


def _overlap_relation(reference, window, recording_key="recording_id",
                      start_key="frame_start", end_key="frame_end",
                      inclusive_end=False, reference_identity=None,
                      window_identity=None):
    """Classify one reference/window pair for overlap and non-overlap proof."""
    if reference_identity is None:
        reference_identity = reference_recording_identity(reference)
    if window_identity is None:
        rid = window.get(recording_key)
        if rid is None:
            rid = window.get("recording_id", window.get("session"))
        window_identity = parse_recording_identity(
            rid, condition=window.get("condition"),
            subject=window.get("subject"),
            wear_condition=window.get("wear_condition"))
    if not reference_identity.get("reliable") or \
            not window_identity.get("reliable"):
        return {
            "relation": "non_overlap_unverifiable",
            "overlap": False,
            "verified_non_overlap": False,
            "proven_different_recording": False,
            "reason": "recording_key_unavailable_or_unreliable",
            "reference_recording": reference_identity,
            "window_recording": window_identity,
        }
    same = recording_identities_match(reference_identity, window_identity)
    if not same:
        return {
            "relation": "non_overlapping_different_recording",
            "overlap": False,
            "verified_non_overlap": True,
            "proven_different_recording": True,
            "reason": None,
            "reference_recording": reference_identity,
            "window_recording": window_identity,
        }
    r_int = _extract_time_interval(
        reference, start_key=start_key, end_key=end_key,
        inclusive_end=inclusive_end)
    w_int = _extract_time_interval(
        window, start_key=start_key, end_key=end_key,
        inclusive_end=inclusive_end)
    if r_int is None or w_int is None:
        return {
            "relation": "non_overlap_unverifiable",
            "overlap": False,
            "verified_non_overlap": False,
            "proven_different_recording": False,
            "reason": ("reference_fragment_interval_missing"
                       if r_int is None else
                       "dynamic_window_interval_missing"),
            "reference_recording": reference_identity,
            "window_recording": window_identity,
        }
    overlap = intervals_overlap(r_int, w_int, inclusive_end=inclusive_end)
    if overlap is None:
        return {
            "relation": "non_overlap_unverifiable",
            "overlap": False,
            "verified_non_overlap": False,
            "proven_different_recording": False,
            "reason": "interval_units_incompatible",
            "reference_recording": reference_identity,
            "window_recording": window_identity,
        }
    if overlap:
        return {
            "relation": "overlap_excluded",
            "overlap": True,
            "verified_non_overlap": False,
            "proven_different_recording": False,
            "reason": "reference_overlaps_dynamic_window",
            "reference_interval": r_int,
            "window_interval": w_int,
            "reference_recording": reference_identity,
            "window_recording": window_identity,
        }
    return {
        "relation": "non_overlapping_same_recording",
        "overlap": False,
        "verified_non_overlap": True,
        "proven_different_recording": False,
        "reason": None,
        "reference_interval": r_int,
        "window_interval": w_int,
        "reference_recording": reference_identity,
        "window_recording": window_identity,
    }


def check_non_overlap(reference, windows, recording_key="recording_id",
                      start_key="frame_start", end_key="frame_end",
                      inclusive_end=False):
    """Check reference fragment J disjoint from dynamic windows.

    Uses normalized recording identities and real interval comparison.
    Missing/ambiguous recording keys or intervals are marked unverifiable and
    are never accepted as non-overlapping by default.  ``non_overlapping_indices``
    contains only windows with verified non-overlap (or provably different
    recordings).
    """
    if reference.get("frame_start") is None and \
            reference.get("frame_end") is None and \
            reference.get("time_start_s") is None and \
            reference.get("time_end_s") is None:
        # Different recording can still be proven; only unavailable recording
        # identity makes all pairs unverifiable.  We let _overlap_relation
        # classify below, but keep explicit no-fragment diagnostic.
        pass
    r_ident = reference_recording_identity(reference)
    overlaps, unverifiable, verified = [], [], []
    relations = []
    for i, w in enumerate(windows):
        if not isinstance(w, dict):
            raise TypeError("windows must be dicts")
        rel = _overlap_relation(
            reference, w, recording_key=recording_key, start_key=start_key,
            end_key=end_key, inclusive_end=inclusive_end,
            reference_identity=r_ident)
        relations.append(rel)
        if rel["overlap"]:
            overlaps.append(i)
        elif rel["verified_non_overlap"]:
            verified.append(i)
        else:
            unverifiable.append(i)
    n = len(windows)
    return {
        "ok": len(overlaps) == 0 and len(unverifiable) == 0,
        "reason": (None if (not overlaps and not unverifiable) else
                   ("reference_overlaps_dynamic_windows" if overlaps else
                    "non_overlap_unverifiable")),
        "overlaps": overlaps,
        "overlapping_window_indices": overlaps,
        "unverifiable_indices": unverifiable,
        "non_overlapping_indices": verified,
        "relations": relations,
    }


def build_reference_mapping(reference, windows, recording_key="recording_id",
                            start_key="frame_start", end_key="frame_end"):
    """Map one static reference to dynamic windows without duplicates as
    independent static observations.

    Windows that overlap J or whose non-overlap cannot be verified are
    excluded from the mapped list rather than silently reusing J.
    """
    chk = check_non_overlap(reference, windows, recording_key=recording_key,
                            start_key=start_key, end_key=end_key)
    verified = set(chk["non_overlapping_indices"])
    relation_by_idx = {i: rel for i, rel in enumerate(
        chk.get("relations", []))}
    mapping = []
    for i, w in enumerate(windows):
        rel = relation_by_idx.get(i, {})
        status = rel.get("relation", "non_overlap_unverifiable")
        mapped = (i in verified) and bool(reference.get("valid", False))
        if not bool(reference.get("valid", False)):
            status = "reference_invalid"
        elif i in set(chk["overlapping_window_indices"]):
            status = "overlap_excluded"
        elif not mapped:
            status = "non_overlap_unverifiable"
        else:
            status = "mapped"
        mapping.append({
            "window_index": i,
            "window": w,
            "reference_id": reference.get("reference_id",
                                          reference.get("recording_id")),
            "reference_recording_id": reference.get("recording_id"),
            "normalized_reference_recording": rel.get(
                "reference_recording", reference_recording_identity(
                    reference)),
            "normalized_window_recording": rel.get(
                "window_recording", parse_recording_identity(
                    w.get(recording_key))),
            "condition": reference.get("condition"),
            "subject": reference_subject(reference),
            "wear_condition": reference_wear_condition(reference),
            "s": reference.get("s"),
            "reference_valid": bool(reference.get("valid", False)),
            "overlaps_reference_fragment": bool(rel.get("overlap", False)),
            "overlap_relation": rel.get("relation"),
            "overlap_verified": bool(rel.get("verified_non_overlap", False)),
            "checked_non_overlap": True,
            "status": status,
            "mapped": bool(mapped),
            "reason": rel.get("reason"),
        })
    return {
        "reference_id": reference.get("reference_id",
                                      reference.get("recording_id")),
        "overlaps": chk["overlaps"],
        "unverifiable_indices": chk["unverifiable_indices"],
        "ok": chk["ok"],
        "mapping": mapping,
        "mapped_windows": [m for m in mapping if m["mapped"]],
        "note": "multiple dynamic windows sharing one reference are not "
                "independent static observational duplicates",
    }


def _reference_unit_id(reference, fallback_index=None):
    if isinstance(reference, dict):
        rid = reference.get("reference_id")
        if rid is None:
            rid = reference.get("recording_id")
        if rid is None:
            cond = reference.get("condition") or {}
            rid = cond.get("code") or cond.get("file") or cond.get("sequence")
        if rid is not None:
            return str(rid)
    return f"ref{fallback_index}" if fallback_index is not None else "reference"


def bind_references_to_samples(references, samples, dataset=None,
                               source_cache_dir=None):
    """Strictly bind reference records to sample records by (subject, wear).

    No single-reference broadcast is performed.  A sample without an exact
    matching reference stays ``missing_reference``.  Overlap is checked with
    normalized recording identities and real frame/time intervals; missing
    keys/intervals are ``non_overlap_unverifiable`` unless a different
    recording is proven.  Returns a versioned checked non-overlap mapping.
    """
    references = list(references or [])
    samples = list(samples or [])
    ref_infos = []
    for ri, r in enumerate(references):
        r = r if isinstance(r, dict) else {}
        r_subj = reference_subject(r)
        r_wear = reference_wear_condition(r)
        r_ident = reference_recording_identity(r)
        ref_infos.append({
            "index": ri,
            "reference": r,
            "reference_id": _reference_unit_id(r, ri),
            "subject": r_subj,
            "wear_condition": r_wear,
            "recording_identity": r_ident,
            "valid": bool(r.get("valid", False)),
            "reason": r.get("reason"),
            "s": r.get("s"),
        })
    mapping = []
    overlap_indices, unverifiable_indices = [], []
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise TypeError("samples must be dicts")
        s_subj = _clean_id_token(
            sample.get("subject", sample.get("domain")))
        s_wear = _clean_id_token(
            sample.get("wear_condition", sample.get("wear")))
        if s_wear is None and sample.get("date") is not None:
            s_wear = _clean_id_token(sample.get("date"))
        s_rid = sample.get("recording_id")
        if s_rid is None:
            s_rid = sample.get("session")
        s_condition = sample.get("condition")
        if s_condition is None and (s_subj is not None or s_wear is not None):
            s_condition = {}
            if s_subj is not None:
                s_condition["subject"] = s_subj
            if s_wear is not None:
                s_condition["wear_condition"] = s_wear
        s_ident = parse_recording_identity(
            s_rid, condition=s_condition, subject=s_subj,
            wear_condition=s_wear)
        base_entry = {
            "sample_index": i,
            "session": sample.get("session", s_rid),
            "subject": s_subj,
            "wear_condition": s_wear,
            "binding_key": (None if s_subj is None else
                            f"{s_subj}|{s_wear if s_wear is not None else ''}"),
            "sample_recording_id": s_rid,
            "normalized_sample_recording": s_ident,
            "normalized_sample_recording_key": s_ident.get("canonical_key"),
            "sample_recording_subject": s_ident.get("subject"),
            "sample_recording_date": s_ident.get("date"),
            "sample_interval": _extract_time_interval(sample),
            "reference_id": None,
            "reference_index": None,
            "reference_recording_id": None,
            "normalized_reference_recording": None,
            "normalized_reference_recording_key": None,
            "reference_recording_subject": None,
            "reference_recording_date": None,
            "reference_valid": False,
            "reference_subject": None,
            "reference_wear_condition": None,
            "overlaps_reference_fragment": False,
            "overlap_relation": None,
            "overlap_verified": False,
            "checked_non_overlap": True,
            "mapped": False,
            "reason": None,
            "multiple_references_for_subject": False,
        }
        if s_subj is None:
            mapping.append({
                **base_entry, "reference_id": None, "reference_index": None,
                "reference_valid": False, "status": "missing_reference",
                "mapped": False, "overlaps_reference_fragment": False,
                "overlap_verified": False, "checked_non_overlap": True,
                "reason": "sample_subject_unavailable_for_strict_binding",
                "multiple_references_for_subject": False,
            })
            continue
        subject_cands = [ri for ri in ref_infos if ri["subject"] == s_subj]
        if not subject_cands:
            mapping.append({
                **base_entry, "reference_id": None, "reference_index": None,
                "reference_valid": False, "status": "missing_reference",
                "mapped": False, "overlaps_reference_fragment": False,
                "overlap_verified": False, "checked_non_overlap": True,
                "reason": "no_reference_for_subject",
                "multiple_references_for_subject": False,
            })
            continue
        wear_source = "sample_meta"
        if s_wear is not None:
            cands = [ri for ri in subject_cands
                     if ri["wear_condition"] == s_wear]
            if not cands:
                mapping.append({
                    **base_entry, "reference_id": None,
                    "reference_index": None, "reference_valid": False,
                    "status": "missing_reference", "mapped": False,
                    "overlaps_reference_fragment": False,
                    "overlap_verified": False,
                    "checked_non_overlap": True,
                    "reason": "no_reference_matching_wear_condition:"
                              f"sample_wear={s_wear!r},available_wears="
                              f"{sorted(set(str(ri['wear_condition']) for ri in subject_cands))}",
                    "multiple_references_for_subject": len(subject_cands) > 1,
                })
                continue
        else:
            cands = [ri for ri in subject_cands
                     if ri["wear_condition"] is None]
            if not cands:
                # Registered convention: self-collected wear is
                # subject+date; when cache sample metadata lacks an explicit
                # wear field, derive it only from a unique matching recording
                # identifier (never ignore explicit wear condition).
                rec_matches = [
                    ri for ri in subject_cands
                    if recording_identities_match(
                        ri["recording_identity"], s_ident)]
                wears = sorted(set(
                    "" if ri["wear_condition"] is None else
                    str(ri["wear_condition"]) for ri in rec_matches))
                if len(wears) == 1 and rec_matches:
                    if rec_matches[0]["wear_condition"] is not None:
                        wear_source = "matched_recording_id"
                        s_wear_effective = rec_matches[0]["wear_condition"]
                        base_entry["wear_condition"] = s_wear_effective
                        base_entry["binding_key"] = (
                            f"{s_subj}|{s_wear_effective}")
                        base_entry["wear_condition_source"] = wear_source
                    cands = rec_matches
                else:
                    mapping.append({
                        **base_entry, "reference_id": None,
                        "reference_index": None, "reference_valid": False,
                        "status": "missing_reference", "mapped": False,
                        "overlaps_reference_fragment": False,
                        "overlap_verified": False,
                        "checked_non_overlap": True,
                        "reason": "sample_wear_condition_missing_and_no_unique_"
                                  "recording_match:available_wears="
                                  f"{sorted(set(str(ri['wear_condition']) for ri in subject_cands))}",
                        "multiple_references_for_subject":
                            len(subject_cands) > 1,
                    })
                    continue
        if len(cands) == 1:
            chosen = cands[0]
        else:
            rec_matches = [
                ri for ri in cands
                if recording_identities_match(
                    ri["recording_identity"], s_ident)]
            if len(rec_matches) == 1:
                chosen = rec_matches[0]
            else:
                mapping.append({
                    **base_entry, "reference_id": None,
                    "reference_index": None, "reference_valid": False,
                    "status": "missing_reference", "mapped": False,
                    "overlaps_reference_fragment": False,
                    "overlap_verified": False, "checked_non_overlap": True,
                    "reason": ("multiple_references_match_recording"
                               if len(rec_matches) > 1 else
                               "ambiguous_multiple_references_for_subject_wear"
                               "_without_unique_recording_match"),
                    "multiple_references_for_subject": True,
                    "candidate_reference_ids": [
                        ri["reference_id"] for ri in cands],
                })
                continue
        chosen_ref = chosen["reference"]
        validation = validate_reference_sample_binding(
            chosen_ref, s_subj, s_wear, wear_condition_source=wear_source)
        rel = _overlap_relation(
            chosen_ref, sample, reference_identity=chosen["recording_identity"],
            window_identity=s_ident)
        if not chosen["valid"]:
            status = "missing_reference"
            mapped = False
            reason = chosen.get("reason") or "reference_invalid_or_missing"
        elif not validation["ok"]:
            status = "missing_reference"
            mapped = False
            reason = "reference_sample_binding_mismatch:" + ";".join(
                validation["reasons"])
        elif rel["overlap"]:
            status = "overlap_excluded"
            mapped = False
            reason = rel["reason"]
        elif not rel["verified_non_overlap"]:
            status = "non_overlap_unverifiable"
            mapped = False
            reason = rel["reason"]
        else:
            status = "mapped"
            mapped = True
            reason = None
        if rel["overlap"]:
            overlap_indices.append(i)
        if status == "non_overlap_unverifiable":
            unverifiable_indices.append(i)
        ref_norm = rel.get(
            "reference_recording", chosen["recording_identity"])
        mapping.append({
            **base_entry,
            "reference_id": chosen["reference_id"],
            "reference_index": chosen["index"],
            "reference_recording_id": chosen_ref.get("recording_id"),
            "normalized_reference_recording": ref_norm,
            "normalized_reference_recording_key": ref_norm.get(
                "canonical_key"),
            "reference_recording_subject": ref_norm.get("subject"),
            "reference_recording_date": ref_norm.get("date"),
            "reference_valid": bool(chosen["valid"]),
            "condition": chosen_ref.get("condition"),
            "reference_subject": chosen["subject"],
            "reference_wear_condition": chosen["wear_condition"],
            "s": chosen["s"],
            "binding_validation": validation,
            "wear_condition_source": wear_source,
            "status": status,
            "overlaps_reference_fragment": bool(rel["overlap"]),
            "overlap_relation": rel["relation"],
            "overlap_verified": bool(rel["verified_non_overlap"]),
            "proven_different_recording": bool(
                rel["proven_different_recording"]),
            "checked_non_overlap": True,
            "mapped": bool(mapped),
            "reason": reason,
            "multiple_references_for_subject":
                len(subject_cands) > 1,
        })
    mapping_payload = {
        "mapping_version": CHECKED_REFERENCE_MAPPING_VERSION,
        "status": CHECKED_REFERENCE_MAPPING_STATUS,
        "checked_non_overlap": True,
        "non_overlap_check_executed": True,
        "strict_binding_rule": "exact_(subject,wear_condition)_match; "
                               "no_single_reference_broadcast",
        "dataset": dataset,
        "source_cache_dir": source_cache_dir,
        "references_signature": references_binding_signature(references),
        "n_samples": len(samples),
        "n_mapped": int(sum(1 for m in mapping if m["mapped"])),
        "n_missing_reference": int(sum(
            1 for m in mapping if m["status"] == "missing_reference")),
        "n_overlap_excluded": len(overlap_indices),
        "n_unverifiable": len(unverifiable_indices),
        "overlap_indices": overlap_indices,
        "unverifiable_indices": unverifiable_indices,
        "independent_static_units_note": "one static fragment per subject/"
                                         "wear condition; per-window entries "
                                         "are mappings, not independent "
                                         "static observations",
        "mapping": mapping,
    }
    return mapping_payload


def _sig_norm(v):
    """Normalize scalar metadata for deterministic cross-save signature."""
    if v is None:
        return None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return None if not np.isfinite(fv) else fv
    if isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return None if not np.isfinite(v) else v
    if isinstance(v, (list, tuple)):
        return [_sig_norm(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _sig_norm(x) for k, x in sorted(v.items())}
    return str(v)


def references_binding_signature(references):
    """Deterministic sha256 signature of reference records used for mapping."""
    import hashlib
    items = []
    for i, r in enumerate(list(references or [])):
        r = r if isinstance(r, dict) else {}
        cond = r.get("condition") or {}
        cond_keep = {}
        if isinstance(cond, dict):
            for k in sorted(cond.keys()):
                cond_keep[str(k)] = _sig_norm(cond.get(k))
        try:
            s_val = None if r.get("s") is None else float(r.get("s"))
            if s_val is not None and not np.isfinite(s_val):
                s_val = None
        except (TypeError, ValueError):
            s_val = None
        items.append({
            "index": i,
            "reference_id": _reference_unit_id(r, i),
            "recording_id": _clean_id_token(r.get("recording_id")),
            "subject": reference_subject(r),
            "wear_condition": reference_wear_condition(r),
            "condition": cond_keep,
            "frame_start": _sig_norm(r.get("frame_start")),
            "frame_end": _sig_norm(r.get("frame_end")),
            "time_start_s": _sig_norm(r.get("time_start_s")),
            "time_end_s": _sig_norm(r.get("time_end_s")),
            "valid": bool(r.get("valid", False)),
            "s": s_val,
        })
    payload = json.dumps(items, ensure_ascii=False, sort_keys=True,
                         default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _mapping_hash_payload(obj):
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                         default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_VOLATILE_MANIFEST_DEPENDENCY_FIELDS = (
    "static_references",
    "treatment",
    "treatment_generation",
    "reference_protocol",
)
_VOLATILE_SCHEMA_DEPENDENCY_FIELDS = (
    "stage2_object_schema",
    "stage2_treatment_objects",
    "removed_quantity_files",
)


def _manifest_dependency_summary(manifest):
    """Canonical manifest dependency digest excluding attachment metadata.

    Sample identity/order/interval mapping is derived from cache meta/config
    and source cache metadata.  Any change in the structural cache manifests
    invalidates a previously built mapping.  Volatile blocks written by
    reference attachment or treatment-cache wrapping are excluded so that
    attaching references does not invalidate the mapping it just generated.
    """
    if not isinstance(manifest, dict):
        return None
    cleaned = {}
    for k in sorted(manifest.keys()):
        if k in _VOLATILE_MANIFEST_DEPENDENCY_FIELDS:
            continue
        v = manifest[k]
        if k == "schema" and isinstance(v, dict):
            v2 = {sk: _sig_norm(sv) for sk, sv in v.items()
                  if sk not in _VOLATILE_SCHEMA_DEPENDENCY_FIELDS}
            if not v2:
                continue
            cleaned[k] = v2
        else:
            cleaned[k] = _sig_norm(v)
    key_hashes = {
        str(k): _mapping_hash_payload(cleaned[k])
        for k in sorted(cleaned.keys())
    }
    return {
        "sha256": _mapping_hash_payload(cleaned),
        "key_hashes": key_hashes,
    }


def _sample_dependency_record(sample):
    """Normalize one cache sample row's identity/order/recording/interval."""
    record = dict(sample) if isinstance(sample, dict) else {}
    rid = record.get("recording_id")
    if rid is None:
        rid = record.get("session")
    subject = _clean_id_token(record.get("subject", record.get("domain")))
    wear = _clean_id_token(record.get("wear_condition", record.get("wear")))
    if wear is None and record.get("date") is not None:
        wear = _clean_id_token(record.get("date"))
    ident = parse_recording_identity(
        rid, condition=record.get("condition"), subject=subject,
        wear_condition=wear, session=record.get("session"))
    binding_key = (None if subject is None else
                   f"{subject}|{wear if wear is not None else ''}")
    interval = _extract_time_interval(record)
    sample_index = record.get("sample_index")
    return {
        "sample_index": (None if sample_index is None else int(sample_index)),
        "recording_id": _clean_id_token(rid),
        "session": _clean_id_token(record.get("session")),
        "subject": subject,
        "wear_condition": wear,
        "binding_key": binding_key,
        "normalized_recording_key": ident.get("canonical_key"),
        "normalized_recording_raw": ident.get("raw"),
        "normalized_recording_code": ident.get("code"),
        "normalized_recording_subject": ident.get("subject"),
        "normalized_recording_date": ident.get("date"),
        "normalized_recording_wear_condition": ident.get("wear_condition"),
        "normalized_recording_reliable": bool(ident.get("reliable")),
        "frame_start": _sig_norm(record.get("frame_start")),
        "frame_end": _sig_norm(record.get("frame_end")),
        "time_start_s": _sig_norm(record.get("time_start_s")),
        "time_end_s": _sig_norm(record.get("time_end_s")),
        "window_frame_interval_available": bool(
            record.get("window_frame_interval_available", False)),
        "interval_present": interval is not None,
        "interval": _sig_norm(interval),
    }


def build_mapping_dependencies(samples, component_manifest=None,
                               source_manifest=None):
    """Build dependency metadata stored with a checked reference mapping."""
    rows = [_sample_dependency_record(s) for s in list(samples or [])]
    return {
        "schema_version": CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION,
        "n_samples": int(len(rows)),
        "component_cache_manifest": _manifest_dependency_summary(
            component_manifest),
        "source_cache_manifest": _manifest_dependency_summary(
            source_manifest),
        "sample_dependencies": rows,
        "sample_row_hashes": [_mapping_hash_payload(r) for r in rows],
        "sample_identity_signature": _mapping_hash_payload(rows),
    }


def _manifest_dependency_mismatches(role, expected, current):
    if expected == current:
        return []
    if expected is None:
        return [
            f"{role} dependency mismatch: absent/unavailable when mapping "
            "was built but current manifest is present "
            f"(current sha256={current.get('sha256')})"]
    if current is None:
        return [
            f"{role} dependency mismatch: manifest present when mapping was "
            "built but is now unavailable "
            f"(expected sha256={expected.get('sha256')})"]
    exp_keys = expected.get("key_hashes") or {}
    cur_keys = current.get("key_hashes") or {}
    changed = sorted(
        k for k in set(exp_keys.keys()) | set(cur_keys.keys())
        if exp_keys.get(k) != cur_keys.get(k))
    if not changed and expected.get("sha256") != current.get("sha256"):
        changed = ["<overall>"]
    bits = []
    for k in changed:
        if k not in cur_keys:
            bits.append(f"{k}(removed)")
        elif k not in exp_keys:
            bits.append(f"{k}(added)")
        else:
            bits.append(f"{k}(changed)")
    return [
        f"{role} dependency mismatch at field(s): {', '.join(bits)} "
        f"[expected sha256={expected.get('sha256')}, "
        f"current sha256={current.get('sha256')}]"
    ]


def _sample_dependency_mismatches(expected, current):
    exp_rows = expected.get("sample_dependencies")
    cur_rows = current.get("sample_dependencies")
    if not isinstance(exp_rows, list) or not isinstance(cur_rows, list):
        return ["sample_dependencies metadata is missing or malformed"]
    mismatches = []
    if len(exp_rows) != len(cur_rows):
        mismatches.append(
            f"sample count changed (expected {len(exp_rows)}, "
            f"current {len(cur_rows)})")
    exp_by_sig = {}
    for i, r in enumerate(exp_rows):
        exp_by_sig.setdefault(_mapping_hash_payload(r), []).append(i)
    exp_content_by_sig = {}
    for i, r in enumerate(exp_rows):
        content = {k: v for k, v in r.items() if k != "sample_index"}
        exp_content_by_sig.setdefault(
            _mapping_hash_payload(content), []).append(i)
    n_common = min(len(exp_rows), len(cur_rows))
    reported = 0
    max_report = 20
    for i in range(n_common):
        er, cr = exp_rows[i], cur_rows[i]
        if er == cr:
            continue
        if reported >= max_report:
            break
        fields = sorted(set(er.keys()) | set(cr.keys()))
        diffs = []
        for f in fields:
            if er.get(f) != cr.get(f):
                diffs.append(
                    f"{f}(expected={er.get(f)!r}, got={cr.get(f)!r})")
        extra = ""
        sig = _mapping_hash_payload(cr)
        content = {k: v for k, v in cr.items() if k != "sample_index"}
        content_sig = _mapping_hash_payload(content)
        if exp_by_sig.get(sig) and i not in exp_by_sig[sig]:
            extra = (f"; row_order_changed: current row {i} matches expected "
                     f"row {exp_by_sig[sig][0]}")
        elif exp_content_by_sig.get(content_sig) and \
                i not in exp_content_by_sig[content_sig]:
            extra = (f"; row_order_changed: current row {i} content matches "
                     f"expected row {exp_content_by_sig[content_sig][0]}")
        mismatches.append(
            f"sample row {i}: " + ", ".join(diffs) + extra)
        reported += 1
    if reported >= max_report and any(
            exp_rows[i] != cur_rows[i] for i in range(n_common)):
        n_diff = sum(1 for i in range(n_common)
                     if exp_rows[i] != cur_rows[i])
        mismatches.append(
            f"... and {max(0, n_diff - reported)} more differing sample row(s)")
    if len(exp_rows) > n_common:
        mismatches.append(
            f"current cache is missing sample rows {n_common}.."
            f"{len(exp_rows) - 1}")
    if len(cur_rows) > n_common:
        mismatches.append(
            f"current cache has unexpected extra sample rows {n_common}.."
            f"{len(cur_rows) - 1}")
    return mismatches


def validate_mapping_dependencies(mapping, current_dependencies):
    """Compare stored mapping dependency metadata with current cache state.

    Raises ``ValueError`` with row/field-specific reasons on any mismatch.
    """
    stored = mapping.get("mapping_dependencies")
    if not isinstance(stored, dict):
        raise ValueError(
            "Reference mapping is missing required mapping_dependencies "
            "metadata; legacy/unverifiable mapping rejected")
    ver = stored.get("schema_version")
    if ver != CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION:
        raise ValueError(
            "Reference mapping mapping_dependencies schema_version is not "
            f"current: {ver!r}, expected "
            f"{CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION}")
    exp_rows = stored.get("sample_dependencies")
    if not isinstance(exp_rows, list):
        raise ValueError(
            "Reference mapping mapping_dependencies has no valid "
            "sample_dependencies list")
    if stored.get("sample_identity_signature") != \
            _mapping_hash_payload(exp_rows):
        raise ValueError(
            "Reference mapping mapping_dependencies sample_identity_signature "
            "is inconsistent with stored sample_dependencies")
    if not isinstance(current_dependencies, dict) or \
            current_dependencies.get("schema_version") != \
            CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION:
        raise ValueError(
            "Current cache mapping dependency metadata is unavailable or "
            "has an incompatible schema_version")
    mismatches = []
    mismatches.extend(_manifest_dependency_mismatches(
        "component_cache_manifest",
        stored.get("component_cache_manifest"),
        current_dependencies.get("component_cache_manifest")))
    mismatches.extend(_manifest_dependency_mismatches(
        "source_cache_manifest",
        stored.get("source_cache_manifest"),
        current_dependencies.get("source_cache_manifest")))
    if stored.get("n_samples") != current_dependencies.get("n_samples"):
        mismatches.append(
            "mapping dependency n_samples changed "
            f"(expected={stored.get('n_samples')!r}, "
            f"current={current_dependencies.get('n_samples')!r})")
    if stored.get("sample_identity_signature") != \
            current_dependencies.get("sample_identity_signature"):
        mismatches.extend(_sample_dependency_mismatches(
            stored, current_dependencies))
    if mismatches:
        raise ValueError(
            "Reference mapping dependency validation failed: " +
            "; ".join(mismatches))
    return True


def validate_checked_reference_mapping(mapping, references=None,
                                       n_samples=None, cache_dir=None,
                                       dependencies=None):
    """Validate version/status/signature/dependencies of a checked mapping."""
    if not isinstance(mapping, dict):
        raise ValueError("reference mapping must be a JSON object/dict")
    ver = mapping.get("mapping_version")
    if ver != CHECKED_REFERENCE_MAPPING_VERSION:
        raise ValueError(
            "Reference mapping is not a current checked non-overlap mapping: "
            f"mapping_version={ver!r}, expected "
            f"{CHECKED_REFERENCE_MAPPING_VERSION}")
    if mapping.get("checked_non_overlap") is not True or \
            mapping.get("non_overlap_check_executed") is not True:
        raise ValueError(
            "Reference mapping must be explicitly checked for non-overlap "
            "(checked_non_overlap=true, non_overlap_check_executed=true)")
    if mapping.get("status") != CHECKED_REFERENCE_MAPPING_STATUS:
        raise ValueError(
            "Reference mapping status must be "
            f"{CHECKED_REFERENCE_MAPPING_STATUS!r}, got "
            f"{mapping.get('status')!r}")
    entries = mapping.get("mapping")
    if not isinstance(entries, list):
        raise ValueError("Reference mapping has no 'mapping' list")
    if n_samples is not None and len(entries) != int(n_samples):
        raise ValueError(
            f"Reference mapping length {len(entries)} != cache n_samples "
            f"{int(n_samples)}")
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            raise ValueError(f"Reference mapping entry {i} is not a dict")
        if e.get("checked_non_overlap") is not True:
            raise ValueError(
                f"Reference mapping entry {i} was not produced by the "
                "checked non-overlap builder")
    if references is not None:
        sig = mapping.get("references_signature")
        exp = references_binding_signature(references)
        if sig != exp:
            raise ValueError(
                "Reference mapping signature does not match the supplied "
                "reference bundle; refusing to reuse a stale/unchecked "
                "mapping")
    stored_deps = mapping.get("mapping_dependencies")
    if not isinstance(stored_deps, dict):
        raise ValueError(
            "Reference mapping is missing required mapping_dependencies "
            "metadata; legacy/unverifiable mapping rejected")
    if stored_deps.get("schema_version") != \
            CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION:
        raise ValueError(
            "Reference mapping mapping_dependencies schema_version is not "
            f"current: {stored_deps.get('schema_version')!r}, expected "
            f"{CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION}")
    if cache_dir is not None or dependencies is not None:
        current = dependencies if dependencies is not None else \
            compute_mapping_dependencies_for_cache(cache_dir)
        validate_mapping_dependencies(mapping, current)
    return True


def resolve_references_from_checked_mapping(mapping, references,
                                            cache_dir=None, dependencies=None):
    """Resolve per-sample reference records from a validated checked mapping.

    Returns ``(references_by_sample, report)``.  No broadcasting is done;
    samples not mapped to a valid, non-overlapping, subject/wear-matched
    reference receive ``None`` (making downstream treatment mark them
    ``missing_reference``) with an explicit reason.
    """
    validate_checked_reference_mapping(
        mapping, references=references,
        n_samples=len(mapping.get("mapping", [])),
        cache_dir=cache_dir, dependencies=dependencies)
    refs = list(references or [])
    entries = mapping.get("mapping", [])
    by_sample, statuses = [], []
    for i, e in enumerate(entries):
        ref = None
        status = e.get("status", "missing_reference")
        reason = e.get("reason")
        if e.get("mapped") is True:
            ri = e.get("reference_index")
            cand = None
            if isinstance(ri, int) and 0 <= ri < len(refs):
                cand = refs[ri]
                if _reference_unit_id(cand, ri) != e.get("reference_id"):
                    cand = None
            if cand is None:
                rid = e.get("reference_id")
                matches = [r for j, r in enumerate(refs)
                           if _reference_unit_id(r, j) == rid]
                if len(matches) == 1:
                    cand = matches[0]
            sample_subject = _clean_id_token(e.get("subject"))
            sample_wear = _clean_id_token(e.get("wear_condition"))
            wear_source = e.get("wear_condition_source", "sample_meta")
            if cand is None:
                status = "missing_reference"
                reason = "mapping_reference_id_not_found"
            elif not bool(cand.get("valid", False)):
                status = "missing_reference"
                reason = cand.get("reason") or "reference_invalid_or_missing"
            else:
                v = validate_reference_sample_binding(
                    cand, sample_subject, sample_wear,
                    wear_condition_source=wear_source)
                if not v["ok"]:
                    status = "missing_reference"
                    reason = ("reference_sample_binding_mismatch:" +
                              ";".join(v["reasons"]))
                elif e.get("overlaps_reference_fragment") is True:
                    status = "overlap_excluded"
                    reason = (reason or
                              "reference_overlaps_dynamic_window")
                elif e.get("overlap_verified") is not True:
                    status = "non_overlap_unverifiable"
                    reason = reason or "non_overlap_unverifiable"
                else:
                    ref = cand
                    status = "mapped"
                    reason = None
        by_sample.append(ref)
        statuses.append({
            "sample_index": i,
            "subject": e.get("subject"),
            "wear_condition": e.get("wear_condition"),
            "reference_id": e.get("reference_id") if ref is not None else None,
            "status": status,
            "mapped": ref is not None,
            "reason": reason,
        })
    report = {
        "mapping_version": mapping.get("mapping_version"),
        "mapping_status": mapping.get("status"),
        "checked_non_overlap": bool(mapping.get("checked_non_overlap")),
        "n_samples": len(entries),
        "n_mapped": int(sum(1 for r in by_sample if r is not None)),
        "n_missing_reference": int(sum(
            1 for s in statuses if s["status"] == "missing_reference")),
        "n_overlap_excluded": int(sum(
            1 for s in statuses if s["status"] == "overlap_excluded")),
        "n_unverifiable": int(sum(
            1 for s in statuses if
             s["status"] == "non_overlap_unverifiable")),
        "statuses": statuses,
    }
    return by_sample, report


def load_checked_reference_mapping(cache_dir, references=None,
                                   mapping_path=None, n_samples=None):
    """Load and validate the checked non-overlap mapping for a cache."""
    if mapping_path is None:
        man_path = os.path.join(cache_dir, "manifest.json")
        mapping_file = None
        if os.path.exists(man_path):
            with open(man_path, encoding="utf-8") as f:
                man = json.load(f)
            mapping_file = ((man.get("static_references") or {})
                            .get("mapping_file"))
        if mapping_file:
            cand = mapping_file if os.path.isabs(mapping_file) else \
                os.path.join(cache_dir, mapping_file)
            if os.path.exists(cand):
                mapping_path = cand
        if mapping_path is None:
            cand = os.path.join(cache_dir, "static_reference_mapping.json")
            if os.path.exists(cand):
                mapping_path = cand
        if mapping_path is None:
            raise FileNotFoundError(
                "Checked reference non-overlap mapping is required but not "
                f"found in cache {cache_dir}; run "
                "attach_references_to_component_cache/extract --attach_cache_dir "
                "to generate static_reference_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(
            f"Checked reference mapping file not found: {mapping_path}")
    with open(mapping_path, encoding="utf-8") as f:
        mapping = json.load(f)
    if n_samples is None:
        try:
            man_path = os.path.join(cache_dir, "manifest.json")
            if os.path.exists(man_path):
                with open(man_path, encoding="utf-8") as f:
                    n_samples = json.load(f).get("n_windows")
        except Exception:
            n_samples = None
    validate_checked_reference_mapping(
        mapping, references=references, n_samples=n_samples,
        cache_dir=cache_dir)
    return mapping, os.path.abspath(mapping_path)


def resolve_references_for_cache(cache_or_dir, references, mapping_path=None):
    """Strict entry-point resolver: checked mapping -> per-sample references."""
    cache_dir = getattr(cache_or_dir, "cache_dir", cache_or_dir)
    references = list(references or [])
    mapping, path = load_checked_reference_mapping(
        cache_dir, references=references, mapping_path=mapping_path)
    refs_by_sample, report = resolve_references_from_checked_mapping(
        mapping, references, cache_dir=cache_dir)
    report["mapping_path"] = path
    report["mapping_valid"] = True
    report["error"] = None
    report["references_signature"] = mapping.get("references_signature")
    return refs_by_sample, report


def prepare_entry_reference_bindings(cache_or_dir, references,
                                     mapping_path=None):
    """Shared first/second-group entry resolver with explicit failure report.

    Strictly requires the checked non-overlap mapping.  When it is missing or
    invalid, every sample is explicitly marked ``missing_reference`` with the
    mapping validation error as reason (no ad-hoc mapping rebuild from the
    bundle, no single-reference broadcast, no zero fill).
    """
    cache_dir = getattr(cache_or_dir, "cache_dir", cache_or_dir)
    references = list(references or [])
    try:
        return resolve_references_for_cache(
            cache_or_dir, references, mapping_path=mapping_path)
    except Exception as exc:
        man_path = os.path.join(cache_dir, "manifest.json")
        n = 0
        if os.path.exists(man_path):
            try:
                with open(man_path, encoding="utf-8") as f:
                    man = json.load(f)
                n = int(man.get("n_windows") or 0)
            except Exception:
                n = 0
        if not n:
            meta_path = os.path.join(cache_dir, "meta.npz")
            if os.path.exists(meta_path):
                try:
                    z = np.load(meta_path, allow_pickle=True)
                    n = int(len(z["y"])) if "y" in z.files else 0
                except Exception:
                    pass
        reason = f"checked_reference_mapping unusable: {exc}"
        statuses = [{
            "sample_index": i, "reference_id": None, "status":
            "missing_reference", "mapped": False, "reason": reason,
        } for i in range(n)]
        report = {
            "mapping_version": None,
            "mapping_status": CHECKED_REFERENCE_MAPPING_STATUS_INVALID,
            "checked_non_overlap": False,
            "mapping_valid": False,
            "error": reason,
            "mapping_path": mapping_path,
            "n_samples": n,
            "n_mapped": 0,
            "n_missing_reference": n,
            "n_overlap_excluded": 0,
            "n_unverifiable": 0,
            "statuses": statuses,
            "note": "entry refuses unchecked/ad-hoc bundle remapping; all "
                    "samples marked missing_reference with explicit reason",
        }
        return [None] * n, report


def assign_reference_ids(reference, reference_id=None):
    rec = dict(reference)
    rec["reference_id"] = reference_id or rec.get("reference_id") or (
        rec.get("recording_id") or "reference")
    return rec


def reference_setting_metadata(reference, test_subject=None,
                               test_env_name=None, source_subjects=None):
    """Classify reference availability protocol for one fold/test subject.

    Source-domain LOSO uses no target-subject reference.  If an independent
    target-subject static fragment is supplied it is recorded as
    ``cross_subject_with_static_reference``: usable only as the prescribed
    input treatment parameter for that target, never for training, encoder
    fitting, readout selection or preprocessing statistics.
    """
    ref_subject = None
    if reference:
        ref_subject = reference.get("subject")
        if ref_subject is None:
            cond = reference.get("condition") or {}
            ref_subject = cond.get("subject")
    is_target = (ref_subject is not None and test_subject is not None and
                 str(ref_subject) == str(test_subject))
    if is_target:
        setting = SETTING_WITH_TARGET_REFERENCE
        note = ("independent target-subject static fragment used only as an "
                "explicit input treatment parameter; separate from direct "
                "LOSO and never leaked into training/encoder/selection")
    else:
        setting = SETTING_DIRECT_LOSO
        note = ("no target-subject static reference supplied; source-domain "
                "only, missing target reference is marked unavailable, never "
                "substituted from another subject")
    return {
        "setting": setting,
        "reference_subject": ref_subject,
        "test_subject": test_subject,
        "test_env_name": test_env_name,
        "is_target_subject_reference": bool(is_target),
        "usable_as_input_parameter": bool(reference is not None and
                                          reference.get("valid", False)),
        "may_enter_training": False,
        "may_enter_encoder": False,
        "may_enter_selection": False,
        "requires_separate_reporting": bool(is_target),
        "note": note,
    }


def validate_no_target_reference_leak(reference, train_subjects=None,
                                      fold=None, split_spec=None,
                                      purpose="training"):
    """Reject using a target-test subject reference for training/selection.

    ``purpose`` in ``{"training", "encoder", "selection"}``.  For ``"input"``
    the target reference is allowed but remains separately reported.
    """
    if reference is None:
        return True
    ref_subject = reference.get("subject")
    if ref_subject is None:
        ref_subject = (reference.get("condition") or {}).get("subject")
    if fold is not None and split_spec is not None:
        test_env = int(fold.get("test_env", -1))
        if 0 <= test_env < len(split_spec.get("envs", [])):
            # env_name for subject datasets is e.g. S5
            env_name = split_spec["envs"][test_env].get("env_name")
            if ref_subject is not None and env_name is not None and \
                    str(ref_subject) == str(env_name) and purpose in (
                        "training", "encoder", "selection"):
                raise ValueError(
                    f"Target-subject reference {ref_subject!r} must not be "
                    f"used for {purpose}; only explicit input treatment "
                    "parameter for the target under "
                    f"{SETTING_WITH_TARGET_REFERENCE}")
    if train_subjects is not None and ref_subject is not None and purpose in (
            "training", "encoder", "selection"):
        if str(ref_subject) not in set(str(s) for s in train_subjects):
            raise ValueError(
                f"Reference subject {ref_subject!r} is not in source training "
                f"subjects for purpose={purpose}")
    return True


# ---------------------------------------------------------------------------
# Saving / loading reference bundles
# ---------------------------------------------------------------------------
def serialize_reference_record(record):
    """Split a reference record into JSON metadata and numpy arrays."""
    arrays = {}
    meta = {}
    array_keys = {
        "B", "V_B", "F_over_s", "s_l", "s_l_valid", "q_B", "q_B_valid",
        "c_B", "c_B_valid", "K_B", "K_B_valid",
    }
    for k, v in record.items():
        if k in array_keys and v is not None:
            arrays[k] = np.asarray(v)
        else:
            meta[k] = v
    return meta, arrays


def save_reference_bundle(path_prefix, records, schema_extra=None):
    """Save references as ``<prefix>.json`` + ``<prefix>.npz``."""
    os.makedirs(os.path.dirname(os.path.abspath(path_prefix)) or ".",
                exist_ok=True)
    json_path = path_prefix + ".json"
    npz_path = path_prefix + ".npz"
    json_records = []
    npz_payload = {}
    for i, rec in enumerate(records):
        meta, arrays = serialize_reference_record(rec)
        meta = dict(meta)
        meta["index"] = i
        json_records.append(meta)
        for k, a in arrays.items():
            npz_payload[f"ref{i}__{k}"] = a
    np.savez_compressed(npz_path, **npz_payload)
    payload = {
        "version": 1,
        "json_file": os.path.basename(json_path),
        "npz_file": os.path.basename(npz_path),
        "n_references": len(records),
        "references": json_records,
        "schema": {
            "objects": ["B[2,H,W]", "s", "F_over_s", "q_B[2,H,W]",
                        "c_B[2,2]", "K_B[2,2,2]", "V_B", "s_l"],
            "reference_fragment": "recording_id + frame/time indices + "
                                  "check range + explicit selection params",
            "source": "source meta + condition/subject/wear condition",
            "validity": "V_B and reference-level valid/status",
            "recovery": "F=s(F/s); X_k=b_k+R_k; F=F_H+F_negH",
            "independent_static_units":
                "one reference fragment per subject/wear condition; copies to "
                "dynamic windows are mappings, not independent static "
                "observations",
        },
        "extra": schema_extra or {},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2,
                  default=_json_default)
    return json_path, npz_path


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def load_reference_bundle(path_prefix):
    """Load a reference bundle saved by :func:`save_reference_bundle`."""
    if path_prefix.endswith(".json"):
        json_path = path_prefix
        npz_path = path_prefix[:-5] + ".npz"
    elif path_prefix.endswith(".npz"):
        npz_path = path_prefix
        json_path = path_prefix[:-4] + ".json"
    else:
        json_path = path_prefix + ".json"
        npz_path = path_prefix + ".npz"
    with open(json_path, encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(npz_path, allow_pickle=True)
    refs = []
    for i, rm in enumerate(meta.get("references", [])):
        rec = dict(rm)
        prefix = f"ref{i}__"
        for k in z.files:
            if k.startswith(prefix):
                rec[k[len(prefix):]] = z[k]
        refs.append(rec)
    return refs, meta


# ---------------------------------------------------------------------------
# Source-data candidate loaders (for diagnostics / extraction)
# ---------------------------------------------------------------------------
def _read_ips_csv(path):
    with open(path, "r", newline="") as fh:
        first = fh.readline()
        ncols = first.count(",") + 1
        arr = np.loadtxt(path, delimiter=",", skiprows=1,
                         usecols=range(1, ncols), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    frames = np.ascontiguousarray(arr.T, dtype=np.float32)
    if frames.shape[1] != 682:
        raise ValueError(f"{path}: expected 682 channels, got {frames.shape}")
    # MATLAB reshape [11,31,2]: linear idx i + 11*j + 341*k
    frames = frames.reshape(len(frames), 2, 31, 11).transpose(0, 1, 3, 2)
    return np.ascontiguousarray(frames, dtype=np.float32)


def iter_selfcollected_candidate_recordings(
        project_root=None, config=None, max_subjects=None,
        max_recordings=None, candidate_actions=None, subject_filter=None,
        start_index=0):
    """Yield self-collected standing-like recordings as field time series.

    Each item is a dict with F[T,2,4,12] (ADC, proxy area 1), V[T,2,4,12],
    hz, time_s, recording_id, subject, condition, source.  Whole recordings
    are yielded as candidate recordings; quasi-static *subsegments* are then
    selected by the explicit scanner (action 01 is never assumed static as a
    whole recording).
    """
    project_root = project_root or DEFAULT_PROJECT_ROOT
    cfg = config or load_reference_config()
    src = (cfg.get("sources") or {}).get("TactileSelfAction", {})
    manifest_csv = src.get(
        "manifest",
        "experiments/subject_specificity_pilot/session_manifest.csv")
    if not os.path.isabs(manifest_csv):
        manifest_csv = os.path.join(project_root, manifest_csv)
    actions = candidate_actions if candidate_actions is not None else \
        src.get("candidate_actions", ["1"])
    actions = set(str(a) for a in actions) if actions is not None else None
    hz = float(src.get("hz", 30.0))
    rows = list(csv.DictReader(open(manifest_csv, encoding="utf-8")))
    rows.sort(key=lambda r: (int(r["subject"]), int(r["action"]),
                             int(r["rep"]), r["code"]))
    yielded = 0
    emitted = 0
    for row in rows:
        if actions is not None and str(row["action"]) not in actions:
            continue
        if subject_filter is not None and str(row["subject"]) not in set(
                map(str, subject_filter)):
            continue
        if max_subjects is not None and int(row["subject"]) > int(max_subjects):
            continue
        p = row["path"]
        if not os.path.isabs(p):
            cand = os.path.join(project_root, "data", "selfcollected",
                                "tactile_canonical_v31",
                                p.split("tactile_canonical_v31/")[-1])
            if not os.path.isdir(cand):
                cand = os.path.join(project_root, "data", p)
            p = cand
        left_f = os.path.join(p, "left.npz")
        right_f = os.path.join(p, "right.npz")
        if not (os.path.exists(left_f) and os.path.exists(right_f)):
            continue
        feet = []
        t_ranges = []
        ok = True
        for side in ("left", "right"):
            f = os.path.join(p, side + ".npz")
            try:
                with np.load(f, allow_pickle=True) as z:
                    x = np.asarray(z["processed48"], np.float64)
                    t = np.asarray(z["wall_time_day_s"], np.float64)
                    rq = np.asarray(z["row_quality_flags"])
                    cv = np.asarray(z["cell_valid"], bool)
            except Exception:
                ok = False
                break
            valid_rows = np.isfinite(t) & (rq == 0)
            if int(valid_rows.sum()) <= 2:
                ok = False
                break
            cv_v = cv[valid_rows]
            xv = np.where(cv_v, x[valid_rows], np.nan)
            tv = t[valid_rows]
            feet.append((tv, xv, cv_v))
            t_ranges.append((float(tv.min()), float(tv.max())))
        if not ok:
            continue
        lo = max(r[0] for r in t_ranges)
        hi = min(r[1] for r in t_ranges)
        if hi - lo < 1.0 / hz:
            continue
        t_grid = np.arange(lo, hi + 1e-9, 1.0 / hz)
        if len(t_grid) < 2:
            continue
        Fs, Vs = [], []
        for side_i, (tv, xv, cv_v) in enumerate(feet):
            flat = np.empty((len(t_grid), xv.shape[1]), np.float32)
            vflat = np.zeros((len(t_grid), xv.shape[1]), dtype=bool)
            for c in range(xv.shape[1]):
                col = xv[:, c]
                good = np.isfinite(col)
                if good.sum() == 0:
                    flat[:, c] = 0.0
                    continue
                flat[:, c] = np.interp(t_grid, tv[good], col[good])
            idx = np.searchsorted(tv, t_grid).clip(0, len(tv) - 1)
            vflat = np.asarray(cv_v[idx], dtype=bool) & np.isfinite(flat)
            flat = np.where(vflat, flat, 0.0)
            Fs.append(flat.reshape(len(t_grid), 4, 12))
            Vs.append(vflat.reshape(len(t_grid), 4, 12))
        F = np.stack(Fs, axis=1).astype(np.float32)  # T,2,4,12
        V = np.stack(Vs, axis=1).astype(bool)
        rec_id = f"S{row['subject']}:{row['date']}:{row['code']}"
        if yielded < int(start_index or 0):
            yielded += 1
            continue
        yielded += 1
        emitted += 1
        yield {
            "recording_id": rec_id,
            "subject": f"S{row['subject']}",
            "wear_condition": str(row["date"]),
            "condition": {"subject": f"S{row['subject']}",
                          "date": str(row["date"]),
                          "action": str(row["action"]),
                          "rep": str(row["rep"]),
                          "code": str(row["code"])},
            "hz": hz,
            "F": F, "V": V,
            "source": {
                "dataset": "TactileSelfAction",
                "source_type": "selfcollected_canonical_v31",
                "path": p,
                "action": str(row["action"]),
                "field_unit": "ADC_amplitude",
                "area_conversion": "uniform cell-area proxy 1.0; ADC uncalibrated",
                "whole_recording_is_not_assumed_static": True,
            },
            "timing_note": "common grid over left/right overlap at configured hz",
        }
        if max_recordings is not None and emitted >= int(max_recordings):
            break


def iter_moveport_still_recordings(
        project_root=None, config=None, max_subjects=None,
        max_trials_per_subject=None, subject_filter=None,
        start_index=0, max_recordings=None):
    """Yield MovePort ``still`` recordings (full 2x11x31 grid, psi proxy)."""
    project_root = project_root or DEFAULT_PROJECT_ROOT
    cfg = config or load_reference_config()
    src = (cfg.get("sources") or {}).get("TactileMovePortAction", {})
    root = src.get("root", "data/moveport/extracted")
    if not os.path.isabs(root):
        root = os.path.join(project_root, root)
    hz = float(src.get("hz", 60.0))
    conds = src.get("candidate_conditions", ["still"])
    yielded = 0
    emitted = 0
    subjects = range(1, 26)
    if subject_filter is not None:
        subjects = [int(str(s).lstrip("S")) for s in subject_filter]
    for s in subjects:
        if max_subjects is not None and s > int(max_subjects):
            break
        sdir = os.path.join(root, str(s))
        if not os.path.isdir(sdir):
            continue
        n_for_subj = 0
        for cond in conds:
            cdir = os.path.join(sdir, str(cond))
            if not os.path.isdir(cdir):
                continue
            files = sorted(glob.glob(os.path.join(cdir, "ips_*.csv")))
            for p in files:
                if max_trials_per_subject is not None and \
                        n_for_subj >= int(max_trials_per_subject):
                    break
                F = _read_ips_csv(p)
                V = np.ones_like(F, dtype=bool)
                n_for_subj += 1
                rec_id = f"S{s}:{cond}:{os.path.basename(p)}"
                if yielded < int(start_index or 0):
                    yielded += 1
                    continue
                yielded += 1
                emitted += 1
                yield {
                    "recording_id": rec_id,
                    "subject": f"S{s}",
                    "wear_condition": None,
                    "condition": {"subject": f"S{s}",
                                  "condition": str(cond),
                                  "file": os.path.basename(p)},
                    "hz": hz,
                    "F": F, "V": V,
                    "source": {
                        "dataset": "TactileMovePortAction",
                        "source_type": "moveport_extracted_still_ips",
                        "path": p,
                        "condition": str(cond),
                        "field_unit": "psi",
                        "area_conversion": "uniform cell-area proxy 1.0 "
                                           "(pressure-cell proxy; 682 cells retained)",
                        "orientation_note": "toe/heel orientation not "
                                            "documented; column layout fixed",
                    },
                }
                if max_recordings is not None and emitted >= int(
                        max_recordings):
                    return


def _underpressure_cell_area(project_root, subject, sequence_info=None):
    layout = os.path.join(project_root, "config", "underpressure",
                          "layout_arrays.npz")
    z = np.load(layout)
    # infer insole size from processed row / npz metadata if present
    size = None
    if sequence_info is not None:
        size = sequence_info.get("insole_size")
    if size is None:
        size = 6
    key = f"cell_area_cm2_size{int(size)}"
    if key not in z.files:
        return None
    return np.asarray(z[key], dtype=np.float32)  # [2,1,16]


def iter_underpressure_candidate_recordings(
        project_root=None, config=None, max_subjects=None,
        max_recordings=None, candidate_sequences=None, subject_filter=None,
        start_index=0, sequence_info_map=None):
    """Yield UnderPressure processed_v1 candidate sequences as fields.

    The mixed sequence ``IdleCrouchingSittingKneeing`` is yielded as a whole
    candidate recording; quasi-static standing subfragments must be selected
    by the explicit scanner, never treating the whole sequence as standing.
    """
    project_root = project_root or DEFAULT_PROJECT_ROOT
    cfg = config or load_reference_config()
    src = (cfg.get("sources") or {}).get("TactileUnderPressureAction", {})
    up_root = src.get("root", "data/underpressure/processed_v1")
    if not os.path.isabs(up_root):
        up_root = os.path.join(project_root, up_root)
    seqs = candidate_sequences if candidate_sequences is not None else \
        src.get("candidate_sequences",
                ["IdleCrouchingSittingKneeing"])
    seqs = set(str(s) for s in seqs) if seqs is not None else None
    index_csv = os.path.join(up_root, "index.csv")
    rows = list(csv.DictReader(open(index_csv, encoding="utf-8")))
    rows.sort(key=lambda r: (str(r["subject"]), str(r["sequence"])))
    yielded = 0
    emitted = 0
    for row in rows:
        if seqs is not None and str(row["sequence"]) not in seqs:
            continue
        if not str(row.get("status", "")).lower().startswith("ok"):
            continue
        subj = str(row["subject"])
        if subject_filter is not None and subj not in set(map(str,
                                                             subject_filter)):
            continue
        if max_subjects is not None:
            try:
                if int(subj.lstrip("S")) > int(max_subjects):
                    continue
            except ValueError:
                pass
        p = row.get("npz_path") or ""
        if not os.path.exists(p):
            cand = os.path.join(up_root, subj,
                                str(row["sequence"]) + ".npz")
            if os.path.exists(cand):
                p = cand
        if not os.path.exists(p):
            continue
        try:
            with np.load(p, allow_pickle=True) as z:
                pressure = np.asarray(z["pressure"], dtype=np.float32)
                hz = float(np.asarray(z["framerate"]).item()) \
                    if "framerate" in z.files else 100.0
                cell_areas = np.asarray(z["cell_areas"], dtype=np.float32) \
                    if "cell_areas" in z.files else None
                insole_size = int(np.asarray(z["insole_size"]).item()) \
                    if "insole_size" in z.files else None
                if cell_areas is not None and cell_areas.size == 16:
                    area = np.broadcast_to(cell_areas.reshape(1, 1, 16),
                                           (2, 1, 16)).astype(np.float32)
                else:
                    area = _underpressure_cell_area(
                        project_root, subj,
                        {"insole_size": insole_size})
                if area is None:
                    area = np.ones((2, 1, 16), dtype=np.float32)
        except Exception:
            continue
        if pressure.ndim != 3 or pressure.shape[1:] != (2, 16):
            continue
        area2 = np.asarray(area, dtype=np.float32).reshape(2, 16)
        F = (pressure * area2[None, :, :]).astype(
            np.float32)[:, :, None, :]  # [T,2,1,16]
        V = np.isfinite(F)
        F = np.where(V, F, 0.0).astype(np.float32)
        rec_id = f"{subj}:{row['sequence']}"
        if yielded < int(start_index or 0):
            yielded += 1
            continue
        yielded += 1
        emitted += 1
        yield {
            "recording_id": rec_id,
            "subject": subj,
            "wear_condition": None,
            "condition": {"subject": subj,
                          "sequence": str(row["sequence"])},
            "hz": hz,
            "F": F, "V": V,
            "source": {
                "dataset": "TactileUnderPressureAction",
                "source_type": "underpressure_processed_v1_sequence",
                "path": p,
                "sequence": str(row["sequence"]),
                "field_unit": "N",
                "area_conversion": "pressure [N/cm^2] * per-cell area [cm^2] "
                                   "from processed npz / layout size table",
                "mixed_activity_sequence_not_assumed_standing":
                    str(row["sequence"]) == "IdleCrouchingSittingKneeing",
            },
        }
        if max_recordings is not None and emitted >= int(max_recordings):
            return


def iter_candidate_recordings(dataset, project_root=None, config=None,
                              **kwargs):
    if dataset == "TactileSelfAction":
        return iter_selfcollected_candidate_recordings(
            project_root=project_root, config=config, **kwargs)
    if dataset == "TactileMovePortAction":
        return iter_moveport_still_recordings(
            project_root=project_root, config=config, **kwargs)
    if dataset == "TactileUnderPressureAction":
        return iter_underpressure_candidate_recordings(
            project_root=project_root, config=config, **kwargs)
    raise ValueError(f"Unknown dataset {dataset}")


def _summarize_metrics(metrics):
    keep = (
        "s", "valid_fraction", "max_abs_d1", "max_abs_d2",
        "max_abs_d1_rel_s", "max_abs_d2_rel_s",
        "rms_d1_rel_s", "rms_d2_rel_s",
        "total_max_abs_d1_rel_s", "total_max_abs_d2_rel_s",
        "n_valid_d1", "n_valid_d2",
    )
    return {k: metrics.get(k) for k in keep if k in metrics}


def diagnose_reference_sources(dataset, project_root=None, config=None,
                                params=None, require_thresholds=False,
                                max_recordings=1, **loader_kwargs):
    """Produce source-data candidate/stability report for one dataset.

    With ``params`` lacking thresholds, reports per-recording candidate
    statistics and ``status='diagnostic_only'``; no reference is selected and
    no numerical threshold is invented.  With explicit thresholds and
    ``require_thresholds=True``, returns selected/missing records.
    """
    cfg = config or load_reference_config()
    records = []
    sensor_for_records = loader_kwargs.pop("sensor", None)
    for rec in iter_candidate_recordings(
            dataset, project_root=project_root, config=cfg,
            max_recordings=max_recordings, **loader_kwargs):
        source_meta = dict(rec.get("source") or {})
        if params is None:
            # Diagnostic without explicit candidate duration cannot scan;
            # report recording-level summary only.
            F, V = rec["F"], rec["V"]
            metrics = stability_metrics(F, V, hz=rec["hz"])
            item = {
                "recording_id": rec["recording_id"],
                "subject": rec["subject"],
                "wear_condition": rec.get("wear_condition"),
                "condition": rec["condition"],
                "source": source_meta,
                "hz": rec["hz"],
                "n_frames": int(F.shape[0]),
                "frame_shape": list(F.shape[1:]),
                "status": "diagnostic_only",
                "reason": "explicit candidate_duration_sec/check range/"
                          "thresholds not configured; recording-level stats only",
                "recording_metrics": _summarize_metrics(metrics),
                "n_candidates": 0,
                "candidate_summary": [],
            }
        else:
            item = reference_from_recording(
                rec["F"], rec["V"], rec["hz"], params,
                source_meta=source_meta, sensor=sensor_for_records,
                condition=rec["condition"], require_thresholds=require_thresholds,
                recording_id=rec["recording_id"], subject=rec["subject"],
                wear_condition=rec.get("wear_condition"))
            item["n_frames"] = int(rec["F"].shape[0])
            item["frame_shape"] = list(rec["F"].shape[1:])
            if item.get("metrics"):
                item["selected_metrics"] = _summarize_metrics(item["metrics"])
            item["candidate_summary"] = [
                {**{k: v for k, v in c.items()
                    if k not in ("B", "V_B", "metrics")},
                 "metrics": _summarize_metrics(c.get("metrics", {}))}
                for c in (item.get("candidate_summary") or [])]
            if "recording_metrics" not in item:
                item["recording_metrics"] = _summarize_metrics(
                    stability_metrics(rec["F"], rec["V"], hz=rec["hz"]))
        records.append(item)
    return {
        "dataset": dataset,
        "mode": ("extract_with_explicit_thresholds"
                 if params is not None and require_thresholds
                 else "diagnostic_only_no_thresholds"),
        "thresholds_confirmed": bool(params is not None and
                                     require_thresholds),
        "selection_params": params,
        "n_recordings_checked": len(records),
        "records": records,
        "confirmation_required": [
            "candidate_duration_sec",
            "pre_check_sec",
            "post_check_sec",
            "step_sec",
            "selection_rule",
            "stability_stats and per-statistic thresholds",
            "min_valid_fraction / require_all_cells_valid",
            "dataset-specific candidate source definitions",
        ] if not (params is not None and require_thresholds) else [],
    }


# ---------------------------------------------------------------------------
# Attachment to component caches: saving reference objects and sample mapping
# ---------------------------------------------------------------------------
def _load_source_meta_and_config(cache_dir):
    manifest_path = os.path.join(cache_dir, "manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    src_dir = (man.get("source_cache") or {}).get("dir")
    src_meta = None
    src_man = None
    if src_dir and os.path.isdir(src_dir):
        mp = os.path.join(src_dir, "meta.npz")
        if os.path.exists(mp):
            z = np.load(mp, allow_pickle=True)
            src_meta = {k: z[k] for k in z.files}
        mj = os.path.join(src_dir, "manifest.json")
        if os.path.exists(mj):
            with open(mj, encoding="utf-8") as f:
                src_man = json.load(f)
    return man, src_meta, src_man


def _window_frame_intervals(man, meta, src_meta, src_man):
    """Reconstruct dynamic window frame intervals from source window order.

    Source cache windows are generated sequentially per recording with fixed
    stride; occurrence rank within a contiguous session block gives the
    window start frame = rank * stride_frames.  Returns list of dict with
    recording_id/session, frame_start/end, or None if unavailable.
    """
    n = len(meta["y"]) if "y" in meta else len(meta.get("session", []))
    sessions = np.asarray(meta.get("session", []))
    if len(sessions) != n:
        return None
    cfg = (src_man or {}).get("config") or man.get("config") or {}
    T = int(cfg.get("T", (src_man or {}).get("input_shape", [0])[0]
                    if (src_man or {}).get("input_shape") else 0))
    stride = int(cfg.get("stride_frames", 0))
    hz = (man.get("config") or {}).get("hz", cfg.get("hz"))
    if T <= 0 or stride <= 0:
        return None
    if "src_index" not in meta or src_meta is None or "session" not in src_meta:
        return None
    src_index = np.asarray(meta["src_index"], dtype=np.int64)
    src_sessions = np.asarray(src_meta["session"])
    # contiguous block starts for source session rows
    block_start = {}
    prev = None
    for i, s in enumerate(src_sessions.tolist()):
        if s != prev:
            block_start[s] = i
            prev = s
    # components session meta still equals source session code/name
    out = []
    for i in range(n):
        row = int(src_index[i])
        if row < 0 or row >= len(src_sessions):
            out.append({"recording_id": str(sessions[i]),
                        "frame_start": None, "frame_end": None,
                        "window_frame_interval_available": False})
            continue
        sess = str(src_sessions[row])
        bs = block_start.get(sess, row)
        ordinal = row - bs
        start = ordinal * stride
        item = {"recording_id": sess,
                "frame_start": int(start), "frame_end": int(start + T),
                "window_frame_interval_available": True}
        if hz is not None:
            try:
                item["time_start_s"] = float(start / float(hz))
                item["time_end_s"] = float((start + T) / float(hz))
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        out.append(item)
    return out


def build_cache_mapping_samples(cache_dir):
    """Reconstruct normalized per-row cache samples for reference mapping.

    Returns ``(samples, component_manifest, source_meta, source_manifest)``.
    Shared by mapping generation and dependency validation so identity,
    order, recording keys and intervals are derived exactly the same way.
    """
    man, src_meta, src_man = _load_source_meta_and_config(cache_dir)
    meta_npz = np.load(os.path.join(cache_dir, "meta.npz"), allow_pickle=True)
    meta = {k: meta_npz[k] for k in meta_npz.files}
    n = int(len(meta.get("y", meta.get("session", []))))
    sessions = np.asarray(meta.get("session", ["", ] * n))
    domains = np.asarray(meta.get("domain", sessions))
    subjects = meta.get("subject")
    if subjects is None:
        subjects = domains
    subjects = np.asarray(subjects)
    wear_arr = None
    for wk in ("wear_condition", "wear", "date"):
        if wk in meta:
            wear_arr = np.asarray(meta[wk])
            break
    intervals = _window_frame_intervals(man, meta, src_meta, src_man)
    samples = []
    for i in range(n):
        item = {}
        if intervals is not None and i < len(intervals):
            item.update(intervals[i])
        else:
            item.update({"recording_id": str(sessions[i]),
                         "frame_start": None, "frame_end": None,
                         "window_frame_interval_available": False})
        item["sample_index"] = i
        item["session"] = str(sessions[i])
        item["subject"] = _clean_id_token(subjects[i]) \
            if i < len(subjects) else None
        wear = None
        if wear_arr is not None and i < len(wear_arr):
            wear = _clean_id_token(wear_arr[i])
        item["wear_condition"] = wear
        cond = {}
        if item["subject"] is not None:
            cond["subject"] = item["subject"]
        if wear is not None:
            cond["wear_condition"] = wear
        if cond:
            item["condition"] = cond
        samples.append(item)
    return samples, man, src_meta, src_man


def compute_mapping_dependencies_for_cache(cache_dir):
    """Compute current mapping dependency metadata from a component cache."""
    samples, man, _, src_man = build_cache_mapping_samples(cache_dir)
    return build_mapping_dependencies(
        samples, component_manifest=man, source_manifest=src_man)


def build_reference_mapping_to_cache(cache_dir, references):
    """Build checked strict reference->dynamic-sample mapping for a cache."""
    samples, man, _, src_man = build_cache_mapping_samples(cache_dir)
    payload = bind_references_to_samples(
        references, samples, dataset=man.get("dataset"),
        source_cache_dir=os.path.abspath(cache_dir))
    # Explicit dependency metadata (sample identity/order/recording/interval
    # plus component/source cache manifests) bound to this mapping.
    payload["mapping_dependencies_schema_version"] = \
        CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION
    payload["mapping_dependencies"] = build_mapping_dependencies(
        samples, component_manifest=man, source_manifest=src_man)
    # keep backwards-compatible dataset field and an explicit note
    payload["dataset"] = man.get("dataset")
    return payload


def attach_references_to_component_cache(cache_dir, references,
                                         reference_files=None,
                                         protocol_note=None,
                                         write_mapping=True):
    """Save independent static reference objects into a component cache.

    Writes ``static_references.json/.npz`` and updates manifest
    ``static_references`` + schema extension without touching existing
    component arrays or historical ``norm.*`` definitions.
    """
    os.makedirs(cache_dir, exist_ok=True)
    # enrich valid reference records with distribution/geometry objects from
    # the cache layout when they were not computed at extraction time
    sensor_for_refs = None
    try:
        sensor_for_refs = TC.ComponentCache(cache_dir).sensor
    except Exception:
        sensor_for_refs = None
    if sensor_for_refs is not None:
        enriched = []
        for r in references:
            rr = dict(r)
            if bool(rr.get("valid")) and rr.get("B") is not None:
                B = np.asarray(rr["B"], dtype=np.float64)
                if B.ndim == 3 and B.shape[0] == 2 and np.isfinite(B).all():
                    sv = float(B.sum())
                    if sv > 0 and rr.get("F_over_s") is None:
                        rr["F_over_s"] = (B / sv).astype(np.float32)
                    need_geom = (rr.get("q_B") is None or
                                 rr.get("c_B") is None or
                                 rr.get("K_B") is None)
                    if need_geom:
                        g = _reference_geometry(B, sensor_for_refs)
                        rr["q_B"] = g["q_B"]
                        rr["q_B_valid"] = g["q_B_valid"]
                        rr["s_l"] = g["per_foot_sum"]
                        rr["s_l_valid"] = g["per_foot_sum_valid"]
                        if rr.get("c_B") is None:
                            rr["c_B"] = g["c_B"]
                            rr["c_B_valid"] = g["c_B_valid"]
                        if rr.get("K_B") is None:
                            rr["K_B"] = g["K_B"]
                            rr["K_B_valid"] = g["K_B_valid"]
            enriched.append(rr)
        references = enriched
    prefix = os.path.join(cache_dir, "static_references")
    jp, npzp = save_reference_bundle(prefix, references, schema_extra={
        "protocol_note": protocol_note,
    })
    mapping = build_reference_mapping_to_cache(cache_dir, references) \
        if write_mapping else None
    if mapping is not None:
        with open(os.path.join(cache_dir, "static_reference_mapping.json"),
                  "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2,
                      default=_json_default)
    man_path = os.path.join(cache_dir, "manifest.json")
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)
    summaries = []
    for r in references:
        summaries.append({
            k: _json_default(r[k]) if isinstance(
                r.get(k), (np.integer, np.floating, np.bool_, np.ndarray))
            else r.get(k)
            for k in ("reference_id", "recording_id", "subject",
                      "wear_condition", "condition", "valid", "status",
                      "reason", "frame_start", "frame_end", "time_start_s",
                      "time_end_s", "s", "hz", "units")
            if k in r
        })
    man["static_references"] = {
        "status": "generated_references_present",
        "reference_file": os.path.basename(jp),
        "npz_file": os.path.basename(npzp),
        "mapping_file": ("static_reference_mapping.json"
                         if mapping is not None else None),
        "mapping_version": (None if mapping is None else
                            mapping.get("mapping_version")),
        "mapping_checked_non_overlap": (None if mapping is None else
                                        bool(mapping.get(
                                            "checked_non_overlap"))),
        "n_references": len(references),
        "n_valid_references": int(sum(1 for r in references
                                       if r.get("valid"))),
        "references": summaries,
        "mapping_summary": None if mapping is None else {
            k: mapping[k] for k in (
                "dataset", "n_samples", "n_mapped", "n_missing_reference",
                "n_overlap_excluded", "n_unverifiable",
                "mapping_version", "mapping_dependencies_schema_version",
                "status", "checked_non_overlap",
                "strict_binding_rule", "independent_static_units_note")
            if k in mapping},
        "mapping_dependencies_summary": None if mapping is None else {
            "schema_version": (mapping.get("mapping_dependencies") or {}).get(
                "schema_version"),
            "sample_identity_signature": (
                mapping.get("mapping_dependencies") or {}).get(
                    "sample_identity_signature"),
            "n_samples": (mapping.get("mapping_dependencies") or {}).get(
                "n_samples"),
        },
        "reference_segment_non_overlap": "checked non-overlap mapping: dynamic "
                                         "windows overlapping J or whose "
                                         "non-overlap cannot be verified are "
                                         "excluded from mapping (never "
                                         "assumed non-overlapping); strict "
                                         "(subject, wear_condition) binding; "
                                         "single references are never "
                                         "broadcast to other subjects",
        "objects": ["B", "s", "F_over_s", "q_B", "c_B", "K_B", "b_k",
                    "R_k=X_k-b_k", "F_H", "F_not_H", "L_H", "L_not_H"],
        "recovery_relations": ["F = s (F/s)", "X_k = b_k + R_k",
                               "F = F_H + F_not_H", "L = L_H + L_not_H"],
        "units": "reference field B and derived b_k use same unified field/"
                 "load units as component cache; s uses field unit; no "
                 "repeated area conversion",
        "validity": "V_B and per-reference valid/status; missing references "
                    "recorded as missing_reference, never zero-filled",
        "independent_static_objects": "each reference fragment saved once; "
                                      "mappings to multiple dynamic windows "
                                      "are not independent static samples",
        "protocol_note": protocol_note,
    }
    schema = man.setdefault("schema", {})
    schema["stage2_object_schema"] = {
        "stage1_reference_objects": {
            "objects": ["original", "baseline b_k", "residual R_k",
                        "scale_normalized F/s", "reference_s",
                        "region_H", "region_notH", "region summaries"],
            "note": "Stage-1 registers these shared objects; Stage-2 reuses "
                    "the same references/regions for before/after comparison",
        },
        "reference_objects": [
            "quasi-static fragment J (recording/time indices)",
            "static field B[2,H,W]", "shared positive scalar s=sum B",
            "F/s field", "per-foot distribution/geometry q_B,c_B,K_B",
            "static baseline b_k=phi_k(B_I;eta_k) only when defined",
            "residual R_k=X_k-b_k (can be negative)",
            "region field F_H=m_H F and complement F_not_H=(1-m_H)F",
            "region summaries L_H and L_not_H=L-L_H",
        ],
        "non_definition_policy": "binary/event/threshold-derived components "
                                 "do not derive static baselines; mark "
                                 "not_applicable/missing_reference, never "
                                 "zero-fill",
        "not_duplicated_as_independent_observations": True,
        "backward_compatible_with": "45 existing components and historical "
                                    "norm.* transforms (untouched)",
    }
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2, default=_json_default)
    return {
        "json_file": jp, "npz_file": npzp, "mapping": mapping,
        "manifest": man,
    }
