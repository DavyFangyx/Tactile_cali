"""Complete native-sequence data layer and fixed-T length adaptation.

Implements the first version of the complete-sequence HAR input protocol:

* native complete instance loaders for the three tactile datasets
  (self-collected dual-foot session, UnderPressure processed sequence,
  MovePort complete IPS trial);
* length adaptation ``scipy.signal.resample(X, num=T, axis=0)`` along the
  shared time axis (default ``T*=1024``; parameterizable 512/1024/2048);
* nearest-native-time mapping for binary contact / validity masks (never
  FFT);
* no temporal expansion for static fields and low-dimensional quantities;
* explicit preservation of true duration ``D_n = N_n * delta_t_n``, native
  timestamps and the target time mapping;
* new instance-level cache reader/writer with metadata manifests.

The old 0.5 s window caches and legacy split/mapping hashes are neither read
nor overwritten by this module.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import OrderedDict

import numpy as np
from scipy.signal import resample

from domainbed import tactile_sequence_specs as SPECS

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT_ROOT = os.path.abspath(os.path.join(MODULE_DIR, "..", ".."))
DEFAULT_SEQUENCE_DATA_ROOT = os.path.join(
    DEFAULT_PROJECT_ROOT, "data", "domainbed_tactile_full_sequence")

TASK_VERSION = SPECS.TASK_VERSION
PROTOCOL_VERSION = SPECS.PROTOCOL_VERSION
DEFAULT_TARGET_T = SPECS.DEFAULT_TARGET_T
SENSITIVITY_TS = tuple(SPECS.SENSITIVITY_TS)
RESAMPLE_METHOD = SPECS.RESAMPLE_METHOD

SEQUENCE_CACHE_SCHEMA = "tactile_full_sequence_cache/v2"
INSTANCE_MANIFEST_SCHEMA = "tactile_sequence_instance_manifest/v2"
OLD_WINDOW_CACHE_COMPATIBLE = False

SELF_GRID_HZ = 30.0
SELF_MIN_VALID_ROWS = 50
SELF_MAX_INTERP_GAP_SEC = 0.15
UP_REL_PATH = os.path.join("data", "underpressure", "processed_v1")
MP_REL_PATH = os.path.join("data", "moveport", "extracted")
SELF_REL_PATH = os.path.join("data", "selfcollected",
                             "tactile_canonical_v31")
SELF_MANIFEST_REL = os.path.join(
    "experiments", "subject_specificity_pilot", "session_manifest.csv")
SELF_LABEL_TABLE_REL = os.path.join(
    "experiments", "posture_benchmark", "labels",
    "selfcollected_actions.json")


class IncompleteValidityError(ValueError):
    """Raised when an incomplete native validity mask cannot be FFT-resampled.

    The protocol forbids filling invalid/missing entries with zeros and
    treating them as real observations in a global FFT resample.
    """


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _as_jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {str(k): _as_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_as_jsonable(v) for v in o]
    if isinstance(o, (np.str_,)):
        return str(o)
    return o


def _write_json(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_as_jsonable(obj), f, ensure_ascii=False, indent=2)


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _stable_json_hash(obj) -> str:
    return hashlib.sha256(
        json.dumps(_as_jsonable(obj), sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()


def _resolve_path(project_root: str, rel_or_abs: str) -> str:
    if os.path.isabs(str(rel_or_abs)):
        return str(rel_or_abs)
    return os.path.join(project_root, str(rel_or_abs))


def _resolve_dataset_root(dataset: str, project_root: str) -> str:
    if dataset == "TactileSelfAction":
        return os.path.join(project_root, SELF_REL_PATH)
    if dataset == "TactileUnderPressureAction":
        return os.path.join(project_root, UP_REL_PATH)
    if dataset == "TactileMovePortAction":
        return os.path.join(project_root, MP_REL_PATH)
    raise ValueError(f"Unknown dataset {dataset!r}")


def _subject_sort_key(subject: str):
    s = str(subject)
    digits = "".join(ch for ch in s if ch.isdigit())
    return (0, int(digits)) if digits else (1, s)


def _dataset_display_subject(subject) -> str:
    s = str(subject)
    if s.upper().startswith("S"):
        return "S" + s[1:]
    return "S" + s


# ---------------------------------------------------------------------------
# Record enumeration (fast; native arrays are loaded separately)
# ---------------------------------------------------------------------------
def _self_npz_summary(path: str):
    if not os.path.exists(path):
        return {"exists": False}
    with np.load(path, allow_pickle=True) as z:
        keys = set(z.files)
        t = np.asarray(z["wall_time_day_s"], dtype=np.float64)
        rq = np.asarray(z["row_quality_flags"])
        cv = np.asarray(z["cell_valid"], dtype=bool)
    if t.ndim != 1 or rq.shape != t.shape or cv.ndim != 2 or \
            cv.shape[0] != t.shape[0]:
        return {"exists": True, "bad_shapes": True,
                "t_shape": list(t.shape), "rq_shape": list(rq.shape),
                "cv_shape": list(cv.shape)}
    valid = np.isfinite(t) & (rq == 0)
    tv = t[valid]
    dt = np.diff(tv) if tv.size > 1 else np.asarray([], dtype=np.float64)
    dt_med = float(np.median(dt)) if dt.size else None
    return {
        "exists": True,
        "raw_n_rows": int(t.shape[0]),
        "valid_rows": int(valid.sum()),
        "raw_first_timestamp": float(tv[0]) if tv.size else None,
        "raw_last_timestamp": float(tv[-1]) if tv.size else None,
        "raw_median_dt_sec": dt_med,
        "raw_median_hz": (1.0 / dt_med) if dt_med else None,
        "row_quality_nonzero": int((rq != 0).sum()),
        "cell_invalid_on_valid_rows": int((~cv[valid]).sum())
        if valid.any() else 0,
        "frame_width": int(cv.shape[1]) if cv.ndim == 2 else None,
    }


def _self_record_base(row: dict, project_root: str):
    date = str(row["date"])
    subject = _dataset_display_subject(row["subject"])
    action = str(row["action"]).zfill(2)
    rep = str(row["rep"])
    code = str(row["code"])
    rel = str(row["path"])
    tail = rel.split("tactile_canonical_v31/")[-1]
    src_dir = os.path.join(project_root, SELF_REL_PATH, tail)
    instance_id = f"TactileSelfAction:{subject}:{date}:{code}"
    rec = {
        "dataset": "TactileSelfAction",
        "instance_id": instance_id,
        "subject": subject,
        "class_key": action,
        "class_name": SPECS.SELF_ACTIONS.get(action, action),
        "class_index": int(SPECS.SELF_ACTION_INDICES.get(action, -1)),
        "label": int(SPECS.SELF_ACTION_INDICES.get(action, -1)),
        "condition": {"subject": subject, "date": date,
                      "action": action, "rep": rep, "code": code},
        "action_code": action,
        "rep": rep,
        "date": date,
        "code": code,
        "source_path": os.path.join(src_dir, "left.npz"),
        "source_dir": src_dir,
        "source_files": [os.path.join(src_dir, "left.npz"),
                         os.path.join(src_dir, "right.npz")],
        "split_group": instance_id,
        "task_version": TASK_VERSION,
        "native_layout": [2, 4, 12],
        "raw_unit": "ADC_amplitude_counts",
        "field_unit": "ADC_amplitude",
        "boundary_source": "session_manifest.csv row -> complete dual-foot "
                           "session; common valid wall_time_day_s overlap; "
                           "existing 30 Hz regularization",
        "boundary_status": "pending_audit",
        "boundary_pending_reasons": [
            "action start/end and preparation/ending segments not "
            "video/annotation verified",
            "manifest action label vs actual session content not verified",
        ],
        "manifest_row": {k: str(v) for k, v in row.items()},
    }
    return rec


def _enumerate_self(project_root: str, include_excluded: bool = True,
                    labels_json_path: str | None = None):
    manifest_csv = os.path.join(project_root, SELF_MANIFEST_REL)
    if not os.path.exists(manifest_csv):
        raise FileNotFoundError(f"Missing selfcollected manifest {manifest_csv}")
    with open(manifest_csv, encoding="utf-8") as _f:
        rows = list(csv.DictReader(_f))
    rows.sort(key=lambda r: (int(r["subject"]), int(r["action"]),
                             int(r["rep"]), str(r["code"])))
    included, excluded = [], []
    for row in rows:
        rec = _self_record_base(row, project_root)
        left = _self_npz_summary(os.path.join(rec["source_dir"], "left.npz"))
        right = _self_npz_summary(os.path.join(rec["source_dir"], "right.npz"))
        rec["raw_time_stats"] = {"left": left, "right": right}
        rec["manifest_has_left_flag"] = str(row.get("has_left"))
        rec["manifest_has_right_flag"] = str(row.get("has_right"))
        reason = None
        detail = None
        if not left.get("exists") or not right.get("exists"):
            reason = "source_missing"
            detail = {"left_exists": bool(left.get("exists")),
                      "right_exists": bool(right.get("exists"))}
        elif left.get("bad_shapes") or right.get("bad_shapes"):
            reason = "malformed_npz_shapes"
            detail = {"left": left, "right": right}
        else:
            lv = int(left.get("valid_rows", 0))
            rv = int(right.get("valid_rows", 0))
            empty_sides = [s for s, n in (("left", lv), ("right", rv))
                           if n <= SELF_MIN_VALID_ROWS]
            if empty_sides:
                side_names = "+".join(empty_sides)
                reason = f"single_foot_or_insufficient_valid_rows:{side_names}"
                detail = {
                    "left_valid_rows": lv, "right_valid_rows": rv,
                    "left_raw_rows": left.get("raw_n_rows"),
                    "right_raw_rows": right.get("raw_n_rows"),
                    "rule": f"> {SELF_MIN_VALID_ROWS} valid rows per foot "
                            f"(isfinite time & row_quality_flags==0) required",
                }
            else:
                lo = max(left["raw_first_timestamp"],
                         right["raw_first_timestamp"])
                hi = min(left["raw_last_timestamp"],
                         right["raw_last_timestamp"])
                n_grid = int(np.floor((hi - lo) * SELF_GRID_HZ + 1e-9)) + 1
                if not np.isfinite(hi - lo) or hi <= lo or n_grid < 2:
                    reason = "insufficient_dual_foot_overlap"
                    detail = {"overlap_lo": lo, "overlap_hi": hi,
                              "n_grid": int(n_grid)}
                else:
                    rec["dual_foot_overlap_raw_sec"] = float(hi - lo)
                    rec["n_grid_preview"] = int(n_grid)
        if reason is None:
            rec["class_index"] = int(SPECS.SELF_ACTION_INDICES[
                rec["action_code"]])
            rec["label"] = rec["class_index"]
            included.append(rec)
        elif include_excluded:
            ex = dict(rec)
            ex["exclusion_reason"] = reason
            ex["exclusion_detail"] = detail
            excluded.append(ex)
    return included, excluded


def _resolve_up_npz_path(row: dict, project_root: str) -> str | None:
    raw = str(row.get("npz_path", "") or "")
    if raw and os.path.isabs(raw) and os.path.exists(raw):
        return raw
    if raw:
        cand = _resolve_path(project_root, raw)
        if os.path.exists(cand):
            return cand
    subj = str(row.get("subject", "")).strip()
    seq = str(row.get("sequence", "")).strip()
    cand = os.path.join(_resolve_path(project_root, UP_REL_PATH),
                        subj, seq + ".npz")
    return cand if os.path.exists(cand) else None


def _enumerate_underpressure(project_root: str,
                            include_excluded: bool = True):
    up_root = _resolve_path(project_root, UP_REL_PATH)
    index_csv = os.path.join(up_root, "index.csv")
    if not os.path.exists(index_csv):
        raise FileNotFoundError(f"Missing UnderPressure index {index_csv}")
    with open(index_csv, encoding="utf-8") as _f:
        rows = list(csv.DictReader(_f))
    rows.sort(key=lambda r: (_subject_sort_key(r["subject"]),
                             str(r["sequence"])))
    included, excluded = [], []
    for row in rows:
        subj = _dataset_display_subject(row["subject"])
        seq = str(row["sequence"]).strip()
        status = str(row.get("status", "")).strip()
        mapped = SPECS.up_class_for_sequence(seq)
        p = _resolve_up_npz_path(row, project_root)
        instance_id = f"TactileUnderPressureAction:{subj}:{seq}"
        insole_raw = row.get("insole_size")
        weight_raw = row.get("weight_kg")
        rec = {
            "dataset": "TactileUnderPressureAction",
            "instance_id": instance_id,
            "subject": subj,
            "subject_in_index": str(row["subject"]),
            "class_key": mapped[0] if mapped else None,
            "class_name": mapped[0] if mapped else None,
            "class_index": mapped[1] if mapped else -1,
            "label": mapped[1] if mapped else -1,
            "condition": {"subject": subj, "sequence": seq,
                          "status": status},
            "sequence": seq,
            "sequence_suffix_variant": bool(
                "-" in seq.rsplit("-", 1)[-1] and
                seq.rsplit("-", 1)[-1].isdigit()),
            "source_path": p,
            "source_files": [p] if p else [],
            "source_path_from_index": str(row.get("npz_path", "")),
            "split_group": instance_id,
            "task_version": TASK_VERSION,
            "native_layout": [2, 1, 16],
            "raw_unit": "N/cm^2",
            "field_unit": "N",
            "index_metadata": {
                "n_frames": int(float(row["n_frames"]))
                if row.get("n_frames") not in (None, "") else None,
                "duration_s": float(row["duration_s"])
                if row.get("duration_s") not in (None, "") else None,
                "framerate": float(row["framerate"])
                if row.get("framerate") not in (None, "") else None,
                "insole_size": int(float(insole_raw))
                if insole_raw not in (None, "") else None,
                "weight_kg": float(weight_raw)
                if weight_raw not in (None, "") else None,
                "mocap_start": int(float(row["mocap_start"]))
                if row.get("mocap_start") not in (None, "") else None,
                "mocap_stop": int(float(row["mocap_stop"]))
                if row.get("mocap_stop") not in (None, "") else None,
                "left_start": int(float(row["left_start"]))
                if row.get("left_start") not in (None, "") else None,
                "left_stop": int(float(row["left_stop"]))
                if row.get("left_stop") not in (None, "") else None,
                "right_start": int(float(row["right_start"]))
                if row.get("right_start") not in (None, "") else None,
                "right_stop": int(float(row["right_stop"]))
                if row.get("right_stop") not in (None, "") else None,
            },
            "boundary_source": "processed_v1 complete electro-mechanical "
                               "aligned sequence via official sync rules "
                               "(mocap ∩ insoles); no official per-action "
                               "instance segmentation",
            "boundary_status": "pending_audit",
            "boundary_pending_reasons": [
                "official/per-sequence action instance boundaries and "
                "start/end/transition segments unavailable/unverified",
                "sequence content vs project-derived class prefix and "
                "Hop->Jump merge pending confirmation",
            ],
        }
        reason = None
        detail = None
        if not status.lower().startswith("ok"):
            reason = f"status_not_ok:{status}"
        elif mapped is None:
            if seq in SPECS.UP_EXCLUDED_SEQUENCE_PREFIXES:
                reason = "not_in_project_derived_4_classes"
                detail = {"sequence": seq,
                          "note": SPECS.UP_EXCLUDED_SEQUENCE_PREFIXES[seq]}
            else:
                reason = "unmapped_sequence_name"
                detail = {"sequence": seq}
        elif p is None:
            reason = "source_missing"
        if reason is None:
            included.append(rec)
        elif include_excluded:
            ex = dict(rec)
            ex["exclusion_reason"] = reason
            ex["exclusion_detail"] = detail
            excluded.append(ex)
    return included, excluded


def _read_ips_csv_shape_only(path: str):
    with open(path, "r", newline="") as fh:
        first = fh.readline()
        if not first:
            return {"exists": True, "empty": True}
        ncols = first.count(",") + 1
        nrows = 0
        with open(path, "r", newline="") as f2:
            next(f2, None)
            for _ in f2:
                nrows += 1
    # File layout: header has sample-index columns; each following row is one
    # of 682 sensor channels across all samples.
    return {
        "exists": True,
        "empty": False,
        "n_channel_rows": int(nrows),
        "n_sample_columns": int(ncols - 1),
        "n_samples": int(ncols - 1),
        "header_columns": int(ncols),
    }


def _enumerate_moveport(project_root: str, include_excluded: bool = True):
    mp_root = _resolve_path(project_root, MP_REL_PATH)
    if not os.path.isdir(mp_root):
        raise FileNotFoundError(f"Missing MovePort extracted root {mp_root}")
    included, excluded = [], []
    subject_dirs = [d for d in os.listdir(mp_root)
                    if os.path.isdir(os.path.join(mp_root, d)) and
                    str(d).isdigit()]
    subject_dirs.sort(key=lambda x: int(x))
    for sdir_name in subject_dirs:
        s_int = int(sdir_name)
        subject = f"S{s_int}"
        sdir = os.path.join(mp_root, sdir_name)
        conds = [c for c in os.listdir(sdir)
                 if os.path.isdir(os.path.join(sdir, c))]
        conds.sort()
        for cond in conds:
            cdir = os.path.join(sdir, cond)
            files = sorted(f for f in os.listdir(cdir)
                           if f.startswith("ips_") and f.endswith(".csv"))
            for fn in files:
                suffix = fn[len("ips_"):-len(".csv")]
                src = os.path.join(cdir, fn)
                video_name = f"video_{suffix}.avi"
                video_path = os.path.join(cdir, video_name)
                video_exists = os.path.exists(video_path)
                video_bytes = (os.path.getsize(video_path)
                               if video_exists else None)
                mapped = SPECS.MOVEPORT_CLASS_INDICES.get(cond)
                instance_id = (f"TactileMovePortAction:{subject}:{cond}:"
                               f"{os.path.splitext(fn)[0]}")
                is_candidate = (SPECS.moveport_subject_valid(s_int) and
                                mapped is not None)
                csv_summary = (_read_ips_csv_shape_only(src)
                               if is_candidate else
                               {"exists": True, "full_row_count_skipped":
                                True, "file": fn})
                rec = {
                    "dataset": "TactileMovePortAction",
                    "instance_id": instance_id,
                    "subject": subject,
                    "subject_number": s_int,
                    "class_key": cond,
                    "class_name": cond,
                    "class_index": mapped if mapped is not None else -1,
                    "label": mapped if mapped is not None else -1,
                    "condition": {"subject": subject, "condition": cond,
                                  "file": fn, "suffix": suffix},
                    "condition_name": cond,
                    "file": fn,
                    "suffix": suffix,
                    "source_path": src,
                    "source_files": [src],
                    "video_path": video_path if video_exists else None,
                    "video_exists": bool(video_exists),
                    "video_bytes": int(video_bytes) if video_bytes else None,
                    "video_content_manually_verified": False,
                    "split_group": instance_id,
                    "task_version": TASK_VERSION,
                    "native_layout": [2, 11, 31],
                    "raw_unit": "psi",
                    "field_unit": "psi_cell_proxy",
                    "csv_summary": csv_summary,
                    "boundary_source": "one ips_<suffix>.csv complete trial "
                                       "file in condition directory; "
                                       "matching video_<suffix>.avi presence "
                                       "recorded",
                    "boundary_status": "pending_audit",
                    "boundary_pending_reasons": [
                        "video/annotation verification of action start/end "
                        "and posture transitions not performed",
                        "trial start/end and transition inclusion rules not "
                        "annotated",
                    ],
                }
                reason = None
                detail = None
                if not SPECS.moveport_subject_valid(s_int):
                    if s_int == SPECS.MOVEPORT_PATIENT_SUBJECT:
                        reason = "excluded_patient_S25"
                        detail = {"subject": subject,
                                  "note": "S25 is the patient subject and is "
                                          "excluded from the healthy "
                                          "S1-S24 four-class task; recorded "
                                          "separately"}
                    else:
                        reason = "subject_outside_S1_S24"
                        detail = {"subject": subject}
                elif mapped is None:
                    reason = "non_task_condition_dir"
                    detail = {"condition": cond,
                              "note": "only still/forward/back/halfsquat "
                                      "are in the task; treadmill_* and "
                                      "ground_gait excluded"}
                else:
                    cs = rec["csv_summary"]
                    if cs.get("empty") or cs.get("n_channel_rows") != 682:
                        reason = "invalid_csv_channels"
                        detail = {"csv_summary": cs, "expected_channels":
                                  682}
                    elif cs.get("n_samples", 0) < 2:
                        reason = "insufficient_samples"
                        detail = {"csv_summary": cs}
                if reason is None:
                    included.append(rec)
                elif include_excluded:
                    ex = dict(rec)
                    ex["exclusion_reason"] = reason
                    ex["exclusion_detail"] = detail
                    excluded.append(ex)
    included.sort(key=lambda r: (r["subject_number"],
                                 SPECS.MOVEPORT_CLASS_INDICES.get(
                                     r["class_key"], 99),
                                 r["file"]))
    excluded.sort(key=lambda r: (
        r.get("subject_number", 999),
        str(r.get("exclusion_reason")), str(r.get("condition_name")),
        str(r.get("file"))))
    return included, excluded


def build_instance_records(dataset: str, project_root: str | None = None,
                           include_excluded: bool = True,
                           task_card: dict | None = None) -> dict:
    """Enumerate complete-instance records from raw data, without windows."""
    if dataset not in SPECS.DATASET_NAMES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    project_root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    if dataset == "TactileSelfAction":
        inc, exc = _enumerate_self(project_root)
        classes = [SPECS.SELF_ACTIONS[k]
                   for k in sorted(SPECS.SELF_ACTIONS)]
        class_keys = sorted(SPECS.SELF_ACTIONS)
        class_index_map = {k: SPECS.SELF_ACTION_INDICES[k]
                           for k in class_keys}
    elif dataset == "TactileUnderPressureAction":
        inc, exc = _enumerate_underpressure(project_root)
        classes = list(SPECS.UP_CLASSES)
        class_keys = list(SPECS.UP_CLASSES)
        class_index_map = dict(SPECS.UP_CLASS_INDICES)
    else:
        inc, exc = _enumerate_moveport(project_root)
        classes = list(SPECS.MOVEPORT_CLASSES)
        class_keys = list(SPECS.MOVEPORT_CLASSES)
        class_index_map = dict(SPECS.MOVEPORT_CLASS_INDICES)
    # Standard section-2.3 registration fields on every included/excluded
    # record.  Unknown values are explicit not_recorded markers.
    for r in inc:
        r.update(SPECS.registration_fields_from_record(r, dataset))
    for r in exc:
        r.update(SPECS.registration_fields_from_record(r, dataset))
    # unique instance_id check
    ids = [r["instance_id"] for r in inc]
    if len(ids) != len(set(ids)):
        dups = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"{dataset}: duplicate included instance_id: "
                         f"{dups[:5]}")
    out = {
        "dataset": dataset,
        "task_id": (task_card or SPECS.build_task_card(
            dataset, project_root)).get("task_id"),
        "task_version": TASK_VERSION,
        "project_root": project_root,
        "source_root": _resolve_dataset_root(dataset, project_root),
        "classes": classes,
        "class_keys": class_keys,
        "class_index_map": class_index_map,
        "included": inc,
        "excluded": exc if include_excluded else [],
        "n_included": len(inc),
        "n_excluded": len(exc),
    }
    return out


# ---------------------------------------------------------------------------
# Native sequence loaders
# ---------------------------------------------------------------------------
def _read_ips_csv_array(path: str):
    """Read one MovePort IPS CSV into frames [N, 682] float32 (psi)."""
    with open(path, "r", newline="") as fh:
        first = fh.readline()
        ncols = first.count(",") + 1
    arr = np.loadtxt(path, delimiter=",", skiprows=1,
                     usecols=range(1, ncols), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    # CSV wide table: rows are channels (682), columns are samples.
    frames = np.ascontiguousarray(arr.T, dtype=np.float32)  # (N, 682)
    if frames.shape[1] != 682:
        raise ValueError(f"{path}: expected 682 channels, got {frames.shape}")
    return frames


def _load_native_self(record: dict, project_root: str) -> dict:
    src_dir = record.get("source_dir")
    if not src_dir or not os.path.isdir(src_dir):
        tail = os.path.relpath(record["source_path"], project_root)
        src_dir = os.path.dirname(record["source_path"])
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(src_dir)
    hz = SELF_GRID_HZ
    feet = []
    ranges = []
    side_stats = {}
    for side in ("left", "right"):
        f = os.path.join(src_dir, side + ".npz")
        with np.load(f, allow_pickle=True) as z:
            x = np.asarray(z["processed48"], dtype=np.float64)
            t = np.asarray(z["wall_time_day_s"], dtype=np.float64)
            rq = np.asarray(z["row_quality_flags"])
            cv = np.asarray(z["cell_valid"], dtype=bool)
        valid = np.isfinite(t) & (rq == 0)
        nvalid = int(valid.sum())
        if nvalid <= SELF_MIN_VALID_ROWS:
            raise ValueError(
                f"{record['instance_id']} {side}: only {nvalid} valid rows "
                f"(> {SELF_MIN_VALID_ROWS} required); single-foot/empty "
                f"session excluded")
        if x.shape != (t.shape[0], 48) or cv.shape != x.shape:
            raise ValueError(
                f"{record['instance_id']} {side}: unexpected native shapes "
                f"x={x.shape}, t={t.shape}, cell_valid={cv.shape}")
        tv = t[valid]
        xv_raw = x[valid]
        cvv = cv[valid]
        x_finite = np.isfinite(xv_raw)
        cell_valid_v = cvv & x_finite
        x_safe = np.where(cell_valid_v, xv_raw, 0.0)
        feet.append((tv, x_safe, cell_valid_v))
        ranges.append((float(tv.min()), float(tv.max())))
        dt = np.diff(tv)
        side_stats[side] = {
            "raw_n_rows": int(len(t)),
            "valid_rows": nvalid,
            "raw_first_timestamp": float(tv[0]),
            "raw_last_timestamp": float(tv[-1]),
            "raw_median_dt_sec": float(np.median(dt)) if dt.size else None,
            "raw_median_hz": (float(1.0 / np.median(dt))
                              if dt.size and np.median(dt) > 0 else None),
            "raw_max_gap_sec": float(np.max(dt)) if dt.size else None,
            "row_quality_flags_nonzero": int((rq != 0).sum()),
            "cell_invalid_on_valid_rows": int((~cell_valid_v).sum()),
            "cell_invalid_fraction_on_valid_rows": float(
                (~cell_valid_v).mean()) if cell_valid_v.size else 0.0,
        }
    lo = max(r[0] for r in ranges)
    hi = min(r[1] for r in ranges)
    if not (hi > lo):
        raise ValueError(f"{record['instance_id']}: no common dual-foot time "
                         f"overlap ({lo}, {hi})")
    t_grid = np.arange(lo, hi + 1e-9, 1.0 / hz)
    if len(t_grid) < 2:
        raise ValueError(f"{record['instance_id']}: fewer than 2 grid "
                         f"frames in overlap")
    Fs, Vs, Vps = [], [], []
    side_validity = {}
    for side_i, (tv, x_safe, cell_valid_v) in enumerate(feet):
        flat = np.empty((len(t_grid), x_safe.shape[1]), dtype=np.float64)
        for c in range(x_safe.shape[1]):
            col = x_safe[:, c]
            good = cell_valid_v[:, c]
            if bool(good.any()):
                flat[:, c] = np.interp(t_grid, tv[good], col[good])
            else:
                flat[:, c] = 0.0
        # Strict gap validity: a grid frame is invalid when the bracketing
        # valid raw timestamps span more than SELF_MAX_INTERP_GAP_SEC (long
        # interpolated holes cannot count as valid static observations).
        # Protocol validity (pre-gap-fix nearest-source-row rule) is kept
        # separately as V_protocol / metadata diagnostics for reproducibility.
        jr = np.searchsorted(tv, t_grid, side="right")
        jl = np.clip(jr - 1, 0, len(tv) - 1)
        jr0 = np.clip(jr, 0, len(tv) - 1)
        gap = tv[jr0] - tv[jl]
        time_valid = ((gap <= SELF_MAX_INTERP_GAP_SEC) &
                      (t_grid >= tv[0]) & (t_grid <= tv[-1]))
        choose_left = np.abs(tv[jl] - t_grid) <= np.abs(tv[jr0] - t_grid)
        idx_strict = np.where(choose_left, jl, jr0)
        idx_protocol = np.searchsorted(tv, t_grid).clip(0, len(tv) - 1)
        vflat_protocol = cell_valid_v[idx_protocol] & np.isfinite(flat)
        vflat = (cell_valid_v[idx_strict] & np.isfinite(flat) &
                 time_valid[:, None])
        flat = np.where(vflat, flat, 0.0)
        Fs.append(flat.reshape(len(t_grid), 4, 12).astype(np.float32))
        Vs.append(vflat.reshape(len(t_grid), 4, 12))
        Vps.append(vflat_protocol.reshape(len(t_grid), 4, 12))
        side_name = ("left", "right")[side_i]
        side_validity[side_name] = {
            "grid_total_frames": int(len(t_grid)),
            "grid_valid_fraction_strict": float(vflat.mean()),
            "grid_valid_fraction_protocol": float(vflat_protocol.mean()),
            "grid_invalidated_by_gap_frames": int((~time_valid).sum()),
            "max_interp_gap_sec": float(SELF_MAX_INTERP_GAP_SEC),
        }
    F = np.stack(Fs, axis=1)  # (N, 2, 4, 12)
    V = np.stack(Vs, axis=1)
    Vp = np.stack(Vps, axis=1)
    N = int(len(t_grid))
    return {
        "record": record,
        "dataset": record["dataset"],
        "X": np.ascontiguousarray(F, dtype=np.float32),  # canonical field ADC
        "raw_input": np.ascontiguousarray(F, dtype=np.float32),
        "V": V,
        "V_protocol": Vp,
        "meta": {
            "N_native": N,
            "native_hz": float(hz),
            "native_start": float(lo),
            "native_start_clock": "wall_time_day_s",
            "native_start_rel_s": 0.0,
            "native_last_timestamp": float(t_grid[-1]),
            "duration_support_sec": float(N / hz),
            "raw_overlap_duration_sec": float(hi - lo),
            "raw_endpoint_difference_sec": float(
                (N - 1) / hz),
            "raw_time_stats": side_stats,
            "grid_rule": "valid rows isfinite(t) & row_quality_flags==0; "
                         "left/right common overlap; "
                         "t_grid=arange(lo,hi+1e-9,1/30); linear "
                         "interpolation per channel; strict validity uses "
                         "nearest bracketing source row and invalidates "
                         "frames spanning >0.15 s; protocol mask preserved "
                         "in V_protocol via nearest source row",
            "field_unit": "ADC_amplitude",
            "raw_unit": "ADC_amplitude_counts",
            "area_conversion": "uniform cell-area proxy 1.0; ADC "
                               "uncalibrated, never claimed as N or Pa",
            "layout": [2, 4, 12],
            "native_layout": "processed48 [rows, 48] reshaped (4,12); "
                             "dual-foot stacked axis 1",
            "validity_rule": "valid source rows and cell_valid; linear "
                             "interpolation grid frames whose bracketing "
                             "valid raw rows span > 0.15 s are invalid; no "
                             "automatic 0.5s window crop; no zero-filling of "
                             "missing feet",
            "native_valid_all": bool(V.all()),
            "native_valid_fraction": float(V.mean()) if V.size else 0.0,
            "protocol_valid_all": bool(Vp.all()),
            "protocol_valid_fraction": float(Vp.mean()) if Vp.size else 0.0,
            "strict_gap_validity": {
                "rule": "interpolated_grid_frame_invalid_if_bracketing_"
                        "valid_timestamps_span_gt_threshold",
                "max_interp_gap_sec": float(SELF_MAX_INTERP_GAP_SEC),
                "gap_invalidated_fraction": float(
                    1.0 - (V.mean() / Vp.mean())
                    if Vp.size and Vp.mean() > 0 else 0.0),
                "side": side_validity,
            },
            "invalid_frame_count": int((~V.any(axis=(1, 2, 3))).sum())
            if V.ndim == 4 else 0,
            "source_metadata": {
                "total_manifest_rows": None,
                "side_stats": side_stats,
                "raw_overlap_lo": float(lo),
                "raw_overlap_hi": float(hi),
            },
        },
    }


def _load_up_cell_area_tables(project_root: str):
    path = os.path.join(project_root, "config", "underpressure",
                        "layout_arrays.npz")
    if not os.path.exists(path):
        path = os.path.join(DEFAULT_PROJECT_ROOT, "config", "underpressure",
                            "layout_arrays.npz")
    if not os.path.exists(path):
        return {}
    with np.load(path, allow_pickle=False) as z:
        out = {}
        for size in (4, 6):
            key = f"cell_area_cm2_size{size}"
            if key in z.files:
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.ndim == 3 and arr.shape[0] == 2:
                    arr = arr[0]
                elif arr.ndim == 2 and arr.shape[0] == 2:
                    arr = arr[0]
                out[size] = arr.reshape(-1)
    return out


def _load_native_underpressure(record: dict, project_root: str) -> dict:
    p = record.get("source_path")
    if not p or not os.path.exists(p):
        p = _resolve_up_npz_path({
            "npz_path": record.get("source_path_from_index", ""),
            "subject": record.get("subject_in_index",
                                  record["subject"].lstrip("S")),
            "sequence": record["sequence"],
        }, project_root)
    if not p or not os.path.exists(p):
        raise FileNotFoundError(
            f"UnderPressure processed npz missing for "
            f"{record['instance_id']}")
    with np.load(p, allow_pickle=True) as z:
        pressure = np.asarray(z["pressure"], dtype=np.float32)
        framerate = (float(np.asarray(z["framerate"]).item())
                     if "framerate" in z.files else 100.0)
        duration_s = (float(np.asarray(z["duration_s"]).item())
                      if "duration_s" in z.files else None)
        cell_areas = (np.asarray(z["cell_areas"], dtype=np.float64).reshape(-1)
                      if "cell_areas" in z.files else None)
        insole_size = (int(np.asarray(z["insole_size"]).item())
                       if "insole_size" in z.files else None)
        weight_kg = (float(np.asarray(z["weight_kg"]).item())
                     if "weight_kg" in z.files else None)
        sync = {}
        for k in ("sync_mocap", "sync_left_insole", "sync_right_insole"):
            if k in z.files:
                sync[k] = np.asarray(z[k]).astype(np.int64).tolist()
        for k in ("raw_mocap_frames", "raw_insole_frames",
                  "insole_framerate_raw", "n_frames"):
            if k in z.files:
                sync[k] = _as_jsonable(np.asarray(z[k]).item())
        seq_name = (str(np.asarray(z["sequence"]).item())
                    if "sequence" in z.files else record["sequence"])
        subj_name = (str(np.asarray(z["subject"]).item())
                     if "subject" in z.files else record["subject"])
    if pressure.ndim != 3 or pressure.shape[1:] != (2, 16):
        raise ValueError(
            f"{record['instance_id']}: bad pressure shape {pressure.shape} "
            f"(expected [N,2,16])")
    N = int(pressure.shape[0])
    if N < 1:
        raise ValueError(f"{record['instance_id']}: empty pressure")
    # Resolve per-subject cell areas (prefer processed npz cell_areas; verify
    # against layout table; never fabricate size 6).
    area1d = None
    area_source = None
    if cell_areas is not None:
        if cell_areas.shape != (16,):
            raise ValueError(
                f"{record['instance_id']}: bad cell_areas shape "
                f"{cell_areas.shape}")
        area1d = cell_areas
        area_source = "processed_npz:cell_areas"
    table_size_verified = None
    if insole_size is not None:
        tables = _load_up_cell_area_tables(project_root)
        if insole_size in tables:
            ref = tables[insole_size]
            if area1d is None:
                area1d = ref
                area_source = f"layout_arrays:size{insole_size}"
            else:
                table_size_verified = bool(np.allclose(
                    area1d, ref, rtol=1e-5, atol=1e-6))
                if not table_size_verified:
                    raise ValueError(
                        f"{record['instance_id']}: npz cell_areas disagree "
                        f"with layout table for insole_size={insole_size}")
    if area1d is None:
        raise ValueError(
            f"{record['instance_id']}: no cell_areas/insole_size; cannot "
            f"fabricate per-subject sensor areas")
    area = np.broadcast_to(area1d.reshape(1, 16), (2, 16))
    area = np.broadcast_to(area[None, :, :], (N, 2, 16)).astype(np.float32)
    F = (pressure * area).astype(np.float32)  # N,2,16 field load N
    V = np.isfinite(pressure) & np.isfinite(area)
    # Keep 0 in invalid slots only together with V=False; loaders/adapters
    # refuse to FFT incomplete validity by default.
    F = np.where(V, F, 0.0).astype(np.float32)
    F = F[:, :, None, :]  # (N,2,1,16) matches config grid [1,16]
    V = V[:, :, None, :]
    hz = float(framerate) if framerate else 100.0
    if hz <= 0:
        raise ValueError(f"{record['instance_id']}: invalid framerate {hz}")
    start = 0.0
    last = (N - 1) / hz
    meta = {
        "N_native": N,
        "native_hz": hz,
        "native_start": start,
        "native_start_clock": "sequence_local_s_after_official_sync",
        "native_start_rel_s": 0.0,
        "native_last_timestamp": float(last),
        "duration_support_sec": float(N / hz),
        "npz_duration_s": duration_s,
        "raw_overlap_duration_sec": duration_s,
        "raw_endpoint_difference_sec": float((N - 1) / hz),
        "field_unit": "N",
        "raw_unit": "N/cm^2",
        "area_conversion": "pressure [N/cm^2] * per-subject cell_areas "
                           "[cm^2] -> N; area from processed npz cell_areas "
                           "verified against layout size table",
        "layout": [2, 1, 16],
        "native_layout": "pressure[T,2,16] with spatial grid (1,16) "
                         "[foot, H=1, W=16]; cell index 0..15 native order",
        "validity_rule": "isfinite(pressure) & isfinite(cell_area); no zero-"
                         "fill of missing observations as valid field",
        "native_valid_all": bool(V.all()),
        "native_valid_fraction": float(V.mean()) if V.size else 0.0,
        "source_metadata": {
            "subject": subj_name,
            "sequence": seq_name,
            "framerate": hz,
            "duration_s": duration_s,
            "insole_size": insole_size,
            "weight_kg": weight_kg,
            "cell_areas_cm2": area1d.astype(np.float32).tolist(),
            "cell_area_source": area_source,
            "cell_area_verified_against_size_table": table_size_verified,
            "sync": sync,
            "pressure_finite_fraction": float(
                np.isfinite(pressure).mean()) if pressure.size else 0.0,
            "pressure_shape": list(pressure.shape),
            "field_shape": [N, 2, 1, 16],
        },
    }
    return {
        "record": record,
        "dataset": record["dataset"],
        "X": np.ascontiguousarray(F, dtype=np.float32),
        "raw_input": np.ascontiguousarray(pressure[:, :, None, :],
                                          dtype=np.float32),
        "raw_pressure": np.ascontiguousarray(pressure, dtype=np.float32),
        "raw_pressure_shape": [N, 2, 16],
        "cell_areas_cm2": area1d.astype(np.float32),
        "V": V,
        "meta": meta,
    }


def _load_native_moveport(record: dict, project_root: str) -> dict:
    p = record.get("source_path")
    if not p or not os.path.exists(p):
        raise FileNotFoundError(
            f"MovePort IPS CSV missing for {record['instance_id']}: {p}")
    frames = _read_ips_csv_array(p)  # (N, 682)
    N = int(frames.shape[0])
    if N < 1:
        raise ValueError(f"{record['instance_id']}: empty IPS CSV")
    # MATLAB reshape [11,31,2]: linear idx i + 11*j + 341*k
    tail = frames.reshape(N, 2, 31, 11).transpose(0, 1, 3, 2)
    tail = np.ascontiguousarray(tail, dtype=np.float32)  # (N,2,11,31)
    V = np.isfinite(tail)
    F = np.where(V, tail, 0.0).astype(np.float32)
    hz = 60.0
    start = 0.0
    last = (N - 1) / hz
    finite_vals = tail[V]
    meta = {
        "N_native": N,
        "native_hz": hz,
        "native_start": start,
        "native_start_clock": "sequence_local_sample_index_s",
        "native_start_rel_s": 0.0,
        "native_last_timestamp": float(last),
        "duration_support_sec": float(N / hz),
        "raw_overlap_duration_sec": None,
        "raw_endpoint_difference_sec": float((N - 1) / hz),
        "field_unit": "psi_cell_proxy",
        "raw_unit": "psi",
        "area_conversion": "uniform cell-area proxy 1.0; raw psi values "
                           "unchanged (psi_cell_proxy, not physical force)",
        "layout": [2, 11, 31],
        "native_layout": "CSV samples x 682 channels reshaped (N,2,31,11)"
                         ".transpose(0,1,3,2) -> cached [N,2,11,31]; all "
                         "682 cells retained (all_cells)",
        "validity_rule": "isfinite(raw psi); file values not clipped or "
                         "rescaled; negative values (none observed) would "
                         "not be automatically removed",
        "native_valid_all": bool(V.all()),
        "native_valid_fraction": float(V.mean()) if V.size else 0.0,
        "source_metadata": {
            "file": record.get("file"),
            "suffix": record.get("suffix"),
            "condition": record.get("condition_name"),
            "video_path": record.get("video_path"),
            "video_exists": record.get("video_exists"),
            "video_bytes": record.get("video_bytes"),
            "video_content_manually_verified": False,
            "n_channels": 682,
            "n_samples": N,
            "raw_min": float(finite_vals.min()) if finite_vals.size else None,
            "raw_max": float(finite_vals.max()) if finite_vals.size else None,
            "raw_mean": float(finite_vals.mean()) if finite_vals.size else None,
            "finite_fraction": float(np.isfinite(tail).mean())
            if tail.size else 0.0,
            "negative_count": int((finite_vals < 0).sum())
            if finite_vals.size else 0,
        },
    }
    return {
        "record": record,
        "dataset": record["dataset"],
        "X": F,
        "raw_input": F,
        "V": V,
        "meta": meta,
    }


def load_native_sequence(record: dict, project_root: str | None = None) -> dict:
    """Load one complete native sequence instance without window cutting."""
    project_root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    ds = record.get("dataset")
    if ds == "TactileSelfAction":
        return _load_native_self(record, project_root)
    if ds == "TactileUnderPressureAction":
        return _load_native_underpressure(record, project_root)
    if ds == "TactileMovePortAction":
        return _load_native_moveport(record, project_root)
    raise ValueError(f"Unknown dataset in record: {ds!r}")


# ---------------------------------------------------------------------------
# Length adaptation: fixed-T FFT resample on the shared time axis
# ---------------------------------------------------------------------------
def nearest_native_indices(N_native: int, T: int) -> np.ndarray:
    """Nearest native sample index for each target support time point.

    Target times follow the half-open support convention
    ``t_bar_j = a + j * D / T`` with ``D = N * dt``; the nearest native
    sample index is ``round(j * N / T)`` clipped to ``[0, N-1]``.  For
    ``T == N`` this is the identity mapping.
    """
    N_native = int(N_native)
    T = int(T)
    if N_native < 1 or T < 1:
        raise ValueError(f"invalid N_native={N_native}, T={T}")
    if T == N_native:
        return np.arange(T, dtype=np.int64)
    j = np.arange(T, dtype=np.float64)
    idx = np.rint(j * (float(N_native) / float(T))).astype(np.int64)
    return np.clip(idx, 0, N_native - 1)


def adapt_continuous_sequence(X, T: int, axis: int = 0,
                              target_dtype=np.float32,
                              require_finite: bool = True) -> np.ndarray:
    """Adapt a continuous real complete native sequence to fixed length T.

    First-version method: ``scipy.signal.resample(X, num=T, axis=axis)``
    along the shared time axis only.  No spatial interpolation, no amplitude
    rescaling, no automatic normalization or clipping.  For ``N == T`` the
    adaptation is the exact identity.
    """
    arr = np.asarray(X)
    if arr.ndim < 1:
        raise ValueError("X must have at least one dimension")
    axis = int(axis) % arr.ndim
    N = int(arr.shape[axis])
    T = int(T)
    if N < 1 or T < 1:
        raise ValueError(f"invalid sequence length N={N}, target T={T}")
    if require_finite and not np.isfinite(arr).all():
        raise IncompleteValidityError(
            "continuous sequence contains non-finite values; invalid/missing "
            "entries must not be filled with zero and FFT-resampled as real "
            "observations")
    if N == T:
        out = np.array(arr, copy=True)
    else:
        work = np.asarray(arr, dtype=np.float64)
        out = resample(work, num=T, axis=axis)
    if target_dtype is not None:
        out = out.astype(target_dtype, copy=False)
    return np.ascontiguousarray(out)


def resample_diagnostics(X_native, X_adapted, T: int, axis: int = 0,
                         compute_roundtrip: bool = True,
                         eps: float = 1e-12) -> dict:
    """Record adaptation error for a continuous sequence.

    Definitions (all computed along the shared time axis):
      * ``identity_T_eq_N``: shape N_native == T, values exactly copied.
      * ``dc_max_abs_error`` / ``dc_max_rel_error``: difference between
        temporal mean per trailing element (amplitude/DC preservation).
      * ``l2_rel_change``: |L2_adapted - L2_native| / L2_native using
        root-mean-square over elements.
      * ``fft_vs_linear_ref_rel_rmse``: relative RMSE between FFT-resampled
        output and linear interpolation of native samples at target times
        ``u_j = j * N / T`` clipped to the native sample range (target
        sample-time convention).
      * ``edge_fft_vs_linear_ref_rel_rmse``: same relative RMSE restricted
        to the first/last 5% target samples; a proxy for FFT periodic
        boundary/ringing error.
      * ``periodic_edge_jump_native`` / ``periodic_edge_jump_adapted``:
        RMS amplitude of the wrap-around discontinuity between the last and
        first sample along time.
      * ``roundtrip_rmse_rel`` (optional): resample the adapted sequence
        back to N_native and compare to the native sequence; for spectral
        downsampling this records truncation loss, for upsampling it is a
        linear-operator consistency check.
    """
    Xn = np.asarray(X_native)
    Ya = np.asarray(X_adapted)
    axis = int(axis) % Xn.ndim
    N = int(Xn.shape[axis])
    T = int(T)
    if int(Ya.shape[axis]) != T:
        raise ValueError(f"adapted axis length {Ya.shape[axis]} != T={T}")
    # Move time axis first for simple computations.
    Xnf = np.moveaxis(Xn, axis, 0).astype(np.float64, copy=False)
    Yaf = np.moveaxis(Ya, axis, 0).astype(np.float64, copy=False)
    if Xnf.shape[1:] != Yaf.shape[1:]:
        raise ValueError(f"shape mismatch native {Xn.shape} vs adapted "
                         f"{Ya.shape}")
    Xn2 = Xnf.reshape(N, -1)
    Ya2 = Yaf.reshape(T, -1)
    scale_rms = float(np.sqrt(np.mean(Xn2 ** 2))) if Xn2.size else 0.0
    scale = max(abs(scale_rms), eps)
    identity = bool(N == T and np.array_equal(
        np.asarray(Xn), np.asarray(Ya), equal_nan=True))
    if identity:
        center = 0.0
        dc_abs = 0.0
    # DC
    m_nat = Xn2.mean(axis=0)
    m_ad = Ya2.mean(axis=0)
    dc_abs_max = float(np.max(np.abs(m_ad - m_nat))) if m_nat.size else 0.0
    dc_rel_max = float(np.max(np.abs(m_ad - m_nat) /
                              np.maximum(np.abs(m_nat), eps))) \
        if m_nat.size else 0.0
    # L2 / RMS
    rms_nat = float(np.sqrt(np.mean(Xn2 ** 2))) if Xn2.size else 0.0
    rms_ad = float(np.sqrt(np.mean(Ya2 ** 2))) if Ya2.size else 0.0
    l2_rel_change = float(abs(rms_ad - rms_nat) / max(abs(rms_nat), eps))
    # Linear reference at target sample times u_j = j * N / T
    u = np.arange(T, dtype=np.float64) * (float(N) / float(T))
    u = np.clip(u, 0.0, float(N - 1))
    i0 = np.floor(u).astype(np.int64)
    i1 = np.minimum(i0 + 1, N - 1)
    w = (u - i0)[:, None]
    lin = (1.0 - w) * Xn2[i0] + w * Xn2[i1]
    diff = Ya2 - lin
    lin_rms = max(float(np.sqrt(np.mean(lin ** 2))), eps)
    fft_vs_linear = float(np.sqrt(np.mean(diff ** 2)) / lin_rms) \
        if diff.size else 0.0
    edge_n = max(1, int(round(0.05 * T)))
    edge_diff = np.concatenate([diff[:edge_n], diff[-edge_n:]], axis=0)
    edge_rms_scale = max(float(np.sqrt(np.mean(
        np.concatenate([lin[:edge_n], lin[-edge_n:]], axis=0) ** 2))), eps)
    edge_fft_vs_linear = float(np.sqrt(np.mean(edge_diff ** 2)) /
                               edge_rms_scale) if edge_diff.size else 0.0
    # Wrap-around discontinuity
    jump_nat = float(np.sqrt(np.mean((Xn2[-1] - Xn2[0]) ** 2)) /
                     scale) if N > 1 and Xn2.size else 0.0
    jump_ad = float(np.sqrt(np.mean((Ya2[-1] - Ya2[0]) ** 2)) /
                    scale) if T > 1 and Ya2.size else 0.0
    diag = {
        "identity_T_eq_N": identity,
        "N_native": N,
        "target_T": T,
        "dc_max_abs_error": dc_abs_max,
        "dc_max_rel_error": dc_rel_max,
        "l2_rel_change": l2_rel_change,
        "fft_vs_linear_ref_rel_rmse": fft_vs_linear,
        "edge_fft_vs_linear_ref_rel_rmse": edge_fft_vs_linear,
        "periodic_edge_jump_native": jump_nat,
        "periodic_edge_jump_adapted": jump_ad,
        "native_rms": rms_nat,
        "adapted_rms": rms_ad,
    }
    if compute_roundtrip:
        if N == T:
            xrt = Ya2
        else:
            xrt = resample(Ya2.astype(np.float64), num=N, axis=0)
        xrt = xrt.reshape((N,) + tuple(Xnf.shape[1:]))
        roundtrip_rmse = float(
            np.sqrt(np.mean((xrt - Xnf) ** 2)) / scale)
        diag["roundtrip_rmse_rel"] = roundtrip_rmse
    else:
        diag["roundtrip_rmse_rel"] = None
    diag["fft_periodic_extension_assumed"] = True
    diag["not_lossless_original_field"] = not identity
    return diag


def native_binary_support_duration(binary_mask, native_hz: float,
                                   time_axis: int = 0,
                                   reduce_axes=None):
    """Native-time-axis contact/event duration in seconds.

    Uses the sampling-support interval ``delta_t = 1/native_hz`` and sums
    native binary frames over ``time_axis`` (and optional ``reduce_axes``).
    Not computed by back-inferring from a fixed-T adapted mask.
    """
    arr = np.asarray(binary_mask)
    if arr.ndim < 1:
        raise ValueError("binary_mask must have at least one dimension")
    dt = 1.0 / float(native_hz)
    if not np.issubdtype(arr.dtype, np.bool_) and not \
            set(np.unique(arr).tolist()).issubset({0, 1, 0.0, 1.0}):
        raise ValueError("binary_mask must be boolean or binary 0/1")
    b = arr.astype(bool, copy=False)
    axes = [int(time_axis) % b.ndim]
    if reduce_axes:
        for ax in reduce_axes:
            a = int(ax) % b.ndim
            if a not in axes:
                axes.append(a)
    return b.sum(axis=tuple(axes)).astype(np.float64) * dt


def adapt_binary_or_validity_mask(mask, T: int, axis: int = 0) -> np.ndarray:
    """Adapt a binary mask / validity mask by nearest native time samples.

    No FFT is used; values and boolean semantics are preserved exactly.
    """
    arr = np.asarray(mask)
    if arr.ndim < 1:
        raise ValueError("mask must have at least one dimension")
    axis = int(axis) % arr.ndim
    N = int(arr.shape[axis])
    T = int(T)
    idx = nearest_native_indices(N, T)
    out = np.take(arr, idx, axis=axis)
    if arr.dtype == bool:
        return np.ascontiguousarray(out.astype(bool, copy=False))
    uniq = np.unique(arr)
    if set(uniq.tolist()).issubset({0, 1, 0.0, 1.0}):
        return np.ascontiguousarray(out)
    raise ValueError(
        "adapt_binary_or_validity_mask expects binary/bool input; "
        f"got values {uniq[:5].tolist()}")


def binary_adaptation_metadata(N_native: int, T: int) -> dict:
    N_native, T = int(N_native), int(T)
    idx = nearest_native_indices(N_native, T)
    target_idx = np.arange(T, dtype=np.float64) * (float(N_native) / T)
    max_err = float(np.max(np.abs(idx.astype(np.float64) - target_idx))) \
        if T else 0.0
    return {
        "policy": "binary_nearest_native",
        "fft_used": False,
        "N_native": N_native,
        "target_T": T,
        "max_abs_native_index_error_samples": max_err,
        "max_abs_native_time_error_sec_native_dt_units": max_err,
        "resolution_loss_note": "nearest native sample; no interpolation "
                                "and no FFT ringing; event timing resolution "
                                "cannot exceed native sample grid",
        "preserves_boolean_values": True,
    }


def adapt_static_or_lowdim(X, *, kind: str = "static_field",
                           native_time_axis: str = "native_time_axis") -> dict:
    """Return static/low-dimensional objects unchanged (no T expansion)."""
    arr = np.asarray(X)
    return {
        "policy": "static_or_lowdim_no_temporal_expansion",
        "X": np.array(arr, copy=True),
        "fft_used": False,
        "target_T": None,
        "temporal_adaptation": "not_applicable",
        "native_time_axis": native_time_axis,
        "output_shape": list(arr.shape),
        "note": "static fields / low-dim scalars are not padded or "
                "resampled to 1024 synthetic time points",
    }


# ---------------------------------------------------------------------------
# Metadata construction
# ---------------------------------------------------------------------------
def time_mapping_block(N_native: int, native_hz: float, native_start: float,
                       target_T: int | None) -> dict:
    N_native = int(N_native)
    dt_n = 1.0 / float(native_hz)
    D = N_native * dt_n
    out = {
        "support_convention": "half-open [a_n, a_n + D_n), "
                              "D_n = N_n * delta_t_n",
        "native_dt_sec": dt_n,
        "native_sample_times": "t_i = native_start + i * native_dt_sec, "
                               "i = 0..N_native-1",
        "native_first_timestamp": float(native_start),
        "native_last_timestamp": float(native_start + (N_native - 1) * dt_n),
        "duration_support_sec": float(D),
        "endpoint_difference_sec": float((N_native - 1) * dt_n),
        "shared_time_mapping_all_feet_and_cells": True,
    }
    if target_T is not None:
        T = int(target_T)
        out.update({
            "target_T": T,
            "target_dt_sec": float(D / T),
            "effective_hz": float(T / D),
            "target_sample_times": "t_bar_j = native_start + j * D_n / T, "
                                   "j = 0..T-1",
            "target_first_timestamp": float(native_start),
            "target_last_timestamp": float(
                native_start + (T - 1) * D / T),
            "resample_method": RESAMPLE_METHOD,
            "resample_axis": 0,
            "fft_periodic_extension_assumed": True,
            "nearest_binary_indices_formula": "clip(round(j*N_native/"
                                              "target_T), 0, N_native-1)",
        })
    else:
        out.update({
            "target_T": None,
            "target_dt_sec": None,
            "effective_hz": None,
            "resample_method": None,
        })
    return out


def build_instance_metadata(record: dict, loaded_meta: dict, *,
                            target_T: int | None = None,
                            resample_diagnostics: dict | None = None,
                            source_fingerprints: dict | None = None,
                            extra: dict | None = None) -> dict:
    """Build protocol-required per-instance metadata.

    Always includes: instance_id, N_native, native_hz, native_start,
    native_last_timestamp, duration_support_sec, target_T, effective_hz,
    resample_method, time_mapping, validity (plus source path/subject/class/
    boundary/version/hash fields).
    """
    N = int(loaded_meta["N_native"])
    hz = float(loaded_meta["native_hz"])
    start = float(loaded_meta["native_start"])
    last = float(loaded_meta["native_last_timestamp"])
    D = float(loaded_meta["duration_support_sec"])
    T = None if target_T is None else int(target_T)
    eff = None if T is None else float(T / D)
    method = None if T is None else RESAMPLE_METHOD
    valid_all = bool(loaded_meta.get("native_valid_all", True))
    validity = {
        "native_valid_all": valid_all,
        "native_valid_fraction": float(
            loaded_meta.get("native_valid_fraction", 1.0 if valid_all else 0.0)),
        "rule": loaded_meta.get("validity_rule"),
        "invalid_frame_count": loaded_meta.get("invalid_frame_count"),
        "fft_requires_complete_validity": True,
        "missing_never_zero_filled_as_valid": True,
    }
    for k in ("protocol_valid_all", "protocol_valid_fraction",
              "strict_gap_validity"):
        if k in loaded_meta:
            validity[k] = loaded_meta[k]
    ds = record.get("dataset")
    reg = SPECS.registration_fields_from_record(record, ds)
    meta = {
        "instance_id": record["instance_id"],
        "dataset": ds,
        "task_version": TASK_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "registration_schema": reg.get("registration_schema"),
        "subject": record.get("subject"),
        "class_key": record.get("class_key"),
        "class_name": record.get("class_name"),
        "class_index": int(record.get("class_index", -1)),
        "label": int(record.get("label", record.get("class_index", -1))),
        "split_group": reg.get("split_group",
                               record.get("split_group",
                                          record["instance_id"])),
        "recording_id": reg.get("recording_id"),
        "wear_condition": reg.get("wear_condition"),
        "wear_condition_separately_recorded":
            reg.get("wear_condition_separately_recorded"),
        "wear_condition_convention": reg.get("wear_condition_convention"),
        "wear_condition_basis": reg.get("wear_condition_basis"),
        "session": reg.get("session"),
        "trial": reg.get("trial"),
        "recording_id_basis": reg.get("recording_id_basis"),
        "session_basis": reg.get("session_basis"),
        "trial_basis": reg.get("trial_basis"),
        "condition": record.get("condition"),
        "source_path": record.get("source_path"),
        "source_files": list(record.get("source_files", [])),
        "boundary_source": record.get("boundary_source"),
        "boundary_status": record.get("boundary_status", "pending_audit"),
        "boundary_pending_reasons": list(
            record.get("boundary_pending_reasons", [])),
        "N_native": N,
        "native_hz": hz,
        "native_start": start,
        "native_start_clock": loaded_meta.get("native_start_clock"),
        "native_start_rel_s": float(
            loaded_meta.get("native_start_rel_s", 0.0)),
        "native_last_timestamp": last,
        "duration_support_sec": D,
        "endpoint_difference_sec": float((N - 1) / hz),
        "target_T": T,
        "effective_hz": eff,
        "resample_method": method,
        "time_mapping": time_mapping_block(N, hz, start, T),
        "validity": validity,
        "native_layout": loaded_meta.get("layout"),
        "raw_unit": loaded_meta.get("raw_unit"),
        "field_unit": loaded_meta.get("field_unit"),
        "area_conversion": loaded_meta.get("area_conversion"),
        "source_metadata": loaded_meta.get("source_metadata", {}),
        "raw_time_stats": loaded_meta.get("raw_time_stats"),
    }
    meta.update(SPECS.model_visible_information_block())
    if "raw_overlap_duration_sec" in loaded_meta:
        meta["raw_overlap_duration_sec"] = loaded_meta.get(
            "raw_overlap_duration_sec")
    if "npz_duration_s" in loaded_meta:
        meta["npz_duration_s"] = loaded_meta.get("npz_duration_s")
    if source_fingerprints is not None:
        meta["source_hash"] = source_fingerprints.get("aggregate_sha256")
        meta["source_files_fingerprints"] = source_fingerprints
    if resample_diagnostics is not None:
        meta["resample_diagnostics"] = resample_diagnostics
    if extra:
        meta.update(extra)
    return _as_jsonable(meta)


def time_mapping_arrays(metadata: dict, *, native: bool = False):
    """Reconstruct native or target sample times from per-instance metadata.

    Returns ``{"times": 1-D array, "dt_sec": float, "kind": ..., ...}``.
    Native times use the regular sample grid ``a_n + i * dt_n``; target times
    use the support convention ``t_bar_j = a_n + j * D_n / T*``.
    """
    N = int(metadata["N_native"])
    hz = float(metadata["native_hz"])
    start = float(metadata["native_start"])
    D = float(metadata.get("duration_support_sec", N / hz))
    if native:
        dt = 1.0 / hz
        return {
            "kind": "native",
            "times": start + np.arange(N, dtype=np.float64) * dt,
            "dt_sec": float(dt),
            "native_hz": hz,
            "duration_support_sec": D,
            "N_native": N,
        }
    T = metadata.get("target_T")
    if T is None:
        raise ValueError("metadata has target_T=None; pass native=True or "
                         "build metadata with target_T")
    T = int(T)
    dt = D / float(T)
    return {
        "kind": "target_adapted",
        "times": start + np.arange(T, dtype=np.float64) * dt,
        "dt_sec": float(dt),
        "target_T": T,
        "effective_hz": float(T / D),
        "duration_support_sec": D,
        "time_mapping": "t_bar_j = native_start + j * D_n / target_T",
    }


def source_fingerprints(record: dict, compute_sha256: bool = True) -> dict:
    """Fingerprints of primary source signal files for instance manifest."""
    files = list(record.get("source_files") or [])
    if not files and record.get("source_path"):
        files = [record["source_path"]]
    out = {}
    agg_parts = []
    for p in files:
        if not p or not os.path.exists(p):
            out[p] = {"exists": False}
            continue
        info = {
            "exists": True,
            "bytes": int(os.path.getsize(p)),
            "mtime_ns": int(os.stat(p).st_mtime_ns),
        }
        if compute_sha256:
            info["sha256"] = sha256_file(p)
        out[p] = info
        agg_parts.append((os.path.basename(p), info.get("bytes"),
                          info.get("sha256")))
    if record.get("video_path") and record.get("video_exists"):
        vp = record["video_path"]
        out[vp] = {
            "exists": True,
            "role": "video_metadata_only_not_content_verified",
            "bytes": int(os.path.getsize(vp)) if os.path.exists(vp) else None,
        }
    return {
        "files": out,
        "aggregate_sha256": _stable_json_hash(agg_parts),
        "sha256_computed": bool(compute_sha256),
    }


# ---------------------------------------------------------------------------
# New sequence cache reader/writer
# ---------------------------------------------------------------------------
def _select_records_subset(records, max_instances=None, instance_ids=None):
    if instance_ids is not None:
        wanted = set(instance_ids)
        sel = [r for r in records if r["instance_id"] in wanted]
        missing = sorted(wanted - {r["instance_id"] for r in sel})
        if missing:
            raise KeyError(f"instance_ids not found: {missing[:5]}")
        return sel
    if max_instances is None or int(max_instances) >= len(records):
        return list(records)
    n = int(max_instances)
    # Deterministic round-robin over classes, then sorted instance order.
    by_class = OrderedDict()
    for r in sorted(records, key=lambda x: x["instance_id"]):
        by_class.setdefault(r.get("class_name", ""), []).append(r)
    chosen = []
    pos = 0
    while len(chosen) < n:
        added = False
        for cls in list(by_class.keys()):
            lst = by_class[cls]
            if pos < len(lst) and len(chosen) < n:
                chosen.append(lst[pos])
                added = True
        if not added:
            break
        pos += 1
    chosen.sort(key=lambda x: x["instance_id"])
    return chosen


def _resolve_task_card_for_build(dataset, project_root, task_card=None,
                                 task_card_path=None,
                                 task_cards_dir_override=None):
    if task_card is not None:
        card = dict(task_card)
        path = task_card_path
        return card, path
    if task_card_path is None:
        task_card_path = SPECS.task_card_path(
            dataset, project_root, task_cards_dir_override)
    if os.path.exists(task_card_path):
        card = SPECS.load_task_card(task_card_path)
        return card, os.path.abspath(task_card_path)
    card = SPECS.build_task_card(dataset, project_root)
    return card, None


def write_sequence_caches(
        dataset: str,
        out_dir: str | None = None,
        target_Ts=(DEFAULT_TARGET_T,),
        project_root: str | None = None,
        task_card: dict | None = None,
        task_card_path: str | None = None,
        task_cards_dir: str | None = None,
        max_instances: int | None = None,
        instance_ids: list | None = None,
        compute_roundtrip: bool = True,
        compute_source_sha256: bool = True,
        overwrite: bool = False,
        verbose: bool = False) -> dict:
    """Build new complete-sequence cache(s) and metadata manifests.

    Reads native complete sequences once per instance, applies the shared
    fixed-length FFT adaption for each T in ``target_Ts``, and writes
    ``<out_dir>/T<T>/<dataset>/{X.npy,V.npy,meta.npz,manifest.json,
    instances_T<T>.json}`` plus a native instance manifest
    ``<out_dir>/instances/<dataset>_instances.json``.

    Old 0.5 s window caches are never read or overwritten.
    """
    project_root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    out_dir = os.path.abspath(out_dir or DEFAULT_SEQUENCE_DATA_ROOT)
    if dataset not in SPECS.DATASET_NAMES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    target_Ts = [int(t) for t in target_Ts]
    card, card_path = _resolve_task_card_for_build(
        dataset, project_root, task_card, task_card_path, task_cards_dir)
    card_validation = SPECS.validate_task_card(card)
    if not card_validation["valid"]:
        raise ValueError(f"Invalid task card for {dataset}: "
                         f"{card_validation['errors']}")
    card_hash = SPECS.task_card_hash_of(card)

    rec_info = build_instance_records(dataset, project_root,
                                      include_excluded=True,
                                      task_card=card)
    records_all = rec_info["included"]
    records = _select_records_subset(records_all, max_instances,
                                     instance_ids)
    if not records:
        raise ValueError(f"{dataset}: no included instance records")

    arrays_by_T = {
        T: {"X": [], "V": [], "records_meta": [], "meta_rows": []}
        for T in target_Ts
    }
    native_records = []
    class_list = list(rec_info["classes"])
    class_key_list = list(rec_info["class_keys"])
    class_name_to_idx = {c: i for i, c in enumerate(class_list)}
    tail_shape = None
    t_start = time.time()
    native_times = {T: 0.0 for T in target_Ts}
    native_diag_times = {T: 0.0 for T in target_Ts}
    for i, rec in enumerate(records):
        loaded = load_native_sequence(rec, project_root)
        nm = loaded["meta"]
        fp = source_fingerprints(rec, compute_sha256=compute_source_sha256)
        base_meta = build_instance_metadata(rec, nm, target_T=None,
                                            source_fingerprints=fp)
        native_records.append(base_meta)
        X0 = loaded["X"]
        V0 = loaded["V"]
        if X0.ndim != 4 or X0.shape[1] != 2:
            raise ValueError(f"{rec['instance_id']}: native X shape "
                             f"{X0.shape} != [N,2,H,W]")
        if tail_shape is None:
            tail_shape = tuple(X0.shape[1:])
        elif tuple(X0.shape[1:]) != tail_shape:
            raise ValueError(f"{rec['instance_id']}: inconsistent spatial "
                             f"shape {X0.shape[1:]} vs {tail_shape}")
        N_native = int(X0.shape[0])
        if not bool(V0.all()):
            # Do not fill invalid values with zeros and FFT them as real
            # observations.  This dataset currently has complete validity
            # on included instances; fail loudly if that changes.
            raise IncompleteValidityError(
                f"{rec['instance_id']}: incomplete native validity mask "
                f"({int((~V0).sum())} invalid elements); cannot FFT-resample "
                f"as a valid field without a defined handling rule")
        for T in target_Ts:
            t0 = time.time()
            Xa = adapt_continuous_sequence(X0, T, axis=0)
            native_times[T] += time.time() - t0
            t0d = time.time()
            diag = resample_diagnostics(
                X0, Xa, T, axis=0, compute_roundtrip=compute_roundtrip) \
                if compute_roundtrip or T != N_native else {
                    "identity_T_eq_N": True,
                    "N_native": N_native, "target_T": T,
                    "dc_max_abs_error": 0.0, "dc_max_rel_error": 0.0,
                    "l2_rel_change": 0.0,
                    "fft_vs_linear_ref_rel_rmse": 0.0,
                    "edge_fft_vs_linear_ref_rel_rmse": 0.0,
                    "periodic_edge_jump_native": 0.0,
                    "periodic_edge_jump_adapted": 0.0,
                    "roundtrip_rmse_rel": 0.0 if compute_roundtrip else None,
                    "fft_periodic_extension_assumed": True,
                    "not_lossless_original_field": False,
                }
            if not compute_roundtrip and "roundtrip_rmse_rel" not in diag:
                diag["roundtrip_rmse_rel"] = None
            native_diag_times[T] += time.time() - t0d
            Va = adapt_binary_or_validity_mask(V0, T, axis=0)
            meta_T = build_instance_metadata(
                rec, nm, target_T=T, resample_diagnostics=diag,
                source_fingerprints=fp,
                extra={"adaptation_validity_policy":
                       "continuous_fft_fixed_T_shared_time_axis"})
            meta_T["adaptation_status"] = "adapted"
            meta_T["validity"]["adapted_valid_all"] = bool(Va.all())
            meta_T["validity"]["adapted_valid_fraction"] = float(
                Va.mean()) if Va.size else 0.0
            arrays_by_T[T]["X"].append(Xa)
            arrays_by_T[T]["V"].append(Va)
            arrays_by_T[T]["records_meta"].append(meta_T)
            arrays_by_T[T]["meta_rows"].append((rec, nm, diag, Xa, Va))
        if verbose and (i + 1) % 25 == 0:
            print(f"  [{dataset}] loaded/adapted {i + 1}/{len(records)} "
                  f"instances ({time.time() - t_start:.1f}s)", flush=True)
    if tail_shape is None:
        raise ValueError(f"{dataset}: no instances loaded")
    C, H, W = tail_shape

    # Native instance manifest (no T requirement)
    native_manifest_path = os.path.join(
        out_dir, "instances", f"{dataset}_instances.json")
    model_visible = SPECS.model_visible_information_block()
    native_manifest = {
        "schema": INSTANCE_MANIFEST_SCHEMA,
        "task_version": TASK_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "required_instance_registration_fields": list(
            SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
        "instance_registration": SPECS.instance_registration_block(dataset),
        **model_visible,
        "dataset": dataset,
        "task_id": card.get("task_id"),
        "task_card_path": card_path,
        "task_card_sha256": card_hash,
        "n_included_instances": len(records),
        "n_total_included_in_source": len(records_all),
        "subset_selection": {
            "max_instances": max_instances,
            "instance_ids": instance_ids,
        },
        "classes": class_list,
        "class_keys": class_key_list,
        "source_root": rec_info["source_root"],
        "included_records": native_records,
        "excluded_records": rec_info["excluded"],
        "exclusion_rule_note": "see task card exclusion_rules; excluded "
                               "records are reported, never zero-filled",
        "boundary_policy": "complete complete-session/sequence/trial "
                           "instances; boundary_status pending_audit; no "
                           "0.5s window cutting",
        "old_window_cache_compatible": OLD_WINDOW_CACHE_COMPATIBLE,
        "written_at_unix": float(time.time()),
    }
    native_manifest["manifest_sha256"] = _stable_json_hash(
        {k: v for k, v in native_manifest.items()
         if k not in ("manifest_sha256", "written_at_unix")})
    _write_json(native_manifest_path, native_manifest)

    outputs = {"instances_manifest": native_manifest_path,
               "dataset": dataset, "caches": {}}
    for T in target_Ts:
        ds_dir = os.path.join(out_dir, f"T{T}", dataset)
        manifest_path = os.path.join(ds_dir, "manifest.json")
        if os.path.exists(manifest_path) and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing sequence cache {ds_dir}; "
                f"pass overwrite=True or choose a new out_dir")
        os.makedirs(ds_dir, exist_ok=True)
        X_list = arrays_by_T[T]["X"]
        V_list = arrays_by_T[T]["V"]
        X = np.stack(X_list, axis=0).astype(np.float32, copy=False) \
            if X_list else np.zeros((0, T, 2, H, W), np.float32)
        V = np.stack(V_list, axis=0).astype(np.uint8, copy=False) \
            if V_list else np.zeros((0, T, 2, H, W), np.uint8)
        np.save(os.path.join(ds_dir, "X.npy"), X)
        np.save(os.path.join(ds_dir, "V.npy"), V)
        meta_list = arrays_by_T[T]["records_meta"]
        inst_meta_path = os.path.join(ds_dir, f"instances_T{T}.json")
        _write_json(inst_meta_path, {
            "schema": INSTANCE_MANIFEST_SCHEMA,
            "task_version": TASK_VERSION,
            "registration_schema": SPECS.REGISTRATION_SCHEMA,
            "required_instance_registration_fields": list(
                SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
            **model_visible,
            "target_T": T,
            "dataset": dataset,
            "instances": meta_list,
        })
        # Numeric meta.npz arrays
        ids = np.asarray([m["instance_id"] for m in meta_list], dtype="<U128")
        y = np.asarray([int(m["label"]) for m in meta_list], dtype=np.int64)
        class_name = np.asarray([str(m["class_name"]) for m in meta_list],
                                dtype="<U64")
        class_key = np.asarray([str(m["class_key"]) for m in meta_list],
                               dtype="<U32")
        subject = np.asarray([str(m["subject"]) for m in meta_list],
                             dtype="<U16")
        domain = subject.copy()
        session = np.asarray([str(m.get("session", "not_recorded"))
                              for m in meta_list], dtype="<U64")
        recording_id = np.asarray(
            [str(m.get("recording_id", "not_recorded")) for m in meta_list],
            dtype="<U128")
        wear_condition = np.asarray(
            [str(m.get("wear_condition", "not_recorded"))
             for m in meta_list], dtype="<U64")
        trial = np.asarray([str(m.get("trial", "not_recorded"))
                            for m in meta_list], dtype="<U32")
        model_visible_duration = np.asarray(
            [bool((m.get("model_visible_duration") or {}).get(
                "visible", False)) for m in meta_list], dtype=bool)
        model_visible_time_coords = np.asarray(
            [bool((m.get("model_visible_time_coords") or {}).get(
                "visible", False)) for m in meta_list], dtype=bool)
        N_native_arr = np.asarray([m["N_native"] for m in meta_list],
                                  dtype=np.int64)
        native_hz_arr = np.asarray([m["native_hz"] for m in meta_list],
                                   dtype=np.float64)
        native_start_arr = np.asarray([m["native_start"] for m in meta_list],
                                      dtype=np.float64)
        native_last_arr = np.asarray(
            [m["native_last_timestamp"] for m in meta_list], dtype=np.float64)
        dur_arr = np.asarray([m["duration_support_sec"] for m in meta_list],
                             dtype=np.float64)
        target_T_arr = np.full(len(meta_list), int(T), dtype=np.int64)
        eff_arr = np.asarray([m["effective_hz"] for m in meta_list],
                             dtype=np.float64)
        valid_frac = np.asarray(
            [m["validity"]["native_valid_fraction"] for m in meta_list],
            dtype=np.float64)
        diag_keys = [
            "identity_T_eq_N", "dc_max_abs_error", "dc_max_rel_error",
            "l2_rel_change", "fft_vs_linear_ref_rel_rmse",
            "edge_fft_vs_linear_ref_rel_rmse",
            "periodic_edge_jump_native", "periodic_edge_jump_adapted",
            "roundtrip_rmse_rel",
        ]
        meta_arrays = {
            "instance_id": ids, "y": y, "label": y,
            "class_name": class_name, "class_key": class_key,
            "subject": subject, "domain": domain, "session": session,
            "recording_id": recording_id, "wear_condition": wear_condition,
            "trial": trial,
            "model_visible_duration": model_visible_duration,
            "model_visible_time_coords": model_visible_time_coords,
            "N_native": N_native_arr, "native_hz": native_hz_arr,
            "native_start": native_start_arr,
            "native_last_timestamp": native_last_arr,
            "duration_support_sec": dur_arr,
            "target_T": target_T_arr, "effective_hz": eff_arr,
            "native_valid_fraction": valid_frac,
            "resample_method": np.asarray(
                [str(RESAMPLE_METHOD)] * len(meta_list), dtype="<U64"),
            "split_group": np.asarray(
                [str(m["split_group"]) for m in meta_list], dtype="<U128"),
        }
        for k in diag_keys:
            vals = []
            for m in meta_list:
                d = m.get("resample_diagnostics") or {}
                v = d.get(k)
                vals.append(np.nan if v is None else float(v))
            meta_arrays[f"diag_{k}"] = np.asarray(vals, dtype=np.float64)
        # dataset-specific convenient arrays
        if dataset == "TactileSelfAction":
            meta_arrays["action_code"] = np.asarray(
                [str(m.get("condition", {}).get("action", ""))
                 for m in meta_list], dtype="<U8")
            meta_arrays["date"] = np.asarray(
                [str(m.get("condition", {}).get("date", ""))
                 for m in meta_list], dtype="<U16")
            meta_arrays["rep"] = np.asarray(
                [str(m.get("condition", {}).get("rep", ""))
                 for m in meta_list], dtype="<U8")
        elif dataset == "TactileUnderPressureAction":
            meta_arrays["sequence"] = np.asarray(
                [str(m.get("condition", {}).get("sequence", ""))
                 for m in meta_list], dtype="<U48")
            meta_arrays["insole_size"] = np.asarray(
                [int(m.get("source_metadata", {}).get("insole_size") or -1)
                 for m in meta_list], dtype=np.int64)
            meta_arrays["weight_kg"] = np.asarray(
                [float(m.get("source_metadata", {}).get("weight_kg") or np.nan)
                 for m in meta_list], dtype=np.float32)
        else:
            meta_arrays["condition"] = np.asarray(
                [str(m.get("condition", {}).get("condition", ""))
                 for m in meta_list], dtype="<U16")
            meta_arrays["video_exists"] = np.asarray(
                [bool(m.get("source_metadata", {}).get("video_exists"))
                 for m in meta_list], dtype=bool)
        np.savez(os.path.join(ds_dir, "meta.npz"), **meta_arrays)

        manifest = {
            "schema": SEQUENCE_CACHE_SCHEMA,
            "cache_version": 2,
            "protocol_version": PROTOCOL_VERSION,
            "task_version": TASK_VERSION,
            "registration_schema": SPECS.REGISTRATION_SCHEMA,
            "required_instance_registration_fields": list(
                SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
            "instance_registration": SPECS.instance_registration_block(dataset),
            **model_visible,
            "task_id": card.get("task_id"),
            "task_card_path": card_path,
            "task_card_sha256": card_hash,
            "task_card_status": card.get("status"),
            "task_card_boundary_verified": bool(
                (card.get("instance_boundary_source") or {}).get("verified")
                if isinstance(card.get("instance_boundary_source"), dict)
                else False),
            "dataset": dataset,
            "task_type": "sequence_level_classification",
            "unit_of_observation": card.get("unit_of_observation"),
            "input_shape": [int(T), 2, int(H), int(W)],
            "num_classes": int(len(class_list)),
            "classes": class_list,
            "class_keys": class_key_list,
            "environments": sorted({str(m["subject"]) for m in meta_list},
                                   key=_subject_sort_key),
            "n_instances": int(len(meta_list)),
            "n_source_included_instances": int(len(records_all)),
            "subset_selection": {"max_instances": max_instances,
                                 "instance_ids": instance_ids},
            "target_T": int(T),
            "resample_method": RESAMPLE_METHOD,
            "resample_axis": 0,
            "resample_library_version": _scipy_version(),
            "resample_parameters": {"window": None, "domain": "time"},
            "time_mapping": {
                "support_convention": "half-open [a_n, a_n+D_n), "
                                      "D_n=N_n*delta_t_n",
                "native_sample_times": "t_i = native_start + i*D_n/N_n",
                "target_sample_times": "t_bar_j = native_start + "
                                       "j*D_n/target_T",
                "effective_hz": "target_T / D_n",
                "shared_mapping_all_feet_and_cells": True,
                "nearest_binary_indices": "clip(round(j*N_n/target_T), "
                                          "0, N_n-1)",
            },
            "invariants": {
                "no_spatial_interpolation": True,
                "no_amplitude_unit_change": True,
                "no_auto_normalization_or_zscore": True,
                "no_negative_clipping": True,
                "no_0.5s_window_fallback": True,
                "invalid_not_zero_filled_as_valid_for_fft": True,
                "binary_masks_not_fft": True,
                "static_lowdim_not_expanded_to_T": True,
            },
            "source": {
                "dataset_root": rec_info["source_root"],
                "instances_manifest": native_manifest_path,
                "instances_manifest_sha256":
                    native_manifest["manifest_sha256"],
                "instances_T_json": f"instances_T{T}.json",
                "instances_T_n": len(meta_list),
            },
            "dimensions": [int(T), 2, int(H), int(W)],
            "dtype": "float32",
            "legacy_window_cache_compatible": OLD_WINDOW_CACHE_COMPATIBLE,
            "normalization_applied_to_input": None,
            "notes": "complete instance native sequences adapted to fixed T "
                     "by FFT resample along shared time axis; duration D_n "
                     "preserved in meta/manifest; old 0.5 s cache untouched",
            "config": {
                "target_T": int(T),
                "resample_method": RESAMPLE_METHOD,
                "resample_library": "scipy",
                "scipy_version": _scipy_version(),
                "numpy_version": np.__version__,
                "compute_roundtrip_diagnostics": bool(compute_roundtrip),
                "source_fingerprints_sha256": bool(compute_source_sha256),
                "build_elapsed_sec": float(time.time() - t_start),
                "adaptation_time_sec_by_T": {
                    str(k): float(v) for k, v in native_times.items()},
                "diagnostics_time_sec_by_T": {
                    str(k): float(v) for k, v in native_diag_times.items()},
            },
        }
        manifest["manifest_sha256"] = _stable_json_hash(
            {k: v for k, v in manifest.items()
             if k not in ("manifest_sha256",)})
        _write_json(manifest_path, manifest)
        outputs["caches"][T] = {
            "dir": ds_dir, "manifest_path": manifest_path,
            "instances_json": inst_meta_path, "manifest": manifest,
        }
    return outputs


def _scipy_version():
    try:
        import scipy
        return str(scipy.__version__)
    except Exception:
        return None


class SequenceCache:
    """Read-only loader for a fixed-T complete-sequence cache directory."""

    def __init__(self, cache_dir: str, verify_hash: bool = True):
        self.cache_dir = os.path.abspath(cache_dir)
        manifest_path = os.path.join(self.cache_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"Missing sequence cache manifest {manifest_path}")
        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("schema") != SEQUENCE_CACHE_SCHEMA:
            raise ValueError(
                f"{manifest_path}: schema {self.manifest.get('schema')!r} "
                f"is not {SEQUENCE_CACHE_SCHEMA!r}; legacy window cache is "
                f"not compatible")
        if verify_hash and "manifest_sha256" in self.manifest:
            got = _stable_json_hash(
                {k: v for k, v in self.manifest.items()
                 if k not in ("manifest_sha256",)})
            if got != self.manifest["manifest_sha256"]:
                raise ValueError(
                    f"Sequence cache manifest hash mismatch in "
                    f"{manifest_path}: stored="
                    f"{self.manifest['manifest_sha256']} recomputed={got}")
        self.dataset = self.manifest["dataset"]
        self.task_version = self.manifest["task_version"]
        self.target_T = int(self.manifest["target_T"])
        self.input_shape = tuple(self.manifest["input_shape"])
        self.classes = list(self.manifest.get("classes", []))
        self.class_keys = list(self.manifest.get("class_keys", []))
        self.num_classes = int(self.manifest["num_classes"])
        self.environments = list(self.manifest.get("environments", []))
        self.method = self.manifest.get("resample_method",
                                        RESAMPLE_METHOD)
        inst_json = os.path.join(
            self.cache_dir,
            self.manifest.get("source", {}).get(
                "instances_T_json", f"instances_T{self.target_T}.json"))
        if os.path.exists(inst_json):
            with open(inst_json, encoding="utf-8") as f:
                self.instances = json.load(f).get("instances", [])
        else:
            self.instances = []
        self.instance_manifest_path = inst_json
        meta_npz = np.load(os.path.join(self.cache_dir, "meta.npz"),
                           allow_pickle=True)
        self.meta = {k: meta_npz[k] for k in meta_npz.files}
        meta_npz.close()
        self.X = np.load(os.path.join(self.cache_dir, "X.npy"),
                         mmap_mode="r")
        V_path = os.path.join(self.cache_dir, "V.npy")
        self.V = (np.load(V_path, mmap_mode="r")
                  if os.path.exists(V_path) else None)
        if tuple(self.X.shape[1:]) != self.input_shape:
            raise ValueError(
                f"{self.cache_dir}: X shape {self.X.shape} != manifest "
                f"input_shape {self.input_shape}")
        if int(self.X.shape[0]) != int(self.manifest["n_instances"]):
            raise ValueError(
                f"{self.cache_dir}: X instances {self.X.shape[0]} != "
                f"manifest {self.manifest['n_instances']}")

    def __len__(self):
        return int(self.X.shape[0])

    def metadata(self, idx: int) -> dict:
        if self.instances:
            return dict(self.instances[int(idx)])
        return {"instance_id": str(self.meta["instance_id"][int(idx)])}

    def get(self, idx: int, with_valid: bool = True):
        idx = int(idx)
        x = np.array(self.X[idx], dtype=np.float32, copy=True)
        if with_valid:
            if self.V is not None:
                v = np.asarray(self.V[idx], dtype=bool)
            else:
                v = np.ones(x.shape, dtype=bool)
            return x, v
        return x

    def get_duration(self, idx: int) -> float:
        return float(self.meta["duration_support_sec"][int(idx)])

    def get_many(self, indices, with_valid: bool = False):
        idx = np.asarray(indices, dtype=np.int64)
        X = np.asarray(self.X[idx], dtype=np.float32)
        if not with_valid:
            return X
        V = (np.asarray(self.V[idx], dtype=bool) if self.V is not None
             else np.ones(X.shape, dtype=bool))
        return X, V

    def instance_ids(self):
        if self.instances:
            return [m["instance_id"] for m in self.instances]
        return [str(x) for x in self.meta["instance_id"].tolist()]

    def subset_indices(self, instance_ids):
        ids = self.instance_ids()
        pos = {v: i for i, v in enumerate(ids)}
        missing = [x for x in instance_ids if x not in pos]
        if missing:
            raise KeyError(f"instance_ids not in cache: {missing[:5]}")
        return [pos[x] for x in instance_ids]


def load_sequence_cache(cache_dir: str, verify_hash: bool = True):
    return SequenceCache(cache_dir, verify_hash=verify_hash)


def iter_native_instances(dataset: str, project_root: str | None = None,
                          task_card: dict | None = None,
                          max_instances: int | None = None):
    """Yield (record, loaded_native) for every included complete instance."""
    project_root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    rec_info = build_instance_records(dataset, project_root,
                                      include_excluded=False,
                                      task_card=task_card)
    records = _select_records_subset(rec_info["included"], max_instances)
    for rec in records:
        yield rec, load_native_sequence(rec, project_root)
