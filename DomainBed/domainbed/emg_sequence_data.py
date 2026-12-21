"""EMG complete-sequence data discovery, loading and cache I/O.

EMG-only module implementing the MovePort complete-trial protocol:
  * discover ``data/moveport/extracted/<subject>/<condition>/emg_*.csv``;
  * 92 healthy main action trials (S1-S24 x still/back/forward/halfsquat) are
    the HAR supervision instances (one complete trial = one instance);
  * S25 and gait conditions are excluded and recorded;
  * JSON/CSV text is read exactly into float64 canonical ``[N,2,8]`` arrays;
  * channel mapping is canonical left/right x 8 muscles and verified
    invertible against raw CSV row order;
  * exact raw-value constant-channel detection (``max(r)==min(r)``) is kept
    separate from ``zero_activation`` and from missing values;
  * complete trial files are located on the native 2000 Hz sample-index time
    axis with half-open support duration D_n = N_native / 2000 s.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import time
from collections import OrderedDict

import numpy as np

from domainbed import emg_sequence_specs as SPECS

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_ROOT_REL = os.path.join("data", "moveport", "extracted")
AUDIT_CSV_REL = os.path.join(
    "z_notes", "实验文档", "数据审计", "MovePort_EMG_逐文件审计.csv")
OUTPUT_RUN_REL = os.path.join(
    "experiments", "emg_full_sequence_har_20261220")

_RAW_NAMES = tuple(SPECS.RAW_CHANNEL_NAMES)
_CANON_FLAT_TO_RAW = list(SPECS.CANONICAL_FLAT_TO_RAW_ROW)
# Inverse map raw row -> canonical flat index.
_RAW_TO_CANON_FLAT = tuple(
    int(i) for i in np.argsort(np.asarray(_CANON_FLAT_TO_RAW)))
_RAW_NAMES_TO_ROW = {n: i for i, n in enumerate(_RAW_NAMES)}


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def write_json(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=json_default)


def stable_json_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      default=json_default)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk_size), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(path: str, rows, fieldnames=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        if fieldnames:
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=list(fieldnames)).writeheader()
        return
    fields = list(fieldnames or rows[0].keys())
    seen = set(fields)
    if fieldnames is None:
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    fields.append(k)
                    seen.add(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


# ---------------------------------------------------------------------------
# CSV reading and channel mapping
# ---------------------------------------------------------------------------
def parse_emg_csv(path: str) -> tuple[np.ndarray, list[str]]:
    """Read one transposed MovePort EMG CSV as float64 (16, N) raw row order."""
    names: list[str] = []
    rows: list[np.ndarray] = []
    path = str(path)
    with open(path, "r", newline="") as fh:
        header_line = fh.readline()
        if not header_line:
            raise ValueError(f"empty CSV: {path}")
        header = header_line.rstrip("\r\n").split(",")
        n_header = len(header) - 1
        if n_header <= 0:
            raise ValueError(f"bad header in {path}: {header_line[:80]!r}")
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            comma = line.find(",")
            if comma < 0:
                raise ValueError(f"misshaped row in {path}")
            names.append(line[:comma])
            row = np.fromstring(line[comma + 1:], sep=",", dtype=np.float64)
            rows.append(row)
    if len(rows) != 16:
        raise ValueError(f"{path}: expected 16 channel rows, got {len(rows)}")
    if tuple(names) != _RAW_NAMES:
        raise ValueError(
            f"{path}: channel names differ from registered raw order: "
            f"{names}")
    values = np.vstack(rows)
    if values.shape[1] != n_header:
        raise ValueError(
            f"{path}: header has {n_header} sample columns, data has "
            f"{values.shape[1]}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite values found")
    return values, names


def raw_array_to_canonical(arr_raw: np.ndarray) -> np.ndarray:
    """(16,N) raw CSV row order -> canonical [N,2,8] (left,right)x8 muscles."""
    a = np.asarray(arr_raw, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 16:
        raise ValueError(f"expected (16,N), got {a.shape}")
    n = a.shape[1]
    flat = a[_CANON_FLAT_TO_RAW, :]
    return np.ascontiguousarray(flat.T.reshape(n, 2, 8))


def canonical_to_raw_array(r_canon: np.ndarray) -> np.ndarray:
    """Inverse: [N,2,8] -> raw CSV rows (16,N)."""
    r = np.asarray(r_canon, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (2, 8):
        raise ValueError(f"expected (N,2,8), got {r.shape}")
    n = r.shape[0]
    flat = r.reshape(n, 16)
    inv = np.argsort(np.asarray(_CANON_FLAT_TO_RAW))
    return np.ascontiguousarray(flat[:, inv].T)


def channel_mapping_record() -> dict:
    return {
        "raw_channel_names": list(_RAW_NAMES),
        "side_order": list(SPECS.SIDE_ORDER),
        "muscle_order": list(SPECS.MUSCLE_ORDER),
        "raw_rows_to_canonical": {
            "left": list(SPECS.LEFT_RAW_ROWS),
            "right": list(SPECS.RIGHT_RAW_ROWS)},
        "canonical_flat_channel_order":
            list(SPECS.CANONICAL_FLAT_CHANNEL_ORDER),
        "canonical_flat_to_raw_row": list(SPECS.CANONICAL_FLAT_TO_RAW_ROW),
        "invertible": True,
    }


# ---------------------------------------------------------------------------
# Discovery / records
# ---------------------------------------------------------------------------
def _subject_sort_key(subject):
    try:
        return (0, int(subject))
    except (TypeError, ValueError):
        return (1, str(subject))


def discover_emg_files(project_root: str | None = None) -> list[dict]:
    root = os.path.abspath(project_root or PROJECT_ROOT)
    droot = os.path.join(root, DATA_ROOT_REL)
    pattern = os.path.join(droot, "*", "*", "emg_*.csv")
    items = []
    for abs_path in glob.glob(pattern):
        base = os.path.basename(abs_path)
        if not (base.startswith("emg_") and base.endswith(".csv")):
            continue
        cond_dir = os.path.dirname(abs_path)
        subj_dir = os.path.dirname(cond_dir)
        subj_name = os.path.basename(subj_dir)
        condition = os.path.basename(cond_dir)
        if not subj_name.isdigit():
            raise ValueError(f"unexpected subject directory: {subj_dir}")
        subject = int(subj_name)
        suffix = base[len("emg_"):-len(".csv")]
        rel = os.path.relpath(abs_path, root).replace(os.sep, "/")
        items.append({
            "abs_path": abs_path,
            "source_path": abs_path,
            "rel_path": rel,
            "file": base,
            "suffix": suffix,
            "subject_int": subject,
            "subject": f"S{subject}",
            "condition": condition,
            "recording_id": f"{subject}/{condition}/{base}",
            "session": f"S{subject}:{condition}",
            "trial": suffix if suffix else "not_recorded",
        })
    items.sort(key=lambda d: (_subject_sort_key(d["subject_int"]),
                              SPECS.ALL_CONDITIONS.index(d["condition"])
                              if d["condition"] in SPECS.ALL_CONDITIONS
                              else 99,
                              d["suffix"]))
    return items


def classify_file_scope(item: dict) -> dict:
    subj = int(item["subject_int"])
    cond = item["condition"]
    is_action = cond in SPECS.ACTION_CONDITIONS
    is_healthy = subj in SPECS.HEALTHY_MAIN_SUBJECTS
    is_main = bool(is_action and is_healthy)
    is_s17 = bool(is_main and subj in SPECS.COMPLETE_FOUR_CLASS_SUBJECTS)
    reasons = []
    if not is_action:
        reasons.append("excluded_non_action_gait_condition")
    if subj in SPECS.PATHOLOGIC_SUBJECTS:
        reasons.append("excluded_patient_subject_S25")
    return {
        "is_action_condition": bool(is_action),
        "is_healthy_main_action": is_main,
        "in_s1_s17_complete_action": is_s17,
        "is_s25_patient_excluded": bool(subj in SPECS.PATHOLOGIC_SUBJECTS),
        "inclusion_reasons_excluded": reasons,
    }


def build_instance_records(project_root: str | None = None,
                           include_excluded: bool = True):
    """Return {'included': 92 records, 'excluded': 300 records, ...}."""
    root = os.path.abspath(project_root or PROJECT_ROOT)
    files = discover_emg_files(root)
    included, excluded = [], []
    for item in files:
        scope = classify_file_scope(item)
        if scope["is_healthy_main_action"]:
            cond = item["condition"]
            inst_id = (f"{SPECS.DATASET}:{item['subject']}:{cond}:"
                       f"emg_{item['suffix']}")
            rec = {
                "dataset": SPECS.DATASET,
                "task_version": SPECS.TASK_VERSION,
                "instance_id": inst_id,
                "recording_id": item["recording_id"],
                "source_path": item["source_path"],
                "source_rel_path": item["rel_path"],
                "source_files": [item["source_path"]],
                "file": item["file"],
                "subject": item["subject"],
                "subject_int": int(item["subject_int"]),
                "condition": cond,
                "session": item["session"],
                "trial": item["trial"],
                "split_group": inst_id,
                "wear_condition": "not_recorded",
                "wear_condition_separately_recorded": False,
                "label": int(SPECS.LABEL_MAP[cond]),
                "label_id": int(SPECS.LABEL_MAP[cond]),
                "class_index": int(SPECS.LABEL_MAP[cond]),
                "label_name": cond,
                "class_name": cond,
                "class_key": cond,
                "tactile_label_id":
                    int(SPECS.TACTILE_LABEL_ID_BY_EMG_NAME[cond]),
                "is_s25_patient_excluded": False,
                "in_s1_s17_complete_action":
                    bool(scope["in_s1_s17_complete_action"]),
                "source_scope": scope,
                "boundary_source": "complete_emg_csv_trial_file",
                "boundary_status": "frozen_complete_file_boundary",
            }
            included.append(rec)
        elif include_excluded:
            excluded.append({
                **item,
                **scope,
                "exclusion_reason": ";".join(
                    scope["inclusion_reasons_excluded"]),
                "note": "excluded from healthy main action 92-trial task; "
                        "recorded, never zero-filled or fabricated",
            })
    included.sort(key=lambda r: (_subject_sort_key(r["subject_int"]),
                                 SPECS.ACTION_CONDITIONS.index(
                                     r["condition"]),
                                 r["trial"]))
    excluded.sort(key=lambda r: (_subject_sort_key(r["subject_int"]),
                                 SPECS.ALL_CONDITIONS.index(
                                     r["condition"])
                                 if r["condition"] in
                                 SPECS.ALL_CONDITIONS else 99,
                                 r["suffix"]))
    classes = list(SPECS.ACTION_CONDITIONS)
    return {
        "included": included,
        "excluded": excluded,
        "classes": classes,
        "class_keys": classes,
        "source_root": os.path.join(root, DATA_ROOT_REL),
        "n_files_discovered": len(files),
    }


def missing_posture_cells(records=None) -> dict:
    root = os.path.abspath(PROJECT_ROOT)
    recs = records if records is not None else build_instance_records(
        root)["included"]
    present = {(r["subject_int"], r["condition"]) for r in recs}
    missing = {}
    for s in SPECS.HEALTHY_MAIN_SUBJECTS:
        miss = [c for c in SPECS.ACTION_CONDITIONS
                if (s, c) not in present]
        if miss:
            missing[f"S{s}"] = miss
    return missing


def audit_summary_from_csv(project_root: str | None = None) -> dict:
    root = os.path.abspath(project_root or PROJECT_ROOT)
    p = os.path.join(root, AUDIT_CSV_REL)
    rows = []
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    main = [r for r in rows
            if r.get("condition") in SPECS.ACTION_CONDITIONS
            and int(r.get("subject", -1)) in SPECS.HEALTHY_MAIN_SUBJECTS]
    s17 = [r for r in main
           if int(r["subject"]) in SPECS.COMPLETE_FOUR_CLASS_SUBJECTS]
    per_class = {c: sum(1 for r in main if r["condition"] == c)
                 for c in SPECS.ACTION_CONDITIONS}
    per_subject_class = {}
    for r in main:
        key = f"S{r['subject']}:{r['condition']}"
        per_subject_class[key] = per_subject_class.get(key, 0) + 1
    multi = {k: v for k, v in per_subject_class.items() if v > 1}
    const_rows = [r for r in main
                  if str(r.get("constant_channel_affected", "0")) == "1"]
    high_rows = [r for r in main
                 if float(r.get("max_uV", 0.0)) >=
                 SPECS.HIGH_ABS_THRESHOLD_UV
                 or float(r.get("min_uV", 0.0)) <=
                 -SPECS.HIGH_ABS_THRESHOLD_UV]
    return {
        "audit_csv": AUDIT_CSV_REL,
        "n_files_audited": len(rows),
        "n_total_frames_audited": int(sum(int(r["n_frames"]) for r in rows))
        if rows else None,
        "total_duration_s_audited":
            float(sum(float(r["duration_s_at_2000hz"]) for r in rows))
            if rows else None,
        "healthy_main_action_s1_s24": {
            "n_trials": len(main),
            "per_class_counts": per_class,
            "multi_trial_subject_posture_units": multi,
            "missing_postures_actual_directories":
                missing_posture_cells(build_instance_records(root)["included"]),
        },
        "complete_four_class_s1_s17": {
            "n_trials": len(s17),
            "subjects": 17,
        },
        "s25_patient_separate": True,
        "constant_channel_affected_main_trials": {
            "n_trials": len(const_rows),
            "paths": [r["path"] for r in const_rows],
            "detail": (
                "S3 L_IL (-3299.899 uV) 5 main trials and S20 R_LG "
                "(-13.394 uV) 4 main trials; flagged constant_zero_variance, "
                "not imputed"),
        },
        "high_abs_ge_3200_main_trials": {
            "n_trials": len(high_rows),
            "threshold_uV": SPECS.HIGH_ABS_THRESHOLD_UV,
            "handling": "high_abs_flag recorded per sample; values kept "
                        "unclipped in main analysis",
        },
        "no_nan_inf_audited": True,
        "fs_hz": SPECS.FS_HZ,
        "source_unit": "uV (README Microvolts; raw values unchanged)",
    }


# ---------------------------------------------------------------------------
# Native trial loading
# ---------------------------------------------------------------------------
def canonical_constant_mask(r_raw: np.ndarray) -> np.ndarray:
    r = np.asarray(r_raw, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (2, 8) or r.shape[0] < 1:
        raise ValueError(f"expected non-empty (N,2,8), got {r.shape}")
    return np.max(r, axis=0) == np.min(r, axis=0)


def load_trial(record_or_path, project_root: str | None = None) -> dict:
    """Load one complete native EMG trial as canonical [N,2,8] float64."""
    root = os.path.abspath(project_root or PROJECT_ROOT)
    if isinstance(record_or_path, dict):
        rec = record_or_path
        path = rec.get("source_path")
        if not path or not os.path.isabs(path):
            rel = rec.get("source_rel_path") or path
            path = os.path.join(root, rel)
    else:
        path = str(record_or_path)
        rec = None
        if not os.path.isabs(path):
            cand = os.path.join(root, path)
            if os.path.exists(cand):
                path = cand
            else:
                path = os.path.join(root, DATA_ROOT_REL, path)
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"EMG trial file missing: {path}")
    arr_raw, names = parse_emg_csv(path)  # (16,N) float64 raw row order
    r = raw_array_to_canonical(arr_raw)   # (N,2,8)
    # Verify channel mapping is exactly invertible.
    back = canonical_to_raw_array(r)
    if not np.array_equal(back, arr_raw):
        raise ValueError(f"{path}: channel mapping inversion failed")
    N = int(r.shape[0])
    const_mask = canonical_constant_mask(r)
    const_values = np.full((2, 8), np.nan, dtype=np.float64)
    if np.any(const_mask):
        const_values[const_mask] = r[0][const_mask]
    high_abs_flag = np.abs(r) >= SPECS.HIGH_ABS_THRESHOLD_UV
    parts = path.split(os.sep)
    condition = parts[-2]
    subject_int = int(parts[-3])
    base = parts[-1]
    suffix = base[len("emg_"):-len(".csv")]
    meta = {
        "N_native": N,
        "native_hz": float(SPECS.FS_HZ),
        "native_start": 0.0,
        "native_start_clock": "sequence_local_sample_index_s",
        "native_last_timestamp": float((N - 1) / SPECS.FS_HZ),
        "duration_support_sec": float(N / SPECS.FS_HZ),
        "endpoint_difference_sec": float((N - 1) / SPECS.FS_HZ),
        "raw_unit": "uV",
        "field_unit": "uV",
        "layout": [2, 8],
        "native_layout": (
            "CSV transposed (16 channel rows x N sample columns) -> raw "
            "row name mapping to canonical [N,2,8] = (left,right) x "
            "(Vlat,RF,ST,TA,MG,LG,SOL,IL)"),
        "validity_rule": (
            "finite raw float64 samples; NaN/Inf rejected (audit confirms "
            "none in 392 files); no clipping, no interpolation, no 0.5 s "
            "windowing"),
        "native_valid_all": True,
        "native_valid_fraction": 1.0,
        "constant_zero_variance": const_mask,
        "constant_values_uV": const_values,
        "n_constant_channels": int(np.count_nonzero(const_mask)),
        "high_abs_sample_count": int(np.count_nonzero(high_abs_flag)),
        "high_abs_any": bool(np.any(high_abs_flag)),
        "file_bytes": int(os.path.getsize(path)),
        "source_metadata": {
            "file": base,
            "suffix": suffix,
            "condition": condition,
            "subject_int": subject_int,
            "n_channels": 16,
            "n_samples": N,
            "channel_names_raw": list(names),
            "constant_channel_indices_canonical":
                [[int(i), int(j)] for i, j in
                 np.argwhere(const_mask).tolist()],
            "raw_min_uV": float(np.min(r)),
            "raw_max_uV": float(np.max(r)),
            "raw_mean_uV": float(np.mean(r)),
            "raw_std_uV": float(np.std(r)),
        },
    }
    return {
        "record": rec,
        "dataset": SPECS.DATASET,
        "path": path,
        "r": r,
        "raw_input": r,
        "V": np.ones(r.shape, dtype=bool),
        "meta": meta,
    }


def source_fingerprints(record: dict, compute_sha256: bool = True) -> dict:
    files = list(record.get("source_files") or [])
    if not files and record.get("source_path"):
        files = [record["source_path"]]
    out = {}
    agg = []
    for p in files:
        if not p or not os.path.exists(p):
            out[p] = {"exists": False}
            continue
        info = {"exists": True, "bytes": int(os.path.getsize(p))}
        if compute_sha256:
            info["sha256"] = sha256_file(p)
        out[p] = info
        agg.append(info.get("sha256") or f"bytes:{info['bytes']}")
    aggregate = hashlib.sha256("|".join(agg).encode("utf-8")).hexdigest()
    return {"files": out, "aggregate_sha256": aggregate}


def build_instance_metadata(record: dict, loaded_meta: dict, *,
                            target_T: int | None = None,
                            resample_diagnostics: dict | None = None,
                            source_fingerprints: dict | None = None,
                            extra: dict | None = None) -> dict:
    N = int(loaded_meta["N_native"])
    hz = float(loaded_meta["native_hz"])
    start = float(loaded_meta["native_start"])
    D = float(loaded_meta["duration_support_sec"])
    T = None if target_T is None else int(target_T)
    eff = None if T is None else float(T / D)
    method = None if T is None else SPECS.RESAMPLE_METHOD
    reg = SPECS.registration_fields_from_record(record)
    const = loaded_meta.get("constant_zero_variance")
    const_indices = ([[int(i), int(j)] for i, j in
                      np.argwhere(np.asarray(const)).tolist()]
                     if const is not None else [])
    validity = {
        "native_valid_all": bool(loaded_meta.get("native_valid_all", True)),
        "native_valid_fraction": float(
            loaded_meta.get("native_valid_fraction", 1.0)),
        "rule": loaded_meta.get("validity_rule"),
        "fft_requires_complete_validity": True,
        "missing_never_zero_filled_as_valid": True,
        "constant_zero_variance_channels": const_indices,
        "n_constant_channels": int(loaded_meta.get("n_constant_channels",
                                                   0)),
        "constant_zero_variance_distinct_from_zero_activation": True,
        "high_abs_threshold_uV": SPECS.HIGH_ABS_THRESHOLD_UV,
        "high_abs_sample_count": int(
            loaded_meta.get("high_abs_sample_count", 0)),
        "high_abs_any": bool(loaded_meta.get("high_abs_any", False)),
    }
    meta = {
        "instance_id": record["instance_id"],
        "dataset": SPECS.DATASET,
        "task_id": SPECS.TASK_ID,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "subject": record.get("subject"),
        "subject_int": int(record.get("subject_int",
                                      str(record.get("subject", "")).lstrip(
                                          "S") or -1)),
        "condition": record.get("condition"),
        "class_key": record.get("class_key"),
        "class_name": record.get("class_name"),
        "class_index": int(record.get("class_index", -1)),
        "label": int(record.get("label", -1)),
        "label_id": int(record.get("label_id", record.get("label", -1))),
        "label_name": record.get("label_name", record.get("class_name")),
        "tactile_label_id": int(record.get("tactile_label_id", -1)),
        "split_group": reg.get("split_group", record["instance_id"]),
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
        "source_path": record.get("source_path"),
        "source_rel_path": record.get("source_rel_path"),
        "source_files": list(record.get("source_files", [])),
        "boundary_source": record.get("boundary_source"),
        "boundary_status": record.get("boundary_status"),
        "N_native": N,
        "native_hz": hz,
        "native_start": start,
        "native_start_clock": loaded_meta.get("native_start_clock"),
        "native_last_timestamp": float(loaded_meta["native_last_timestamp"]),
        "duration_support_sec": D,
        "endpoint_difference_sec": float(
            loaded_meta.get("endpoint_difference_sec", (N - 1) / hz)),
        "target_T": T,
        "effective_hz": eff,
        "resample_method": method,
        "time_mapping": SPECS.time_mapping_block(N, hz, start, T),
        "validity": validity,
        "native_layout": loaded_meta.get("layout"),
        "raw_unit": loaded_meta.get("raw_unit"),
        "field_unit": loaded_meta.get("field_unit"),
        "source_metadata": loaded_meta.get("source_metadata", {}),
        "model_visible_information": SPECS.model_visible_information_block(),
    }
    meta.update(SPECS.model_visible_information_block())
    if source_fingerprints is not None:
        meta["source_hash"] = source_fingerprints.get("aggregate_sha256")
        meta["source_files_fingerprints"] = source_fingerprints
    if resample_diagnostics is not None:
        meta["resample_diagnostics"] = resample_diagnostics
    if extra:
        meta.update(extra)
    return meta


# ---------------------------------------------------------------------------
# Artifact index / task card writing
# ---------------------------------------------------------------------------
def write_instance_artifacts(out_dir: str, project_root: str | None = None,
                             compute_sha256: bool = True) -> dict:
    root = os.path.abspath(project_root or PROJECT_ROOT)
    rec_info = build_instance_records(root, include_excluded=True)
    included = rec_info["included"]
    excluded = rec_info["excluded"]
    audit_summary = audit_summary_from_csv(root)
    card = SPECS.build_task_card(root, audit_summary)
    card_path = os.path.join(out_dir, "task_cards",
                             f"{SPECS.DATASET}_task_card.json")
    card = SPECS.save_task_card(card_path, card)

    rows = []
    for rec in included:
        fps = source_fingerprints(rec, compute_sha256=compute_sha256)
        rows.append({
            "instance_id": rec["instance_id"],
            "recording_id": rec["recording_id"],
            "source_path": rec["source_rel_path"],
            "source_abs_path": rec["source_path"],
            "source_sha256": fps.get("aggregate_sha256"),
            "file_bytes": next(iter(fps["files"].values())).get("bytes")
            if fps.get("files") else None,
            "subject": rec["subject"],
            "subject_int": rec["subject_int"],
            "condition": rec["condition"],
            "session": rec["session"],
            "trial": rec["trial"],
            "split_group": rec["split_group"],
            "wear_condition": rec["wear_condition"],
            "label_id": rec["label_id"],
            "label_name": rec["label_name"],
            "class_name": rec["class_name"],
            "class_index": rec["class_index"],
            "tactile_label_id": rec["tactile_label_id"],
            "in_s1_s17_complete_action":
                rec["in_s1_s17_complete_action"],
            "target_T": SPECS.DEFAULT_TARGET_T,
            "resample_method": SPECS.RESAMPLE_METHOD,
            "native_hz": SPECS.FS_HZ,
            "native_start": 0.0,
            "boundary_source": rec["boundary_source"],
            "boundary_status": rec["boundary_status"],
        })
    # Add native shape/duration facts from audit CSV if available for speed.
    audit_path = os.path.join(root, AUDIT_CSV_REL)
    audit_by_rel = {}
    if os.path.exists(audit_path):
        with open(audit_path, newline="", encoding="utf-8") as f:
            for ar in csv.DictReader(f):
                audit_by_rel[ar["path"]] = ar
    for row in rows:
        ar = audit_by_rel.get(row["source_path"])
        row["N_native"] = int(ar["n_frames"]) if ar else None
        row["duration_support_sec"] = (
            float(ar["n_frames"]) / SPECS.FS_HZ if ar else None)
        row["endpoint_difference_sec"] = (
            (int(ar["n_frames"]) - 1) / SPECS.FS_HZ if ar else None)
        row["constant_channel_affected"] = (
            int(ar.get("constant_channel_affected", 0)) if ar else None)
        row["high_abs_observed_in_file"] = (
            bool(float(ar["max_uV"]) >= SPECS.HIGH_ABS_THRESHOLD_UV or
                 float(ar["min_uV"]) <= -SPECS.HIGH_ABS_THRESHOLD_UV)
            if ar else None)
    idx_path = os.path.join(out_dir, "artifacts", "instance_index_main.csv")
    write_csv(idx_path, rows)
    exc_rows = [{
        "source_path": e["rel_path"], "subject": e["subject"],
        "condition": e["condition"], "trial": e["suffix"],
        "exclusion_reason": e["exclusion_reason"],
        "is_action_condition": e["is_action_condition"],
        "is_s25_patient_excluded": e["is_s25_patient_excluded"],
    } for e in excluded]
    exc_path = os.path.join(out_dir, "artifacts",
                            "excluded_trials.csv")
    write_csv(exc_path, exc_rows)
    missing = missing_posture_cells(included)
    missing_path = os.path.join(out_dir, "artifacts",
                                "missing_posture_cells.json")
    write_json(missing_path, {
        "schema": "emg_sequence_missing_posture_cells/v1",
        "rule": "actual directories only; missing subject x posture cells are "
                "not fabricated or zero-filled",
        "healthy_S1_S24_missing": missing,
        "expected_S1_S17_complete_four_class": [],
    })
    summary = {
        "dataset": SPECS.DATASET,
        "task_version": SPECS.TASK_VERSION,
        "task_card_path": card_path,
        "task_card_sha256": SPECS.task_card_hash_of(card),
        "task_card_valid": bool(card.get("task_card_validation", {}).get(
            "valid")),
        "n_included_instances": len(included),
        "n_excluded_files": len(excluded),
        "n_s1_s17_instances": sum(
            1 for r in included if r["in_s1_s17_complete_action"]),
        "instance_index_csv": idx_path,
        "excluded_trials_csv": exc_path,
        "missing_posture_cells_json": missing_path,
        "audit_summary": audit_summary,
    }
    summary_path = os.path.join(out_dir, "artifacts",
                                "instance_index_summary.json")
    write_json(summary_path, summary)
    return {
        "records_included": included,
        "records_excluded": excluded,
        "task_card": card,
        "task_card_path": card_path,
        "task_card_sha256": SPECS.task_card_hash_of(card),
        "index_rows": rows,
        "index_csv": idx_path,
        "excluded_csv": exc_path,
        "missing_json": missing_path,
        "summary": summary,
        "summary_path": summary_path,
    }


# ---------------------------------------------------------------------------
# Sequence cache reader
# ---------------------------------------------------------------------------
class EmgSequenceCache:
    """Read-only loader for an EMG complete-sequence component cache."""

    def __init__(self, cache_dir: str, verify_hash: bool = True):
        self.cache_dir = os.path.abspath(cache_dir)
        mp = os.path.join(self.cache_dir, "manifest.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"Missing EMG sequence cache manifest {mp}")
        with open(mp, encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("schema") != SPECS.CACHE_SCHEMA:
            raise ValueError(
                f"{mp}: schema {self.manifest.get('schema')!r} is not "
                f"{SPECS.CACHE_SCHEMA!r}")
        if verify_hash and "manifest_sha256" in self.manifest:
            got = stable_json_hash(
                {k: v for k, v in self.manifest.items()
                 if k != "manifest_sha256"})
            if got != self.manifest["manifest_sha256"]:
                raise ValueError(
                    f"Cache manifest hash mismatch in {mp}: "
                    f"stored={self.manifest['manifest_sha256']} "
                    f"recomputed={got}")
        self.dataset = self.manifest["dataset"]
        self.task_version = self.manifest["task_version"]
        self.target_T = int(self.manifest["target_T"])
        self.classes = list(self.manifest.get("classes", []))
        self.num_classes = int(self.manifest.get("num_classes", 4))
        self.environments = list(self.manifest.get("environments", []))
        self.components = dict(self.manifest.get("components", {}))
        self.component_ids = list(self.components.keys())
        self.treatments = dict(self.manifest.get("treatments", {}))
        inst_json = os.path.join(
            self.cache_dir, "instances_T%d.json" % self.target_T)
        if not os.path.exists(inst_json):
            inst_json = os.path.join(
                self.cache_dir,
                self.manifest.get("instances_file",
                                  f"instances_T{self.target_T}.json"))
        with open(inst_json, encoding="utf-8") as f:
            self.instance_manifest = json.load(f)
        self.instances = list(self.instance_manifest.get("instances", []))
        self.instance_manifest_path = inst_json
        meta_npz = np.load(os.path.join(self.cache_dir, "meta.npz"),
                           allow_pickle=True)
        self.meta = {k: meta_npz[k] for k in meta_npz.files}
        meta_npz.close()
        self.refs = {}
        rp = os.path.join(self.cache_dir, "refs.npz")
        if os.path.exists(rp):
            z = np.load(rp, allow_pickle=True)
            self.refs = {k: z[k] for k in z.files}
            z.close()
        self.sensor = {}
        sp = os.path.join(self.cache_dir, "sensor.npz")
        if os.path.exists(sp):
            z = np.load(sp, allow_pickle=True)
            self.sensor = {k: z[k] for k in z.files}
            z.close()
        self._mmap = {}
        self._treat_mmap = {}

    def __len__(self):
        return len(self.instances)

    def instance_ids(self):
        return [m["instance_id"] for m in self.instances]

    def metadata(self, idx: int) -> dict:
        return dict(self.instances[int(idx)])

    def _component_paths(self, component_id: str):
        spec = self.components[component_id]
        base = os.path.join(self.cache_dir, spec.get("path", ""))
        return (os.path.join(base, spec.get("X_file", "X.npy")),
                os.path.join(base, spec.get("V_file", "V.npy")))

    def _load_mm(self, component_id: str):
        if component_id not in self._mmap:
            xp, vp = self._component_paths(component_id)
            self._mmap[component_id] = (np.load(xp, mmap_mode="r"),
                                        np.load(vp, mmap_mode="r"))
        return self._mmap[component_id]

    def get_component(self, component_id: str, indices=None,
                      with_valid: bool = True):
        if isinstance(indices, (int, np.integer)):
            indices = [int(indices)]
        xm, vm = self._load_mm(component_id)
        if indices is None:
            X = np.asarray(xm)
            V = np.asarray(vm).astype(bool) if with_valid else None
        else:
            idx = np.asarray(indices, dtype=np.int64)
            X = np.asarray(xm[idx])
            V = np.asarray(vm[idx]).astype(bool) if with_valid else None
        return (X, V) if with_valid else X

    def spec(self, component_id: str) -> dict:
        return dict(self.components[component_id])

    def treatment_paths(self, component_id: str, treatment_id: str):
        key = f"{component_id}__{treatment_id}"
        trec = self.treatments[key]
        base = os.path.join(self.cache_dir, trec["path"])
        return (os.path.join(base, trec.get("X_file", "X.npy")),
                os.path.join(base, trec.get("V_file", "V.npy")))

    def get_treatment(self, component_id: str, treatment_id: str,
                      indices=None, with_valid: bool = True):
        key = f"{component_id}__{treatment_id}"
        if key not in self._treat_mmap:
            xp, vp = self.treatment_paths(component_id, treatment_id)
            self._treat_mmap[key] = (np.load(xp, mmap_mode="r"),
                                     np.load(vp, mmap_mode="r"))
        xm, vm = self._treat_mmap[key]
        if indices is None:
            X = np.asarray(xm)
            V = np.asarray(vm).astype(bool) if with_valid else None
        else:
            idx = np.asarray(indices, dtype=np.int64)
            X = np.asarray(xm[idx])
            V = np.asarray(vm[idx]).astype(bool) if with_valid else None
        return (X, V) if with_valid else X

    def instance_metadata_by_id(self, instance_id: str) -> dict:
        for m in self.instances:
            if m["instance_id"] == instance_id:
                return dict(m)
        raise KeyError(instance_id)
