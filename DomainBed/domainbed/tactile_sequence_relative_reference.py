"""Loader/verifier for the per-session bilateral-support relative QS reference.

The new reference is produced by
``experiments/relative_quasi_static_reference_analysis/outputs/``
``bilateral_support_relative_qs``:

* ``session_reference_index.csv``: one row per session (available or missing),
  containing the selected window frames/time, status and explicit
  ``missing_reason``;
* ``b_s_index.csv``: one row per available reference (B_n, s_n, frame range,
  units/layout and source metadata, ``array_key``);
* ``reference_fields_bilateral_support_relative_qs.npz``:
  ``B__<array_key>`` float32 ``[2,H,W]`` and ``V_B__<array_key>`` bool.

Semantics enforced here:

* The reference is an **in-sample relative quasi-static control** computed
  from a 0.2 s window inside the same complete instance with a fixed,
  label-independent rule.  It is *not* an independent static calibration and
  is not a formal independent static reference.
* A missing session produces an explicit ``status="missing_reference"`` entry
  with ``B=None``, ``V_B=None``, ``s_n=None`` and ``array_key=None``.  No
  fallback (whole-instance mean, zero field, or another subject's reference)
  is ever fabricated.
* Every available entry is verified against the session index, the b_s index
  and the NPZ arrays (instance_id/dataset/subject, selected frame interval,
  time interval, shape, s_n=sum(B), finite values, V_B dtype/mask).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, OrderedDict

import numpy as np

RELATIVE_REFERENCE_SUBDIR = os.path.join(
    "experiments", "relative_quasi_static_reference_analysis", "outputs",
    "bilateral_support_relative_qs")
REFERENCE_NPZ_NAME = "reference_fields_bilateral_support_relative_qs.npz"
B_S_INDEX_NAME = "b_s_index.csv"
SESSION_INDEX_NAME = "session_reference_index.csv"

PROTOCOL_IN_SAMPLE_REL_QS = \
    "in_sample_bilateral_support_relative_qs_control"
PROTOCOL_IN_SAMPLE_REL_QS_MISSING = \
    "in_sample_bilateral_support_relative_qs_control_missing_reference"
PROTOCOL_FORMAL_MISSING = \
    "formal_missing_reference_no_independent_static_reference_available"
PROTOCOL_NOT_APPLICABLE = "not_applicable_no_static_reference_used"
PROTOCOL_LEGACY_MEAN = "in_sample_full_instance_mean_control"

IN_SAMPLE_CONTROL_PROTOCOLS = frozenset({
    PROTOCOL_LEGACY_MEAN,
    PROTOCOL_IN_SAMPLE_REL_QS,
})
MISSING_REFERENCE_PROTOCOLS = frozenset({
    PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
    PROTOCOL_FORMAL_MISSING,
})

REFERENCE_RULE = {
    "window_sec": 0.2,
    "step_sec": 0.1,
    "min_valid_fraction": 0.95,
    "mask_kind": "strict_gap_mask",
    "selection_rule": "minimax_percentile_joint_low",
    "bilateral_foot_share_low": 0.2,
    "bilateral_foot_share_high": 0.8,
    "selection_label_independent": True,
    "reference_type": "in_sample_relative_quasi_static_control",
    "independent_of_instance": False,
    "formal_independent_static_reference": False,
}

MISSING_REFERENCE_RULE = {
    "static_reference_missing": (
        "no B_n/s_n/b_k is generated; no fallback to whole-instance mean, "
        "zero field, or another subject's reference"),
    "dependent_treatments": (
        "N_s/N_B and derived reference quantities remain missing_reference "
        "and produce no valid treated result; they are excluded from common "
        "before/after evaluation subsets and coverage is recorded"),
    "independent_treatments": (
        "N0/N_z/N_H/N_L/N_static_total and native operators compute normally "
        "under their own validity rules and are not interrupted by a missing "
        "reference"),
    "har_samples": (
        "original complete HAR instances are retained; recomputing a "
        "treatment-specific common subset excludes unavailable treated "
        "samples without deleting the HAR instance"),
}


def _sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _parse_float(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        x = float(s)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _parse_int(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def _parse_json_maybe(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple, dict)):
        return v
    s = str(v).strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        return s


def _layout_shape(row):
    layout = _parse_json_maybe(row.get("layout"))
    if isinstance(layout, list) and layout:
        try:
            return [int(x) for x in layout]
        except Exception:
            return None
    return None


class BilateralSupportRelativeReferenceIndex:
    """Validated read-only index of the bilateral-support relative reference."""

    def __init__(self, output_dir: str | None = None,
                 project_root: str | None = None,
                 verify: bool = True,
                 s_tolerance_abs: float = 1e-2,
                 s_tolerance_rel: float = 1e-4):
        if project_root is None:
            project_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", ".."))
        self.project_root = os.path.abspath(project_root)
        self.output_dir = os.path.abspath(
            output_dir or os.path.join(self.project_root,
                                       RELATIVE_REFERENCE_SUBDIR))
        self.session_index_path = os.path.join(self.output_dir,
                                               SESSION_INDEX_NAME)
        self.b_s_index_path = os.path.join(self.output_dir, B_S_INDEX_NAME)
        self.npz_path = os.path.join(self.output_dir, REFERENCE_NPZ_NAME)
        for p in (self.session_index_path, self.b_s_index_path,
                  self.npz_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"bilateral-support relative reference file missing: {p}")
        self.file_sha256 = {
            "session_reference_index": _sha256_file(
                self.session_index_path),
            "b_s_index": _sha256_file(self.b_s_index_path),
            "reference_fields_npz": _sha256_file(self.npz_path),
        }
        with open(self.session_index_path, encoding="utf-8") as f:
            self.session_rows = list(csv.DictReader(f))
        with open(self.b_s_index_path, encoding="utf-8") as f:
            self.b_s_rows = list(csv.DictReader(f))
        self.session_by_key = OrderedDict()
        for r in self.session_rows:
            key = (str(r.get("dataset")), str(r.get("instance_id")))
            if key in self.session_by_key:
                raise ValueError(
                    f"duplicate session reference row for {key}")
            self.session_by_key[key] = r
        self.b_s_by_key = OrderedDict()
        for r in self.b_s_rows:
            key = (str(r.get("dataset")), str(r.get("instance_id")))
            if key in self.b_s_by_key:
                raise ValueError(f"duplicate b_s reference row for {key}")
            self.b_s_by_key[key] = r
        self._npz = np.load(self.npz_path)
        self._npz_keys = set(self._npz.files)
        self.s_tolerance_abs = float(s_tolerance_abs)
        self.s_tolerance_rel = float(s_tolerance_rel)
        self.verification = {
            "source_dir": self.output_dir,
            "source_paths": {
                "session_reference_index": self.session_index_path,
                "b_s_index": self.b_s_index_path,
                "reference_fields_npz": self.npz_path,
            },
            "source_sha256": self.file_sha256,
            "n_session_rows": len(self.session_rows),
            "n_b_s_rows": len(self.b_s_rows),
            "n_npz_keys": len(self._npz_keys),
            "status_counts": dict(Counter(
                str(r.get("status")) for r in self.session_rows)),
            "dataset_status_counts": {
                ds: dict(Counter(
                    str(r.get("status")) for r in self.session_rows
                    if str(r.get("dataset")) == ds))
                for ds in sorted({str(r.get("dataset"))
                                  for r in self.session_rows})
            },
            "missing_reason_counts": dict(Counter(
                str(r.get("missing_reason")) for r in self.session_rows
                if str(r.get("status")) != "available")),
            "rule": dict(REFERENCE_RULE),
            "missing_reference_rule": dict(MISSING_REFERENCE_RULE),
            "old_full_instance_mean_used_as_reference": False,
            "lookup_checks": Counter(),
            "errors": [],
            "ok": True,
        }
        if verify:
            self._verify_all()

    # ------------------------------------------------------------------
    def _verify_all(self):
        errs = self.verification["errors"]
        # b_s rows <-> NPZ arrays
        for r in self.b_s_rows:
            key = str(r.get("array_key"))
            if f"B__{key}" not in self._npz_keys or \
                    f"V_B__{key}" not in self._npz_keys:
                errs.append(f"b_s array_key {key} missing in NPZ")
                continue
            B = np.asarray(self._npz[f"B__{key}"])
            VB = np.asarray(self._npz[f"V_B__{key}"])
            if B.dtype != np.float32:
                errs.append(f"{key}: B dtype {B.dtype} != float32")
            if VB.dtype != np.bool_:
                errs.append(f"{key}: V_B dtype {VB.dtype} != bool")
            if B.ndim != 3 or B.shape[0] != 2 or VB.shape != B.shape:
                errs.append(f"{key}: invalid shapes B={B.shape} "
                            f"V_B={VB.shape}")
            if not bool(np.isfinite(B).all()):
                errs.append(f"{key}: non-finite B values")
            if bool(VB.any() is False):
                errs.append(f"{key}: empty V_B")
            if (~VB).any() and float(np.max(np.abs(B[~VB]))) > 0.0:
                errs.append(f"{key}: non-zero B at V_B=False cells")
            s_row = _parse_float(r.get("s_n"))
            s_sum = float(np.sum(B.astype(np.float64)))
            if s_row is None or not np.isfinite(s_row) or s_row <= 0:
                errs.append(f"{key}: invalid s_n {s_row}")
            else:
                tol = max(self.s_tolerance_abs,
                          self.s_tolerance_rel * abs(s_row))
                if abs(s_row - s_sum) > tol:
                    errs.append(
                        f"{key}: s_n={s_row} != sum(B)={s_sum} "
                        f"(diff={abs(s_row - s_sum)} > tol={tol})")
            bshape = _parse_json_maybe(r.get("B_shape"))
            if isinstance(bshape, list) and \
                    [int(x) for x in bshape] != list(B.shape):
                errs.append(f"{key}: B_shape {bshape} != npz {list(B.shape)}")
            layout = _layout_shape(r)
            if layout is not None and layout != list(B.shape):
                errs.append(f"{key}: layout {layout} != B shape "
                            f"{list(B.shape)}")
        # sessions <-> b_s
        for r in self.session_rows:
            key = (str(r.get("dataset")), str(r.get("instance_id")))
            status = str(r.get("status"))
            if status == "available":
                if key not in self.b_s_by_key:
                    errs.append(f"available session {key} missing b_s row")
                    continue
                br = self.b_s_by_key[key]
                for fld in ("frame_start", "frame_end"):
                    if _parse_int(r.get(fld)) != _parse_int(br.get(fld)):
                        errs.append(
                            f"{key}: session/b_s mismatch field {fld}: "
                            f"{r.get(fld)!r} vs {br.get(fld)!r}")
                if str(r.get("subject")) != str(br.get("subject")):
                    errs.append(
                        f"{key}: session/b_s mismatch field subject: "
                        f"{r.get('subject')!r} vs {br.get('subject')!r}")
                for fld in ("time_start_s", "time_end_s"):
                    a, b = _parse_float(r.get(fld)), _parse_float(br.get(fld))
                    if a is None or b is None or abs(a - b) > 1e-9:
                        errs.append(
                            f"{key}: session/b_s mismatch {fld}: {a} vs {b}")
                if _parse_float(r.get("s_n")) is None or \
                        _parse_float(br.get("s_n")) is None or \
                        abs(_parse_float(r.get("s_n")) -
                            _parse_float(br.get("s_n"))) > 1e-6:
                    errs.append(f"{key}: s_n mismatch session vs b_s")
            else:
                if key in self.b_s_by_key:
                    errs.append(
                        f"missing session {key} unexpectedly has b_s row")
                if not str(r.get("missing_reason") or "").strip():
                    errs.append(
                        f"missing session {key} lacks explicit missing_reason")
        if errs:
            self.verification["ok"] = False
            raise ValueError(
                "bilateral-support relative reference verification failed: "
                + "; ".join(errs[:10]) +
                (f" (+{len(errs) - 10} more)" if len(errs) > 10 else ""))
        self.verification["all_b_s_rows_match_npz"] = True
        self.verification["all_available_sessions_match_b_s"] = True
        self.verification["all_missing_sessions_have_reason_and_no_b_s"] = \
            True
        self.verification["s_tolerance"] = {
            "abs": self.s_tolerance_abs, "rel": self.s_tolerance_rel}
        self.verification["max_abs_s_minus_sum_B"] = max(
            [abs(_parse_float(r.get("s_n")) -
                 float(np.sum(np.asarray(
                     self._npz[f"B__{r['array_key']}"], dtype=np.float64))))
             for r in self.b_s_rows] or [0.0])

    # ------------------------------------------------------------------
    def _record_check(self, result: str):
        self.verification["lookup_checks"][result] += 1

    def _make_available_reference(self, row, b_row, B, V_B):
        s_n = _parse_float(b_row.get("s_n"))
        frame_start = _parse_int(b_row.get("frame_start"))
        frame_end = _parse_int(b_row.get("frame_end"))
        time_start = _parse_float(b_row.get("time_start_s"))
        time_end = _parse_float(b_row.get("time_end_s"))
        subject = str(b_row.get("subject"))
        dataset = str(b_row.get("dataset"))
        iid = str(b_row.get("instance_id"))
        layout = _layout_shape(b_row)
        source_paths = {
            "session_reference_index": self.session_index_path,
            "b_s_index": self.b_s_index_path,
            "reference_fields_npz": self.npz_path,
        }
        verification = {
            "session_index_status": str(row.get("status")),
            "instance_id_matches": iid == str(row.get("instance_id")),
            "dataset_matches": dataset == str(row.get("dataset")),
            "subject_matches": subject == str(row.get("subject")),
            "frame_start_matches_session": (
                frame_start == _parse_int(row.get("frame_start"))),
            "frame_end_matches_session": (
                frame_end == _parse_int(row.get("frame_end"))),
            "time_start_matches_session": (
                time_start is not None and
                abs(time_start - (_parse_float(row.get("time_start_s"))
                                  if _parse_float(
                                      row.get("time_start_s")) is not None
                                  else float("nan"))) <= 1e-9),
            "time_end_matches_session": (
                time_end is not None and
                abs(time_end - (_parse_float(row.get("time_end_s"))
                                if _parse_float(
                                    row.get("time_end_s")) is not None
                                else float("nan"))) <= 1e-9),
            "s_n_matches_session": (
                abs(s_n - (_parse_float(row.get("s_n"))
                           if _parse_float(row.get("s_n")) is not None
                           else float("nan"))) <= 1e-6),
            "B_shape": list(B.shape),
            "V_B_shape": list(V_B.shape),
            "npz_array_key": str(b_row.get("array_key")),
            "s_n": s_n,
            "B_sum": float(np.sum(B.astype(np.float64))),
            "s_n_minus_B_sum": float(
                s_n - np.sum(B.astype(np.float64))),
            "B_finite": bool(np.isfinite(B).all()),
            "V_B_dtype": str(V_B.dtype),
            "B_dtype": str(B.dtype),
            "layout": layout,
            "field_unit": b_row.get("field_unit"),
            "raw_unit": b_row.get("raw_unit"),
            "native_hz": _parse_float(b_row.get("native_hz")),
            "valid_fraction": _parse_float(row.get("valid_fraction")),
        }
        reference = {
            "B": np.asarray(B, dtype=np.float32).copy(),
            "V_B": np.asarray(V_B, dtype=bool).copy(),
            "valid": True,
            "s": float(s_n),
            "reference_protocol": PROTOCOL_IN_SAMPLE_REL_QS,
            "independent_of_instance": False,
            "is_formal_independent_static_reference": False,
            "source": self.output_dir,
            "source_paths": source_paths,
            "reference_id": (
                f"{dataset}:{iid}:bilateral_support_relative_qs_window"),
            "recording_id": iid,
            "subject": subject,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "time_start_s": time_start,
            "time_end_s": time_end,
            "native_hz": _parse_float(b_row.get("native_hz")),
            "units": b_row.get("field_unit"),
            "field_unit": b_row.get("field_unit"),
            "raw_unit": b_row.get("raw_unit"),
            "layout": layout,
            "array_key": str(b_row.get("array_key")),
            "selection_params": dict(REFERENCE_RULE),
            "note": (
                "per-session in-sample relative quasi-static control selected "
                "inside the same complete instance by a fixed label-"
                "independent rule; NOT an independent static calibration or "
                "formal independent static reference"),
            "source_objects_recorded_separately": True,
            "duplicate_copies_are_not_independent_static_samples": True,
        }
        return {
            "dataset": dataset,
            "instance_id": iid,
            "subject": subject,
            "scope_id": row.get("scope_id"),
            "scope": row.get("scope"),
            "status": "available",
            "missing_reason": None,
            "array_key": str(b_row.get("array_key")),
            "frame_start": frame_start,
            "frame_end": frame_end,
            "time_start_s": time_start,
            "time_end_s": time_end,
            "native_hz": _parse_float(b_row.get("native_hz")),
            "field_unit": b_row.get("field_unit"),
            "raw_unit": b_row.get("raw_unit"),
            "layout": layout,
            "layout_raw": b_row.get("layout"),
            "B_shape": list(B.shape),
            "B": reference["B"],
            "V_B": reference["V_B"],
            "s_n": float(s_n),
            "B_sum": float(np.sum(B.astype(np.float64))),
            "valid_fraction": _parse_float(row.get("valid_fraction")),
            "reference_protocol": PROTOCOL_IN_SAMPLE_REL_QS,
            "independent_of_instance": False,
            "formal_independent_static_reference": False,
            "reference": reference,
            "verification": verification,
            "source_paths": source_paths,
        }

    def _make_missing_entry(self, dataset, instance_id, row=None,
                            reason_override=None):
        row = row or {}
        reason = reason_override or str(
            row.get("missing_reason") or "").strip() or \
            f"reference_status_{row.get('status', 'unknown')}"
        subject = row.get("subject")
        frame_start = _parse_int(row.get("frame_start"))
        frame_end = _parse_int(row.get("frame_end"))
        time_start = _parse_float(row.get("time_start_s"))
        time_end = _parse_float(row.get("time_end_s"))
        source_paths = {
            "session_reference_index": self.session_index_path,
            "b_s_index": self.b_s_index_path,
            "reference_fields_npz": self.npz_path,
        }
        # Explicitly no B, V_B, s_n or b_k are generated for missing sessions.
        reference = {
            "B": None,
            "V_B": None,
            "valid": False,
            "status": "missing_reference",
            "reason": reason,
            "s": None,
            "reference_protocol": PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
            "independent_of_instance": False,
            "is_formal_independent_static_reference": False,
            "source": self.output_dir,
            "source_paths": source_paths,
            "recording_id": str(instance_id),
            "subject": subject,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "time_start_s": time_start,
            "time_end_s": time_end,
            "selection_params": dict(REFERENCE_RULE),
            "note": (
                "no qualified bilateral-support window for this session; "
                "static reference is missing and no fallback (whole-instance "
                "mean, zero value, or another subject) is fabricated"),
        }
        return {
            "dataset": dataset,
            "instance_id": str(instance_id),
            "subject": subject,
            "scope_id": row.get("scope_id"),
            "scope": row.get("scope"),
            "status": "missing_reference",
            "missing_reason": reason,
            "array_key": None,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "time_start_s": time_start,
            "time_end_s": time_end,
            "native_hz": _parse_float(row.get("native_hz")),
            "field_unit": row.get("field_unit"),
            "raw_unit": row.get("raw_unit"),
            "layout": _layout_shape(row),
            "layout_raw": row.get("layout"),
            "B_shape": None,
            "B": None,
            "V_B": None,
            "s_n": None,
            "B_sum": None,
            "valid_fraction": _parse_float(row.get("valid_fraction")),
            "reference_protocol": PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
            "independent_of_instance": False,
            "formal_independent_static_reference": False,
            "reference": reference,
            "verification": {
                "session_index_status": str(row.get("status"))
                if row else "not_present",
                "missing_reason": reason,
                "missing_row_found": bool(row),
                "B_generated": False,
                "V_B_generated": False,
                "s_n_generated": False,
                "b_s_row_absent": True,
            },
            "source_paths": source_paths,
        }

    # ------------------------------------------------------------------
    def lookup(self, dataset: str, instance_id: str) -> dict:
        """Look up one session and return a verified available/missing entry."""
        key = (str(dataset), str(instance_id))
        row = self.session_by_key.get(key)
        if row is None:
            self._record_check("missing_not_in_session_index")
            return self._make_missing_entry(
                str(dataset), str(instance_id), row=None,
                reason_override="not_found_in_session_reference_index")
        status = str(row.get("status"))
        if status != "available":
            # Verify no b_s row exists for a missing session.
            if key in self.b_s_by_key:
                self.verification["ok"] = False
                raise ValueError(
                    f"missing session {key} unexpectedly has b_s row")
            self._record_check(f"missing_status_{status}")
            return self._make_missing_entry(str(dataset), str(instance_id),
                                            row=row)
        b_row = self.b_s_by_key.get(key)
        if b_row is None:
            self.verification["ok"] = False
            raise ValueError(f"available session {key} missing b_s row")
        array_key = str(b_row.get("array_key"))
        b_key = f"B__{array_key}"
        vb_key = f"V_B__{array_key}"
        if b_key not in self._npz_keys or vb_key not in self._npz_keys:
            self.verification["ok"] = False
            raise ValueError(
                f"session {key}: NPZ missing arrays for array_key={array_key}")
        B = np.asarray(self._npz[b_key])
        V_B = np.asarray(self._npz[vb_key])
        entry = self._make_available_reference(row, b_row, B, V_B)
        # Verify lookup-level invariants (raise on source corruption).
        checks = entry["verification"]
        bad = []
        for k in ("instance_id_matches", "dataset_matches", "subject_matches",
                  "frame_start_matches_session", "frame_end_matches_session",
                  "time_start_matches_session", "time_end_matches_session",
                  "s_n_matches_session"):
            if not bool(checks.get(k)):
                bad.append(k)
        if entry["layout"] is not None and \
                checks["B_shape"] != list(entry["layout"]):
            bad.append("B_shape_vs_layout")
        if not checks["B_finite"]:
            bad.append("B_finite")
        if not bool(np.isfinite(V_B).all()):
            bad.append("V_B_finite")
        if bad:
            self.verification["ok"] = False
            raise ValueError(
                f"session {key}: reference verification failed: {bad}")
        self._record_check("available_verified")
        return entry

    def missing_rule_record(self) -> dict:
        return {
            "rule": dict(MISSING_REFERENCE_RULE),
            "reference_rule": dict(REFERENCE_RULE),
            "source_protocol": PROTOCOL_IN_SAMPLE_REL_QS,
            "missing_protocol": PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
            "formal_missing_protocol": PROTOCOL_FORMAL_MISSING,
            "independent_of_instance": False,
            "formal_independent_static_reference": False,
            "old_full_instance_mean_used_as_reference": False,
        }

    def provenance_summary(self) -> dict:
        out = dict(self.verification)
        out["lookup_checks"] = dict(self.verification["lookup_checks"])
        out["missing_reference_rule"] = dict(MISSING_REFERENCE_RULE)
        out["reference_rule"] = dict(REFERENCE_RULE)
        out["protocols"] = {
            "in_sample_control": PROTOCOL_IN_SAMPLE_REL_QS,
            "in_sample_control_missing_reference":
                PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
            "formal_missing_independent_reference": PROTOCOL_FORMAL_MISSING,
            "not_applicable": PROTOCOL_NOT_APPLICABLE,
            "legacy_mean_control_not_used": PROTOCOL_LEGACY_MEAN,
        }
        out["old_full_instance_mean_used_as_reference"] = False
        return out


def entry_to_selection_record(entry: dict) -> dict:
    """Compact JSON/CSV record of the selected reference for provenance."""
    row = {
        "dataset": entry.get("dataset"),
        "instance_id": entry.get("instance_id"),
        "subject": entry.get("subject"),
        "scope": entry.get("scope"),
        "status": entry.get("status"),
        "missing_reason": entry.get("missing_reason"),
        "array_key": entry.get("array_key"),
        "frame_start": entry.get("frame_start"),
        "frame_end": entry.get("frame_end"),
        "time_start_s": entry.get("time_start_s"),
        "time_end_s": entry.get("time_end_s"),
        "native_hz": entry.get("native_hz"),
        "field_unit": entry.get("field_unit"),
        "raw_unit": entry.get("raw_unit"),
        "layout": json.dumps(entry.get("layout")),
        "B_shape": json.dumps(entry.get("B_shape")),
        "s_n": entry.get("s_n"),
        "B_sum": entry.get("B_sum"),
        "valid_fraction": entry.get("valid_fraction"),
        "reference_protocol": entry.get("reference_protocol"),
        "independent_of_instance": False,
        "formal_independent_static_reference": False,
        "B_present": entry.get("B") is not None,
        "V_B_present": entry.get("V_B") is not None,
        "B_n_generated": entry.get("B") is not None,
        "s_n_generated": entry.get("s_n") is not None,
        "verification_ok": bool(
            entry.get("status") == "missing_reference" or
            all(v is not False for k, v in entry.get("verification", {}).items()
                if k.endswith(("_matches", "_matches_session", "_finite")))),
        "verification": json.dumps(entry.get("verification"),
                                   ensure_ascii=False, sort_keys=True),
        "source_reference_dir": (entry.get("source_paths") or {}).get(
            "reference_fields_npz"),
    }
    return row
