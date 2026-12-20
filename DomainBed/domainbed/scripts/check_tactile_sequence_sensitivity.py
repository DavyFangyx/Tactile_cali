#!/usr/bin/env python3
"""Length sensitivity, resampling error and scale diagnostics.

Outputs are split into two explicitly labelled scopes:

* ``all_data_descriptive`` (the original full-data tables): every included
  instance across all subjects is traversed.  These are descriptive
  diagnostics only (``source_domain_only=false``,
  ``all_data_descriptive_non_official=true``) and must not be reported as
  source-domain-only or used to select T, because any subject can be held
  out by an outer LOSO fold.
* ``source_domain_train_val_excluding_test_subject``: per dataset x fold x T
  summaries computed only from that fold's source-domain train/val
  instance rows (the outer test subject is excluded).  These are generated
  after strictly binding the new sequence split spec to the actual cache
  rows with ``validate_split_against_cache``.

The script never evaluates an outer test model or uses outer test
performance to choose T.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter, OrderedDict

import numpy as np

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS

ALL_DATA_SCOPE = "all_data_descriptive"
SOURCE_FOLD_SCOPE = "source_domain_train_val_excluding_test_subject"
SOURCE_CROSS_FOLD_SCOPE = "source_domain_cross_fold_summary"

DIAG_KEYS = (
    "dc_max_abs_error", "dc_max_rel_error", "l2_rel_change",
    "fft_vs_linear_ref_rel_rmse", "edge_fft_vs_linear_ref_rel_rmse",
    "periodic_edge_jump_native", "periodic_edge_jump_adapted",
    "roundtrip_rmse_rel",
)

PER_INSTANCE_FIELDS = [
    "dataset", "instance_id", "subject", "class_name", "target_T",
    "N_native", "native_hz", "duration_support_sec", "effective_hz",
    "native_valid_fraction", "resample_method", "identity_T_eq_N",
    "dc_max_abs_error", "dc_max_rel_error", "l2_rel_change",
    "fft_vs_linear_ref_rel_rmse", "edge_fft_vs_linear_ref_rel_rmse",
    "periodic_edge_jump_native", "periodic_edge_jump_adapted",
    "roundtrip_rmse_rel", "adapt_sec",
    "scope", "source_domain_only", "all_data_descriptive_non_official",
    "outer_test_used_for_T_selection",
]

PER_INSTANCE_NUMERIC = {
    "target_T": int, "N_native": int, "native_hz": float,
    "duration_support_sec": float, "effective_hz": float,
    "native_valid_fraction": float, "identity_T_eq_N": "bool",
    "dc_max_abs_error": float, "dc_max_rel_error": float,
    "l2_rel_change": float, "fft_vs_linear_ref_rel_rmse": float,
    "edge_fft_vs_linear_ref_rel_rmse": float,
    "periodic_edge_jump_native": float,
    "periodic_edge_jump_adapted": float, "roundtrip_rmse_rel": float,
    "adapt_sec": float,
}


def _stats(vals):
    arr = np.asarray([v for v in vals if v is not None and
                      np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "min": None, "median": None, "mean": None,
                "p90": None, "max": None}
    return {
        "n": int(arr.size), "min": float(arr.min()),
        "median": float(np.median(arr)), "mean": float(arr.mean()),
        "p90": float(np.percentile(arr, 90)), "max": float(arr.max()),
    }


def _parse_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "y")


def _coerce_row(row: dict) -> dict:
    out = dict(row)
    for k, conv in PER_INSTANCE_NUMERIC.items():
        if k not in out:
            continue
        v = out[k]
        if v is None or v == "":
            out[k] = None
            continue
        if conv == "bool":
            out[k] = _parse_bool(v)
        elif conv is int:
            out[k] = int(float(v))
        else:
            out[k] = float(v)
    return out


def add_all_data_scope_fields(row: dict) -> dict:
    """Mark a full-data row as descriptive all-data, NOT source-domain-only."""
    row["scope"] = ALL_DATA_SCOPE
    row["source_domain_only"] = False
    row["all_data_descriptive_non_official"] = True
    row["outer_test_used_for_T_selection"] = False
    return row


def summarize_all_data_rows(per_instance_rows, datasets, Ts,
                            classes_by_dataset, input_shapes_by_dataset,
                            full_dataset_by_dataset, n_instances_full,
                            enc_kwargs, elapsed_by_dataset=None,
                            max_instances=None, roundtrip_computed=True):
    """Build corrected all-data descriptive summaries from per-instance rows.

    The numeric content is computed only from the per-instance rows (which
    may have been reused from an existing CSV or freshly recomputed).
    """
    per_instance_rows = [_coerce_row(r) for r in per_instance_rows]
    summaries = OrderedDict()
    for ds in datasets:
        ds_rows = [r for r in per_instance_rows if str(r.get("dataset")) == ds]
        if not ds_rows:
            continue
        # one representative row per instance for dataset-level counts
        inst_first = OrderedDict()
        for r in ds_rows:
            iid = str(r.get("instance_id"))
            if iid not in inst_first:
                inst_first[iid] = r
        classes = list(classes_by_dataset.get(ds, []))
        if not classes:
            classes = sorted({str(r.get("class_name")) for r in ds_rows})
        n_evaluated = len(inst_first)
        subjects = sorted({str(r.get("subject")) for r in inst_first.values()},
                          key=SD._subject_sort_key)
        class_counts = {str(c): int(sum(
            1 for r in inst_first.values()
            if str(r.get("class_name")) == str(c))) for c in classes}
        full_dataset = bool(full_dataset_by_dataset.get(
            ds, n_evaluated == int(n_instances_full.get(ds, n_evaluated))))
        ds_summary = {
            "dataset": ds,
            "task_version": SPECS.TASK_VERSION,
            "scope": ALL_DATA_SCOPE,
            "source_domain_only": False,
            "all_data_descriptive_non_official": True,
            "outer_test_used_for_T_selection": False,
            "not_valid_for_T_selection": True,
            "includes_all_subjects_including_any_fold_test_subjects": True,
            "note": "full-data descriptive diagnostics over every included "
                    "subject; NOT source-domain-only and NOT for T selection; "
                    "use sensitivity_source_domain_by_fold for per-fold "
                    "source-domain train/val statistics excluding the test "
                    "subject",
            "full_dataset": full_dataset,
            "n_instances_full": int(n_instances_full.get(ds, n_evaluated)),
            "n_instances_evaluated": int(n_evaluated),
            "n_subjects": int(len(subjects)),
            "subjects": subjects,
            "class_counts": class_counts,
            "elapsed_sec": (float(elapsed_by_dataset[ds])
                            if elapsed_by_dataset and ds in
                            elapsed_by_dataset else None),
            "static_lowdim_not_expanded_to_T": True,
            "binary_masks_not_fft": True,
            "by_T": OrderedDict(),
        }
        for T in Ts:
            rows_t = [r for r in ds_rows
                      if int(r.get("target_T")) == int(T)]
            if not rows_t:
                continue
            dur = [r.get("duration_support_sec") for r in rows_t]
            n_native = [r.get("N_native") for r in rows_t]
            eff_hz = [r.get("effective_hz") for r in rows_t]
            valid_frac = [r.get("native_valid_fraction") for r in rows_t]
            adapt_sec = [r.get("adapt_sec") for r in rows_t]
            diag_lists = {
                k: [r.get(k) for r in rows_t] for k in DIAG_KEYS}
            input_shape = input_shapes_by_dataset.get(ds, {}).get(int(T))
            if input_shape is None:
                raise ValueError(
                    f"{ds} T={T}: input_shape unavailable for all-data "
                    f"summary; cache manifest required")
            input_shape = tuple(int(x) for x in input_shape)
            scale = BL.compute_scale_statistics(
                input_shape, len(classes), enc_kwargs)
            ds_summary["by_T"][str(T)] = {
                "target_T": int(T),
                "scope": ALL_DATA_SCOPE,
                "source_domain_only": False,
                "all_data_descriptive_non_official": True,
                "outer_test_used_for_T_selection": False,
                "n_instances": int(len(rows_t)),
                "duration_support_sec": _stats(dur),
                "N_native": _stats(n_native),
                "effective_hz": _stats(eff_hz),
                "native_valid_fraction": _stats(valid_frac),
                "resample_diagnostics": {
                    k: _stats(v) for k, v in diag_lists.items()},
                "adaptation_time_sec": _stats(adapt_sec),
                "compute_scale": scale,
                "estimated_total_cache_bytes_float32": int(
                    len(rows_t) *
                    scale["input_bytes_float32_per_instance"]),
            }
        summaries[ds] = ds_summary
    return summaries


def build_all_data_summary_rows(summaries) -> list:
    rows = []
    for ds, s in summaries.items():
        for T, b in s["by_T"].items():
            diag = b["resample_diagnostics"]
            rows.append({
                "dataset": ds, "target_T": int(T),
                "scope": ALL_DATA_SCOPE,
                "source_domain_only": False,
                "all_data_descriptive_non_official": True,
                "outer_test_used_for_T_selection": False,
                "not_valid_for_T_selection": True,
                "full_dataset": s["full_dataset"],
                "n_instances": s["n_instances_evaluated"],
                "n_subjects": s["n_subjects"],
                "class_coverage_n": len(
                    [c for c, n in s["class_counts"].items() if n > 0]),
                "duration_median_sec": b["duration_support_sec"]["median"],
                "N_native_median": b["N_native"]["median"],
                "effective_hz_median": b["effective_hz"]["median"],
                "effective_hz_min": b["effective_hz"]["min"],
                "dc_max_rel_error_median":
                    diag["dc_max_rel_error"]["median"],
                "l2_rel_change_median": diag["l2_rel_change"]["median"],
                "fft_vs_linear_rel_rmse_median":
                    diag["fft_vs_linear_ref_rel_rmse"]["median"],
                "edge_fft_vs_linear_rel_rmse_median":
                    diag["edge_fft_vs_linear_ref_rel_rmse"]["median"],
                "periodic_jump_adapted_median":
                    diag["periodic_edge_jump_adapted"]["median"],
                "roundtrip_rmse_rel_median":
                    diag["roundtrip_rmse_rel"]["median"],
                "adapt_sec_mean": b["adaptation_time_sec"]["mean"],
                "input_elements_per_instance":
                    b["compute_scale"]["input_elements_per_instance"],
                "input_bytes_float32_per_instance":
                    b["compute_scale"]["input_bytes_float32_per_instance"],
                "n_parameters": b["compute_scale"]["n_parameters"],
                "approx_forward_macs_per_instance":
                    b["compute_scale"]["approx_forward_macs_per_instance"],
                "temporal_steps_after_stride":
                    b["compute_scale"]["temporal_steps_after_stride"],
            })
    return rows


def _stable_ids_hash(instance_ids):
    blob = json.dumps([str(x) for x in sorted(instance_ids)],
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _fold_source_stats(rows_source):
    """Summary statistics for one fold-source set of per-instance rows."""
    return {
        "duration_support_sec": _stats(
            [r.get("duration_support_sec") for r in rows_source]),
        "N_native": _stats([r.get("N_native") for r in rows_source]),
        "effective_hz": _stats(
            [r.get("effective_hz") for r in rows_source]),
        "native_valid_fraction": _stats(
            [r.get("native_valid_fraction") for r in rows_source]),
        "resample_diagnostics": {
            k: _stats([r.get(k) for r in rows_source])
            for k in DIAG_KEYS},
        "adaptation_time_sec": _stats(
            [r.get("adapt_sec") for r in rows_source]),
    }


def compute_source_domain_by_fold(per_instance_rows, spec, cache, Ts,
                                  *, split_file=None,
                                  require_all_source_rows=True):
    """Compute per-fold source-domain stats excluding the test subject.

    Strictly validates ``spec`` against ``cache`` first, then for each fold
    and T aggregates ONLY the per-instance rows belonging to that fold's
    source-domain train/val instance ids.  The outer test rows are excluded
    from every statistic; a hash and counts of included ids are recorded.
    """
    binding = SS.validate_split_against_cache(spec, cache)
    ds = str(spec["dataset"])
    meta = cache.meta
    ids = [str(x) for x in meta["instance_id"]]
    subjects = [str(x) for x in meta["subject"]]
    rows = [_coerce_row(r) for r in per_instance_rows]
    ds_rows = [r for r in rows if str(r.get("dataset")) == ds]
    by_t_id = {}
    for T in Ts:
        m = {}
        for r in ds_rows:
            if int(r.get("target_T")) != int(T):
                continue
            iid = str(r.get("instance_id"))
            if iid in m:
                raise ValueError(
                    f"{ds} T={T}: duplicate per-instance rows for {iid!r}")
            m[iid] = r
        by_t_id[int(T)] = m
    fold_entries = []
    csv_rows = []
    for f in spec.get("folds", []):
        fold_id = int(f.get("fold"))
        train_idx = [int(i) for i in f.get("train_indices", [])]
        val_idx = [int(i) for i in f.get("val_indices", [])]
        test_idx = [int(i) for i in f.get("test_indices", [])]
        test_set = set(test_idx)
        source_idx = sorted(set(train_idx) | set(val_idx))
        if set(source_idx) & test_set:
            raise ValueError(
                f"{ds} fold {fold_id}: train/val source intersects test rows")
        held = f.get("held_out_identity") or {}
        held_subject = held.get("subject")
        if spec.get("protocol") == "leave_one_subject_out" and \
                held_subject is not None:
            leaked = [i for i in source_idx
                      if subjects[i] == str(held_subject)]
            if leaked:
                raise ValueError(
                    f"{ds} fold {fold_id}: held-out subject "
                    f"{held_subject!r} appears in source rows {leaked[:5]}")
        held_identity = (str(held_subject) if held_subject is not None
                         else f"session_fold_{held.get('fold', fold_id)}")
        source_ids = [ids[i] for i in source_idx]
        test_ids = [ids[i] for i in test_idx]
        if set(source_ids) & set(test_ids):
            raise ValueError(
                f"{ds} fold {fold_id}: source/test instance_ids overlap")
        source_subjects = sorted({subjects[i] for i in source_idx},
                                 key=SD._subject_sort_key)
        test_subjects = sorted({subjects[i] for i in test_idx},
                               key=SD._subject_sort_key)
        fold_entry = {
            "dataset": ds,
            "task_version": spec.get("task_version"),
            "split_hash": spec.get("split_hash"),
            "fold": fold_id,
            "held_out_identity_type": held.get("type"),
            "held_out_identity": held_identity,
            "held_out_subject": (str(held_subject)
                                 if held_subject is not None else None),
            "held_out_identity_block": held,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_source": len(source_idx),
            "n_test_excluded": len(test_idx),
            "source_subjects": source_subjects,
            "test_subjects_excluded": test_subjects,
            "source_instance_ids_sha256": _stable_ids_hash(source_ids),
            "test_instance_ids_sha256": _stable_ids_hash(test_ids),
            "source_domain_only": True,
            "scope": SOURCE_FOLD_SCOPE,
            "all_data_descriptive_non_official": False,
            "outer_test_used_for_T_selection": False,
            "test_used_for_statistics": False,
            "test_used_for_T_selection": False,
            "test_subject_excluded_from_source": True,
            "source_definition": "fold source-domain train_indices + "
                                 "val_indices only; outer test subject "
                                 "rows excluded from all statistics",
            "by_T": OrderedDict(),
        }
        for T in Ts:
            T = int(T)
            m = by_t_id[T]
            missing = [iid for iid in source_ids if iid not in m]
            if missing:
                msg = (f"{ds} fold {fold_id} T={T}: missing "
                       f"{len(missing)} source per-instance rows (e.g. "
                       f"{missing[:3]}); cannot compute complete source-"
                       f"domain summary")
                if require_all_source_rows:
                    raise ValueError(msg)
                rows_source = [m[iid] for iid in source_ids
                               if iid in m]
            else:
                rows_source = [m[iid] for iid in source_ids]
            stats = _fold_source_stats(rows_source)
            # ensure no test instance id entered the rows used
            used_ids = {str(r.get("instance_id")) for r in rows_source}
            if used_ids & set(test_ids):
                raise ValueError(
                    f"{ds} fold {fold_id} T={T}: test rows entered source "
                    f"statistics")
            by_t_entry = {
                "target_T": T,
                "source_domain_only": True,
                "scope": SOURCE_FOLD_SCOPE,
                "outer_test_used_for_T_selection": False,
                "test_used_for_statistics": False,
                "test_used_for_T_selection": False,
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "n_source": len(source_idx),
                "n_test_excluded": len(test_idx),
                "n_source_rows_used": len(rows_source),
                "n_test_rows_excluded": len(test_idx),
                **stats,
            }
            fold_entry["by_T"][str(T)] = by_t_entry
            diag = stats["resample_diagnostics"]
            csv_rows.append({
                "dataset": ds,
                "task_version": spec.get("task_version"),
                "split_hash": spec.get("split_hash"),
                "fold": fold_id,
                "held_out_identity_type": held.get("type"),
                "held_out_identity": held_identity,
                "held_out_subject": (str(held_subject)
                                     if held_subject is not None else ""),
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "n_source": len(source_idx),
                "n_test_excluded": len(test_idx),
                "target_T": T,
                "source_domain_only": True,
                "scope": SOURCE_FOLD_SCOPE,
                "all_data_descriptive_non_official": False,
                "outer_test_used_for_T_selection": False,
                "test_used_for_statistics": False,
                "test_used_for_T_selection": False,
                "test_subject_excluded_from_source": True,
                "source_instance_ids_sha256":
                    fold_entry["source_instance_ids_sha256"],
                "source_subjects": ",".join(source_subjects),
                "n_source_rows_used": len(rows_source),
                "duration_min": stats["duration_support_sec"]["min"],
                "duration_median": stats["duration_support_sec"]["median"],
                "duration_mean": stats["duration_support_sec"]["mean"],
                "duration_max": stats["duration_support_sec"]["max"],
                "N_native_median": stats["N_native"]["median"],
                "effective_hz_min": stats["effective_hz"]["min"],
                "effective_hz_median": stats["effective_hz"]["median"],
                "effective_hz_mean": stats["effective_hz"]["mean"],
                "effective_hz_max": stats["effective_hz"]["max"],
                "native_valid_fraction_median":
                    stats["native_valid_fraction"]["median"],
                "roundtrip_rmse_rel_median":
                    diag["roundtrip_rmse_rel"]["median"],
                "roundtrip_rmse_rel_mean":
                    diag["roundtrip_rmse_rel"]["mean"],
                "edge_fft_vs_linear_ref_rel_rmse_median":
                    diag["edge_fft_vs_linear_ref_rel_rmse"]["median"],
                "fft_vs_linear_ref_rel_rmse_median":
                    diag["fft_vs_linear_ref_rel_rmse"]["median"],
                "dc_max_rel_error_median":
                    diag["dc_max_rel_error"]["median"],
                "l2_rel_change_median":
                    diag["l2_rel_change"]["median"],
                "periodic_jump_adapted_median":
                    diag["periodic_edge_jump_adapted"]["median"],
                "adapt_sec_mean":
                    stats["adaptation_time_sec"]["mean"],
            })
        fold_entries.append(fold_entry)
    # cross-fold summary from per-fold source-domain rows
    cross_fold_rows = []
    dataset_entry = {
        "dataset": ds,
        "task_version": spec.get("task_version"),
        "split_file": split_file,
        "split_hash": spec.get("split_hash"),
        "cache_dir": getattr(cache, "cache_dir", None),
        "cache_manifest_sha256": binding["cache_manifest_sha256"],
        "strict_binding": binding,
        "protocol": spec.get("protocol"),
        "n_folds": len(fold_entries),
        "scope": "source_domain_cross_fold_summary",
        "source_domain_only": True,
        "outer_test_used_for_T_selection": False,
        "test_used_for_statistics": False,
        "test_used_for_T_selection": False,
        "folds": fold_entries,
        "cross_fold_summary_by_T": OrderedDict(),
    }
    for T in Ts:
        T = int(T)
        fold_ts = [fe["by_T"][str(T)] for fe in fold_entries
                   if str(T) in fe["by_T"]]
        if not fold_ts:
            continue
        metric_values = {
            "effective_hz_median": [x["effective_hz"]["median"]
                                    for x in fold_ts],
            "duration_sec_median": [
                x["duration_support_sec"]["median"] for x in fold_ts],
            "N_native_median": [x["N_native"]["median"] for x in fold_ts],
            "roundtrip_rmse_rel_median": [
                x["resample_diagnostics"]["roundtrip_rmse_rel"]["median"]
                for x in fold_ts],
            "edge_fft_vs_linear_rel_rmse_median": [
                x["resample_diagnostics"][
                    "edge_fft_vs_linear_ref_rel_rmse"]["median"]
                for x in fold_ts],
            "fft_vs_linear_rel_rmse_median": [
                x["resample_diagnostics"][
                    "fft_vs_linear_ref_rel_rmse"]["median"]
                for x in fold_ts],
            "dc_max_rel_error_median": [
                x["resample_diagnostics"]["dc_max_rel_error"]["median"]
                for x in fold_ts],
            "l2_rel_change_median": [
                x["resample_diagnostics"]["l2_rel_change"]["median"]
                for x in fold_ts],
            "periodic_jump_adapted_median": [
                x["resample_diagnostics"][
                    "periodic_edge_jump_adapted"]["median"]
                for x in fold_ts],
        }
        cs = {
            "target_T": T,
            "scope": SOURCE_CROSS_FOLD_SCOPE,
            "source_domain_only": True,
            "outer_test_used_for_T_selection": False,
            "test_used_for_statistics": False,
            "test_used_for_T_selection": False,
            "n_folds": len(fold_ts),
            "n_source_min": int(min(x["n_source"] for x in fold_ts)),
            "n_source_max": int(max(x["n_source"] for x in fold_ts)),
            "metrics_fold_level": {
                k: {
                    "n_folds": len([v for v in vals if v is not None]),
                    "mean_of_fold_medians": float(np.mean(
                        [v for v in vals if v is not None]))
                    if any(v is not None for v in vals) else None,
                    "std_of_fold_medians": float(np.std(
                        [v for v in vals if v is not None]))
                    if any(v is not None for v in vals) else None,
                    "min_of_fold_medians": float(np.min(
                        [v for v in vals if v is not None]))
                    if any(v is not None for v in vals) else None,
                    "max_of_fold_medians": float(np.max(
                        [v for v in vals if v is not None]))
                    if any(v is not None for v in vals) else None,
                } for k, vals in metric_values.items()},
            "definition": "mean/std/min/max across per-fold source-domain "
                          "medians; each fold uses only its own train+val "
                          "source rows; outer test subject excluded",
        }
        dataset_entry["cross_fold_summary_by_T"][str(T)] = cs
        cross_row = {
            "dataset": ds,
            "task_version": spec.get("task_version"),
            "split_hash": spec.get("split_hash"),
            "target_T": T,
            "n_folds": len(fold_ts),
            "n_source_min": cs["n_source_min"],
            "n_source_max": cs["n_source_max"],
            "scope": SOURCE_CROSS_FOLD_SCOPE,
            "source_domain_only": True,
            "outer_test_used_for_T_selection": False,
            "test_used_for_statistics": False,
            "test_used_for_T_selection": False,
        }
        for k, m in cs["metrics_fold_level"].items():
            cross_row[k + "_fold_mean"] = m["mean_of_fold_medians"]
            cross_row[k + "_fold_std"] = m["std_of_fold_medians"]
            cross_row[k + "_fold_min"] = m["min_of_fold_medians"]
            cross_row[k + "_fold_max"] = m["max_of_fold_medians"]
        cross_fold_rows.append(cross_row)
    return {
        "dataset_entry": dataset_entry,
        "by_fold_rows": csv_rows,
        "cross_fold_rows": cross_fold_rows,
        "binding": binding,
    }


def _write_csv_rows(path, rows, fieldnames=None):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = list(fieldnames or rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _load_cache_for_split(cache_root, ds, ts, split_spec=None):
    candidates = []
    if split_spec is not None and split_spec.get("cache_dir"):
        candidates.append(str(split_spec["cache_dir"]))
    if SPECS.DEFAULT_TARGET_T in ts:
        candidates.append(os.path.join(
            cache_root, f"T{SPECS.DEFAULT_TARGET_T}", ds))
    for T in ts:
        candidates.append(os.path.join(cache_root, f"T{int(T)}", ds))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.json")):
            return SD.SequenceCache(c)
    raise FileNotFoundError(
        f"{ds}: no sequence cache found to bind split; looked in "
        f"{candidates[:5]}")


def _compare_with_previous_summary(prev_summary_path, summary_rows):
    if not os.path.exists(prev_summary_path):
        return {"compared": False,
                "reason": "previous summary CSV absent"}
    try:
        with open(prev_summary_path, encoding="utf-8") as f:
            prev_rows = list(csv.DictReader(f))
    except Exception as exc:
        return {"compared": False, "reason": f"unreadable: {exc}"}
    prev_map = {(r.get("dataset"), int(float(r.get("target_T")))): r
                for r in prev_rows}
    new_map = {(r.get("dataset"), int(r.get("target_T"))): r
               for r in summary_rows}
    compare_cols = [
        "full_dataset", "n_instances", "n_subjects",
        "class_coverage_n", "duration_median_sec", "N_native_median",
        "effective_hz_median", "effective_hz_min",
        "dc_max_rel_error_median", "l2_rel_change_median",
        "fft_vs_linear_rel_rmse_median",
        "edge_fft_vs_linear_rel_rmse_median",
        "periodic_jump_adapted_median", "roundtrip_rmse_rel_median",
        "input_elements_per_instance", "input_bytes_float32_per_instance",
        "n_parameters", "approx_forward_macs_per_instance",
        "temporal_steps_after_stride",
    ]
    max_abs = 0.0
    n_compared = 0
    mismatches = []
    for key, new_r in new_map.items():
        old_r = prev_map.get(key)
        if old_r is None:
            mismatches.append({"dataset": key[0], "target_T": key[1],
                               "reason": "missing_in_previous"})
            continue
        for col in compare_cols:
            if col not in new_r or col not in old_r:
                continue
            ov, nv = old_r[col], new_r[col]
            try:
                of, nf = float(ov), float(nv)
                diff = abs(of - nf)
                max_abs = max(max_abs, diff)
                n_compared += 1
                if diff > 1e-12:
                    mismatches.append({
                        "dataset": key[0], "target_T": key[1],
                        "column": col, "previous": of, "new": nf,
                        "abs_diff": diff})
            except (TypeError, ValueError):
                if str(ov) != str(nv):
                    mismatches.append({
                        "dataset": key[0], "target_T": key[1],
                        "column": col, "previous": ov, "new": nv})
                n_compared += 1
    return {
        "compared": True,
        "previous_summary_path": os.path.abspath(prev_summary_path),
        "n_rows_compared": len(new_map),
        "n_fields_compared": n_compared,
        "max_abs_diff": float(max_abs),
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
        "all_compared_numeric_values_match": bool(
            len(mismatches) == 0 and max_abs <= 1e-12),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--Ts", nargs="+", type=int,
                    default=list(SPECS.SENSITIVITY_TS))
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--cache_root", default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--split_dir", default=None,
                    help="directory of <Dataset>_split.json new sequence "
                         "splits for per-fold source-domain summaries")
    ap.add_argument("--no_by_fold", action="store_true",
                    help="skip per-fold source-domain summaries (not "
                         "recommended; main outputs still all-data "
                         "descriptive)")
    ap.add_argument("--reuse_per_instance_csv", action="store_true",
                    help="reuse an existing sensitivity_per_instance.csv "
                         "numeric rows to avoid recomputing resampling; "
                         "provenance is recorded in sensitivity_results.json")
    ap.add_argument("--per_instance_csv", default=None)
    ap.add_argument("--parse_roundtrip", action="store_true",
                    help="deprecated alias; roundtrip skipped only with "
                         "--no_roundtrip")
    ap.add_argument("--max_instances", type=int, default=None)
    ap.add_argument("--no_roundtrip", action="store_true")
    ap.add_argument("--hidden_dim", type=int, default=32)
    ap.add_argument("--temporal_stride", type=int, default=8)
    ap.add_argument("--feature_dim", type=int, default=64)
    args = ap.parse_args()
    project_root = os.path.abspath(args.project_root)
    out_dir = os.path.abspath(
        args.out_dir or os.path.join(project_root, "experiments",
                                     "full_sequence_har", "sensitivity"))
    split_dir = os.path.abspath(
        args.split_dir or os.path.join(project_root, "experiments",
                                       "full_sequence_har", "splits"))
    cache_root = os.path.abspath(args.cache_root)
    os.makedirs(out_dir, exist_ok=True)
    per_instance_path = os.path.abspath(
        args.per_instance_csv or os.path.join(
            out_dir, "sensitivity_per_instance.csv"))
    prev_summary_path = os.path.join(out_dir, "sensitivity_summary.csv")
    enc_kwargs = {"hidden_dim": args.hidden_dim,
                  "temporal_stride": args.temporal_stride,
                  "feature_dim": args.feature_dim,
                  "duration_dim": 16, "use_duration": True}
    Ts = [int(t) for t in args.Ts]

    classes_by_dataset = {}
    n_instances_full = {}
    n_instances_evaluated = {}
    input_shapes_by_dataset = {}
    elapsed_by_dataset = {}
    summary_rows_numeric_source = []
    reuse_provenance = {
        "reused_existing_per_instance_rows": False,
        "per_instance_csv": per_instance_path,
        "resampling_recomputed": True,
    }
    raw_rows_for_write = None
    if args.reuse_per_instance_csv:
        if not os.path.exists(per_instance_path):
            raise FileNotFoundError(
                f"--reuse_per_instance_csv requested but {per_instance_path} "
                f"does not exist")
        prev_sha = SD.sha256_file(per_instance_path)
        with open(per_instance_path, encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        reuse_provenance = {
            "reused_existing_per_instance_rows": True,
            "per_instance_csv": per_instance_path,
            "per_instance_csv_previous_sha256": prev_sha,
            "resampling_recomputed": False,
            "note": "per-instance numeric values preserved verbatim from the "
                    "previous CSV; only scope labelling columns were added; "
                    "all-data summaries and by-fold source-domain summaries "
                    "were rebuilt from these rows without re-running "
                    "resampling",
        }
        raw_rows_for_write = []
        for r in old_rows:
            new_r = dict(r)
            add_all_data_scope_fields(new_r)
            raw_rows_for_write.append(new_r)
            summary_rows_numeric_source.append(_coerce_row(new_r))
        # input shapes and class lists from sequence cache manifests
        for ds in args.datasets:
            rec_info = SD.build_instance_records(ds, project_root,
                                                 include_excluded=False)
            n_instances_full[ds] = len(rec_info["included"])
            classes_by_dataset[ds] = list(rec_info["classes"])
            input_shapes_by_dataset[ds] = {}
            for T in Ts:
                cdir = os.path.join(cache_root, f"T{T}", ds)
                mpath = os.path.join(cdir, "manifest.json")
                if not os.path.exists(mpath):
                    raise FileNotFoundError(
                        f"{ds} T={T}: cache manifest needed for reuse-mode "
                        f"compute_scale: {mpath}")
                with open(mpath, encoding="utf-8") as mf:
                    man = json.load(mf)
                input_shapes_by_dataset[ds][T] = tuple(
                    man["input_shape"])
        ds_ids_seen = {}
        for r in summary_rows_numeric_source:
            ds_ids_seen.setdefault(r["dataset"], set()).add(
                str(r["instance_id"]))
        for ds, s in ds_ids_seen.items():
            n_instances_evaluated[ds] = len(s)
    else:
        per_instance_rows = []
        for ds in args.datasets:
            rec_info = SD.build_instance_records(ds, project_root,
                                                 include_excluded=False)
            records_full = rec_info["included"]
            n_instances_full[ds] = len(records_full)
            classes_by_dataset[ds] = list(rec_info["classes"])
            records = records_full
            if args.max_instances is not None:
                records = SD._select_records_subset(
                    records, args.max_instances)
            n_instances_evaluated[ds] = len(records)
            input_shapes_by_dataset[ds] = {}
            tail_shape = None
            t0_all = time.time()
            for i, rec in enumerate(records):
                loaded = SD.load_native_sequence(rec, project_root)
                nm = loaded["meta"]
                X0 = loaded["X"]
                V0 = loaded["V"]
                N = int(X0.shape[0])
                hz = float(nm["native_hz"])
                D = float(nm["duration_support_sec"])
                if tail_shape is None:
                    tail_shape = tuple(X0.shape[1:])
                for T in Ts:
                    t0 = time.time()
                    Xa = SD.adapt_continuous_sequence(X0, T, axis=0)
                    adapt_sec = time.time() - t0
                    diag = SD.resample_diagnostics(
                        X0, Xa, T, axis=0,
                        compute_roundtrip=not args.no_roundtrip)
                    row = {
                        "dataset": ds,
                        "instance_id": rec["instance_id"],
                        "subject": rec.get("subject"),
                        "class_name": rec.get("class_name"),
                        "target_T": int(T),
                        "N_native": N,
                        "native_hz": hz,
                        "duration_support_sec": D,
                        "effective_hz": float(T / D),
                        "native_valid_fraction": float(V0.mean()),
                        "resample_method": SD.RESAMPLE_METHOD,
                        "identity_T_eq_N": bool(diag["identity_T_eq_N"]),
                        "dc_max_abs_error": diag["dc_max_abs_error"],
                        "dc_max_rel_error": diag["dc_max_rel_error"],
                        "l2_rel_change": diag["l2_rel_change"],
                        "fft_vs_linear_ref_rel_rmse":
                            diag["fft_vs_linear_ref_rel_rmse"],
                        "edge_fft_vs_linear_ref_rel_rmse":
                            diag["edge_fft_vs_linear_ref_rel_rmse"],
                        "periodic_edge_jump_native":
                            diag["periodic_edge_jump_native"],
                        "periodic_edge_jump_adapted":
                            diag["periodic_edge_jump_adapted"],
                        "roundtrip_rmse_rel":
                            diag.get("roundtrip_rmse_rel"),
                        "adapt_sec": float(adapt_sec),
                    }
                    add_all_data_scope_fields(row)
                    per_instance_rows.append(row)
                    input_shapes_by_dataset[ds][int(T)] = (
                        int(T), int(tail_shape[0]), int(tail_shape[1]),
                        int(tail_shape[2]))
                if (i + 1) % 50 == 0:
                    print(f"[{ds}] {i+1}/{len(records)} instances "
                          f"elapsed={time.time()-t0_all:.1f}s", flush=True)
            elapsed_by_dataset[ds] = float(time.time() - t0_all)
        summary_rows_numeric_source = per_instance_rows

    # all-data descriptive summary (corrected scope fields)
    summaries = summarize_all_data_rows(
        summary_rows_numeric_source, args.datasets, Ts,
        classes_by_dataset, input_shapes_by_dataset,
        {ds: (args.max_instances is None or
              args.max_instances >= n_instances_full.get(ds, 0))
         for ds in args.datasets},
        n_instances_full, enc_kwargs,
        elapsed_by_dataset=elapsed_by_dataset if not
        args.reuse_per_instance_csv else None,
        max_instances=args.max_instances,
        roundtrip_computed=not args.no_roundtrip)
    summary_rows = build_all_data_summary_rows(summaries)
    prev_compare = {"compared": False, "reason": "fresh computation"}
    if args.reuse_per_instance_csv:
        prev_compare = _compare_with_previous_summary(
            prev_summary_path, summary_rows)

    # write per-instance CSV (with scope columns; preserve reused strings)
    if raw_rows_for_write is not None:
        _write_csv_rows(per_instance_path, raw_rows_for_write,
                        fieldnames=PER_INSTANCE_FIELDS)
    else:
        _write_csv_rows(per_instance_path, summary_rows_numeric_source,
                        fieldnames=PER_INSTANCE_FIELDS)

    # per-fold source-domain summaries bound strictly to splits/cache rows
    by_fold_rows = []
    cross_fold_rows = []
    by_fold_datasets = OrderedDict()
    if not args.no_by_fold:
        for ds in args.datasets:
            split_file = os.path.join(split_dir, f"{ds}_split.json")
            if not os.path.exists(split_file):
                raise FileNotFoundError(
                    f"{ds}: new sequence split file not found for by-fold "
                    f"source-domain summary: {split_file}; pass "
                    f"--no_by_fold only if intentionally skipping")
            spec_raw = SS.load_sequence_split_spec(split_file, verify=False)
            cache = _load_cache_for_split(cache_root, ds, Ts, spec_raw)
            spec = SS.load_sequence_split_spec(
                split_file, verify=True)
            res = compute_source_domain_by_fold(
                summary_rows_numeric_source, spec, cache, Ts,
                split_file=split_file, require_all_source_rows=True)
            by_fold_datasets[ds] = res["dataset_entry"]
            by_fold_rows.extend(res["by_fold_rows"])
            cross_fold_rows.extend(res["cross_fold_rows"])

    # write remaining outputs
    _write_csv_rows(os.path.join(out_dir, "sensitivity_summary.csv"),
                    summary_rows)
    by_fold_csv = os.path.join(
        out_dir, "sensitivity_source_domain_by_fold.csv")
    cross_fold_csv = os.path.join(
        out_dir, "sensitivity_source_domain_cross_fold.csv")
    if not args.no_by_fold:
        _write_csv_rows(by_fold_csv, by_fold_rows)
        _write_csv_rows(cross_fold_csv, cross_fold_rows)
        SD._write_json(os.path.join(
            out_dir, "sensitivity_source_domain_by_fold.json"), {
            "schema": "tactile_sequence_sensitivity_by_fold/v1",
            "task_version": SPECS.TASK_VERSION,
            "protocol_version": SPECS.PROTOCOL_VERSION,
            "scope": "source_domain_by_fold",
            "source_domain_only": True,
            "outer_test_used_for_T_selection": False,
            "test_used_for_statistics": False,
            "test_used_for_T_selection": False,
            "strict_split_cache_binding_required": True,
            "Ts": Ts,
            "datasets": by_fold_datasets,
            "by_fold_csv": by_fold_csv,
            "cross_fold_csv": cross_fold_csv,
            "note": "per dataset x fold x T statistics use only that fold's "
                    "source-domain train_indices + val_indices rows; the "
                    "held-out outer test subject rows are excluded from all "
                    "statistics and are never used for T selection",
        })
    SD._write_json(os.path.join(out_dir, "sensitivity_results.json"), {
        "schema": "tactile_sequence_sensitivity_results/v2",
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "dataset_summaries": summaries,
        "by_fold_source_domain": {
            "outputs": {
                "by_fold_csv": by_fold_csv if not args.no_by_fold else None,
                "by_fold_json": os.path.join(
                    out_dir,
                    "sensitivity_source_domain_by_fold.json")
                if not args.no_by_fold else None,
                "cross_fold_csv": cross_fold_csv
                if not args.no_by_fold else None,
            },
            "scope": "source_domain_train_val_excluding_test_subject",
            "source_domain_only": True,
            "outer_test_used_for_T_selection": False,
            "test_used_for_statistics": False,
        },
        "config": {
            "Ts": Ts,
            "max_instances": args.max_instances,
            "roundtrip_computed": not args.no_roundtrip,
            "encoder_kwargs": enc_kwargs,
            "task_version": SPECS.TASK_VERSION,
            "protocol_version": SPECS.PROTOCOL_VERSION,
            "scope": ALL_DATA_SCOPE,
            "full_data_outputs_scope": ALL_DATA_SCOPE,
            "source_domain_only": False,
            "all_data_descriptive_non_official": True,
            "outer_test_used_for_T_selection": False,
            "not_valid_for_T_selection": True,
            "note": "The top-level dataset_summaries and "
                    "sensitivity_summary.csv traverse all included subjects "
                    "and are all-data descriptive diagnostics only "
                    "(source_domain_only=false; NOT for T selection). "
                    "Per-fold source-domain summaries excluding each fold's "
                    "held-out test subject are in "
                    "sensitivity_source_domain_by_fold.{csv,json} and are "
                    "the only source-domain length-sensitivity view. T* is "
                    "fixed at 1024 for the first main version.",
            "per_instance_provenance": {
                **reuse_provenance,
                "per_instance_csv_sha256": SD.sha256_file(
                    per_instance_path),
                "per_instance_csv_fields": PER_INSTANCE_FIELDS,
                "scope_columns_added": [
                    "scope", "source_domain_only",
                    "all_data_descriptive_non_official",
                    "outer_test_used_for_T_selection"],
            },
            "previous_summary_value_check": prev_compare,
        },
    })
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
