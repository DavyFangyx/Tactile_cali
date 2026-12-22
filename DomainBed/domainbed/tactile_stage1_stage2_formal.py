"""Formal Stage-1 / Stage-2 protocol helpers and runner core.

This module implements the new formal first/second-stage experiment protocol on
top of the fixed implementation in ``tactile_axis_operators``,
``tactile_stage1_axis_objects``, ``tactile_stage2_decoupling`` and
``tactile_stage2_evaluation``.

Fixed protocol points preserved
-------------------------------
* Complete native-time instance objects are derived on the native time axis
  first; only then are temporal objects length-adapted to the fixed protocol
  length ``TARGET_T = 1024`` using the existing complete-sequence adaptation
  rules (continuous real sequences: FFT resample on the whole native sequence
  only when all native entries are valid -- missing values are never zero-
  filled and FFT-imputed; binary/state masks: nearest native samples with an
  adapted validity mask; static fields / low-dimensional vectors: unchanged,
  no synthetic time expansion).  Forward temporal difference arrays of length
  ``N_native - 1`` are resampled using their own array time length and this
  convention is recorded.
* Task Y protocol uses outer leave-one-subject-out splits from the frozen split
  spec/cache with strict row binding.  Identity S protocol is built within the
  outer source domain (excluding the outer held-out subject), prefers
  same-action strata, never slices a recording, never uses the outer held-out
  subject, and reports insufficient support instead of fabricating it.
* The default identity allocation (one validation recording, one test
  recording, remaining recordings to training; structural minimum one
  recording per side) is an implementation convention, not a protocol rule.
* Variable-length contact interval tables are adapted to a fixed per-foot
  descriptive summary vector solely as an explicit implementation convention
  for encoder/readout input; the native interval table and native consistency
  checks remain the primary object records.
* No new numerical protocol thresholds are introduced.  Encoder/readout
  configurations, adaptation choices and joint-input concatenation/broadcast
  conventions are recorded explicitly as implementation conventions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from collections import Counter, OrderedDict

import numpy as np
import torch
import torch.nn as nn

from domainbed import tactile_axis_operators as OPS
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS
from domainbed import tactile_stage1_axis_objects as S1
from domainbed import tactile_stage2_decoupling as S2
from domainbed import tactile_stage2_evaluation as EV

TARGET_T = 1024
FORMAL_SCHEMA = "tactile_stage1_stage2_formal/v1"
ADAPTED_CACHE_SCHEMA = "tactile_stage1_stage2_adapted_cache/v1"
CHECKPOINT_SCHEMA = "tactile_stage1_stage2_checkpoint/v1"
MINIMAL_ARTIFACT_POLICY = "encoder_metrics_predictions_v1"

FORMAL_SEED = 0
FORMAL_ENCODER_CONFIG = ENC.merge_encoder_config({
    "latent_dim": 8,
    "max_epochs": 4,
    "max_steps_per_epoch": 12,
    "early_stop_patience": 2,
    "batch_size": 16,
    "lr": 0.01,
    "weight_decay": 1e-4,
    "selection_metric": "source_common_val_reconstruction_loss",
    "labels_used_for_encoder_fit": False,
})
FORMAL_ENCODER_CONFIG_PER_TIMESTEP_128_V1 = \
    ENC.per_timestep_128_v1_config({
        "selection_metric": "source_val_reconstruction_loss",
        "labels_used_for_encoder_fit": False,
    })
FORMAL_ENCODER_CONFIGS = {
    ENC.REPRESENTATION_VERSION_LEGACY: FORMAL_ENCODER_CONFIG,
    ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        FORMAL_ENCODER_CONFIG_PER_TIMESTEP_128_V1,
}


def encoder_config_for_version(version: str | None = None) -> dict:
    ver = str(version or ENC.REPRESENTATION_VERSION_LEGACY)
    if ver not in FORMAL_ENCODER_CONFIGS:
        raise ValueError(
            f"unknown representation_version {ver!r}; known: "
            f"{sorted(FORMAL_ENCODER_CONFIGS)}")
    return dict(FORMAL_ENCODER_CONFIGS[ver])


def default_output_subdir(version: str | None = None) -> str:
    ver = str(version or ENC.REPRESENTATION_VERSION_LEGACY)
    if ver == ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        return "per_timestep_128_v1"
    return ""


FORMAL_READOUT_CONFIG = EV._fit_readout_classification.__globals__ if False else {
    "type": "linear_probe_on_frozen_component_embedding_equal_instance_ce",
    "steps": 100,
    "lr": 0.05,
    "weight_decay": 1e-2,
    "eval_every": 25,
    "seed": FORMAL_SEED,
    "selection": "source_val_ce",
    "encoder_frozen": True,
    "nonlinear_readout": True,
    "mlp_hidden": 16,
    "mlp_steps": 100,
    "mlp_lr": 0.05,
    "labels_used_for_test": False,
    "no_input_prior_source": "source_train_labels",
}

STAGE1_EVAL_OBJECT_IDS = [
    oid for oid, e in S1.STAGE1_OBJECT_REGISTRY.items()
    if (e.get("status") == "implemented" and e.get("representative")) or
    e.get("status") == "derived_equivalence"
]
STAGE1_DERIVED_IDS = list(S1.STAGE1_DERIVED_EQUIVALENCE_IDS)
STAGE1_SCOPE_EXCLUDED_IDS = list(S1.STAGE1_DEFERRED_OBJECT_IDS)
STAGE1_LAYOUT_EXCEPTION_IDS = ("spatial.grad_grid_row", "spatial.grad_grid_col")
PAIRING_IDS = list(S2.PAIRING_IDS)
SUPTERM_PAIRINGS = ("T3", "T4")

PAIRING_REMAINDER_STRUCTURE = {
    "S1": "time_field", "S2": "time_field", "S3": "static_field",
    "T1": "time_field", "T2": "time_field", "T3": "time_field",
    "T4": "time_curve", "T5": "time_curve", "T6": "time_field",
    "B1": "time_curve", "D1": "static_field", "D2": "static_field",
}

JOINT_CONCAT_CONVENTION = (
    "Joint (theta,R) input is built from the adapted R tensor and the adapted "
    "(broadcast) theta tensor concatenated on the channel/feature axis: "
    "time-field [T,C,H,W] -> axis=1; time-curve [T,...] -> axis=1 (or last "
    "axis when 1-D); static-field [C,H,W] -> axis=0; low-dim -> flattened "
    "concatenation.  T3/T4 joint inputs concatenate [R, mean_b, std_b].  This "
    "is an implementation input convention, not a new protocol statistic."
)
INTERVAL_SUMMARY_CONVENTION = (
    "Variable-length event.contact_intervals table [K,7] is adapted to a "
    "fixed 16-dim low-dim input vector (per foot: n_intervals, "
    "n_truncated_intervals, total_contact_frames, total_observed_duration_s, "
    "mean_duration_s, population std duration_s ddof=0, max_duration_s, "
    "min_duration_s; empty valid interval list -> zeros).  This summary is an "
    "implementation convention for encoder/readout input only, not a new "
    "protocol object or threshold; native tables and consistency checks are "
    "retained."
)


def _json_safe(obj):
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        if obj.size <= 16 and obj.dtype.kind in "iufb":
            return [_json_safe(x) for x in obj.reshape(-1).tolist()]
        return {"shape": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, set):
        return sorted(_json_safe(x) for x in obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return str(obj)


def _result_storage_summary(obj):
    """Keep results/configuration; feature preprocessing is recomputable.

    In-memory probe artifacts remain untouched. A result summary must never
    repeat a 131072-element preprocessing vector in each enclosing JSON.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "_artifacts":
                continue
            if k == "embedding_standardization" and isinstance(v, dict):
                meta = {a: b for a, b in v.items()
                        if a not in ("mean", "std")}
                if "mean" in v:
                    meta["embedding_dim"] = int(np.size(v["mean"]))
                meta.update({
                    "storage": "recompute_from_encoder_and_train_instance_ids",
                    "std_threshold": 1e-8, "constant_scale": 1.0,
                })
                out[k] = meta
            else:
                out[k] = _result_storage_summary(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_result_storage_summary(v) for v in obj]
    return obj


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_json_safe(_result_storage_summary(obj)), f,
                      ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _sha256_json(obj):
    blob = json.dumps(_json_safe(obj), sort_keys=True, ensure_ascii=False,
                      default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _safe_name(s):
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))


def _config_hash(cfg):
    return _sha256_json(cfg)


def encoder_config_hash(config=None):
    return _config_hash(FORMAL_ENCODER_CONFIG if config is None else config)


def readout_config_hash(config=None):
    return _config_hash(FORMAL_READOUT_CONFIG if config is None
                        else config)


# ---------------------------------------------------------------------------
# Structure / adaptation specifications
# ---------------------------------------------------------------------------
def stage1_object_structure(oid, dataset=None):
    """Return adaptation/template structure record for a Stage-1 object."""
    entry = S1.STAGE1_OBJECT_REGISTRY.get(oid)
    if entry is None:
        raise KeyError(f"unknown stage1 object {oid!r}")
    out_struct = entry.get("output_structure")
    rec = {
        "object_id": oid,
        "registry_status": entry.get("status"),
        "representative": bool(entry.get("representative")),
        "value_branch": entry.get("value_branch"),
        "output_structure": out_struct,
        "unit": entry.get("unit"),
    }
    if dataset == "TactileUnderPressureAction" and \
            oid in STAGE1_LAYOUT_EXCEPTION_IDS:
        rec.update({
            "structure": "layout_not_applicable",
            "policy": "layout_not_applicable",
            "template": None, "kind": None, "binary": False,
            "time_axis": False,
            "reason": "layout_not_applicable",
            "note": (entry.get("layout_exception") or {}).get(
                dataset, "layout_not_applicable"),
        })
        return rec
    if out_struct == "spatiotemporal_field":
        rec.update({"structure": "time_field",
                    "policy": "continuous_fft_resample",
                    "template": "SpatioTemporalEncoder", "kind": "continuous",
                    "binary": False, "time_axis": True})
    elif out_struct == "spatiotemporal_binary_mask":
        rec.update({"structure": "time_field",
                    "policy": "binary_nearest_native",
                    "template": "SpatioTemporalEncoder", "kind": "binary",
                    "binary": True, "time_axis": True})
    elif out_struct in ("time_curve", "time_vector_curve",
                        "time_matrix3_curve", "time_region_curve",
                        "time_coord_curve", "foot_state_time_series"):
        is_binary_state = (oid == "event.foot_contact_state")
        rec.update({
            "structure": "time_curve",
            "policy": ("binary_nearest_native" if is_binary_state
                       else "continuous_fft_resample"),
            "template": "TimeCurveEncoder",
            "kind": ("binary" if is_binary_state else "continuous"),
            "binary": bool(is_binary_state),
            "time_axis": True,
        })
    elif out_struct == "interval_table_plus_list":
        rec.update({
            "structure": "lowdim",
            "policy": "interval_summary_convention",
            "template": "LowDimEncoder", "kind": "continuous",
            "binary": False, "time_axis": False,
            "convention": INTERVAL_SUMMARY_CONVENTION,
        })
    elif out_struct in ("static_field", "static_time_map"):
        rec.update({
            "structure": "static_field",
            "policy": "static_or_lowdim_no_temporal_expansion",
            "template": "StaticFieldEncoder", "kind": "continuous",
            "binary": False, "time_axis": False,
        })
    elif out_struct in ("foot_vector", "foot_coord_vector", "scalar"):
        rec.update({
            "structure": "lowdim",
            "policy": "static_or_lowdim_no_temporal_expansion",
            "template": "LowDimEncoder", "kind": "continuous",
            "binary": False, "time_axis": False,
        })
    else:
        rec.update({
            "structure": "unsupported",
            "policy": "unsupported",
            "template": None, "kind": None, "binary": False,
            "time_axis": False,
            "reason": f"unsupported_output_structure:{out_struct}",
        })
    return rec


def template_spec_for_structure(structure, kind="continuous"):
    if structure == "time_field":
        return {"template": "SpatioTemporalEncoder", "kind": kind}
    if structure == "time_curve":
        return {"template": "TimeCurveEncoder", "kind": kind}
    if structure == "static_field":
        return {"template": "StaticFieldEncoder", "kind": kind}
    if structure == "lowdim":
        return {"template": "LowDimEncoder", "kind": kind}
    raise ValueError(f"no template for structure {structure!r}")


def _interval_summary(result):
    """Fixed 16-dim per-foot descriptive summary of contact interval table."""
    if result is None or result.status not in (OPS.STATUS_DEFINED,):
        return None, None, {
            "status": None if result is None else result.status,
            "reason": None if result is None else result.reason,
            "convention": INTERVAL_SUMMARY_CONVENTION,
        }
    meta = dict(result.meta or {})
    intervals = meta.get("intervals")
    if intervals is None:
        # The table rows alone preserve count/columns enough for counts; use
        # rows if meta list absent.
        intervals = []
        if result.value is not None and np.asarray(result.value).size > 0:
            tab = np.asarray(result.value, dtype=np.float64)
            for row in tab:
                intervals.append({
                    "foot_index": int(row[0]),
                    "n_contact_frames": int(row[3]),
                    "observed_duration_seconds": float(row[6]),
                    "truncated": False,
                })
    feats = []
    per_foot = {}
    for f in range(2):
        rows = [x for x in intervals if int(x.get("foot_index", -1)) == f]
        n = len(rows)
        durs = np.asarray([float(x.get("observed_duration_seconds", 0.0))
                           for x in rows], dtype=np.float64)
        frames = sum(int(x.get("n_contact_frames", 0)) for x in rows)
        n_trunc = sum(1 for x in rows if bool(x.get("truncated", False)))
        total = float(durs.sum()) if n else 0.0
        mean = float(durs.mean()) if n else 0.0
        std = float(durs.std(ddof=0)) if n else 0.0
        mx = float(durs.max()) if n else 0.0
        mn = float(durs.min()) if n else 0.0
        feats.extend([float(n), float(n_trunc), float(frames), total,
                      mean, std, mx, mn])
        per_foot[("left", "right")[f]] = {
            "n_intervals": n, "n_truncated_intervals": n_trunc,
            "n_contact_frames_total": int(frames),
            "total_observed_duration_seconds": total,
            "mean_interval_duration_seconds": mean,
            "std_interval_duration_seconds_ddof0": std,
            "max_interval_duration_seconds": mx,
            "min_interval_duration_seconds": mn,
        }
    arr = np.asarray(feats, dtype=np.float32).reshape(1, -1)
    return arr, None, {
        "status": result.status,
        "pattern": "per_foot_8_features_x_2_feet",
        "per_foot_summary": per_foot,
        "native_n_intervals": meta.get("n_intervals"),
        "native_n_truncated_intervals": meta.get("n_truncated_intervals"),
        "native_per_foot": meta.get("per_foot"),
        "convention": INTERVAL_SUMMARY_CONVENTION,
    }


def adapt_object_result(result, spec, loaded_meta=None, *,
                        target_T=TARGET_T, time_axis_convention=None):
    """Adapt one native ObjectResult to fixed encoder input representation."""
    loaded_meta = dict(loaded_meta or {})
    spec = dict(spec or {})
    base = {
        "object_id": spec.get("object_id"),
        "structure": spec.get("structure"),
        "policy": spec.get("policy"),
        "template": spec.get("template"),
        "kind": spec.get("kind", "continuous"),
        "binary": bool(spec.get("binary", False)),
        "status": None if result is None else result.status,
        "reason": None if result is None else result.reason,
        "unit": None if result is None else result.unit,
        "array": None,
        "mask": None,
        "available": False,
        "adapted_shape": None,
        "native_shape": None,
        "target_T": int(target_T),
        "time_axis_convention": time_axis_convention,
        "convention_note": spec.get("convention"),
    }
    if spec.get("structure") == "layout_not_applicable":
        base.update({"available": False,
                     "reason": spec.get("reason", "layout_not_applicable"),
                     "status": "layout_not_applicable",
                     "layout_not_applicable": True,
                     "note": spec.get("note")})
        return base
    if result is None or result.value is None:
        base.update({
            "available": False,
            "reason": (("status:%s:%s" % {
                "s": base["status"], "r": base["reason"]}) if False else
                f"status:{base['status']}:{base['reason']}"),
        })
        return base
    status = str(result.status)
    if status in (OPS.STATUS_LAYOUT_NOT_APPLICABLE,
                  OPS.STATUS_NOT_IN_FIRST_BATCH_SCOPE, OPS.STATUS_DEFERRED):
        base.update({"available": False,
                     "reason": f"status:{status}:{result.reason}"})
        return base
    if spec.get("structure") == "unsupported":
        base.update({"available": False,
                     "reason": spec.get("reason", "unsupported_structure")})
        return base
    if spec.get("policy") == "interval_summary_convention":
        arr, mask, info = _interval_summary(result)
        if arr is None:
            base.update({"available": False,
                         "reason": info.get("reason") or "interval_missing"})
            return base
        base.update({
            "available": True, "array": arr, "mask": mask,
            "adapted_shape": list(arr.shape),
            "native_shape": (None if result.value is None else
                             list(np.asarray(result.value).shape)),
            "interval_summary": info,
        })
        return base
    arr = np.asarray(result.value, dtype=np.float64)
    valid = (np.asarray(result.valid, dtype=bool)
             if result.valid is not None else np.isfinite(arr))
    if valid.shape != arr.shape:
        base.update({"available": False, "reason": "valid_shape_mismatch"})
        return base
    base["native_shape"] = list(arr.shape)
    base["native_n_valid_elements"] = int(valid.sum())
    base["native_n_total_elements"] = int(valid.size)
    base["native_valid_fraction"] = (float(valid.mean())
                                     if valid.size else None)
    struct = spec.get("structure")
    time_curve_1d_reshaped = False
    if struct == "time_curve" and arr.ndim == 1:
        # TimeCurveEncoder expects [T, ...] with at least 2 dims; reshape
        # 1-D time curve [T] -> [T, 1] as an implementation convention.
        time_curve_1d_reshaped = True
        arr = arr.reshape(-1, 1)
        valid = valid.reshape(-1, 1)
        base["time_curve_1d_reshaped_to_T_by_1"] = True
        base["native_shape_original_1d"] = list(base["native_shape"])
    if struct in ("time_field", "time_curve"):
        N_arr = int(arr.shape[0])
        base["native_array_time_len"] = N_arr
        if N_arr < 1:
            base.update({"available": False, "reason": "empty_time_axis"})
            return base
        if int(loaded_meta.get("N_native", N_arr)) != N_arr:
            base["time_axis_note"] = (
                "native_array_time_len_differs_from_loaded_N_native; "
                "resampled using the actual array time axis length")
        if spec.get("binary"):
            if not bool(valid.any()):
                base.update({"available": False, "reason": "no_valid_elements"})
                return base
            vals = arr[valid]
            if not np.isfinite(vals).all() or not np.isin(
                    np.unique(vals), [0.0, 1.0]).all():
                base.update({
                    "available": False,
                    "reason": "nonbinary_values_in_valid_support"})
                return base
            xbin = np.where(valid, arr, 0.0).astype(np.float32)
            Xa = SD.adapt_binary_or_validity_mask(xbin, int(target_T),
                                                  axis=0)
            Va = SD.adapt_binary_or_validity_mask(valid, int(target_T),
                                                  axis=0)
            mask = None if bool(Va.all()) else Va
            base.update({
                "available": True, "array": np.asarray(Xa, dtype=np.float32),
                "mask": mask, "adapted_shape": list(Xa.shape),
                "adapted_valid_fraction": float(Va.mean()),
                "adaptation": {
                    "policy": "binary_nearest_native",
                    "fft_used": False,
                    "target_T": int(target_T),
                    "native_array_time_len": N_arr,
                    "metadata": SD.binary_adaptation_metadata(
                        N_arr, int(target_T)),
                    "missing_not_zero_filled": True,
                },
            })
            return base
        # continuous temporal object
        if not bool(np.isfinite(arr[valid]).all()):
            base.update({"available": False,
                         "reason": "nonfinite_values_in_continuous_valid"})
            return base
        if bool(valid.all()):
            if not bool(np.isfinite(arr).all()):
                base.update({"available": False,
                             "reason": "nonfinite_values_in_continuous_native"})
                return base
            Xa = SD.adapt_continuous_sequence(arr, int(target_T), axis=0)
            base.update({
                "available": True,
                "array": np.asarray(Xa, dtype=np.float32),
                "mask": None, "adapted_shape": list(Xa.shape),
                "adapted_valid_fraction": 1.0,
                "adaptation": {
                    "policy": "continuous_fft_resample",
                    "fft_used": True,
                    "target_T": int(target_T),
                    "native_array_time_len": N_arr,
                    "source_loaded_N_native": loaded_meta.get("N_native"),
                    "target_dtype": "float32",
                    "missing_not_zero_filled": True,
                    "note": ("native complete instance derived first; FFT "
                             "resample on full native time axis only, no "
                             "amplitude scaling/clipping, no spatial "
                             "interpolation"),
                },
            })
            return base
        # Partial native validity (missing observations or structurally
        # undefined denominator/event entries): FFT zero-fill/imputation is
        # forbidden.  Use nearest native sample mapping with an adapted
        # validity mask so invalid entries are excluded from losses/metrics.
        idx = SD.nearest_native_indices(N_arr, int(target_T))
        xclean = np.where(valid, arr, 0.0)
        Xa = np.take(xclean, idx, axis=0).astype(np.float32)
        Va = np.take(valid, idx, axis=0).astype(bool)
        mask = None if bool(Va.all()) else Va
        base.update({
            "available": True,
            "array": np.asarray(Xa, dtype=np.float32),
            "mask": mask,
            "adapted_shape": list(Xa.shape),
            "adapted_valid_fraction": float(Va.mean()),
            "native_valid_fraction": float(valid.mean()),
            "adaptation": {
                "policy": "continuous_nearest_masked_partial_validity",
                "fft_used": False,
                "target_T": int(target_T),
                "native_array_time_len": N_arr,
                "source_loaded_N_native": loaded_meta.get("N_native"),
                "target_dtype": "float32",
                "native_valid_fraction": float(valid.mean()),
                "adapted_valid_fraction": float(Va.mean()),
                "missing_not_zero_filled": True,
                "invalid_tensor_storage": (
                    "invalid entries stored as 0 for tensor construction only "
                    "and masked out of encoder standardization, "
                    "reconstruction loss/metrics and readout statistics; "
                    "never counted as valid observations"),
                "metadata": SD.binary_adaptation_metadata(
                    N_arr, int(target_T)),
                "convention_note": (
                    "Implementation length-adaptation convention for "
                    "continuous temporal objects with partial native "
                    "invalidity: nearest native sample mapping plus adapted "
                    "validity mask; no FFT over zero-filled missing and no "
                    "interpolation/imputation of invalid values.  Not a new "
                    "protocol threshold."),
            },
        })
        return base
    if struct == "static_field":
        if not bool(valid.any()):
            base.update({"available": False, "reason": "no_valid_elements"})
            return base
        if not bool(np.isfinite(arr[valid]).all()):
            base.update({"available": False,
                         "reason": "nonfinite_values_in_valid_support"})
            return base
        mask = None if bool(valid.all()) else valid.copy()
        out_arr = np.where(valid, arr, np.nan).astype(np.float32)
        base.update({
            "available": True, "array": out_arr, "mask": mask,
            "adapted_shape": list(out_arr.shape),
            "adapted_valid_fraction": float(valid.mean()),
            "adaptation": {
                "policy": "static_or_lowdim_no_temporal_expansion",
                "target_T": None,
                "temporal_adaptation": "not_applicable",
                "no_synthetic_time_points_added": True,
            },
        })
        return base
    if struct == "lowdim":
        if arr.ndim == 0:
            arr = arr.reshape(1)
            valid = valid.reshape(1)
        if not bool(valid.any()):
            base.update({"available": False, "reason": "no_valid_elements"})
            return base
        if not bool(np.isfinite(arr[valid]).all()):
            base.update({"available": False,
                         "reason": "nonfinite_values_in_valid_support"})
            return base
        mask = None if bool(valid.all()) else valid.copy()
        out_arr = np.where(valid, arr, np.nan).astype(np.float32)
        base.update({
            "available": True, "array": out_arr, "mask": mask,
            "adapted_shape": list(out_arr.shape),
            "adapted_valid_fraction": float(valid.mean()),
            "adaptation": {
                "policy": "static_or_lowdim_no_temporal_expansion",
                "target_T": None,
                "temporal_adaptation": "not_applicable",
                "scalar_reshaped_to_shape_1": bool(arr.size == 1),
            },
        })
        return base
    base.update({"available": False,
                 "reason": f"unknown_structure:{struct}"})
    return base


# ---------------------------------------------------------------------------
# Pairing branch construction / conversion helpers
# ---------------------------------------------------------------------------
def _result_key(prefix_pid, role):
    return f"stage2::{prefix_pid}::{role}"


def _combine_masks(masks_shapes, target_shape):
    any_mask = False
    out = np.ones(target_shape, dtype=bool)
    for m in masks_shapes:
        if m is None:
            continue
        any_mask = True
        ma = np.asarray(m, dtype=bool)
        if ma.shape != target_shape:
            ma = _broadcast_to_target_bool(ma, target_shape)
        out = out & ma
    return out if any_mask and not bool(out.all()) else None


def _broadcast_to_target_bool(arr, target_shape):
    arr = np.asarray(arr, dtype=bool)
    target_shape = tuple(int(x) for x in target_shape)
    if arr.shape == target_shape:
        return arr
    if arr.size == 1:
        return np.broadcast_to(arr.reshape(1), target_shape)
    if arr.ndim == len(target_shape):
        try:
            return np.broadcast_to(arr, target_shape)
        except ValueError:
            pass
    if arr.ndim < len(target_shape):
        if arr.shape == target_shape[1:]:
            return np.broadcast_to(arr[None], target_shape)
        if arr.shape[0] == target_shape[0]:
            new = arr.reshape(arr.shape +
                               (1,) * (len(target_shape) - arr.ndim))
            return np.broadcast_to(new, target_shape)
        if arr.shape == target_shape[-arr.ndim:]:
            new = arr.reshape((1,) * (len(target_shape) - arr.ndim) +
                              arr.shape)
            return np.broadcast_to(new, target_shape)
    raise ValueError(f"cannot broadcast mask shape {arr.shape} -> "
                     f"{target_shape}")


def _broadcast_to_target(arr, target_shape):
    arr = np.asarray(arr, dtype=np.float64)
    target_shape = tuple(int(x) for x in target_shape)
    if arr.shape == target_shape:
        return arr
    if arr.size == 1:
        return np.broadcast_to(arr.reshape(1), target_shape).copy()
    if arr.ndim == len(target_shape):
        try:
            return np.broadcast_to(arr, target_shape).copy()
        except ValueError:
            pass
    if arr.ndim < len(target_shape):
        if arr.shape == target_shape[1:]:
            new = arr[None]
        elif arr.shape[0] == target_shape[0]:
            new = arr.reshape(arr.shape +
                              (1,) * (len(target_shape) - arr.ndim))
        elif arr.shape == target_shape[-arr.ndim:]:
            new = arr.reshape((1,) * (len(target_shape) - arr.ndim) +
                              arr.shape)
        else:
            raise ValueError(f"cannot broadcast shape {arr.shape} -> "
                             f"{target_shape}")
        if np.broadcast_shapes(new.shape, target_shape) != target_shape:
            raise ValueError(f"incompatible broadcast shape {new.shape} -> "
                             f"{target_shape}")
        return np.broadcast_to(new, target_shape).copy()
    raise ValueError(f"cannot broadcast shape {arr.shape} -> "
                     f"{target_shape}")


def _concat_joint_arrays(arrays, masks, structure):
    """Concatenate adapted tensors along recorded channel/feature axis."""
    arrays = [np.asarray(a, dtype=np.float32) for a in arrays]
    if structure == "lowdim":
        flat = [a.reshape(-1) for a in arrays]
        mflat = []
        any_mask = False
        for a, m in zip(arrays, masks):
            if m is None:
                mflat.append(np.ones(a.size, dtype=bool))
            else:
                any_mask = True
                mflat.append(np.asarray(m, dtype=bool).reshape(-1))
        out = np.concatenate(flat, axis=0).astype(np.float32)
        mo = np.concatenate(mflat, axis=0) if any_mask else None
        if mo is not None and bool(mo.all()):
            mo = None
        return out, mo
    target_shape = arrays[0].shape
    b_arrays = [arrays[0]]
    b_masks = [masks[0]]
    for a, m in zip(arrays[1:], masks[1:]):
        b_arrays.append(_broadcast_to_target(a, target_shape).astype(
            np.float32))
        b_masks.append(None if m is None else _broadcast_to_target_bool(
            m, target_shape))
    if structure == "time_field":
        if len(target_shape) != 4:
            raise ValueError(f"time_field joint expects 4D, got "
                             f"{target_shape}")
        axis = 1
    elif structure == "time_curve":
        if len(target_shape) == 1:
            out = np.stack(b_arrays, axis=-1).astype(np.float32)
            mo = _combine_masks(b_masks, out.shape)
            return out, mo
        axis = 1
    elif structure == "static_field":
        if len(target_shape) != 3:
            raise ValueError(f"static_field joint expects 3D, got "
                             f"{target_shape}")
        axis = 0
    elif structure == "lowdim":
        raise AssertionError
    else:
        raise ValueError(f"unknown joint structure {structure!r}")
    out = np.concatenate(b_arrays, axis=axis).astype(np.float32)
    mo = None
    if any(m is not None for m in b_masks):
        expanded = []
        for a, m in zip(b_arrays, b_masks):
            mm = np.ones(a.shape, dtype=bool) if m is None else m
            expanded.append(mm)
        mo = np.concatenate(expanded, axis=axis)
        if bool(mo.all()):
            mo = None
    return out, mo


def _combine_two_factor_theta(mean_ad, std_ad, pid):
    """Combine T3/T4 mean/std subterms into the joint pair theta input."""
    base = {
        "object_id": _result_key(pid, "theta"),
        "structure": "static_field" if (
            mean_ad.get("array") is not None and
            mean_ad["array"].ndim == 3) else "lowdim",
        "policy": "constructed_multi_stat_factor_pair_convention",
        "kind": "continuous", "binary": False,
        "available": False, "array": None, "mask": None,
        "reason": None, "status": "constructed",
        "template": None, "convention_note": (
            "T3/T4 multi-stat factor theta is the joint pair (mean, std) "
            "adapted arrays stacked on channel/feature axis=0 as one fixed "
            "input; this is an input convention, while subterms mean-only and "
            "std-only are separately evaluated."),
    }
    if not mean_ad.get("available") or not std_ad.get("available"):
        base["reason"] = (
            "factor_subterm_unavailable:mean=%s,std=%s" % (
                mean_ad.get("available"), std_ad.get("available")))
        return base
    a = np.asarray(mean_ad["array"], dtype=np.float32)
    b = np.asarray(std_ad["array"], dtype=np.float32)
    if a.shape != b.shape:
        base["reason"] = f"factor_subterm_shape_mismatch:{a.shape}!={b.shape}"
        return base
    def _stack_pair(x, y, mask_x, mask_y):
        if x.ndim == 3:
            z = np.concatenate([x, y], axis=0).astype(np.float32)
            if mask_x is None and mask_y is None:
                return z, None
            m = np.ones((2,) + x.shape, dtype=bool)
            if mask_x is not None:
                m[0] = np.asarray(mask_x, dtype=bool)
            if mask_y is not None:
                m[1] = np.asarray(mask_y, dtype=bool)
            mm = np.concatenate([m[0], m[1]], axis=0)
            return z, (None if bool(mm.all()) else mm)
        # low-dim scalar/vector: flatten and concatenate into one vector
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        z = np.concatenate([xf, yf], axis=0).astype(np.float32)
        if mask_x is None and mask_y is None:
            return z, None
        mx = (np.ones(xf.size, dtype=bool) if mask_x is None else
              np.asarray(mask_x, dtype=bool).reshape(-1))
        my = (np.ones(yf.size, dtype=bool) if mask_y is None else
              np.asarray(mask_y, dtype=bool).reshape(-1))
        mm = np.concatenate([mx, my], axis=0)
        return z, (None if bool(mm.all()) else mm)
    out, mo = _stack_pair(a, b, mean_ad.get("mask"), std_ad.get("mask"))
    base.update({
        "available": True, "array": out, "mask": mo,
        "adapted_shape": list(out.shape),
        "adapted_valid_fraction": float(
            (np.ones(out.shape, bool) if mo is None else mo).mean()),
        "adaptation": {"policy": "constructed_multi_stat_factor_pair",
                       "target_T": None,
                       "temporal_adaptation": "not_applicable",
                       "convention_note": (
                           "T3/T4 joint theta concatenates adapted mean and "
                           "std subterms: static fields channel axis=0; "
                           "low-dim flattened vector concat; input convention "
                           "only")},
    })
    base["structure"] = "static_field" if out.ndim == 3 else "lowdim"
    base["template"] = ("StaticFieldEncoder"
                        if base["structure"] == "static_field"
                        else "LowDimEncoder")
    return base


def _build_joint_branch(pid, theta_adapted, r_adapted, mean_ad=None,
                        std_ad=None):
    r_struct = r_adapted.get("structure")
    base = {
        "object_id": _result_key(pid, "joint"),
        "structure": r_struct,
        "policy": "constructed_joint_input_convention",
        "template": r_adapted.get("template"),
        "kind": "continuous", "binary": False,
        "available": False, "array": None, "mask": None,
        "reason": None, "status": "constructed",
        "adapted_shape": None,
        "convention_note": JOINT_CONCAT_CONVENTION,
    }
    if not r_adapted.get("available") or r_adapted.get("array") is None:
        base["reason"] = "remainder_unavailable:" + str(
            r_adapted.get("reason"))
        return base
    if pid in SUPTERM_PAIRINGS:
        if mean_ad is None or std_ad is None or \
                not mean_ad.get("available") or not std_ad.get("available"):
            base["reason"] = "factor_subterms_unavailable"
            return base
        try:
            arr, mask = _concat_joint_arrays(
                [r_adapted["array"], mean_ad["array"], std_ad["array"]],
                [r_adapted.get("mask"), mean_ad.get("mask"),
                 std_ad.get("mask")], r_struct)
        except Exception as exc:
            base["reason"] = f"joint_concat_error:{exc}"
            return base
    else:
        if not theta_adapted.get("available") or \
                theta_adapted.get("array") is None:
            base["reason"] = "theta_unavailable:" + str(
                theta_adapted.get("reason"))
            return base
        try:
            arr, mask = _concat_joint_arrays(
                [r_adapted["array"], theta_adapted["array"]],
                [r_adapted.get("mask"), theta_adapted.get("mask")], r_struct)
        except Exception as exc:
            base["reason"] = f"joint_concat_error:{exc}"
            return base
    if not np.isfinite(arr[np.ones(arr.shape, bool) if mask is None
                           else mask]).all():
        base["reason"] = "joint_nonfinite_on_valid_support"
        return base
    base.update({
        "available": True, "array": arr, "mask": mask,
        "adapted_shape": list(arr.shape),
        "adapted_valid_fraction": float(
            (np.ones(arr.shape, bool) if mask is None else mask).mean()),
        "adaptation": {
            "policy": "constructed_joint_input_broadcast_concat",
            "convention": JOINT_CONCAT_CONVENTION,
            "target_T": r_adapted.get("adaptation", {}).get("target_T"),
        },
    })
    return base


def _compact_stage1_object_summary(o):
    meta = dict(o.meta or {})
    return {
        "object_id": o.object_id,
        "status": o.status,
        "reason": o.reason,
        "unit": o.unit,
        "shape": None if o.value is None else list(o.value.shape),
        "n_valid": o.n_valid(),
        "n_total": o.n_total(),
        "coverage": o.coverage(),
        "per_foot": _json_safe(meta.get("per_foot")),
        "n_intervals": meta.get("n_intervals"),
        "n_truncated_intervals": meta.get("n_truncated_intervals"),
        "layout_exception": _json_safe(meta.get("layout_exception")),
        "exception_reason": meta.get("exception_reason"),
        "computed": meta.get("computed"),
        "ddof": meta.get("ddof"),
    }


def _compact_stage1_checks(checks):
    rels = {}
    for k, v in (checks.get("relations") or {}).items():
        rels[k] = {
            "relation_type": v.get("relation_type"),
            "status": v.get("status"),
            "condition_met": v.get("condition_met"),
            "checked": v.get("checked"),
            "passed": v.get("passed"),
            "n_checked": v.get("n_checked"),
            "max_abs_error": v.get("max_abs_error"),
            "max_rel_error": v.get("max_rel_error"),
            "reason": v.get("reason"),
            "condition_reason": v.get("condition_reason"),
        }
    return {
        "all_checked_passed": checks.get("all_checked_passed"),
        "failed_relations": checks.get("failed_relations"),
        "checked_relations": checks.get("checked_relations"),
        "condition_not_met_relations": checks.get(
            "condition_not_met_relations"),
        "relations": rels,
    }


def _compact_pairing_summary(pair):
    rec = dict(pair.recovery or {})
    std = dict(pair.standardization or {})
    std_summary = {
        "epsilon": std.get("epsilon"),
        "rule": std.get("rule"),
        "raw_std_summary": None,
        "actual_divisor_summary": None,
        "floor_applied_count": std.get("floor_applied_count"),
    }
    for key in ("raw_std", "actual_divisor"):
        arr = std.get(key)
        if isinstance(arr, np.ndarray):
            fin = arr[np.isfinite(arr)]
            std_summary[key + "_summary"] = {
                "shape": list(arr.shape),
                "finite_count": int(fin.size),
                "min": float(fin.min()) if fin.size else None,
                "max": float(fin.max()) if fin.size else None,
                "zero_count": int((fin == 0).sum()) if fin.size else 0,
            }
        elif arr is not None:
            std_summary[key + "_summary"] = _json_safe(arr)
    floor_mask = std.get("floor_applied_mask")
    if isinstance(floor_mask, np.ndarray):
        std_summary["floor_applied_count"] = int(floor_mask.sum())
        std_summary["floor_applied_mask_any"] = bool(floor_mask.any())
    return {
        "pairing_id": pair.pairing_id,
        "name": pair.name,
        "status": pair.status,
        "executed": bool(pair.executed),
        "reason": pair.reason,
        "mother_object_id": getattr(pair.mother, "object_id", None),
        "factor_object_ids": [getattr(f, "object_id", str(f))
                              for f in (pair.factors or [])],
        "factor_subterm_keys": sorted((pair.factor_subterms or {}).keys()),
        "remainder_object_id": pair.remainder.object_id,
        "remainder_unit": pair.remainder_unit,
        "remainder_dimensions": pair.remainder_dimensions,
        "epsilon": std.get("epsilon"),
        "standardization": std_summary,
        "recovery": _json_safe(rec),
        "support": _json_safe(pair.support or {}),
        "states": _json_safe(pair.states or {}),
        "units": _json_safe(pair.units or {}),
        "broadcast": _json_safe(pair.broadcast or {}),
        "template_factor_object": _json_safe(pair.template_factor_object),
    }


def _context_summary(ctx):
    return {
        "dataset": ctx.dataset,
        "T_native": int(ctx.T),
        "layout_shape": [int(ctx.H), int(ctx.W)],
        "dt": float(ctx.dt),
        "duration_support_sec_ctx": float(ctx.D),
        "load_unit": ctx.load_unit,
        "raw_unit": ctx.raw_unit,
        "coords_order": list(ctx.coords_order),
        "coords_unit": ctx.coords_unit,
        "cell_area_unit": ctx.cell_area_unit,
        "region_names": list(ctx.region_names),
        "grid_gradient_applicable": bool(ctx.grid_gradient_applicable),
        "grid_gradient_exception_reason":
            ctx.grid_gradient_exception_reason,
        "grid_axis_coord_interpretation":
            ctx.grid_axis_coord_interpretation,
        "contact_rule": _json_safe(ctx.contact_meta),
        "n_valid_native": int(np.asarray(ctx.V).sum()),
        "n_total_native": int(np.asarray(ctx.V).size),
    }


def _load_meta_compact(loaded):
    nm = loaded.get("meta") or {}
    keep = ("N_native", "native_hz", "native_start", "duration_support_sec",
            "field_unit", "raw_unit", "area_conversion", "validity_rule",
            "layout", "native_layout", "native_valid_all",
            "native_valid_fraction", "protocol_valid_all")
    return {k: _json_safe(nm.get(k)) for k in keep if k in nm}


# ---------------------------------------------------------------------------
# Native instance bundle construction (shard payload for adapted cache)
# ---------------------------------------------------------------------------
def _structure_spec_for_object(oid, dataset, fallback_structure=None):
    if oid in S1.STAGE1_OBJECT_REGISTRY:
        return stage1_object_structure(oid, dataset=dataset)
    if fallback_structure is None:
        raise KeyError(f"cannot resolve structure for object {oid!r}")
    if fallback_structure in ("time_field", "time_curve"):
        policy = "continuous_fft_resample"
    elif fallback_structure == "static_field":
        policy = "static_or_lowdim_no_temporal_expansion"
    elif fallback_structure == "lowdim":
        policy = "static_or_lowdim_no_temporal_expansion"
    else:
        raise ValueError(f"unsupported fallback structure {fallback_structure}")
    tpl = template_spec_for_structure(fallback_structure, "continuous")
    return {
        "object_id": oid, "structure": fallback_structure,
        "policy": policy, "template": tpl["template"], "kind": "continuous",
        "binary": False, "time_axis": fallback_structure in (
            "time_field", "time_curve"),
    }


def _ensure_adapted_key(adapted, result_obj, key, dataset, loaded_meta,
                        fallback_structure=None, forced_spec=None):
    if key in adapted:
        return key
    spec = (dict(forced_spec) if forced_spec is not None else
            _structure_spec_for_object(
                getattr(result_obj, "object_id", key), dataset,
                fallback_structure=fallback_structure))
    spec = dict(spec)
    spec.setdefault("object_id", key)
    ad = adapt_object_result(result_obj, spec, loaded_meta,
                             target_T=TARGET_T)
    ad["input_key"] = key
    adapted[key] = ad
    return key


def _pairing_branch_map_for_instance(adapted, dataset, loaded_meta, pairs):
    """Construct adapted Stage-2 branch inputs and static branch map."""
    branch_map = OrderedDict()
    extra_specs = {}
    for pid in PAIRING_IDS:
        pair = pairs[pid]
        if pid in SUPTERM_PAIRINGS:
            fsub = pair.factor_subterms or {}
            mean_obj = fsub.get("mean")
            std_obj = fsub.get("std")
            if not isinstance(mean_obj, OPS.ObjectResult):
                mean_obj = pair.factors[0] if pair.factors else None
            if not isinstance(std_obj, OPS.ObjectResult):
                std_obj = pair.factors[1] if len(pair.factors or []) > 1 \
                    else None
            if mean_obj is not None:
                mean_key = _ensure_adapted_key(
                    adapted, mean_obj, mean_obj.object_id, dataset,
                    loaded_meta)
            else:
                mean_key = _result_key(pid, "theta_mean")
            if std_obj is not None:
                std_key = _ensure_adapted_key(
                    adapted, std_obj, std_obj.object_id, dataset,
                    loaded_meta)
            else:
                std_key = _result_key(pid, "theta_std")
            mean_ad = adapted.get(mean_key)
            std_ad = adapted.get(std_key)
            theta_key = _result_key(pid, "theta")
            if theta_key not in adapted:
                theta_ad = _combine_two_factor_theta(
                    mean_ad or {"available": False,
                                "reason": "mean_missing"},
                    std_ad or {"available": False, "reason": "std_missing"},
                    pid)
                theta_ad["input_key"] = theta_key
                adapted[theta_key] = theta_ad
            subterm_roles = {
                "theta_mean": mean_key,
                "theta_std": std_key,
                "theta_joint": theta_key,
            }
            mean_for_joint = mean_ad
            std_for_joint = std_ad
        else:
            fac = pair.factors[0] if pair.factors else None
            if fac is not None and hasattr(fac, "object_id"):
                theta_key = _ensure_adapted_key(
                    adapted, fac, fac.object_id, dataset, loaded_meta)
            else:
                theta_key = _result_key(pid, "theta")
                if theta_key not in adapted:
                    adapted[theta_key] = {
                        "object_id": theta_key, "input_key": theta_key,
                        "structure": "lowdim", "policy": "unavailable",
                        "template": "LowDimEncoder", "kind": "continuous",
                        "binary": False, "available": False,
                        "array": None, "mask": None,
                        "reason": "factor_object_missing",
                        "status": "missing",
                    }
            subterm_roles = {}
            mean_for_joint = None
            std_for_joint = None
        # mother X
        mother_obj = pair.mother
        mid = getattr(mother_obj, "object_id", None)
        if mid is not None and mid in adapted:
            mother_key = mid
        else:
            mother_key = _result_key(pid, "X")
            if mother_obj is not None:
                fallback = ("time_field" if pid in (
                    "S1", "S2", "T1", "T2", "T3", "T6") else
                    "static_field" if pid == "S3" else "time_curve")
                _ensure_adapted_key(
                    adapted, mother_obj, mother_key, dataset, loaded_meta,
                    fallback_structure=fallback,
                    forced_spec={
                        "object_id": mother_key,
                        "structure": fallback,
                        "policy": ("continuous_fft_resample"
                                   if fallback != "static_field" else
                                   "static_or_lowdim_no_temporal_expansion"),
                        "template": template_spec_for_structure(
                            fallback)["template"],
                        "kind": "continuous", "binary": False,
                        "time_axis": fallback != "static_field",
                    })
            else:
                adapted[mother_key] = {
                    "object_id": mother_key, "input_key": mother_key,
                    "structure": "lowdim", "policy": "unavailable",
                    "template": "LowDimEncoder", "kind": "continuous",
                    "binary": False, "available": False,
                    "array": None, "mask": None,
                    "reason": "mother_object_missing",
                    "status": "missing",
                }
        # remainder R
        r_struct = PAIRING_REMAINDER_STRUCTURE[pid]
        r_key = _result_key(pid, "R")
        if pair.remainder is None:
            adapted[r_key] = {
                "object_id": r_key, "input_key": r_key,
                "structure": r_struct, "policy": "unavailable",
                "template": template_spec_for_structure(r_struct)["template"],
                "kind": "continuous", "binary": False,
                "available": False, "array": None, "mask": None,
                "reason": "remainder_missing", "status": "pairing_unavailable",
            }
        else:
            spec = {
                "object_id": pair.remainder.object_id,
                "structure": r_struct,
                "policy": ("continuous_fft_resample"
                           if r_struct in ("time_field", "time_curve")
                           else "static_or_lowdim_no_temporal_expansion"),
                "template": template_spec_for_structure(r_struct)["template"],
                "kind": "continuous", "binary": False,
                "time_axis": r_struct in ("time_field", "time_curve"),
            }
            ad = adapt_object_result(pair.remainder, spec, loaded_meta,
                                     target_T=TARGET_T)
            ad["input_key"] = r_key
            if not pair.executed or pair.status != OPS.STATUS_DEFINED:
                if ad.get("available"):
                    # native pairing was skipped/unavailable: do not treat
                    # remainder as an evaluable branch
                    ad["available"] = True if pair.executed else False
                if pair.status != OPS.STATUS_DEFINED and \
                        pair.status != OPS.STATUS_DEFINED:
                    if not pair.executed or pair.remainder.value is None:
                        ad["available"] = False
                        ad["reason"] = (
                            f"pairing_status:{pair.status}:{pair.reason}")
            if pair.remainder.value is None or not bool(pair.executed):
                ad["available"] = False
                ad["reason"] = f"pairing_status:{pair.status}:{pair.reason}"
            adapted[r_key] = ad
        # joint (theta, R)
        j_key = _result_key(pid, "joint")
        theta_ad = adapted.get(theta_key)
        r_ad = adapted.get(r_key)
        joint_ad = _build_joint_branch(
            pid, theta_ad or {"available": False, "reason": "theta_missing"},
            r_ad or {"available": False, "structure": r_struct,
                     "template": template_spec_for_structure(
                         r_struct)["template"],
                     "reason": "remainder_missing"},
            mean_ad=mean_for_joint, std_ad=std_for_joint)
        joint_ad["input_key"] = j_key
        adapted[j_key] = joint_ad
        branch_map[pid] = {
            "pairing_id": pid,
            "name": pair.name,
            "roles": {
                "X": {"input_key": mother_key},
                "theta": {"input_key": theta_key},
                "R": {"input_key": r_key},
                "joint": {"input_key": j_key},
            },
            "subterm_roles": subterm_roles,
            "mother_object_id": mid,
            "factor_object_ids": [
                getattr(f, "object_id", str(f))
                for f in (pair.factors or [])],
            "factor_subterm_keys": sorted(
                (pair.factor_subterms or {}).keys()),
            "remainder_object_id": getattr(pair.remainder, "object_id", None),
            "remainder_structure": r_struct,
            "factor_subterm_rule": S2.PAIRING_SPECS[pid].get(
                "factor_subterm_rule"),
            "epsilon_rule": S2.PAIRING_SPECS[pid].get("epsilon_rule"),
            "valid_condition": S2.PAIRING_SPECS[pid].get("valid_condition"),
            "support_rule": S2.PAIRING_SPECS[pid].get("support_rule"),
        }
    return branch_map


def compute_instance_bundle(dataset, record, project_root, *,
                            target_T=TARGET_T):
    """Compute native Stage-1/2 objects, checks and adapted branch inputs."""
    loaded = SD.load_native_sequence(record, project_root)
    ctx = OPS.AxisFieldContext.from_native_loaded(
        loaded, dataset=dataset, project_root=project_root)
    objs = S1.compute_stage1_objects(ctx)
    checks = S1.check_stage1_native_identities(ctx, objs)
    pairs = S2.build_all_pairings(ctx)
    loaded_meta = dict(loaded.get("meta") or {})
    loaded_meta_compact = _load_meta_compact(loaded)

    adapted = OrderedDict()
    for oid in STAGE1_EVAL_OBJECT_IDS:
        spec = stage1_object_structure(oid, dataset=dataset)
        spec = dict(spec)
        spec["object_id"] = oid
        ad = adapt_object_result(objs[oid], spec, loaded_meta,
                                 target_T=target_T)
        ad["input_key"] = oid
        adapted[oid] = ad
    branch_map = _pairing_branch_map_for_instance(
        adapted, dataset, loaded_meta, pairs)

    # Key-level compact metadata (per-instance availability kept aligned in
    # cache metadata; per-instance details stored here only for native audit).
    adapted_payload = OrderedDict()
    for key, ad in adapted.items():
        adapted_payload[key] = {
            "array": (None if ad.get("array") is None
                      else np.asarray(ad["array"], dtype=np.float32)),
            "mask": (None if ad.get("mask") is None
                     else np.asarray(ad["mask"], dtype=bool)),
        }
        if ad.get("object_id") == "event.contact_intervals" and \
                ad.get("interval_summary"):
            adapted_payload[key]["interval_summary"] = _json_safe(
                ad.get("interval_summary"))
    key_static_meta = {}
    for key, ad in adapted.items():
        key_static_meta[key] = {
            k: _json_safe(v) for k, v in ad.items()
            if k not in ("array", "mask")
        }
    record_meta = {
        "dataset": dataset,
        "instance_id": str(record["instance_id"]),
        "subject": str(record.get("subject")),
        "class_name": (None if record.get("class_name") is None
                       else str(record.get("class_name"))),
        "label": record.get("label"),
        "class_index": record.get("class_index"),
        "class_key": record.get("class_key"),
        "recording_id": (None if record.get("recording_id") is None
                         else str(record.get("recording_id"))),
        "split_group": str(record.get("split_group",
                                      record["instance_id"])),
        "global_index": (None if record.get("global_index") is None
                         else int(record.get("global_index"))),
        "session": record.get("session"),
        "trial": record.get("trial"),
        "wear_condition": record.get("wear_condition"),
    }
    native_pairings = {
        pid: _compact_pairing_summary(pairs[pid]) for pid in PAIRING_IDS
    }
    native_objects = {
        oid: _compact_stage1_object_summary(objs[oid])
        for oid in S1.STAGE1_OBJECT_REGISTRY
    }
    return {
        "schema": ADAPTED_CACHE_SCHEMA,
        "dataset": dataset,
        "target_T": int(target_T),
        "record_meta": record_meta,
        "loaded_meta": loaded_meta_compact,
        "context_summary": _context_summary(ctx),
        "adapted": adapted_payload,
        "key_static_meta": key_static_meta,
        "branch_map": branch_map,
        "native_checks": _compact_stage1_checks(checks),
        "native_objects": native_objects,
        "native_pairings": native_pairings,
        "native_contact_rule": _json_safe(ctx.contact_meta),
    }


def _build_shard_worker(task):
    dataset, record, project_root, target_T, shard_path = task
    t0 = time.time()
    try:
        bundle = compute_instance_bundle(
            dataset, record, project_root, target_T=target_T)
        tmp = shard_path + ".tmp"
        with open(tmp, "wb") as f:
            import pickle as _pickle
            _pickle.dump(bundle, f, protocol=_pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, shard_path)
        sidecar = {}
        for key, ad in bundle["adapted"].items():
            arr = ad.get("array")
            m = ad.get("mask")
            sidecar[key] = {
                "available": bool(arr is not None),
                "reason": (None if arr is not None else
                           (bundle["key_static_meta"].get(key, {}) or {}).get(
                               "reason", "array_missing")),
                "shape": (None if arr is None else
                          [int(x) for x in np.asarray(arr).shape]),
                "mask_not_none": bool(m is not None),
                "mask_any_false": bool(m is not None and
                                       not bool(np.asarray(m).all())),
            }
        meta_payload = {
            "instance_id": str(record["instance_id"]),
            "record_meta": bundle["record_meta"],
            "loaded_meta": bundle["loaded_meta"],
            "context_summary": bundle["context_summary"],
            "key_sidecar": sidecar,
            "branch_map": bundle["branch_map"],
            "native_checks": bundle["native_checks"],
            "native_objects": bundle["native_objects"],
            "native_pairings": bundle["native_pairings"],
            "native_contact_rule": bundle["native_contact_rule"],
            "key_static_meta": bundle["key_static_meta"],
        }
        side_tmp = shard_path + ".meta.tmp"
        with open(side_tmp, "wb") as f:
            _pickle.dump(meta_payload, f, protocol=_pickle.HIGHEST_PROTOCOL)
        os.replace(side_tmp, shard_path + ".meta.pkl")
        return {
            "instance_id": str(record["instance_id"]),
            "ok": True, "shard_path": shard_path,
            "n_keys": len(bundle["adapted"]),
            "elapsed_sec": float(time.time() - t0),
        }
    except Exception as exc:
        import traceback
        return {
            "instance_id": str(record.get("instance_id")),
            "ok": False, "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "elapsed_sec": float(time.time() - t0),
        }


# ---------------------------------------------------------------------------
# Adapted dataset cache build / reader
# ---------------------------------------------------------------------------
def _write_json_compact(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(obj), f, ensure_ascii=False, separators=(",", ":"),
                  allow_nan=False)
    os.replace(tmp, path)


def _pooled_stats(vals):
    arr = np.asarray([v for v in vals if v is not None and
                      np.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "min": None, "mean": None, "max": None}
    return {"n": int(arr.size), "min": float(arr.min()),
            "mean": float(arr.mean()), "max": float(arr.max())}


def summarize_native_records(native_records, dataset=None):
    """Aggregate native Stage-1 checks and Stage-2 pairing records."""
    rel_acc = OrderedDict()
    obj_acc = OrderedDict()
    pair_acc = OrderedDict((pid, {
        "status_counts": Counter(), "executed_counts": Counter(),
        "reason_counts": Counter(), "recovery_status_counts": Counter(),
        "recovery_passed_counts": Counter(),
        "recovery_reason_counts": Counter(),
        "recovery_max_abs_error_max": None,
        "recovery_max_rel_error_max": None,
        "recovery_n_checked_sum": 0,
        "epsilon_values": set(),
        "state_sums": Counter(),
        "state_any_true_counts": Counter(),
        "support_coverage_fraction_of_mother_valid": _pooled_stats([]),
        "support_common_uniform_time_support_counts": Counter(),
        "support_pairing_skipped_counts": Counter(),
        "support_cop_support_only_counts": Counter(),
        "failed_recovery_instances": [],
        "n_instances": 0,
    }) for pid in PAIRING_IDS)
    coverage_vals = OrderedDict((pid, []) for pid in PAIRING_IDS)
    n_instances = 0
    rec_objs = []
    for rec in native_records:
        n_instances += 1
        iid = rec.get("instance_id", rec.get("record_meta", {}).get(
            "instance_id"))
        chk = rec.get("native_checks", {}) or {}
        for rid, v in (chk.get("relations") or {}).items():
            acc = rel_acc.setdefault(rid, {
                "relation_type": v.get("relation_type"),
                "n_instances": 0, "status_counts": Counter(),
                "condition_met_count": 0, "checked_count": 0,
                "passed_true_count": 0, "passed_false_count": 0,
                "passed_null_count": 0,
                "max_abs_error_max": None,
                "max_rel_error_max": None,
                "reason_counts": Counter(),
                "condition_reason_counts": Counter(),
                "failed_instances": [],
            })
            acc["n_instances"] += 1
            st = v.get("status")
            acc["status_counts"][str(st)] += 1
            if v.get("condition_met"):
                acc["condition_met_count"] += 1
            if v.get("checked"):
                acc["checked_count"] += 1
            p = v.get("passed")
            if p is True:
                acc["passed_true_count"] += 1
            elif p is False:
                acc["passed_false_count"] += 1
                if len(acc["failed_instances"]) < 20:
                    acc["failed_instances"].append(iid)
            else:
                acc["passed_null_count"] += 1
            mae = v.get("max_abs_error")
            if mae is not None and np.isfinite(float(mae)):
                acc["max_abs_error_max"] = (
                    float(mae) if acc["max_abs_error_max"] is None
                    else max(acc["max_abs_error_max"], float(mae)))
            mre = v.get("max_rel_error")
            if mre is not None and np.isfinite(float(mre)):
                acc["max_rel_error_max"] = (
                    float(mre) if acc["max_rel_error_max"] is None
                    else max(acc["max_rel_error_max"], float(mre)))
            if v.get("reason"):
                acc["reason_counts"][str(v.get("reason"))] += 1
            if v.get("condition_reason"):
                acc["condition_reason_counts"][str(
                    v.get("condition_reason"))] += 1
        for oid, o in (rec.get("native_objects") or {}).items():
            acc = obj_acc.setdefault(oid, {
                "status_counts": Counter(), "reason_counts": Counter(),
                "coverage_fraction": {"vals": []},
                "n_valid_elements_sum": 0, "n_total_elements_sum": 0,
                "n_defined_instances": 0,
            })
            st = str(o.get("status"))
            acc["status_counts"][st] += 1
            if st == OPS.STATUS_DEFINED:
                acc["n_defined_instances"] += 1
            if o.get("reason"):
                acc["reason_counts"][str(o.get("reason"))] += 1
            if o.get("coverage") is not None:
                acc["coverage_fraction"]["vals"].append(o.get("coverage"))
            acc["n_valid_elements_sum"] += int(o.get("n_valid") or 0)
            acc["n_total_elements_sum"] += int(o.get("n_total") or 0)
        for pid, ps in (rec.get("native_pairings") or {}).items():
            if pid not in pair_acc:
                continue
            acc = pair_acc[pid]
            acc["n_instances"] += 1
            acc["status_counts"][str(ps.get("status"))] += 1
            acc["executed_counts"][str(bool(ps.get("executed")))] += 1
            if ps.get("reason"):
                acc["reason_counts"][str(ps.get("reason"))] += 1
            recov = ps.get("recovery") or {}
            acc["recovery_status_counts"][str(recov.get("status"))] += 1
            acc["recovery_passed_counts"][str(recov.get("passed"))] += 1
            if recov.get("reason"):
                acc["recovery_reason_counts"][str(
                    recov.get("reason"))] += 1
            if recov.get("passed") is False and \
                    len(acc["failed_recovery_instances"]) < 20:
                acc["failed_recovery_instances"].append(iid)
            for k in ("max_abs_error", "max_rel_error"):
                v = recov.get(k)
                if v is not None and np.isfinite(float(v)):
                    key = f"recovery_{k}_max"
                    acc[key] = (float(v) if acc[key] is None
                                else max(acc[key], float(v)))
            acc["recovery_n_checked_sum"] += int(
                recov.get("n_checked") or 0)
            if ps.get("epsilon") is not None:
                acc["epsilon_values"].add(float(ps.get("epsilon")))
            states = ps.get("states") or {}
            for k, v in states.items():
                if isinstance(v, bool):
                    if v:
                        acc["state_any_true_counts"][k] += 1
                elif isinstance(v, (int, np.integer)):
                    acc["state_sums"][k] += int(v)
            for k in ("n_mother_valid_elements",
                      "n_zero_denominator_elements",
                      "n_missing_factor_elements",
                      "n_constant_group_cells",
                      "n_epsilon_floor_applied_cells",
                      "n_valid_remainder_elements"):
                if k not in states and ps.get("support", {}).get(k) is not None:
                    acc["state_sums"][k] += int(
                        ps["support"].get(k) or 0)
            sup = ps.get("support") or {}
            cov = sup.get("coverage_fraction_of_mother_valid")
            if cov is not None:
                coverage_vals[pid].append(cov)
            for k, dst in ((
                    "common_uniform_time_support",
                    "support_common_uniform_time_support_counts"),
                    ("pairing_skipped",
                     "support_pairing_skipped_counts"),
                    ("cop_support_only",
                     "support_cop_support_only_counts")):
                if k in sup:
                    acc[dst][str(bool(sup.get(k)))] += 1
        rec_objs.append({
            "instance_id": iid,
            "dataset": dataset,
            "subject": rec.get("record_meta", {}).get("subject"),
            "class_name": rec.get("record_meta", {}).get("class_name"),
            "native_checks": chk,
            "native_objects_status": {
                oid: {"status": o.get("status"), "reason": o.get("reason"),
                      "coverage": o.get("coverage"),
                      "n_valid": o.get("n_valid"),
                      "n_total": o.get("n_total")}
                for oid, o in (rec.get("native_objects") or {}).items()},
            "native_pairings_status": {
                pid: {"pairing_id": ps.get("pairing_id"),
                      "status": ps.get("status"),
                      "executed": ps.get("executed"),
                      "reason": ps.get("reason"),
                      "epsilon": ps.get("epsilon"),
                      "recovery": ps.get("recovery"),
                      "states": ps.get("states"),
                      "support": ps.get("support"),
                      "units": ps.get("units"),
                      "standardization": ps.get("standardization")}
                for pid, ps in (rec.get("native_pairings") or {}).items()},
            "key_status": rec.get("key_status"),
        })
    # finalize relation accumulators
    rels_out = {}
    for rid, acc in rel_acc.items():
        o = dict(acc)
        for k in ("status_counts", "reason_counts",
                  "condition_reason_counts"):
            o[k] = dict(acc[k])
        rels_out[rid] = o
    objs_out = {}
    for oid, acc in obj_acc.items():
        o = dict(acc)
        o["status_counts"] = dict(acc["status_counts"])
        o["reason_counts"] = dict(acc["reason_counts"])
        vals = acc["coverage_fraction"].get("vals", [])
        o["coverage_fraction"] = _pooled_stats(vals)
        objs_out[oid] = o
    pairs_out = {}
    for pid, acc in pair_acc.items():
        o = {}
        for k, v in acc.items():
            if k == "support_coverage_fraction_of_mother_valid":
                o[k] = _pooled_stats(
                    coverage_vals.get(pid, []))
            elif k == "epsilon_values":
                o[k] = sorted(v)
            elif isinstance(v, Counter):
                o[k] = dict(v)
            else:
                o[k] = v
        pairs_out[pid] = o
    all_checked_passed = all(
        not any(v.get("passed") is False
                for v in (r.get("native_checks", {}).get("relations")
                          or {}).values())
        for r in native_records)
    return {
        "schema": "tactile_native_stage1_stage2_summary/v1",
        "dataset": dataset,
        "n_instances": n_instances,
        "stage1_relations": rels_out,
        "stage1_objects": objs_out,
        "stage2_pairings": pairs_out,
        "stage1_all_checked_relations_passed": bool(all_checked_passed),
    }


def _split_binding_info(dataset, project_root, split_dir=None):
    split_index_path = os.path.join(
        split_dir or os.path.join(project_root, "experiments",
                                  "full_sequence_har", "splits"),
        "split_index.json")
    split_index = _read_json(split_index_path)
    ds_info = (split_index.get("datasets") or {}).get(dataset)
    if ds_info is None:
        raise KeyError(f"{dataset}: missing in split_index.json")
    split_file = ds_info["split_file"]
    cache_dir = ds_info.get("cache_dir")
    if cache_dir is None:
        spec_peek = _read_json(split_file)
        cache_dir = spec_peek.get("cache_dir")
    frozen_cache = SD.load_sequence_cache(cache_dir, verify_hash=True)
    spec = SS.load_bound_sequence_split(split_file, frozen_cache,
                                        verify=True)
    real_cache = frozen_cache.cache_dir
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.abspath(cache_dir)
    return {
        "split_index_path": split_index_path,
        "split_index": split_index,
        "split_file": split_file,
        "split_spec": spec,
        "split_hash": spec.get("split_hash"),
        "split_version": split_index.get("split_version"),
        "task_version": spec.get("task_version"),
        "task_id": spec.get("task_id"),
        "task_card_path": spec.get("task_card_path"),
        "task_card_sha256": spec.get("task_card_sha256"),
        "cache_dir": cache_dir,
        "frozen_cache": frozen_cache,
        "cache_manifest_sha256": frozen_cache.manifest.get("manifest_sha256"),
        "n_folds": len(spec.get("folds", [])),
        "n_instances": len(spec.get("instances", [])),
        "project_root": project_root,
    }


def build_adapted_cache(dataset, project_root, cache_root, *,
                        target_T=TARGET_T, workers=4, resume=True,
                        split_dir=None, max_instances=None,
                        retry_failed=2):
    """Compute and combine the adapted per-dataset formal input cache."""
    t0 = time.time()
    project_root = os.path.abspath(project_root)
    binding = _split_binding_info(dataset, project_root, split_dir=split_dir)
    if binding["task_version"] != SPECS.TASK_VERSION:
        raise ValueError(
            f"{dataset}: task_version {binding['task_version']!r} != "
            f"{SPECS.TASK_VERSION!r}")
    if binding["split_hash"] != binding["split_index"]["datasets"][
            dataset].get("split_hash"):
        raise ValueError(f"{dataset}: split_hash mismatch vs split_index")
    if binding["cache_manifest_sha256"] != binding["split_index"]["datasets"][
            dataset].get("cache_manifest_sha256"):
        raise ValueError(f"{dataset}: cache_manifest_sha256 mismatch")
    records = SD.build_instance_records(
        dataset, project_root, include_excluded=False)["included"]
    if max_instances is not None:
        records = records[:int(max_instances)]
    spec_ids = [str(r["instance_id"]) for r in
                binding["split_spec"].get("instances", [])]
    rec_ids = [str(r["instance_id"]) for r in records]
    if not max_instances and spec_ids != rec_ids:
        raise ValueError(
            f"{dataset}: split spec instance order != instance records order")
    frozen_ids = binding["frozen_cache"].instance_ids()
    if not max_instances and frozen_ids != rec_ids:
        raise ValueError(
            f"{dataset}: frozen cache instance order != instance records")
    ds_cache_dir = os.path.join(cache_root, dataset)
    shards_dir = os.path.join(ds_cache_dir, "shards")
    arrays_dir = os.path.join(ds_cache_dir, "arrays")
    os.makedirs(shards_dir, exist_ok=True)
    os.makedirs(arrays_dir, exist_ok=True)
    tasks = []
    for i, rec in enumerate(records):
        iid = str(rec["instance_id"])
        shard_path = os.path.join(shards_dir, f"{i:05d}__{_safe_name(iid)}.pkl")
        tasks.append((iid, rec, shard_path))
    pending = []
    for iid, rec, sp in tasks:
        meta_path = sp + ".meta.pkl"
        if resume and os.path.exists(sp) and os.path.exists(meta_path):
            continue
        pending.append((dataset, rec, project_root, int(target_T), sp))
    shard_results = []
    if pending:
        from multiprocessing import get_context
        ctx_mp = get_context("spawn")
        with ctx_mp.Pool(processes=max(1, int(workers))) as pool:
            for res in pool.imap_unordered(_build_shard_worker, pending):
                shard_results.append(res)
                print(json.dumps({"cache_build": dataset,
                                  "instance_id": res.get("instance_id"),
                                  "ok": res.get("ok"),
                                  "error": res.get("error"),
                                  "elapsed_sec": round(
                                      res.get("elapsed_sec", 0.0), 2)},
                                 ensure_ascii=False), flush=True)
        failed = [r for r in shard_results if not r.get("ok")]
        for attempt in range(int(retry_failed)):
            if not failed:
                break
            retry_tasks = []
            for r in failed:
                iid = r["instance_id"]
                match = next((x for x in tasks if x[0] == iid), None)
                if match is None:
                    continue
                retry_tasks.append((dataset, match[1], project_root,
                                    int(target_T), match[2]))
            failed = []
            if not retry_tasks:
                break
            with ctx_mp.Pool(processes=max(1, int(workers))) as pool:
                for res in pool.imap_unordered(_build_shard_worker,
                                               retry_tasks):
                    print(json.dumps({
                        "cache_build_retry": dataset,
                        "instance_id": res.get("instance_id"),
                        "ok": res.get("ok"), "error": res.get("error")},
                        ensure_ascii=False), flush=True)
                    if not res.get("ok"):
                        failed.append(res)
        if failed:
            raise RuntimeError(
                f"{dataset}: cache build failed for instances: "
                f"{failed[:5]}")
    # ---- combine shards into stacked arrays + native records ----
    sidecars = []
    missing_shards = []
    for i, (iid, rec, sp) in enumerate(tasks):
        meta_path = sp + ".meta.pkl"
        if not os.path.exists(sp) or not os.path.exists(meta_path):
            missing_shards.append(iid)
            continue
        with open(meta_path, "rb") as f:
            import pickle as _pickle
            sidecars.append((i, iid, rec, sp,
                             _pickle.load(f)))
    if missing_shards:
        raise RuntimeError(f"{dataset}: missing cache shards {missing_shards[:5]}")
    all_keys = []
    for _, _, _, _, sc in sidecars:
        for k in sc["key_sidecar"].keys():
            if k not in all_keys:
                all_keys.append(k)
    # stable order: stage1 objects first, then constructed stage2 keys
    stage1_present = [k for k in STAGE1_EVAL_OBJECT_IDS if k in all_keys]
    extra_keys = [k for k in all_keys if k not in stage1_present]
    all_keys = stage1_present + extra_keys
    n_inst = len(sidecars)
    instance_ids = [x[1] for x in sidecars]
    record_metas = [x[4]["record_meta"] for x in sidecars]
    branch_map = sidecars[0][4]["branch_map"]
    for _, iid, _, _, sc in sidecars[1:]:
        if _sha256_json(sc["branch_map"]) != _sha256_json(branch_map):
            raise ValueError(f"{dataset}: inconsistent branch_map across "
                             f"instances at {iid}")
    # Determine expected shapes and availability
    key_specs = OrderedDict()
    availability = {}
    for key in all_keys:
        shapes = Counter()
        reasons = []
        mask_required = False
        static_meta = None
        for idx, iid, rec, sp, sc in sidecars:
            ent = sc["key_sidecar"].get(key)
            if ent is None or not ent.get("available"):
                reasons.append(
                    None if ent is None else ent.get("reason"))
                continue
            if static_meta is None:
                static_meta = (sc.get("key_static_meta", {}) or {}).get(key)
            shapes[tuple(int(x) for x in ent["shape"])] += 1
            if ent.get("mask_any_false"):
                mask_required = True
            reasons.append(None)
        if static_meta is None:
            for _, _, _, _, sc in sidecars:
                sm = (sc.get("key_static_meta", {}) or {}).get(key)
                if sm is not None:
                    static_meta = sm
                    break
        if static_meta is not None:
            static_meta = dict(static_meta)
            # aggregate adaptation policy counts across instances if present
            pol_counts = Counter()
            for idx, iid, rec, sp, sc in sidecars:
                sm = (sc.get("key_static_meta", {}) or {}).get(key) or {}
                adp = sm.get("adaptation")
                if isinstance(adp, dict) and adp.get("policy"):
                    pol_counts[str(adp.get("policy"))] += 1
            if pol_counts:
                static_meta["adaptation_policy_counts"] = dict(pol_counts)
        if shapes:
            expected_shape = list(shapes.most_common(1)[0][0])
        else:
            expected_shape = None
        avail_list = []
        reason_list = []
        for idx, iid, rec, sp, sc in sidecars:
            ent = sc["key_sidecar"].get(key)
            ok = bool(ent is not None and ent.get("available")) and \
                (expected_shape is not None and
                 list(ent.get("shape") or []) == expected_shape)
            rsn = None
            if not ok:
                rsn = (ent.get("reason") if ent is not None else
                       "key_missing_in_instance") or "unavailable"
                if ent is not None and ent.get("available") and \
                        expected_shape is not None and \
                        list(ent.get("shape") or []) != expected_shape:
                    rsn = (f"shape_mismatch:{ent.get('shape')}!="
                           f"{expected_shape}")
            avail_list.append(ok)
            reason_list.append(rsn)
        availability[key] = (avail_list, reason_list)
        array_file = (None if expected_shape is None else
                      f"arrays/{_safe_name(key)}.npy")
        mask_file = (f"arrays/{_safe_name(key)}__mask.npy"
                     if (expected_shape is not None and mask_required)
                     else None)
        reason_counts = Counter(r for r in reason_list if r is not None)
        key_specs[key] = {
            "key": key,
            "shape": expected_shape,
            "array_file": array_file,
            "mask_required": bool(mask_required),
            "mask_file": mask_file,
            "available_count": int(sum(avail_list)),
            "n_instances": n_inst,
            "reason_counts": dict(reason_counts),
            "static_meta": _json_safe(static_meta or {}),
            "origin": ("stage1_object" if key in STAGE1_EVAL_OBJECT_IDS
                       else "constructed_stage2_input"),
            "availability": {
                "available": [bool(x) for x in avail_list],
                "reasons": reason_list,
            },
        }
    # Second pass: write mmap arrays row-wise and build native records
    native_records = []
    mmaps = {}
    mask_mmaps = {}
    try:
        for key, spec in key_specs.items():
            shp = spec["shape"]
            if shp is None:
                continue
            arr_path = os.path.join(ds_cache_dir, spec["array_file"])
            mmaps[key] = np.lib.format.open_memmap(
                arr_path, mode="w+", dtype=np.float32,
                shape=(n_inst,) + tuple(shp))
            if spec["mask_file"]:
                mpath = os.path.join(ds_cache_dir, spec["mask_file"])
                mask_mmaps[key] = np.lib.format.open_memmap(
                    mpath, mode="w+", dtype=bool,
                    shape=(n_inst,) + tuple(shp))
        for row_idx, iid, rec, sp, sc in sidecars:
            with open(sp, "rb") as f:
                import pickle as _pickle
                bundle = _pickle.load(f)
            for key in all_keys:
                spec = key_specs[key]
                ad = bundle["adapted"].get(key)
                avail = availability[key][0][row_idx]
                if key in mmaps:
                    if ad is not None and ad.get("array") is not None and \
                            list(ad["array"].shape) == spec["shape"]:
                        mmaps[key][row_idx] = np.asarray(
                            ad["array"], dtype=np.float32)
                    else:
                        mmaps[key][row_idx] = 0.0
                    if key in mask_mmaps:
                        m = ad.get("mask") if ad is not None else None
                        if m is not None and list(m.shape) == spec["shape"]:
                            mask_mmaps[key][row_idx] = np.asarray(m, bool)
                        else:
                            mask_mmaps[key][row_idx] = True
            # per-instance native record + status compact
            key_status = {}
            for key, spec in key_specs.items():
                av = availability[key][0][row_idx]
                rs = availability[key][1][row_idx]
                key_status[key] = {
                    "available": bool(av), "reason": rs,
                }
            ksm = bundle.get("key_static_meta") or {}
            # enrich per-key status with native status/policy/adapted shape
            for key, st_meta in ksm.items():
                if key not in key_status:
                    continue
                key_status[key].update({
                    "status": st_meta.get("status"),
                    "policy": st_meta.get("policy"),
                    "structure": st_meta.get("structure"),
                    "template": st_meta.get("template"),
                    "kind": st_meta.get("kind"),
                    "binary": st_meta.get("binary"),
                    "adapted_shape": st_meta.get("adapted_shape"),
                    "native_shape": st_meta.get("native_shape"),
                    "unit": st_meta.get("unit"),
                    "native_valid_fraction":
                        st_meta.get("native_valid_fraction"),
                    "interval_summary": st_meta.get("interval_summary"),
                    "adaptation": (
                        None if not isinstance(st_meta.get("adaptation"), dict)
                        else {
                            k: st_meta["adaptation"].get(k)
                            for k in ("policy", "fft_used", "target_T",
                                      "native_array_time_len",
                                      "temporal_adaptation",
                                      "missing_not_zero_filled")
                            if k in st_meta["adaptation"]}),
                })
            native_records.append({
                "instance_id": iid,
                "record_meta": bundle["record_meta"],
                "loaded_meta": bundle["loaded_meta"],
                "context_summary": bundle["context_summary"],
                "native_checks": bundle["native_checks"],
                "native_objects": bundle["native_objects"],
                "native_pairings": bundle["native_pairings"],
                "native_contact_rule": bundle["native_contact_rule"],
                "key_status": key_status,
            })
        for mm in list(mmaps.values()) + list(mask_mmaps.values()):
            mm.flush()
    finally:
        for mm in list(mmaps.values()) + list(mask_mmaps.values()):
            try:
                del mm
            except Exception:
                pass
    native_summary = summarize_native_records(native_records,
                                              dataset=dataset)
    cache_meta = {
        "schema": ADAPTED_CACHE_SCHEMA,
        "dataset": dataset,
        "target_T": int(target_T),
        "project_root": project_root,
        "generated_at_unix": time.time(),
        "n_instances": n_inst,
        "instance_ids": instance_ids,
        "record_metas": record_metas,
        "keys": key_specs,
        "branch_map": branch_map,
        "task_version": binding["task_version"],
        "task_id": binding["task_id"],
        "task_card_sha256": binding["task_card_sha256"],
        "split_file": binding["split_file"],
        "split_hash": binding["split_hash"],
        "cache_dir_frozen": binding["cache_dir"],
        "cache_manifest_sha256": binding["cache_manifest_sha256"],
        "conventions": {
            "target_T_fixed": int(target_T),
            "continuous_temporal_adaptation": (
                "FFT resample on native time axis when all native entries are "
                "valid; for partial native validity, nearest native sample "
                "mapping with adapted validity mask (invalid entries masked "
                "out of losses/metrics; no zero-fill/FFT imputation, no "
                "interpolation); explicit implementation convention, not a "
                "new protocol threshold"),
            "binary_temporal_adaptation": (
                "nearest native sample with adapted validity mask"),
            "static_lowdim_adaptation": (
                "unchanged; no synthetic T expansion; scalar -> [1]"),
            "forward_diff_time_axis": (
                "T_native-1 forward-diff arrays resampled using their own "
                "array time-axis length; recorded in adaptation metadata"),
            "contact_interval_summary": INTERVAL_SUMMARY_CONVENTION,
            "joint_input_concat": JOINT_CONCAT_CONVENTION,
            "stage1_object_ids": list(STAGE1_EVAL_OBJECT_IDS),
            "stage1_scope_excluded_ids": list(STAGE1_SCOPE_EXCLUDED_IDS),
            "note": "adaptation/joint/interval conventions are explicit "
                    "implementation registrations, not new protocol "
                    "thresholds or rules",
        },
    }
    _write_json_compact(os.path.join(ds_cache_dir, "native_records.json"),
                        native_records)
    native_pairing_index = {
        r["instance_id"]: (r.get("native_pairings_status") or
                           r.get("native_pairings") or {})
        for r in native_records
    }
    _write_json_compact(os.path.join(ds_cache_dir,
                                     "native_pairing_index.json"),
                        native_pairing_index)
    _write_json(os.path.join(ds_cache_dir, "native_summary.json"),
                native_summary)
    _write_json(os.path.join(ds_cache_dir, "cache_meta.json"), cache_meta)
    return {
        "dataset": dataset,
        "cache_dir": ds_cache_dir,
        "n_instances": n_inst,
        "n_keys": len(key_specs),
        "elapsed_sec": float(time.time() - t0),
        "native_summary_path": os.path.join(ds_cache_dir,
                                            "native_summary.json"),
        "cache_meta_path": os.path.join(ds_cache_dir, "cache_meta.json"),
    }


class AdaptedCache:
    """Read-only memory-mapped reader for one formal adapted dataset cache."""

    def __init__(self, cache_dir, load_arrays=True):
        self.cache_dir = os.path.abspath(cache_dir)
        self.meta = _read_json(os.path.join(self.cache_dir, "cache_meta.json"))
        if self.meta.get("schema") != ADAPTED_CACHE_SCHEMA:
            raise ValueError(
                f"{cache_dir}: adapted cache schema mismatch "
                f"{self.meta.get('schema')!r}")
        self.dataset = self.meta["dataset"]
        self.target_T = int(self.meta["target_T"])
        self.instance_ids = list(self.meta["instance_ids"])
        self.id_to_idx = {iid: i for i, iid in enumerate(self.instance_ids)}
        self.record_metas = list(self.meta["record_metas"])
        self.record_by_id = {r["instance_id"]: r for r in self.record_metas}
        self.keys = OrderedDict(self.meta["keys"])
        self.branch_map = OrderedDict(self.meta["branch_map"])
        self._arrays = {}
        self._masks = {}
        self._availability = {}
        for key, spec in self.keys.items():
            av = []
            rs = []
            # availability lists are stored implicitly? load native_records
            # key_status? We need per-instance availability: stored in compact
            # sidecar? write separately in cache_meta for fast access.
            av_raw = spec.get("availability")
            if av_raw is None:
                av_raw = self._load_key_availability_from_native(key)
            av = [bool(x) for x in av_raw.get("available", [])]
            rs = list(av_raw.get("reasons", []))
            self._availability[key] = (av, rs)
        if load_arrays:
            self._open_mmaps()

    def _load_key_availability_from_native(self, key):
        # This path is only used if cache_meta lacks explicit lists; it scans
        # native_records.json once lazily.
        if not hasattr(self, "_native_key_status"):
            path = os.path.join(self.cache_dir, "native_records.json")
            recs = _read_json(path)
            self._native_key_status = {
                r["instance_id"]: r.get("key_status", {}) for r in recs}
        av = []
        rs = []
        for iid in self.instance_ids:
            ks = self._native_key_status.get(iid, {}).get(key)
            ok = bool(ks and ks.get("available"))
            av.append(ok)
            rs.append(None if ok else (ks or {}).get("reason",
                                                     "key_missing"))
        return {"available": av, "reasons": rs}

    def _open_mmaps(self):
        for key, spec in self.keys.items():
            if spec.get("array_file"):
                self._arrays[key] = np.load(
                    os.path.join(self.cache_dir, spec["array_file"]),
                    mmap_mode="r")
            if spec.get("mask_file"):
                self._masks[key] = np.load(
                    os.path.join(self.cache_dir, spec["mask_file"]),
                    mmap_mode="r")

    def key_static_meta(self, key):
        if key not in self.keys:
            raise KeyError(f"unknown adapted input key {key!r}")
        return dict(self.keys[key].get("static_meta") or {})

    def key_spec(self, key):
        if key not in self.keys:
            raise KeyError(f"unknown adapted input key {key!r}")
        return self.keys[key]

    def is_available(self, key, iid):
        if key not in self._availability:
            raise KeyError(f"unknown adapted input key {key!r}")
        iid = str(iid)
        if iid not in self.id_to_idx:
            return False, "instance_not_in_cache"
        idx = self.id_to_idx[iid]
        av, rs = self._availability[key]
        if idx >= len(av):
            return False, "availability_index_out_of_range"
        return bool(av[idx]), (None if av[idx] else (
            rs[idx] if idx < len(rs) and rs[idx] else "unavailable"))

    def availability_summary(self, key, iids=None):
        ids = self.instance_ids if iids is None else [str(x) for x in iids]
        counts = Counter()
        reasons = Counter()
        for iid in ids:
            ok, rsn = self.is_available(key, iid)
            counts["available" if ok else "unavailable"] += 1
            if not ok:
                reasons[str(rsn)] += 1
        return {"key": key, "n_total": len(ids),
                "available": counts["available"],
                "unavailable": counts["unavailable"],
                "reason_counts": dict(reasons)}

    def get_items(self, key, ids):
        """Return branch item dict {iid: {array, mask/valid}} for ids.

        Only available ids may be requested; missing ids raise KeyError.
        """
        if key not in self._arrays:
            raise KeyError(f"key {key!r} has no array data")
        arr = self._arrays[key]
        mask_mm = self._masks.get(key)
        out = {}
        for iid in ids:
            iid = str(iid)
            ok, rsn = self.is_available(key, iid)
            if not ok:
                raise KeyError(
                    f"requested unavailable item key={key!r} id={iid!r} "
                    f"reason={rsn}")
            idx = self.id_to_idx[iid]
            row = np.array(arr[idx], dtype=np.float32, copy=True)
            item = {"array": row}
            if mask_mm is not None:
                m = np.array(mask_mm[idx], dtype=bool, copy=True)
                item["valid"] = m
                item["mask"] = m
            out[iid] = item
        return out

    def load_native_summary(self):
        if not hasattr(self, "_native_summary"):
            self._native_summary = _read_json(
                os.path.join(self.cache_dir, "native_summary.json"))
        return self._native_summary

    def load_native_pairing_index(self):
        if not hasattr(self, "_native_pairing_index"):
            self._native_pairing_index = _read_json(
                os.path.join(self.cache_dir, "native_pairing_index.json"))
        return self._native_pairing_index

    def native_recovery_for_protocol(self, pairing_id, instance_ids):
        idx = self.load_native_pairing_index()
        if not any(isinstance(v, dict) and v for v in idx.values()):
            # Fallback for caches written before native_pairing_index used
            # the native_records ``native_pairings`` field.
            recs = _read_json(os.path.join(self.cache_dir,
                                           "native_records.json"))
            idx = {r["instance_id"]: (r.get("native_pairings_status") or
                                      r.get("native_pairings") or {})
                   for r in recs}
        ids = [str(x) for x in instance_ids]
        status_counts = Counter()
        rec_status_counts = Counter()
        rec_passed_counts = Counter()
        max_abs = None
        max_rel = None
        n_checked_sum = 0
        eps_values = set()
        reasons = Counter()
        failed = []
        coverage = []
        states_sum = Counter()
        support_true = Counter()
        for iid in ids:
            ps = (idx.get(iid) or {}).get(pairing_id)
            if ps is None:
                status_counts["missing_record"] += 1
                continue
            status_counts[str(ps.get("status"))] += 1
            if ps.get("reason"):
                reasons[str(ps.get("reason"))] += 1
            recov = ps.get("recovery") or {}
            rec_status_counts[str(recov.get("status"))] += 1
            rec_passed_counts[str(recov.get("passed"))] += 1
            if recov.get("passed") is False:
                failed.append(iid)
            for k, dst in (("max_abs_error", "abs"), ("max_rel_error", "rel")):
                v = recov.get(k)
                if v is not None and np.isfinite(float(v)):
                    if dst == "abs":
                        max_abs = (float(v) if max_abs is None else
                                   max(max_abs, float(v)))
                    else:
                        max_rel = (float(v) if max_rel is None else
                                   max(max_rel, float(v)))
            n_checked_sum += int(recov.get("n_checked") or 0)
            if ps.get("epsilon") is not None:
                eps_values.add(float(ps["epsilon"]))
            sup = ps.get("support") or {}
            cov = sup.get("coverage_fraction_of_mother_valid")
            if cov is not None:
                coverage.append(cov)
            for k, v in (ps.get("states") or {}).items():
                if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                    states_sum[k] += int(v)
            for k in ("common_uniform_time_support", "pairing_skipped",
                      "cop_support_only", "all_active_cells_full_time_support"):
                if k in sup:
                    support_true[f"{k}={bool(sup[k])}"] += 1
        return {
            "pairing_id": pairing_id,
            "n_instances_in_protocol": len(ids),
            "status_counts": dict(status_counts),
            "reason_counts": dict(reasons),
            "recovery_status_counts": dict(rec_status_counts),
            "recovery_passed_counts": dict(rec_passed_counts),
            "failed_recovery_instances": failed[:20],
            "n_failed_recovery": len(failed),
            "recovery_max_abs_error_max": max_abs,
            "recovery_max_rel_error_max": max_rel,
            "recovery_n_checked_sum": int(n_checked_sum),
            "epsilon_values": sorted(eps_values),
            "state_sums": dict(states_sum),
            "support_coverage_fraction_of_mother_valid": _pooled_stats(
                coverage),
            "support_flag_counts": dict(support_true),
        }

    def branch_input_spec(self, input_key):
        meta = self.key_static_meta(input_key)
        structure = meta.get("structure")
        template = meta.get("template")
        kind = meta.get("kind", "continuous")
        if template is None and structure is not None:
            tpl = template_spec_for_structure(structure, kind)
            template = tpl["template"]
        if template is None:
            raise ValueError(f"{input_key}: missing template in key meta")
        return {
            "template": template,
            "kind": kind,
            "structure": structure,
            "binary": bool(meta.get("binary", False)),
            "policy": meta.get("policy"),
            "input_key": input_key,
        }


# ---------------------------------------------------------------------------
# Checkpoint save / load / validation helpers
# ---------------------------------------------------------------------------
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_artifacts(obj):
    if isinstance(obj, dict):
        return {k: _strip_artifacts(v) for k, v in obj.items()
                if k != "_artifacts"}
    if isinstance(obj, list):
        return [_strip_artifacts(x) for x in obj]
    if isinstance(obj, tuple):
        return [_strip_artifacts(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj
    return obj


def _prediction_json(preds):
    out = {}
    for side, d in (preds or {}).items():
        def _round_arr(a):
            if a is None:
                return None
            arr = np.asarray(a)
            if arr.dtype.kind in "iu":
                return arr.tolist()
            return [[round(float(x), 8) for x in row]
                    if arr.ndim == 2 else round(float(x), 8)
                    for row in arr] if arr.ndim == 2 else [
                round(float(x), 8) for x in arr.tolist()]
        out[str(side)] = {
            "instance_ids": [str(x) for x in d.get("instance_ids", [])],
            "y_true": [int(x) for x in (d.get("y_true") or [])],
            "linear_probs": _round_arr(d.get("linear_probs")),
            "linear_pred": _round_arr(d.get("linear_pred")),
            "mlp_probs": _round_arr(d.get("mlp_probs")),
            "mlp_pred": _round_arr(d.get("mlp_pred")),
        }
    return out


def save_branch_checkpoint(branch_result, out_dir, provenance, *,
                           stage_name="stage1"):
    """Save the best encoder, predictions, results and provenance.

    Probe weights are retained only for legacy runs. Returns an index with
    absolute paths and sha256 hashes of the retained files.
    """
    if not branch_result or not branch_result.get("evaluated"):
        return {
            "status": "not_evaluated",
            "reason": (branch_result or {}).get("reason") if branch_result
            else "missing_result",
            "checkpoint_saved": False,
        }
    art = branch_result.get("_artifacts")
    if art is None:
        raise ValueError("branch result has no _artifacts; evaluate with "
                         "return_objects=True")
    os.makedirs(out_dir, exist_ok=True)
    prov = _json_safe(dict(provenance or {}))
    enc_art = art["encoder"]
    enc_summary = dict(enc_art.get("encoder_summary") or {})
    rep_keys = (
        "representation_version", "encoder_template", "input_shape",
        "latent_shape", "feature_width", "time_axis", "analysis_view",
        "target_shape", "model_visible_inputs",
        "numerical_preprocess_reference", "config_hash",
        "optimizer", "learning_rate", "weight_decay", "batch_size",
        "max_epochs", "actual_epochs", "actual_updates", "best_epoch",
        "selection_metric", "self_reconstruction_train",
        "self_reconstruction_val", "self_reconstruction_test",
        "representation_variance", "effective_rank", "fidelity_status",
        "fidelity_reason",
    )
    rep_fields = {}
    for k in rep_keys:
        v = enc_art.get(k)
        if v is None:
            v = enc_summary.get(k)
        rep_fields[k] = _json_safe(v)
    minimal = (rep_fields.get("representation_version") ==
               ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1)
    prov.update({
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "stage": stage_name,
        "branch": branch_result.get("branch"),
        "status": branch_result.get("status"),
        "target": branch_result.get("target"),
        "protocol": branch_result.get("protocol"),
        "seed": int(provenance.get("seed", FORMAL_SEED)),
        "labels_used_for_encoder_fit": False,
        "labels_used_for_encoder_selection": False,
        "test_labels_used_for_fit_or_selection": False,
        "encoder_selection_criterion": "source_val_reconstruction_loss_only",
        "readout_selection_criterion": "source_val_ce",
        "outer_test_evaluated_at_best_source_val_checkpoint": True,
        "selected_epoch": (branch_result.get("encoder") or {}).get(
            "best_epoch"),
        "selected_val_loss": (branch_result.get("encoder") or {}).get(
            "best_val_loss"),
    })
    prov.update(rep_fields)
    files = {}

    def _save_torch(name, payload):
        path = os.path.join(out_dir, name)
        tmp = path + ".tmp"
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        files[name] = {"sha256": _sha256_file(path),
                       "bytes": int(os.path.getsize(path))}
        return path

    enc_payload = {
        "schema": CHECKPOINT_SCHEMA,
        "provenance": prov,
        "template_info": enc_art["template_info"],
        "config": enc_art["config"],
        "latent_dim": enc_art["latent_dim"],
        "n_parameters": enc_art["n_parameters"],
        "input_mean": enc_art["input_mean"],
        "input_std": enc_art["input_std"],
        "is_binary": enc_art["is_binary"],
        "identity_retain": enc_art["identity_retain"],
        "best_epoch": enc_art["best_epoch"],
        "best_val_loss": enc_art["best_val_loss"],
        "selection": enc_art.get("selection"),
        "labels_used_for_encoder_fit": False,
        "state_dict": enc_art["state_dict"],
    }
    enc_payload.update(rep_fields)
    if minimal:
        enc_payload["artifact_policy"] = MINIMAL_ARTIFACT_POLICY
        enc_payload["readout_configs"] = {
            key: {"model": value.get("config"),
                  "training": (value.get("summary") or {}).get("config")}
            for key in ("readout_linear", "readout_mlp")
            if (value := art.get(key))
        }
    enc_path = _save_torch("encoder.pt", enc_payload)
    lin_art = art["readout_linear"]
    lin_path = None if minimal else _save_torch("readout_linear.pt", {
        "schema": CHECKPOINT_SCHEMA,
        "provenance": prov,
        "state_dict": lin_art["state_dict"],
        "config": lin_art["config"],
        "summary": lin_art["summary"],
        "labels_used_for_test": False,
        **{k: rep_fields.get(k) for k in
           ("representation_version", "analysis_view", "config_hash")},
    })
    mlp_path = None
    if art.get("readout_mlp") and not minimal:
        mlp_art = art["readout_mlp"]
        mlp_path = _save_torch("readout_mlp.pt", {
            "schema": CHECKPOINT_SCHEMA,
            "provenance": prov,
            "state_dict": mlp_art["state_dict"],
            "config": mlp_art["config"],
            "summary": mlp_art["summary"],
            "labels_used_for_test": False,
            **{k: rep_fields.get(k) for k in
               ("representation_version", "analysis_view", "config_hash")},
        })
    aux_paths = {}
    aux_art = art.get("aux")
    if aux_art and not minimal:
        for aux_name in ("action_only", "joint_XY"):
            if aux_name not in aux_art:
                continue
            for arch in ("linear", "mlp"):
                a = aux_art[aux_name].get(arch)
                if not a:
                    continue
                fname = f"readout_{aux_name}_{arch}.pt"
                aux_paths[f"{aux_name}_{arch}"] = _save_torch(fname, {
                    "schema": CHECKPOINT_SCHEMA,
                    "provenance": prov,
                    "aux_name": aux_name,
                    "arch": arch,
                    "state_dict": a.get("model_state_dict"),
                    "config": a.get("model_config"),
                    "labels_used_for_test": False,
                })
    pred_payload = {
        "schema": CHECKPOINT_SCHEMA,
        "provenance": prov,
        "class_names": branch_result.get("class_names"),
        "target_kind": branch_result.get("target_kind"),
        "predictions": _prediction_json(art.get("predictions")),
        "aux_controls_note": (
            "aux action_only / joint_XY readouts compare action-only vs "
            "(Y,X) identity prediction on identical splits/readout budgets; "
            "action features are inputs, not identity targets"),
    }
    pred_path = os.path.join(out_dir, "predictions.json")
    _write_json(pred_path, pred_payload)
    files["predictions.json"] = {
        "sha256": _sha256_file(pred_path),
        "bytes": int(os.path.getsize(pred_path))}
    emb_path = None
    emb = art.get("embeddings")
    emb_meta = dict(art.get("embeddings_meta") or {})
    if emb:
        emb_path = os.path.join(out_dir, "embeddings.npz")
        arrays = {}
        preds_art = art.get("predictions") or {}
        feature_dim = None
        for side in ("train", "val", "test"):
            if side in emb:
                e = np.asarray(emb[side], dtype=np.float32)
                if e.ndim == 2:
                    feature_dim = int(e.shape[1])
                ids = (preds_art.get(side) or {}).get("instance_ids") or []
                arrays[f"{side}_instance_ids"] = np.asarray(
                    [str(x) for x in ids], dtype="U256")
        # High-dimensional ordered_flatten sequence features are regenerated
        # on demand from the saved encoder + adapted cache (docs 03 §2.5);
        # only metadata + instance ids are written.
        is_new = (str(rep_fields.get("representation_version")) ==
                  ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1)
        write_arrays = (not is_new) or (feature_dim is not None and
                                        feature_dim <= 4096)
        if write_arrays:
            for side in ("train", "val", "test"):
                if side in emb:
                    arrays[f"{side}_embeddings"] = np.asarray(
                        emb[side], dtype=np.float32)
            arrays["embedding_storage_mode"] = np.asarray(
                ["arrays"], dtype="U32")
        else:
            arrays["embedding_storage_mode"] = np.asarray(
                ["metadata_only_on_demand_ordered_flatten"], dtype="U64")
        arrays["representation_version"] = np.asarray(
            [str(rep_fields.get("representation_version"))], dtype="U64")
        arrays["analysis_view"] = np.asarray(
            [str(rep_fields.get("analysis_view"))], dtype="U64")
        arrays["latent_shape"] = np.asarray(
            [json.dumps(rep_fields.get("latent_shape"))], dtype="U256")
        arrays["feature_width"] = np.asarray(
            [str(rep_fields.get("feature_width"))], dtype="U64")
        np.savez_compressed(emb_path, **arrays)
        files["embeddings.npz"] = {
            "sha256": _sha256_file(emb_path),
            "bytes": int(os.path.getsize(emb_path))}
    prov_path = os.path.join(out_dir, "provenance.json")
    _write_json(prov_path, {
        "provenance": prov,
        "encoder_reconstruction": branch_result.get(
            "encoder_reconstruction"),
        "coverage": branch_result.get("coverage"),
        "metrics_keys": sorted((branch_result.get("metrics") or {}).keys()),
    })
    files["provenance.json"] = {
        "sha256": _sha256_file(prov_path),
        "bytes": int(os.path.getsize(prov_path))}
    res_path = os.path.join(out_dir, "branch_result.json")
    _write_json(res_path, {k: v for k, v in branch_result.items()
                           if k not in ("checkpoint", "_artifacts")})
    files["branch_result.json"] = {
        "sha256": _sha256_file(res_path),
        "bytes": int(os.path.getsize(res_path))}
    index = {
        "schema": CHECKPOINT_SCHEMA,
        "status": "saved",
        "artifact_policy": (MINIMAL_ARTIFACT_POLICY if minimal else
                            "encoder_and_readouts_legacy"),
        "probe_checkpoints_retained": not minimal,
        "probe_reproduction": "saved encoder + training ids/config/seed",
        "checkpoint_saved": True,
        "dir": os.path.abspath(out_dir),
        "encoder_checkpoint_path": enc_path,
        "readout_linear_checkpoint_path": lin_path,
        "readout_mlp_checkpoint_path": mlp_path,
        "aux_readout_paths": aux_paths,
        "predictions_path": pred_path,
        "embeddings_path": emb_path,
        "provenance_path": prov_path,
        "branch_result_path": res_path,
        "files": files,
        "selected_epoch": enc_art["best_epoch"],
        "selected_val_loss": enc_art["best_val_loss"],
        "n_parameters": enc_art["n_parameters"],
        "latent_dim": enc_art["latent_dim"],
        "template": enc_art["template_info"].get("template"),
        "input_shape": enc_art["template_info"].get("input_shape"),
        "seed": int(provenance.get("seed", FORMAL_SEED)),
        "provenance_sha256": files["provenance.json"]["sha256"],
        "split_hash": prov.get("split_hash"),
        "train_indices_hash": prov.get("train_indices_hash"),
        "val_indices_hash": prov.get("val_indices_hash"),
        "test_indices_hash": prov.get("test_indices_hash"),
        **rep_fields,
        "embeddings_meta": emb_meta,
    }
    idx_path = os.path.join(out_dir, "checkpoint_index.json")
    _write_json(idx_path, index)
    if minimal:
        for name in os.listdir(out_dir):
            if name.startswith("readout") and name.endswith(".pt"):
                os.unlink(os.path.join(out_dir, name))
    return index


def build_encoder_from_checkpoint(payload):
    """Reconstruct an encoder model from a loaded encoder.pt payload."""
    if payload.get("identity_retain") or payload.get("state_dict") is None:
        return None
    ti = payload["template_info"]
    tpl = ti["template"]
    shape = tuple(int(x) for x in ti["input_shape"])
    cfg = ENC.merge_encoder_config(payload.get("config") or {})
    ver = payload.get("representation_version")
    if ver is None:
        ver = cfg.get("representation_version")
    if ver == ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        enc_ok = ENC.validate_representation_record(
            payload, expected_version=ver,
            expected_analysis_view="ordered_flatten")
        if not enc_ok["valid"]:
            raise ValueError(
                f"per_timestep_128_v1 checkpoint metadata invalid: "
                f"{enc_ok['errors']}")
        exp_shape = ENC.expected_latent_shape(
            tpl, shape, int(cfg.get("feature_channels", 128)))
        if payload.get("latent_shape") is not None and \
                [int(x) for x in payload["latent_shape"]] != \
                [int(x) for x in exp_shape]:
            raise ValueError(
                f"latent_shape mismatch on checkpoint load: "
                f"{payload.get('latent_shape')} != {exp_shape}")
        model = ENC.build_encoder_model(
            tpl, shape, cfg,
            representation_version=ver)
        if model is None:
            return None
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model
    cls_map = {
        "SpatioTemporalEncoder": ENC.SpatioTemporalAutoencoder,
        "TimeCurveEncoder": ENC.TimeCurveAutoencoder,
        "StaticFieldEncoder": ENC.StaticFieldAutoencoder,
        "LowDimEncoder": ENC.LowDimMLPAutoencoder,
    }
    if tpl not in cls_map:
        raise ValueError(f"unknown encoder template {tpl!r}")
    model = cls_map[tpl](shape, **cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def encoder_from_checkpoint_payload(payload, device="cpu"):
    """Reconstruct a FittedComponentEncoder from encoder.pt payload."""
    cfg = ENC.merge_encoder_config(payload.get("config") or {})
    ver = payload.get("representation_version")
    if ver is None:
        ver = cfg.get("representation_version")
    if ver == ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        chk = ENC.validate_representation_record(
            payload, expected_version=ver,
            expected_analysis_view="ordered_flatten")
        if not chk["valid"]:
            raise ValueError(
                f"invalid per_timestep_128_v1 checkpoint payload: "
                f"{chk['errors']}")
    model = build_encoder_from_checkpoint(payload)
    ti = dict(payload["template_info"])
    enc = ENC.FittedComponentEncoder(
        ti, cfg, device, model=model,
        latent_dim=int(payload.get("latent_dim") or 0),
        n_parameters=int(payload.get("n_parameters") or 0),
        input_mean=float(payload.get("input_mean") or 0.0),
        input_std=float(payload.get("input_std") or 1.0),
        best_epoch=payload.get("best_epoch"),
        best_val_loss=payload.get("best_val_loss"),
        lowdim_mode=cfg.get("lowdim_mode", "identity_retain"),
        representation_version=ver,
        latent_shape=payload.get("latent_shape"),
        feature_width=payload.get("feature_width"),
        analysis_view=payload.get("analysis_view"),
        actual_epochs=payload.get("actual_epochs"),
        actual_updates=payload.get("actual_updates"),
        selection_metric=payload.get("selection_metric"))
    if model is not None:
        model = model.to(device)
        enc.model = model
    enc.identity_retain = bool(payload.get("identity_retain") or
                               enc.identity_retain)
    enc.is_binary = bool(payload.get("is_binary"))
    return enc


def build_readout_from_checkpoint(payload):
    """Reconstruct a linear/MLP readout from a loaded readout payload."""
    cfg = dict(payload["config"])
    arch = cfg["arch"]
    dim = int(cfg["embedding_dim"])
    out_dim = int(cfg.get("output_dim") or cfg.get("n_classes") or 1)
    if arch == "linear":
        model = nn.Linear(dim, out_dim)
    elif arch == "mlp":
        hidden = max(4, int(cfg.get("hidden", 16)))
        model = nn.Sequential(nn.Linear(dim, hidden),
                              nn.ReLU(inplace=True),
                              nn.Linear(hidden, out_dim))
    else:
        raise ValueError(f"unknown readout arch {arch!r}")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def validate_checkpoint_dir(ckpt_dir):
    """Validate one checkpoint directory: shas, loadability, provenance."""
    errors = []
    ckpt_dir = os.path.abspath(ckpt_dir)
    idx_path = os.path.join(ckpt_dir, "checkpoint_index.json")
    if not os.path.exists(idx_path):
        return {"dir": ckpt_dir, "valid": False,
                "errors": ["missing checkpoint_index.json"]}
    try:
        idx = _read_json(idx_path)
    except Exception as exc:
        return {"dir": ckpt_dir, "valid": False,
                "errors": [f"cannot read index: {exc}"]}
    files = idx.get("files") or {}
    for name, rec in files.items():
        p = os.path.join(ckpt_dir, name)
        if not os.path.exists(p):
            errors.append(f"missing file {name}")
            continue
        got = _sha256_file(p)
        if got != rec.get("sha256"):
            errors.append(f"sha256 mismatch {name}: {got} != "
                          f"{rec.get('sha256')}")
        if "bytes" in rec and os.path.getsize(p) != int(rec["bytes"]):
            errors.append(f"size mismatch {name}")
    loaded = {}
    enc_payload = {}
    try:
        enc_payload = torch.load(os.path.join(ckpt_dir, "encoder.pt"),
                                 map_location="cpu", weights_only=False)
        loaded["encoder"] = enc_payload
        if not enc_payload.get("labels_used_for_encoder_fit") is False:
            errors.append("encoder label isolation flag not False")
        if enc_payload.get("state_dict") is not None:
            model = build_encoder_from_checkpoint(enc_payload)
            if model is None:
                errors.append("learned encoder model reconstruction failed")
        elif not enc_payload.get("identity_retain"):
            errors.append("encoder state_dict None but not identity_retain")
        rv = str(enc_payload.get("representation_version") or
                 ENC.REPRESENTATION_VERSION_LEGACY)
        if rv == ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
            ti = enc_payload.get("template_info") or {}
            exp_ls = ENC.expected_latent_shape(
                ti.get("template"), ti.get("input_shape") or [],
                int((enc_payload.get("config") or {}).get(
                    "feature_channels", 128)))
            chk = ENC.validate_representation_record(
                enc_payload, expected_version=rv,
                expected_latent_shape=exp_ls,
                expected_analysis_view="ordered_flatten")
            errors.extend(chk["errors"])
            if idx.get("representation_version") != rv:
                errors.append(
                    "checkpoint index representation_version mismatch: "
                    f"{idx.get('representation_version')!r} != {rv!r}")
            if enc_payload.get("split_hash") is None and \
                    (enc_payload.get("provenance") or {}).get(
                        "split_hash") is None:
                errors.append("missing split_hash on new-version checkpoint")
    except Exception as exc:
        errors.append(f"encoder.pt load failed: {type(exc).__name__}: {exc}")
    for fname in ("readout_linear.pt", "readout_mlp.pt"):
        p = os.path.join(ckpt_dir, fname)
        if not os.path.exists(p):
            continue
        try:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            model = build_readout_from_checkpoint(payload)
            loaded[fname] = payload
        except Exception as exc:
            errors.append(f"{fname} load failed: {type(exc).__name__}: {exc}")
    if not os.path.exists(os.path.join(ckpt_dir, "predictions.json")):
        errors.append("missing predictions.json")
    else:
        try:
            preds = _read_json(os.path.join(ckpt_dir, "predictions.json"))
            if "predictions" not in preds:
                errors.append("predictions.json missing predictions field")
        except Exception as exc:
            errors.append(f"predictions.json unreadable: {exc}")
    emb_storage_mode = None
    if not os.path.exists(os.path.join(ckpt_dir, "embeddings.npz")):
        errors.append("missing embeddings.npz")
    else:
        try:
            z = np.load(os.path.join(ckpt_dir, "embeddings.npz"),
                        allow_pickle=False)
            if "embedding_storage_mode" in z.files:
                emb_storage_mode = str(z["embedding_storage_mode"][0])
            if "train_embeddings" not in z.files and \
                    emb_storage_mode != "metadata_only_on_demand_ordered_flatten":
                errors.append("embeddings.npz missing train_embeddings")
            if emb_storage_mode == "metadata_only_on_demand_ordered_flatten":
                for side in ("train", "val", "test"):
                    if f"{side}_instance_ids" not in z.files:
                        errors.append(
                            f"embeddings.npz missing {side}_instance_ids")
            if "representation_version" in z.files:
                rv_z = str(z["representation_version"][0])
                rv_p = str(enc_payload.get("representation_version") or
                           ENC.REPRESENTATION_VERSION_LEGACY)
                if rv_z != rv_p:
                    errors.append(
                        "embeddings.npz representation_version mismatch: "
                        f"{rv_z} != {rv_p}")
            z.close()
        except Exception as exc:
            errors.append(f"embeddings.npz unreadable: {exc}")
    prov_path = os.path.join(ckpt_dir, "provenance.json")
    if not os.path.exists(prov_path):
        errors.append("missing provenance.json")
    else:
        try:
            prov = (_read_json(prov_path) or {}).get("provenance") or {}
            for k in ("labels_used_for_encoder_fit",
                      "labels_used_for_encoder_selection",
                      "test_labels_used_for_fit_or_selection"):
                if prov.get(k) is not False:
                    errors.append(f"provenance {k} is not False")
            if not prov.get("split_hash"):
                errors.append("provenance missing split_hash")
            if not prov.get("task_card_sha256"):
                errors.append("provenance missing task_card_sha256")
            rv_p = str(prov.get("representation_version") or
                       ENC.REPRESENTATION_VERSION_LEGACY)
            if enc_payload and str(enc_payload.get(
                    "representation_version") or
                    ENC.REPRESENTATION_VERSION_LEGACY) != rv_p:
                errors.append(
                    "provenance representation_version mismatch vs encoder")
            if rv_p == ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
                for k in ("train_indices_hash", "val_indices_hash",
                          "test_indices_hash", "config_hash"):
                    if not prov.get(k):
                        errors.append(f"provenance missing {k}")
        except Exception as exc:
            errors.append(f"provenance.json unreadable: {exc}")
    prov_v = {}
    try:
        prov_v = (_read_json(prov_path) or {}).get("provenance") or {}
    except Exception:
        prov_v = {}
    return {
        "dir": ckpt_dir,
        "valid": len(errors) == 0,
        "errors": errors,
        "template": idx.get("template"),
        "n_parameters": idx.get("n_parameters"),
        "latent_dim": idx.get("latent_dim"),
        "selected_epoch": idx.get("selected_epoch"),
        "files": sorted(files.keys()),
        "provenance_split_hash": prov_v.get("split_hash"),
        "provenance_task_card_sha256": prov_v.get("task_card_sha256"),
        "provenance_cache_manifest_sha256": prov_v.get(
            "cache_manifest_sha256"),
        "provenance_protocol_key": prov_v.get("protocol_key"),
        "provenance_protocol_type": prov_v.get("protocol_type"),
        "provenance_stage": prov_v.get("stage"),
        "provenance_dataset": prov_v.get("dataset"),
        "provenance_fold": prov_v.get("fold"),
        "representation_version": prov_v.get(
            "representation_version",
            enc_payload.get("representation_version")),
        "encoder_template": prov_v.get("encoder_template"),
        "latent_shape": prov_v.get("latent_shape"),
        "feature_width": prov_v.get("feature_width"),
        "analysis_view": prov_v.get("analysis_view"),
        "actual_epochs": prov_v.get("actual_epochs"),
        "actual_updates": prov_v.get("actual_updates"),
        "best_epoch": prov_v.get("best_epoch"),
        "selection_metric": prov_v.get("selection_metric"),
        "fidelity_status": prov_v.get("fidelity_status"),
        "embeddings_storage_mode": emb_storage_mode,
    }


# ---------------------------------------------------------------------------
# Shared branch evaluator (within-fold cross-stage/no-leak cache)
# ---------------------------------------------------------------------------
class SharedBranchEvaluator:
    """Evaluate frozen-encoder + readout branches with exact-key reuse.

    Reuse happens only for identical (protocol key, input key, common-support
    instance sets, branch template spec, target, labels/aux features, encoder
    config, readout config, seed).  Different protocols/supports never share a
    fit, so an encoder can never see evaluation recordings of another
    protocol.
    """

    def __init__(self, *, device="cpu", seed=FORMAL_SEED,
                 encoder_config=None, readout_config=None,
                 item_loader=None, verbose=False):
        self.device = str(device)
        self.seed = int(seed)
        self.encoder_config = dict(encoder_config or FORMAL_ENCODER_CONFIG)
        self.readout_config = dict(readout_config or FORMAL_READOUT_CONFIG)
        self.item_loader = item_loader
        self.verbose = bool(verbose)
        self.cache = {}
        self.n_fits = 0
        self.n_reuses = 0
        self.fit_log = []

    def _cache_key(self, protocol, protocol_key, input_key,
                   common_ids_by_side, branch_spec, target_kind,
                   class_names, aux_tag):
        payload = {
            "protocol_key": str(protocol_key),
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "split_unit": protocol.get("split_unit"),
            "input_key": str(input_key),
            "common_ids_by_side": {
                side: [str(x) for x in common_ids_by_side[side]]
                for side in ("train", "val", "test")},
            "branch_spec": branch_spec,
            "target_kind": str(target_kind),
            "class_names": [str(c) for c in (class_names or [])],
            "aux_tag": aux_tag,
            "encoder_config_hash": _config_hash(self.encoder_config),
            "readout_config_hash": _config_hash(self.readout_config),
            "seed": self.seed,
        }
        return _sha256_json(payload)

    def evaluate(self, protocol, protocol_key, input_key, common_ids_by_side,
                 branch_spec, *, target_kind="classification",
                 labels_by_id=None, class_names=None,
                 aux_features_by_id=None, aux_tag=None,
                 branch_name=None, items_by_id=None):
        key = self._cache_key(
            protocol, protocol_key, input_key, common_ids_by_side,
            branch_spec, target_kind, class_names, aux_tag)
        if key in self.cache:
            ent = self.cache[key]
            self.n_reuses += 1
            ent["reuse_count"] += 1
            info = {
                "fit_id": ent["fit_id"],
                "reused": True,
                "reuse_count": ent["reuse_count"],
                "shared_branch_cache_key": key,
            }
            return ent["result"], info
        if items_by_id is not None:
            ids_flat = []
            for side in ("train", "val", "test"):
                for iid in common_ids_by_side[side]:
                    if str(iid) not in ids_flat:
                        ids_flat.append(str(iid))
            items = {str(iid): items_by_id[str(iid)] for iid in ids_flat}
        else:
            if self.item_loader is None:
                raise ValueError("SharedBranchEvaluator has no item_loader")
            ids_flat = []
            for side in ("train", "val", "test"):
                for iid in common_ids_by_side[side]:
                    if str(iid) not in ids_flat:
                        ids_flat.append(str(iid))
            items = self.item_loader(input_key, ids_flat)
        res = EV.evaluate_branch_on_protocol(
            protocol, items, target_kind=target_kind,
            labels_by_id=(labels_by_id if labels_by_id is not None
                          else protocol.get("label_by_instance_id", {})),
            class_names=class_names,
            common_ids_by_side={side: [str(x) for x in
                                       common_ids_by_side[side]]
                                for side in ("train", "val", "test")},
            branch_spec=branch_spec,
            encoder_config=self.encoder_config,
            readout_config=self.readout_config,
            device=self.device, seed=self.seed,
            branch_name=branch_name or input_key,
            return_objects=True,
            aux_features_by_id=aux_features_by_id)
        fit_id = key[:16]
        self.n_fits += 1
        self.cache[key] = {
            "result": res,
            "fit_id": fit_id,
            "reuse_count": 0,
            "cache_key": key,
            "input_key": str(input_key),
            "protocol_key": str(protocol_key),
        }
        rec = {
            "fit_id": fit_id,
            "protocol_key": str(protocol_key),
            "input_key": str(input_key),
            "branch_name": branch_name,
            "status": res.get("status"),
            "template": (res.get("template_info") or {}).get("template"),
            "latent_dim": (res.get("encoder") or {}).get("latent_dim"),
            "n_parameters": (res.get("encoder") or {}).get("n_parameters"),
            "best_epoch": (res.get("encoder") or {}).get("best_epoch"),
            "n_train": res.get("n_train"),
            "n_val": res.get("n_val"),
            "n_test": res.get("n_test"),
            "elapsed": None,
        }
        self.fit_log.append(rec)
        if self.verbose:
            print(json.dumps({"branch_fit": rec}, ensure_ascii=False),
                  flush=True)
        info = {
            "fit_id": fit_id,
            "reused": False,
            "reuse_count": 0,
            "shared_branch_cache_key": key,
        }
        return res, info


# ---------------------------------------------------------------------------
# Formal protocol construction (task LOSO, identity per-action, identity pooled)
# ---------------------------------------------------------------------------
def _split_summary_full(protocol):
    out = {}
    for side in ("train", "val", "test"):
        sp = protocol.get("splits", {}).get(side, {})
        ids = [str(x) for x in sp.get("instance_ids", [])]
        subjects = [str(x) for x in sp.get("subjects", [])]
        recs = [x for x in sp.get("recordings", []) if x is not None]
        acts = sp.get("actions", [])
        labels = sp.get("labels", [])
        out[side] = {
            "n_instances": int(sp.get("n_instances", len(ids))),
            "n_unique_subjects": len(set(subjects)),
            "n_unique_recordings": len(set(str(x) for x in recs)),
            "n_unique_actions": len({str(x) for x in acts
                                     if x is not None}),
            "subjects": sorted(set(subjects)),
            "actions": sorted({str(x) for x in acts if x is not None}),
            "action_counts": dict(Counter(
                str(x) for x in acts if x is not None)),
            "label_counts": dict(Counter(str(x) for x in labels)),
            "instance_ids": ids,
            "instance_ids_sha256": _sha256_json(ids),
        }
    return out


def _compact_identity_support(protocol, action_class_names=None):
    sup = EV.summarize_identity_action_support(
        protocol, action_class_names=action_class_names)
    cells = []
    for cell in sup.get("cells", []):
        sides = {}
        for side in ("train", "val", "test"):
            s = cell["sides"][side]
            sides[side] = {
                "n_instances": int(s.get("n_instances", 0)),
                "n_recordings": int(s.get("n_recordings", 0)),
            }
        cells.append({
            "identity": cell["identity"],
            "action": cell["action"],
            "sides": sides,
            "total_instances": int(cell.get("total_instances", 0)),
            "total_recordings": int(cell.get("total_recordings", 0)),
        })
    strata_support = []
    for row in protocol.get("support", {}).get("strata", []):
        strata_support.append({
            "subject": row.get("subject"),
            "action": row.get("action"),
            "status": row.get("status"),
            "reason": row.get("reason"),
            "evaluable": row.get("evaluable"),
            "n_instances": row.get("n_instances"),
            "n_recordings": row.get("n_recordings"),
            "required_independent_recordings": row.get(
                "required_independent_recordings"),
            "min_recordings_per_split": row.get(
                "min_recordings_per_split"),
            "recording_disjoint_across_splits": row.get(
                "recording_disjoint_across_splits"),
        })
    return {
        "schema": sup["schema"],
        "protocol": sup["protocol"],
        "per_action_mode": sup["per_action_mode"],
        "evaluated_identities": sup["evaluated_identities"],
        "actions": sup["actions"],
        "action_class_names": sup["action_class_names"],
        "n_cells_total": sup["n_cells_total"],
        "n_cells_with_test": sup["n_cells_with_test"],
        "action_side_instance_totals": sup["action_side_instance_totals"],
        "cells": cells,
        "strata_support": strata_support,
        "n_strata_sufficient": sup.get("n_strata_sufficient"),
        "n_strata_insufficient": sup.get("n_strata_insufficient"),
        "insufficient_rows_count": len(sup.get("insufficient_rows", [])),
        "insufficient_reasons": dict(Counter(
            str(r.get("reason")) for r in sup.get("insufficient_rows", []))),
    }


def _protocol_summary(protocol, protocol_type, action, dataset,
                      binding, fold, dataset_class_names):
    split_sum = _split_summary_full(protocol)
    base = {
        "dataset": dataset,
        "protocol_key_source": None,
        "protocol_type": protocol_type,
        "action": action,
        "protocol": protocol.get("protocol"),
        "target": protocol.get("target"),
        "split_unit": protocol.get("split_unit"),
        "status": protocol.get("status"),
        "insufficient_reasons": protocol.get("insufficient_reasons"),
        "held_out_subject": protocol.get("held_out_subject"),
        "held_out_identity": protocol.get("held_out_identity"),
        "fold": int(fold),
        "fold_hash": (next((f.get("fold_hash") for f in binding[
            "split_spec"].get("folds", []) if int(f.get("fold", -1)) ==
            int(fold)), None)),
        "task_id": protocol.get("task_id", binding.get("task_id")),
        "task_version": binding.get("task_version"),
        "split_hash": protocol.get("split_hash", binding.get("split_hash")),
        "frozen_split_file": binding.get("split_file"),
        "frozen_split_hash": binding.get("split_hash"),
        "task_card_sha256": binding.get("task_card_sha256"),
        "cache_manifest_sha256": binding.get("cache_manifest_sha256"),
        "classes": protocol.get("classes"),
        "dataset_action_class_names": list(dataset_class_names),
        "splits": split_sum,
        "protocol_isolation": protocol.get("protocol_isolation"),
        "grouping_info": protocol.get("grouping_info"),
        "split_allocation_convention": protocol.get(
            "split_allocation_convention"),
        "protocol_numeric_threshold": protocol.get(
            "protocol_numeric_threshold"),
        "threshold_source": protocol.get("threshold_source"),
        "sufficiency_threshold_note": protocol.get(
            "sufficiency_threshold_note"),
        "implementation_convention_note": (
            "Identity default allocation (1 val / 1 test recording, remainder "
            "train; structural minimum one independent recording per side) "
            "and no numeric threshold are implementation conventions, not "
            "protocol rules."),
    }
    if protocol_type.startswith("identity"):
        base["evaluated_identities"] = protocol.get(
            "evaluated_identities")
        base["outer_source_subjects"] = protocol.get(
            "outer_source_subjects")
        base["per_action"] = protocol.get("per_action")
        base["min_recordings_per_split"] = protocol.get(
            "min_recordings_per_split")
        base["identity_action_support"] = _compact_identity_support(
            protocol, action_class_names=dataset_class_names)
        base["protocol_support_summary"] = {
            "n_strata_total": protocol.get("support", {}).get(
                "n_strata_total"),
            "n_strata_sufficient": protocol.get("support", {}).get(
                "n_strata_sufficient"),
            "n_strata_insufficient": protocol.get("support", {}).get(
                "n_strata_insufficient"),
            "no_same_recording_train_test_split": protocol.get(
                "support", {}).get("no_same_recording_train_test_split"),
            "recording_conflicts": protocol.get("support", {}).get(
                "recording_conflicts"),
        }
    return base


def build_formal_protocols_for_fold(binding, fold, dataset):
    """Construct task Y and identity S protocols for one outer fold."""
    split_spec = binding["split_spec"]
    fold_spec = next((f for f in split_spec.get("folds", [])
                      if int(f.get("fold", -1)) == int(fold)), None)
    if fold_spec is None:
        raise ValueError(f"{dataset}: fold {fold} missing in split spec")
    held_info = fold_spec.get("held_out_identity") or {}
    held_subject = held_info.get("subject")
    if held_info.get("type") != "subject" or held_subject is None:
        raise ValueError(
            f"{dataset} fold {fold}: formal outer split must be subject LOSO; "
            f"got {held_info}")
    dataset_class_names = [str(c) for c in (
        split_spec.get("classes") or [])]
    task = EV.build_task_protocol_from_split_spec(
        split_spec, fold=fold, class_names=dataset_class_names,
        task_name="Y")
    if task.get("protocol_isolation", {}).get(
            "test_subject_excluded_from_train_val") is not True:
        raise ValueError(f"{dataset} fold {fold}: task split isolation failed")
    t_splits = task.get("splits", {})
    for side, key in (("train", "train_instance_ids"),
                      ("val", "val_instance_ids"),
                      ("test", "test_instance_ids")):
        got = set(str(x) for x in t_splits.get(side, {}).get(
            "instance_ids", []))
        exp = set(str(x) for x in fold_spec.get(key, []))
        if exp and got != exp:
            raise ValueError(
                f"{dataset} fold {fold}: task protocol {side} ids != frozen "
                f"fold {key}")
    records = task.get("instances", [])
    actions = []
    for act in dataset_class_names:
        if any(str(r.get("action")) == str(act) for r in records):
            actions.append(str(act))
    for act in sorted({str(r.get("action")) for r in records
                       if r.get("action") is not None}):
        if act not in actions:
            actions.append(act)
    aux = EV.action_onehot_features(records, dataset_class_names)
    aux_features = aux["features_by_instance_id"]

    protocols = []
    t_sum = _protocol_summary(task, "task_loso", None, dataset, binding,
                              fold, dataset_class_names)
    t_sum["protocol_key"] = "task_loso"
    t_sum["aux_features_role"] = None
    t_sum["outer_test_evaluated_at_best_source_val_checkpoint"] = True
    t_sum["source_train_val_selection_only"] = True
    protocols.append({
        "protocol_key": "task_loso",
        "protocol_type": "task_loso",
        "action": None,
        "protocol": task,
        "summary": t_sum,
        "aux_features_by_id": None,
        "aux_tag": None,
        "target_kind": "classification",
    })
    task_proto_iso_errors = []
    for act in actions:
        filtered = [r for r in records
                    if str(r.get("action")) == str(act)]
        ident = EV.build_identity_protocol(
            filtered, held_out_subject=held_subject, per_action=True,
            seed=FORMAL_SEED)
        iso = EV.validate_protocol_isolation(task, ident)
        if not iso.get("valid"):
            raise ValueError(
                f"{dataset} fold {fold} action {act}: protocol isolation "
                f"failed: {iso.get('errors')}")
        key = f"identity_action::{_safe_name(act)}"
        s = _protocol_summary(ident, "identity_action", str(act), dataset,
                              binding, fold, dataset_class_names)
        s["protocol_key"] = key
        s["protocol_isolation_validation"] = iso
        s["aux_features_role"] = (
            "not_applicable_within_single_action_protocol; action-only vs "
            "(Y,X) control is evaluated on identity_multiaction_pooled")
        protocols.append({
            "protocol_key": key,
            "protocol_type": "identity_action",
            "action": str(act),
            "protocol": ident,
            "summary": s,
            "aux_features_by_id": None,
            "aux_tag": None,
            "target_kind": "classification",
        })
        task_proto_iso_errors.append(iso.get("valid"))
    pooled = EV.build_identity_protocol(
        records, held_out_subject=held_subject, per_action=False,
        seed=FORMAL_SEED)
    iso = EV.validate_protocol_isolation(task, pooled)
    if not iso.get("valid"):
        raise ValueError(
            f"{dataset} fold {fold}: pooled identity protocol isolation "
            f"failed: {iso.get('errors')}")
    key = "identity_multiaction_pooled"
    s = _protocol_summary(pooled, "identity_multiaction_pooled", None,
                          dataset, binding, fold, dataset_class_names)
    s["protocol_key"] = key
    s["protocol_isolation_validation"] = iso
    s["aux_features_role"] = (
        "action_onehot_input_feature_for_action_only_vs_(Y,X)_control")
    s["identity_action_confound_controls_required"] = True
    protocols.append({
        "protocol_key": key,
        "protocol_type": "identity_multiaction_pooled",
        "action": None,
        "protocol": pooled,
        "summary": s,
        "aux_features_by_id": aux_features,
        "aux_tag": f"action_onehot::{key}",
        "target_kind": "classification",
    })
    return protocols


# ---------------------------------------------------------------------------
# Common support / provenance helpers
# ---------------------------------------------------------------------------
def _protocol_split_ids(protocol):
    ids = []
    for side in ("train", "val", "test"):
        for iid in protocol.get("splits", {}).get(side, {}).get(
                "instance_ids", []):
            s = str(iid)
            if s not in ids:
                ids.append(s)
    return ids


def _common_support_compact(support):
    if support is None:
        return None
    per_branch_excl_counts = {}
    for side in ("train", "val", "test"):
        side_data = support.get("sides", {}).get(side, {})
        pc = {}
        for b, ids in (side_data.get("per_branch_excluded_ids") or {}).items():
            pc[b] = dict(Counter(str(x.get("reason"))
                                  for x in ids))
        per_branch_excl_counts[side] = pc
    return {
        "status": support.get("status"),
        "reasons": support.get("reasons"),
        "original_counts": support.get("original_counts"),
        "common_counts": support.get("common_counts"),
        "exclusion_reason_counts": support.get("exclusion_reason_counts"),
        "per_branch_excluded_reason_counts": per_branch_excl_counts,
        "common_instance_ids_by_side": {
            side: [str(x) for x in
                   (support.get("common_instance_ids") or {}).get(side, [])]
            for side in ("train", "val", "test")},
        "common_instance_ids_sha256": _sha256_json({
            side: [str(x) for x in
                   (support.get("common_instance_ids") or {}).get(side, [])]
            for side in ("train", "val", "test")}),
    }


def _evaluability_for_protocol(cache, input_key, protocol):
    ev = {}
    for iid in _protocol_split_ids(protocol):
        ok, rsn = cache.is_available(input_key, iid)
        ev[iid] = (bool(ok), (None if ok else str(rsn)))
    return ev


def _runner_code_fingerprint():
    paths = [
        __file__,
        os.path.abspath(EV.__file__),
        os.path.abspath(S2.__file__),
        os.path.abspath(S1.__file__),
        os.path.abspath(OPS.__file__),
        os.path.abspath(ENC.__file__),
        os.path.abspath(SD.__file__),
    ]
    out = {}
    for p in paths:
        if os.path.exists(p):
            out[os.path.basename(p)] = _sha256_file(p)
    return out


def _branch_provenance(*, dataset, fold, binding, protocol_rec,
                       branch_identity, input_key, common_support_compact,
                       adapter_key_meta, evaluator_info, stage_name,
                       encoder_config=None, readout_config=None,
                       extra=None):
    protocol = protocol_rec["protocol"]
    enc_cfg = dict(encoder_config or FORMAL_ENCODER_CONFIG)
    ro_cfg = dict(readout_config or FORMAL_READOUT_CONFIG)
    rep_ver = ENC.representation_version_of(enc_cfg)
    common_ids = ((common_support_compact or {}).get(
        "common_instance_ids_by_side") or {})
    split_hashes = {}
    for side in ("train", "val", "test"):
        ids = common_ids.get(side)
        if ids is None:
            ids = protocol.get("splits", {}).get(side, {}).get(
                "instance_ids", [])
        split_hashes[side] = _sha256_json([str(x) for x in ids])
    prov = {
        "schema": FORMAL_SCHEMA,
        "stage": stage_name,
        "dataset": dataset,
        "fold": int(fold),
        "protocol_key": protocol_rec["protocol_key"],
        "protocol_type": protocol_rec["protocol_type"],
        "protocol_action": protocol_rec["action"],
        "protocol_name": protocol.get("protocol"),
        "protocol_target": protocol.get("target"),
        "protocol_split_unit": protocol.get("split_unit"),
        "held_out_subject": protocol.get("held_out_subject"),
        "task_id": binding.get("task_id"),
        "task_version": binding.get("task_version"),
        "split_hash": binding.get("split_hash"),
        "frozen_split_file": binding.get("split_file"),
        "task_card_sha256": binding.get("task_card_sha256"),
        "cache_manifest_sha256": binding.get("cache_manifest_sha256"),
        "adapter_cache_schema": ADAPTED_CACHE_SCHEMA,
        "target_T_fixed": TARGET_T,
        "seed": FORMAL_SEED,
        "representation_version": rep_ver,
        "analysis_view": enc_cfg.get("analysis_view",
                                     "legacy_global_latent_vector"),
        "encoder_config": enc_cfg,
        "encoder_config_hash": encoder_config_hash(enc_cfg),
        "config_hash": encoder_config_hash(enc_cfg),
        "readout_config": ro_cfg,
        "readout_config_hash": readout_config_hash(ro_cfg),
        "train_indices_hash": split_hashes["train"],
        "val_indices_hash": split_hashes["val"],
        "test_indices_hash": split_hashes["test"],
        "feature_version_validated": True,
        "branch_identity": branch_identity,
        "input_key": input_key,
        "adapter_input_meta": _json_safe(adapter_key_meta),
        "common_support": _json_safe(common_support_compact),
        "shared_fit": evaluator_info,
        "labels_used_for_encoder_fit": False,
        "labels_used_for_encoder_selection": False,
        "test_labels_used_for_fit_or_selection": False,
        "encoder_selection_criterion": "source_val_reconstruction_loss_only",
        "readout_selection_criterion": "source_val_ce",
        "outer_test_evaluated_at_best_source_val_checkpoint": True,
        "protocol_splits_instance_ids_sha256": {
            side: _sha256_json([str(x) for x in
                                protocol.get("splits", {}).get(side, {}).get(
                                    "instance_ids", [])])
            for side in ("train", "val", "test")},
    }
    if protocol_rec["protocol_type"].startswith("identity"):
        prov["identity_aux_features_role"] = protocol_rec.get("aux_tag")
        prov["identity_action_confound_note"] = (
            "Action one-hot is an input feature for action-only vs (Y,X) "
            "identity-readout controls; it is never an identity target label. "
            "Encoder fitting never uses action or identity labels.")
    if extra:
        prov.update(_json_safe(extra))
    return prov


def _placeholder_branch_result(*, protocol, protocol_rec, branch_name,
                               input_key, status, reason, common_support,
                               metadata=None):
    common_ids = (common_support.get("common_instance_ids")
                  if common_support else {}) or {}
    ids_by_side = {side: [str(x) for x in common_ids.get(side, [])]
                   for side in ("train", "val", "test")}
    return {
        "branch": branch_name,
        "status": status,
        "reason": reason,
        "evaluated": False,
        "protocol": protocol.get("protocol"),
        "target": protocol.get("target"),
        "protocol_key": protocol_rec["protocol_key"],
        "protocol_type": protocol_rec["protocol_type"],
        "target_kind": protocol_rec.get("target_kind"),
        "input_key": input_key,
        "instance_ids": ids_by_side,
        "n_train": len(ids_by_side["train"]),
        "n_val": len(ids_by_side["val"]),
        "n_test": len(ids_by_side["test"]),
        "metrics": {},
        "loss_R_Q": None,
        "U_Q": None,
        "coverage": {
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "protocol_status": protocol.get("status"),
        },
        "exclusion_reasons": (common_support or {}).get(
            "exclusion_reason_counts", {}),
        "common_support": _common_support_compact(common_support),
        "labels_used_for_encoder_fit": False,
        "checkpoint": {"status": "not_saved", "checkpoint_saved": False,
                       "reason": reason},
        "metadata": _json_safe(metadata or {}),
    }


def _registry_entry_compact(oid):
    e = S1.STAGE1_OBJECT_REGISTRY[oid]
    return {
        "object_id": oid,
        "name": e.get("name"),
        "symbol": e.get("symbol"),
        "value_branch": e.get("value_branch"),
        "axis": e.get("axis"),
        "operator_family": e.get("operator_family"),
        "statistical_type": e.get("statistical_type"),
        "parent_object_id": e.get("parent_object_id"),
        "path": e.get("path"),
        "unit": e.get("unit"),
        "valid_condition": e.get("valid_condition"),
        "output_structure": e.get("output_structure"),
        "shape_desc": e.get("shape_desc"),
        "layout_exception": e.get("layout_exception"),
        "representative": e.get("representative"),
        "registry_status": e.get("status"),
    }


def run_stage1_protocol(protocol_rec, cache, evaluator, *,
                        stage1_out_dir, dataset, fold, binding,
                        fingerprint, result_path=None, object_ids=None):
    """Run all Stage-1 representative/derived objects on one protocol."""
    protocol = protocol_rec["protocol"]
    pkey = protocol_rec["protocol_key"]
    eval_object_ids = (list(object_ids) if object_ids is not None
                       else list(STAGE1_EVAL_OBJECT_IDS))
    t0 = time.time()
    result = {
        "schema": FORMAL_SCHEMA,
        "stage": "stage1",
        "dataset": dataset,
        "fold": int(fold),
        "protocol_key": pkey,
        "protocol_type": protocol_rec["protocol_type"],
        "action": protocol_rec["action"],
        "protocol_summary": protocol_rec["summary"],
        "object_ids": eval_object_ids,
        "derived_equivalence_ids": list(STAGE1_DERIVED_IDS),
        "scope_excluded_ids": list(STAGE1_SCOPE_EXCLUDED_IDS),
        "registry_validation": S1.validate_stage1_registry(),
        "fingerprint": fingerprint,
        "runner_code_fingerprint": _runner_code_fingerprint(),
        "representation_version": ENC.representation_version_of(
            evaluator.encoder_config),
        "analysis_view": evaluator.encoder_config.get(
            "analysis_view", "legacy_global_latent_vector"),
        "objects": OrderedDict(),
        "completed": False,
    }
    if protocol.get("status") != "sufficient":
        reason = ";".join(protocol.get("insufficient_reasons") or
                          ["protocol_insufficient"])
        result["status"] = "skipped_protocol_insufficient_data"
        result["reason"] = reason
        for oid in eval_object_ids:
            result["objects"][oid] = {
                "object_id": oid,
                "branch": oid,
                "input_key": oid,
                "status": "skipped_protocol_insufficient",
                "reason": reason,
                "evaluated": False,
                "protocol_key": pkey,
                "protocol_type": protocol_rec["protocol_type"],
                "action": protocol_rec["action"],
                "protocol_common_support": None,
                "checkpoint": {"status": "not_saved",
                               "checkpoint_saved": False,
                               "reason": reason},
                "registry_entry": _registry_entry_compact(oid),
            }
        result["completed"] = True
        result["elapsed_sec"] = float(time.time() - t0)
        result["smoke_object_subset"] = (object_ids is not None)
        if result_path:
            _write_json(result_path, result)
        return result
    labels_by_id = protocol.get("label_by_instance_id", {})
    class_names = protocol.get("classes")
    aux_features = protocol_rec.get("aux_features_by_id")
    aux_tag = protocol_rec.get("aux_tag")
    target_kind = protocol_rec.get("target_kind", "classification")
    native_summary = cache.load_native_summary()
    for oid in eval_object_ids:
        spec = cache.key_spec(oid)
        static_meta = cache.key_static_meta(oid)
        ev = _evaluability_for_protocol(cache, oid, protocol)
        support = EV.build_common_support(
            protocol, {"branch": ev}, branches=("branch",))
        common_ids = {side: [str(x) for x in
                             support["common_instance_ids"].get(side, [])]
                      for side in ("train", "val", "test")}
        compact_sup = _common_support_compact(support)
        if support.get("status") != "sufficient" or any(
                len(common_ids[s]) == 0 for s in ("train", "val", "test")):
            if (static_meta.get("status") == "layout_not_applicable" or
                    static_meta.get("policy") == "layout_not_applicable"):
                st, rsn = "layout_not_applicable", (
                    static_meta.get("note") or "layout_not_applicable")
            else:
                reasons = Counter()
                for iid in _protocol_split_ids(protocol):
                    ok, rsn_i = ev.get(iid, (False, "missing"))
                    if not ok:
                        reasons[str(rsn_i)] += 1
                st = ("unavailable_all_protocol_instances"
                      if len(reasons) == 1 and
                      list(reasons.keys())[0].startswith(
                          "native_only_incomplete_validity")
                      else "insufficient_common_support")
                rsn = ";".join(f"{k}:{v}" for k, v in reasons.items())
            out = _placeholder_branch_result(
                protocol=protocol, protocol_rec=protocol_rec,
                branch_name=oid, input_key=oid, status=st, reason=rsn,
                common_support=support,
                metadata={"registry_entry": _registry_entry_compact(oid),
                          "native_adapted_status": static_meta.get("status"),
                          "native_adapted_reason": static_meta.get("reason")})
            out["object_id"] = oid
            out["registry_entry"] = _registry_entry_compact(oid)
            out["protocol_common_support"] = compact_sup
            out["adapted_key_spec"] = _json_safe(static_meta)
            out["native_dataset_object_summary"] = (
                native_summary.get("stage1_objects", {}).get(oid))
            result["objects"][oid] = out
            continue
        branch_spec = cache.branch_input_spec(oid)
        eval_spec = {"template": branch_spec["template"],
                     "kind": branch_spec["kind"]}
        res, einfo = evaluator.evaluate(
            protocol, pkey, oid, common_ids, eval_spec,
            target_kind=target_kind, labels_by_id=labels_by_id,
            class_names=class_names, aux_features_by_id=aux_features,
            aux_tag=aux_tag, branch_name=oid)
        out = dict(res)
        out.update({
            "object_id": oid,
            "branch_role": "stage1_object",
            "input_key": oid,
            "registry_entry": _registry_entry_compact(oid),
            "protocol_common_support": compact_sup,
            "adapted_key_spec": _json_safe(static_meta),
            "adapted_input_shape": spec.get("shape"),
            "shared_fit": einfo,
            "native_dataset_object_summary": (
                native_summary.get("stage1_objects", {}).get(oid)),
        })
        ckpt_dir = os.path.join(
            stage1_out_dir, dataset, f"fold_{int(fold)}", "checkpoints",
            _safe_name(pkey), _safe_name(oid))
        prov = _branch_provenance(
            dataset=dataset, fold=fold, binding=binding,
            protocol_rec=protocol_rec, branch_identity=oid,
            input_key=oid, common_support_compact=compact_sup,
            adapter_key_meta=static_meta, evaluator_info=einfo,
            stage_name="stage1",
            encoder_config=evaluator.encoder_config,
            readout_config=evaluator.readout_config,
            extra={
                "object_id": oid,
                "registry_entry": _registry_entry_compact(oid),
                "derived_equivalence": oid in STAGE1_DERIVED_IDS,
                "scope_excluded": oid in STAGE1_SCOPE_EXCLUDED_IDS,
            })
        out["checkpoint"] = save_branch_checkpoint(
            res, ckpt_dir, prov, stage_name="stage1")
        result["objects"][oid] = _strip_artifacts(out)
    result["completed"] = True
    result["elapsed_sec"] = float(time.time() - t0)
    result["smoke_object_subset"] = (object_ids is not None)
    result["coverage_summary"] = {
        "n_objects_registered": len(eval_object_ids),
        "status_counts": dict(Counter(
            str(v.get("status")) for v in result["objects"].values())),
        "evaluated_count": int(sum(
            1 for v in result["objects"].values() if v.get("evaluated"))),
        "checkpoint_saved_count": int(sum(
            1 for v in result["objects"].values()
            if (v.get("checkpoint") or {}).get("checkpoint_saved"))),
    }
    if result_path:
        _write_json(result_path, result)
    return result


def _branch_alias_summary(branch_res, alias_of):
    if branch_res is None:
        return None
    return {
        "alias_of": alias_of,
        "branch": branch_res.get("branch"),
        "input_key": branch_res.get("input_key"),
        "status": branch_res.get("status"),
        "evaluated": branch_res.get("evaluated"),
        "reason": branch_res.get("reason"),
        "n_train": branch_res.get("n_train"),
        "n_val": branch_res.get("n_val"),
        "n_test": branch_res.get("n_test"),
        "loss_R_Q": branch_res.get("loss_R_Q"),
        "U_Q": branch_res.get("U_Q"),
        "metrics": branch_res.get("metrics"),
        "coverage": branch_res.get("coverage"),
        "checkpoint": branch_res.get("checkpoint"),
        "shared_fit": branch_res.get("shared_fit"),
        "input_shape": (branch_res.get("template_info") or {}).get(
            "input_shape"),
        "template": (branch_res.get("template_info") or {}).get("template"),
    }


def _identity_action_controls_comparison(branches_out):
    out = {}
    for role, br in branches_out.items():
        aux = br.get("aux_action_controls")
        if not aux:
            continue
        def _ce(block):
            if not block:
                return None
            lin = block.get("linear") or {}
            met = lin.get("metrics_test_normalized") or {}
            return {"ce": met.get("ce"), "accuracy": met.get("accuracy"),
                    "macro_f1_present_classes": met.get(
                        "macro_f1_present_classes"),
                    "U_Q": lin.get("U_Q_action_or_model_loss_only")}
        out[role] = {
            "branch_only_linear_test": {
                "ce": (br.get("metrics") or {}).get("test", {}).get("ce"),
                "accuracy": (br.get("metrics") or {}).get(
                    "test", {}).get("accuracy"),
            },
            "action_only_linear_test": _ce(aux.get("action_only")),
            "joint_XY_linear_test": _ce(aux.get("joint_XY")),
            "action_only_mlp_test": (
                None if not aux.get("action_only") or
                not aux["action_only"].get("mlp")
                else (aux["action_only"]["mlp"].get(
                    "metrics_test_normalized"))),
            "joint_XY_mlp_test": (
                None if not aux.get("joint_XY") or
                not aux["joint_XY"].get("mlp")
                else (aux["joint_XY"]["mlp"].get(
                    "metrics_test_normalized"))),
            "aux_feature_dim": aux.get("aux_feature_dim"),
            "branch_embedding_dim": aux.get("branch_embedding_dim"),
            "joint_embedding_dim": aux.get("joint_embedding_dim"),
            "capacity_training_control": aux.get(
                "capacity_training_control"),
        }
    return out


def _assemble_pairing_result(*, pairing_id, protocol_rec, branches_out,
                             grouping="common_support"):
    primary = ["X", "theta", "R", "joint"]
    losses = {}
    for role, br in branches_out.items():
        losses[role] = br.get("loss_R_Q")
    def _delta(a, b):
        va, vb = losses.get(a), losses.get(b)
        if va is None or vb is None:
            return None
        return float(va - vb)
    R_X, R_th = losses.get("X"), losses.get("theta")
    R_R, R_j = losses.get("R"), losses.get("joint")
    delta_R_vs_X = _delta("X", "R")
    delta_theta_given_R = (None if R_R is None or R_j is None
                           else float(R_R - R_j))
    delta_R_given_theta = (None if R_th is None or R_j is None
                           else float(R_th - R_j))
    delta_best = (None if R_th is None or R_R is None or R_j is None
                  else float(min(R_th, R_R) - R_j))
    deltas = {
        "Delta_Q_R_vs_X": delta_R_vs_X,
        "Delta_Q(R;X)": delta_R_vs_X,
        "Delta_Q_theta_given_R": delta_theta_given_R,
        "Delta_Q(theta|R)": delta_theta_given_R,
        "Delta_Q_R_given_theta": delta_R_given_theta,
        "Delta_Q(R|theta)": delta_R_given_theta,
        "Delta_Q_best": delta_best,
        "Delta_Q_best_formula": "min{R_Q(theta),R_Q(R)}-R_Q(theta,R)",
        "joint_increment_over_best_single": delta_best,
        "joint_increment_over_X": _delta("X", "joint"),
    }
    factor_subterms = {}
    for role in ("theta_mean", "theta_std"):
        if role in branches_out:
            factor_subterms[role] = _branch_alias_summary(
                branches_out[role], role)
    if "theta_joint" in branches_out:
        factor_subterms["theta_joint"] = _branch_alias_summary(
            branches_out["theta_joint"], "theta_joint")
    elif pairing_id in SUPTERM_PAIRINGS and "theta" in branches_out:
        factor_subterms["theta_joint"] = _branch_alias_summary(
            branches_out["theta"], "theta")
    evaluated = all(
        branches_out.get(r, {}).get("evaluated") for r in primary)
    return {
        "pairing_id": pairing_id,
        "pairing_spec": _json_safe(S2.PAIRING_SPECS[pairing_id]),
        "protocol": protocol_rec["protocol"].get("protocol"),
        "protocol_key": protocol_rec["protocol_key"],
        "protocol_type": protocol_rec["protocol_type"],
        "action": protocol_rec["action"],
        "target": protocol_rec["protocol"].get("target"),
        "target_kind": protocol_rec.get("target_kind", "classification"),
        "status": ("evaluated" if evaluated else
                   "partially_evaluated_or_insufficient"),
        "evaluated": bool(evaluated),
        "branches": branches_out,
        "losses_R_Q": losses,
        "deltas": deltas,
        "U_Q": {b: br.get("U_Q") for b, br in branches_out.items()},
        "factor_subterms": factor_subterms,
        "coverage": {b: br.get("coverage")
                     for b, br in branches_out.items()},
        "exclusion_reasons": {b: br.get("exclusion_reasons")
                              for b, br in branches_out.items()},
        "labels_isolated_from_encoders": all(
            branches_out[b].get("labels_used_for_encoder_fit") is False
            for b in branches_out),
        "identity_action_controls_comparison": (
            _identity_action_controls_comparison(branches_out)
            if protocol_rec["protocol_type"].startswith("identity")
            else None),
        "branch_capacity": {
            b: {
                "input_key": br.get("input_key"),
                "input_shape": (br.get("template_info") or {}).get(
                    "input_shape"),
                "template": (br.get("template_info") or {}).get("template"),
                "latent_dim": (br.get("encoder") or {}).get("latent_dim"),
                "n_parameters": (br.get("encoder") or {}).get(
                    "n_parameters"),
                "learned_compression": (br.get("encoder") or {}).get(
                    "learned_compression"),
                "identity_retain": (br.get("encoder") or {}).get(
                    "identity_retain"),
                "best_epoch": (br.get("encoder") or {}).get("best_epoch"),
                "readout_embedding_dim": (br.get("readout") or {}).get(
                    "linear", {}).get("summary", {}).get(
                    "embedding_dim"),
                "shared_fit": br.get("shared_fit"),
            } for b, br in branches_out.items()},
        "grouping": grouping,
    }


def run_stage2_protocol(protocol_rec, cache, evaluator, *,
                        stage2_out_dir, dataset, fold, binding,
                        fingerprint, result_path=None, pairing_ids=None):
    """Run all 12 Stage-2 pairings on one protocol with shared common support."""
    protocol = protocol_rec["protocol"]
    pkey = protocol_rec["protocol_key"]
    eval_pairing_ids = (list(pairing_ids) if pairing_ids is not None
                        else list(PAIRING_IDS))
    t0 = time.time()
    native_summary = cache.load_native_summary()
    result = {
        "schema": FORMAL_SCHEMA,
        "stage": "stage2",
        "dataset": dataset,
        "fold": int(fold),
        "protocol_key": pkey,
        "protocol_type": protocol_rec["protocol_type"],
        "action": protocol_rec["action"],
        "protocol_summary": protocol_rec["summary"],
        "pairing_ids": eval_pairing_ids,
        "registry_validation": S2.validate_stage2_registry(),
        "fingerprint": fingerprint,
        "runner_code_fingerprint": _runner_code_fingerprint(),
        "representation_version": ENC.representation_version_of(
            evaluator.encoder_config),
        "analysis_view": evaluator.encoder_config.get(
            "analysis_view", "legacy_global_latent_vector"),
        "pairings": OrderedDict(),
        "completed": False,
    }
    if protocol.get("status") != "sufficient":
        reason = ";".join(protocol.get("insufficient_reasons") or
                          ["protocol_insufficient"])
        result["status"] = "skipped_protocol_insufficient_data"
        result["reason"] = reason
        for pid in eval_pairing_ids:
            result["pairings"][pid] = {
                "pairing_id": pid,
                "pairing_spec": _json_safe(S2.PAIRING_SPECS[pid]),
                "protocol_key": pkey,
                "protocol_type": protocol_rec["protocol_type"],
                "action": protocol_rec["action"],
                "status": "skipped_protocol_insufficient",
                "evaluated": False,
                "reason": reason,
                "branches": {},
                "losses_R_Q": {},
                "deltas": {},
                "U_Q": {},
                "factor_subterms": {},
                "checkpoint_all_saved": False,
            }
        result["completed"] = True
        result["elapsed_sec"] = float(time.time() - t0)
        result["smoke_pairing_subset"] = (pairing_ids is not None)
        if result_path:
            _write_json(result_path, result)
        return result
    labels_by_id = protocol.get("label_by_instance_id", {})
    class_names = protocol.get("classes")
    aux_features = protocol_rec.get("aux_features_by_id")
    aux_tag = protocol_rec.get("aux_tag")
    target_kind = protocol_rec.get("target_kind", "classification")
    protocol_ids_all = _protocol_split_ids(protocol)
    is_new_version = ENC.is_per_timestep_128_v1(evaluator.encoder_config)
    for pid in eval_pairing_ids:
        t_pair = time.time()
        bm = cache.branch_map[pid]
        roles_map = bm["roles"]
        support_roles = OrderedDict()
        for role in ("X", "theta", "R", "joint"):
            support_roles[role] = roles_map[role]["input_key"]
        sub_roles = bm.get("subterm_roles") or {}
        for role in ("theta_mean", "theta_std"):
            if pid in SUPTERM_PAIRINGS and role in sub_roles:
                support_roles[role] = sub_roles[role]
        evaluability = {}
        for role, ikey in support_roles.items():
            evaluability[role] = _evaluability_for_protocol(
                cache, ikey, protocol)
        if is_new_version:
            # Joint main reference is concat(Z_theta, Z_R): availability is
            # governed by theta and R branches, not by a joint input tensor.
            evaluability["joint"] = evaluability["R"]
        support = EV.build_common_support(
            protocol, evaluability, branches=list(support_roles.keys()))
        common_ids = {side: [str(x) for x in
                             support["common_instance_ids"].get(side, [])]
                      for side in ("train", "val", "test")}
        compact_sup = _common_support_compact(support)
        native_rec_protocol = cache.native_recovery_for_protocol(
            pid, protocol_ids_all)
        common_flat = []
        for side in ("train", "val", "test"):
            for x in common_ids[side]:
                if x not in common_flat:
                    common_flat.append(x)
        native_rec_common = (cache.native_recovery_for_protocol(
            pid, common_flat) if common_flat else None)
        native_ds = (native_summary.get("stage2_pairings") or {}).get(pid)
        if native_ds:
            native_ds = {
                k: native_ds.get(k) for k in (
                    "n_instances", "status_counts", "executed_counts",
                    "reason_counts", "recovery_status_counts",
                    "recovery_passed_counts", "recovery_reason_counts",
                    "recovery_max_abs_error_max",
                    "recovery_max_rel_error_max",
                    "recovery_n_checked_sum", "epsilon_values",
                    "state_sums", "state_any_true_counts",
                    "support_coverage_fraction_of_mother_valid",
                    "support_common_uniform_time_support_counts",
                    "support_pairing_skipped_counts",
                    "support_cop_support_only_counts",
                    "failed_recovery_instances")}
        base_pair_meta = {
            "native_recovery_protocol_support": native_rec_protocol,
            "native_recovery_common_support": native_rec_common,
            "native_recovery_dataset_summary": native_ds,
            "protocol_common_support": compact_sup,
            "pairing_branch_map": _json_safe({
                "roles": roles_map,
                "subterm_roles": sub_roles,
                "mother_object_id": bm.get("mother_object_id"),
                "factor_object_ids": bm.get("factor_object_ids"),
                "remainder_structure": bm.get("remainder_structure"),
            }),
        }
        if support.get("status") != "sufficient" or any(
                len(common_ids[s]) == 0 for s in ("train", "val", "test")):
            placeholder_branches = {}
            for role, ikey in support_roles.items():
                reasons = Counter()
                for iid in protocol_ids_all:
                    ok, rsn = evaluability[role].get(
                        iid, (False, "missing"))
                    if not ok:
                        reasons[str(rsn)] += 1
                st = "insufficient_common_support"
                rsn = ";".join(f"{k}:{v}" for k, v in reasons.items())
                if any("pairing_status:pairing_unavailable" in k
                       for k in reasons) and role in ("R", "joint", "X"):
                    st = "pairing_unavailable"
                placeholder_branches[role] = _placeholder_branch_result(
                    protocol=protocol, protocol_rec=protocol_rec,
                    branch_name=role, input_key=ikey, status=st, reason=rsn,
                    common_support=support,
                    metadata={"pairing_id": pid})
                placeholder_branches[role].update({
                    "branch_role": role,
                    "pairing_id": pid,
                    "shared_fit": None,
                })
            if pid in SUPTERM_PAIRINGS:
                for role in ("theta_mean", "theta_std"):
                    if role not in placeholder_branches and \
                            role in sub_roles:
                        placeholder_branches[role] = \
                            _placeholder_branch_result(
                                protocol=protocol, protocol_rec=protocol_rec,
                                branch_name=role,
                                input_key=sub_roles[role],
                                status="insufficient_common_support",
                                reason="common_support_excluded",
                                common_support=support,
                                metadata={"pairing_id": pid})
            assembled = _assemble_pairing_result(
                pairing_id=pid, protocol_rec=protocol_rec,
                branches_out=placeholder_branches,
                grouping="common_support_insufficient")
            # mark explicit unavailable status/reason and keep primary info
            assembled.update(base_pair_meta)
            assembled["status"] = (
                "pairing_unavailable"
                if any("pairing_status:pairing_unavailable" in str(
                    (br.get("reason") or "")) for br in
                    placeholder_branches.values())
                else "insufficient_common_support")
            assembled["evaluated"] = False
            assembled["reason"] = ";".join(
                f"{role}:{br.get('reason')}" for role, br in
                placeholder_branches.items() if br.get("reason"))
            assembled["elapsed_sec"] = float(time.time() - t_pair)
            result["pairings"][pid] = _strip_artifacts(assembled)
            continue
        # evaluate all branches on the identical common support
        branches_out = OrderedDict()
        res_by_role = {}
        for role, ikey in support_roles.items():
            if is_new_version and role == "joint":
                # joint main reference is built from frozen theta/R features
                # (concat(Z_theta,Z_R)); no joint autoencoder.
                continue
            spec = cache.branch_input_spec(ikey)
            eval_spec = {"template": spec["template"], "kind": spec["kind"]}
            static_meta = cache.key_static_meta(ikey)
            res, einfo = evaluator.evaluate(
                protocol, pkey, ikey, common_ids, eval_spec,
                target_kind=target_kind, labels_by_id=labels_by_id,
                class_names=class_names,
                aux_features_by_id=aux_features, aux_tag=aux_tag,
                branch_name=role)
            res_by_role[role] = res
            out = dict(res)
            out.update({
                "pairing_id": pid,
                "branch_role": role,
                "input_key": ikey,
                "adapted_key_spec": _json_safe(static_meta),
                "protocol_common_support": compact_sup,
                "shared_fit": einfo,
            })
            ckpt_dir = os.path.join(
                stage2_out_dir, dataset, f"fold_{int(fold)}", "checkpoints",
                _safe_name(pkey), pid, _safe_name(role))
            prov = _branch_provenance(
                dataset=dataset, fold=fold, binding=binding,
                protocol_rec=protocol_rec,
                branch_identity=f"{pid}:{role}", input_key=ikey,
                common_support_compact=compact_sup,
                adapter_key_meta=static_meta, evaluator_info=einfo,
                stage_name="stage2",
                encoder_config=evaluator.encoder_config,
                readout_config=evaluator.readout_config,
                extra={
                    "pairing_id": pid,
                    "branch_role": role,
                    "pairing_role_input_key": ikey,
                    "pairing_factor_object_ids": bm.get(
                        "factor_object_ids"),
                    "pairing_mother_object_id": bm.get(
                        "mother_object_id"),
                    "pairing_remainder_structure": bm.get(
                        "remainder_structure"),
                })
            out["checkpoint"] = save_branch_checkpoint(
                res, ckpt_dir, prov, stage_name="stage2")
            branches_out[role] = _strip_artifacts(out)
        if is_new_version:
            jres = EV.evaluate_joint_concat_branch(
                protocol, res_by_role.get("theta"), res_by_role.get("R"),
                common_ids_by_side=common_ids, target_kind=target_kind,
                labels_by_id=labels_by_id, class_names=class_names,
                readout_config=evaluator.readout_config,
                device=evaluator.device, seed=evaluator.seed,
                branch_name="joint",
                aux_features_by_id=aux_features,
                require_version=ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1,
                return_objects=True)
            ikey = "concat(Z_theta,Z_R)"
            jmeta = {
                "template": "ConcatFeaturesReference",
                "joint_reference": "concat(Z_theta,Z_R)",
                "joint_encoder_trained": False,
                "source_input_keys": {
                    "theta": support_roles.get("theta"),
                    "R": support_roles.get("R")},
            }
            out = dict(jres)
            out.update({
                "pairing_id": pid,
                "branch_role": "joint",
                "input_key": ikey,
                "adapted_key_spec": _json_safe(jmeta),
                "protocol_common_support": compact_sup,
                "shared_fit": {
                    "joint_reference": "concat(Z_theta,Z_R)",
                    "reused": False,
                    "joint_encoder_trained": False,
                },
            })
            ckpt_dir = os.path.join(
                stage2_out_dir, dataset, f"fold_{int(fold)}", "checkpoints",
                _safe_name(pkey), pid, _safe_name("joint"))
            prov = _branch_provenance(
                dataset=dataset, fold=fold, binding=binding,
                protocol_rec=protocol_rec,
                branch_identity=f"{pid}:joint", input_key=ikey,
                common_support_compact=compact_sup,
                adapter_key_meta=jmeta, evaluator_info=out["shared_fit"],
                stage_name="stage2",
                encoder_config=evaluator.encoder_config,
                readout_config=evaluator.readout_config,
                extra={
                    "pairing_id": pid,
                    "branch_role": "joint",
                    "joint_reference": "concat(Z_theta,Z_R)",
                    "joint_encoder_trained": False,
                    "pairing_role_input_key": ikey,
                    "pairing_factor_object_ids": bm.get(
                        "factor_object_ids"),
                    "pairing_mother_object_id": bm.get(
                        "mother_object_id"),
                    "pairing_remainder_structure": bm.get(
                        "remainder_structure"),
                })
            out["checkpoint"] = save_branch_checkpoint(
                jres, ckpt_dir, prov, stage_name="stage2")
            branches_out["joint"] = _strip_artifacts(out)
        assembled = _assemble_pairing_result(
            pairing_id=pid, protocol_rec=protocol_rec,
            branches_out=branches_out, grouping="common_support")
        assembled.update(base_pair_meta)
        assembled["elapsed_sec"] = float(time.time() - t_pair)
        assembled["checkpoint_all_saved"] = bool(all(
            (br.get("checkpoint") or {}).get("checkpoint_saved")
            for br in branches_out.values() if br.get("evaluated")))
        result["pairings"][pid] = assembled
    result["completed"] = True
    result["elapsed_sec"] = float(time.time() - t0)
    result["smoke_pairing_subset"] = (pairing_ids is not None)
    result["coverage_summary"] = {
        "n_pairings": len(eval_pairing_ids),
        "status_counts": dict(Counter(
            str(v.get("status")) for v in result["pairings"].values())),
        "evaluated_pairings": int(sum(
            1 for v in result["pairings"].values() if v.get("evaluated"))),
        "checkpoint_saved_count": int(sum(
            1 for p in result["pairings"].values()
            for br in (p.get("branches") or {}).values()
            if (br.get("checkpoint") or {}).get("checkpoint_saved"))),
    }
    if result_path:
        _write_json(result_path, result)
    return result


def _run_stage1_protocol_subset(protocol_rec, cache, evaluator, **kwargs):
    return run_stage1_protocol(protocol_rec, cache, evaluator,
                               object_ids=kwargs.pop("object_ids"),
                               **kwargs)


def _run_stage2_protocol_subset(protocol_rec, cache, evaluator, **kwargs):
    return run_stage2_protocol(protocol_rec, cache, evaluator,
                               pairing_ids=kwargs.pop("pairing_ids"),
                               **kwargs)


# ---------------------------------------------------------------------------
# Fold-level formal runner
# ---------------------------------------------------------------------------
def protocol_fingerprint(dataset, fold, protocol_rec, binding, cache):
    protocol = protocol_rec["protocol"]
    payload = {
        "schema": FORMAL_SCHEMA,
        "dataset": dataset,
        "fold": int(fold),
        "protocol_key": protocol_rec["protocol_key"],
        "protocol_type": protocol_rec["protocol_type"],
        "action": protocol_rec["action"],
        "protocol": protocol.get("protocol"),
        "protocol_status": protocol.get("status"),
        "target": protocol.get("target"),
        "split_ids_hash": {
            side: _sha256_json([str(x) for x in
                                protocol.get("splits", {}).get(side, {}).get(
                                    "instance_ids", [])])
            for side in ("train", "val", "test")},
        "split_hash": binding.get("split_hash"),
        "task_version": binding.get("task_version"),
        "task_card_sha256": binding.get("task_card_sha256"),
        "cache_manifest_sha256": binding.get("cache_manifest_sha256"),
        "target_T": TARGET_T,
        "encoder_config_hash": encoder_config_hash(),
        "readout_config_hash": readout_config_hash(),
        "seed": FORMAL_SEED,
        "runner_code_fingerprint": _runner_code_fingerprint(),
        "cache_keys_sha256": _sha256_json(sorted(cache.keys.keys())),
        "cache_branch_map_sha256": _sha256_json(cache.branch_map),
        "conventions": cache.meta.get("conventions"),
    }
    return _sha256_json(payload)


def _protocol_result_brief(stage, protocol_rec, result):
    if stage == "stage1":
        objects = result.get("objects") or {}
        return {
            "protocol_key": protocol_rec["protocol_key"],
            "protocol_type": protocol_rec["protocol_type"],
            "action": protocol_rec["action"],
            "status": result.get("status"),
            "evaluated": bool(result.get("completed")),
            "objects_evaluated": int(sum(
                1 for v in objects.values() if v.get("evaluated"))),
            "objects_status_counts": dict(Counter(
                str(v.get("status")) for v in objects.values())),
            "checkpoints_saved": int(sum(
                1 for v in objects.values()
                if (v.get("checkpoint") or {}).get("checkpoint_saved"))),
            "elapsed_sec": result.get("elapsed_sec"),
        }
    pairings = result.get("pairings") or {}
    branch_status = Counter()
    branch_eval = 0
    branch_ckpt = 0
    for p in pairings.values():
        for br in (p.get("branches") or {}).values():
            branch_status[str(br.get("status"))] += 1
            if br.get("evaluated"):
                branch_eval += 1
            if (br.get("checkpoint") or {}).get("checkpoint_saved"):
                branch_ckpt += 1
    return {
        "protocol_key": protocol_rec["protocol_key"],
        "protocol_type": protocol_rec["protocol_type"],
        "action": protocol_rec["action"],
        "status": result.get("status"),
        "evaluated": bool(result.get("completed")),
        "pairings_evaluated": int(sum(
            1 for v in pairings.values() if v.get("evaluated"))),
        "pairing_status_counts": dict(Counter(
            str(v.get("status")) for v in pairings.values())),
        "branch_evaluated": branch_eval,
        "branch_status_counts": dict(branch_status),
        "checkpoints_saved": branch_ckpt,
        "elapsed_sec": result.get("elapsed_sec"),
    }


def run_fold_formal(dataset, fold, *, device="cpu", project_root,
                    cache_root, stage1_out_dir, stage2_out_dir,
                    split_dir=None, resume=True, verbose=False,
                    encoder_config=None, readout_config=None,
                    max_objects=None, max_protocols=None,
                    max_pairings=None):
    """Run Stage-1 and Stage-2 formal experiments for one outer fold.

    ``max_objects``/``max_protocols``/``max_pairings`` are smoke/testing
    controls only; formal runs leave them None.
    """
    t0 = time.time()
    project_root = os.path.abspath(project_root)
    cache_root = os.path.abspath(cache_root)
    stage1_out_dir = os.path.abspath(stage1_out_dir)
    stage2_out_dir = os.path.abspath(stage2_out_dir)
    binding = _split_binding_info(dataset, project_root, split_dir=split_dir)
    cache_dir = os.path.join(cache_root, dataset)
    cache = AdaptedCache(cache_dir)
    if cache.meta.get("task_version") != binding.get("task_version") or \
            cache.meta.get("task_card_sha256") != binding.get(
                "task_card_sha256") or \
            cache.meta.get("cache_manifest_sha256") != binding.get(
                "cache_manifest_sha256") or \
            cache.meta.get("split_hash") != binding.get("split_hash"):
        raise ValueError(
            f"{dataset}: adapted cache binding mismatch against frozen "
            f"split/cache protocol")
    spec_ids = [str(r["instance_id"])
                for r in binding["split_spec"].get("instances", [])]
    if cache.instance_ids != spec_ids:
        raise ValueError(
            f"{dataset}: adapted cache instance order != frozen split spec "
            f"instances")
    enc_cfg = dict(encoder_config or FORMAL_ENCODER_CONFIG)
    ro_cfg = dict(readout_config or FORMAL_READOUT_CONFIG)
    evaluator = SharedBranchEvaluator(
        device=device, seed=FORMAL_SEED, encoder_config=enc_cfg,
        readout_config=ro_cfg, item_loader=cache.get_items,
        verbose=verbose)
    protocols = build_formal_protocols_for_fold(binding, fold, dataset)
    if max_protocols is not None:
        protocols = protocols[:int(max_protocols)]
    fold_s1_dir = os.path.join(stage1_out_dir, dataset,
                               f"fold_{int(fold)}")
    fold_s2_dir = os.path.join(stage2_out_dir, dataset,
                               f"fold_{int(fold)}")
    s1_prot_dir = os.path.join(fold_s1_dir, "protocols")
    s2_prot_dir = os.path.join(fold_s2_dir, "protocols")
    os.makedirs(s1_prot_dir, exist_ok=True)
    os.makedirs(s2_prot_dir, exist_ok=True)
    s1_briefs = OrderedDict()
    s2_briefs = OrderedDict()
    for prec in protocols:
        pkey = prec["protocol_key"]
        fp = protocol_fingerprint(dataset, fold, prec, binding, cache)
        s1_path = os.path.join(s1_prot_dir, f"{_safe_name(pkey)}.json")
        s2_path = os.path.join(s2_prot_dir, f"{_safe_name(pkey)}.json")
        s1_res = None
        s2_res = None
        if resume and os.path.exists(s1_path):
            try:
                loaded = _read_json(s1_path)
                if loaded.get("completed") and loaded.get("fingerprint") == fp:
                    s1_res = loaded
            except Exception:
                s1_res = None
        if resume and os.path.exists(s2_path):
            try:
                loaded = _read_json(s2_path)
                if loaded.get("completed") and loaded.get("fingerprint") == fp:
                    s2_res = loaded
            except Exception:
                s2_res = None
        if s1_res is None:
            if max_objects is not None:
                # smoke mode: temporarily restrict evaluated object list
                res = _run_stage1_protocol_subset(
                    prec, cache, evaluator, stage1_out_dir=stage1_out_dir,
                    dataset=dataset, fold=fold, binding=binding,
                    fingerprint=fp, result_path=s1_path,
                    object_ids=STAGE1_EVAL_OBJECT_IDS[:int(max_objects)])
            else:
                res = run_stage1_protocol(
                    prec, cache, evaluator, stage1_out_dir=stage1_out_dir,
                    dataset=dataset, fold=fold, binding=binding,
                    fingerprint=fp, result_path=s1_path)
            s1_res = res
        if s2_res is None:
            if max_pairings is not None:
                res = _run_stage2_protocol_subset(
                    prec, cache, evaluator, stage2_out_dir=stage2_out_dir,
                    dataset=dataset, fold=fold, binding=binding,
                    fingerprint=fp, result_path=s2_path,
                    pairing_ids=PAIRING_IDS[:int(max_pairings)])
            else:
                res = run_stage2_protocol(
                    prec, cache, evaluator, stage2_out_dir=stage2_out_dir,
                    dataset=dataset, fold=fold, binding=binding,
                    fingerprint=fp, result_path=s2_path)
            s2_res = res
        s1_briefs[pkey] = _protocol_result_brief("stage1", prec, s1_res)
        s2_briefs[pkey] = _protocol_result_brief("stage2", prec, s2_res)
        s1_briefs[pkey]["result_file"] = s1_path
        s2_briefs[pkey]["result_file"] = s2_path
        if verbose or True:
            print(json.dumps({
                "fold_protocol_done": dataset, "fold": int(fold),
                "protocol_key": pkey,
                "stage1_objects_eval": s1_briefs[pkey].get(
                    "objects_evaluated"),
                "stage2_pairings_eval": s2_briefs[pkey].get(
                    "pairings_evaluated"),
                "evaluator_fits": evaluator.n_fits,
                "evaluator_reuses": evaluator.n_reuses,
                "elapsed_sec": round(time.time() - t0, 2),
            }, ensure_ascii=False), flush=True)
    common_prov = {
        "schema": FORMAL_SCHEMA,
        "dataset": dataset,
        "fold": int(fold),
        "fold_hash": next((f.get("fold_hash") for f in binding[
            "split_spec"].get("folds", []) if int(f.get("fold", -1)) ==
            int(fold)), None),
        "held_out_identity": next((f.get("held_out_identity") for f in
                                   binding["split_spec"].get("folds", [])
                                   if int(f.get("fold", -1)) == int(fold)),
                                  None),
        "task_id": binding.get("task_id"),
        "task_version": binding.get("task_version"),
        "split_hash": binding.get("split_hash"),
        "frozen_split_file": binding.get("split_file"),
        "task_card_sha256": binding.get("task_card_sha256"),
        "cache_manifest_sha256": binding.get("cache_manifest_sha256"),
        "adapted_cache_dir": cache_dir,
        "adapted_cache_meta_path": os.path.join(cache_dir, "cache_meta.json"),
        "native_summary_path": os.path.join(cache_dir, "native_summary.json"),
        "native_summary_sha256": _sha256_file(os.path.join(
            cache_dir, "native_summary.json")) if os.path.exists(
            os.path.join(cache_dir, "native_summary.json")) else None,
        "target_T_fixed": TARGET_T,
        "seed": FORMAL_SEED,
        "representation_version": ENC.representation_version_of(enc_cfg),
        "analysis_view": enc_cfg.get("analysis_view",
                                     "legacy_global_latent_vector"),
        "encoder_config": enc_cfg,
        "encoder_config_hash": _config_hash(enc_cfg),
        "config_hash": _config_hash(enc_cfg),
        "readout_config": ro_cfg,
        "readout_config_hash": _config_hash(ro_cfg),
        "runner_code_fingerprint": _runner_code_fingerprint(),
        "outer_test_used_for_model_selection": False,
        "source_val_selection_only": True,
        "labels_isolated_from_encoders": True,
        "identity_default_allocation_convention": (
            "1 val / 1 test recording, remainder train; structural minimum "
            "one independent recording per side; implementation convention, "
            "not a protocol rule"),
        "adaptation_conventions": cache.meta.get("conventions"),
        "evaluator_stats_this_process": {
            "n_fits": evaluator.n_fits,
            "n_reuses": evaluator.n_reuses,
            "fit_log": evaluator.fit_log if verbose else None,
        },
    }
    s1_fold = dict(common_prov)
    s1_fold.update({
        "stage": "stage1",
        "n_protocols": len(s1_briefs),
        "protocol_results": s1_briefs,
        "completed": True,
        "elapsed_sec": float(time.time() - t0),
        "max_objects_smoke_limit": max_objects,
        "max_protocols_smoke_limit": max_protocols,
    })
    s2_fold = dict(common_prov)
    s2_fold.update({
        "stage": "stage2",
        "n_protocols": len(s2_briefs),
        "protocol_results": s2_briefs,
        "completed": True,
        "elapsed_sec": float(time.time() - t0),
        "max_pairings_smoke_limit": max_pairings,
        "max_protocols_smoke_limit": max_protocols,
    })
    _write_json(os.path.join(fold_s1_dir, "results.json"), s1_fold)
    _write_json(os.path.join(fold_s2_dir, "results.json"), s2_fold)
    _write_json(os.path.join(fold_s1_dir, "run_meta.json"), common_prov)
    _write_json(os.path.join(fold_s2_dir, "run_meta.json"), common_prov)
    return {"stage1": s1_fold, "stage2": s2_fold}


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------
import csv as _csv


def _write_csv_rows(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows and not fieldnames:
        return
    fields = list(fieldnames or [])
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row_out = {}
            for k in fields:
                v = r.get(k)
                if isinstance(v, (dict, list, tuple)):
                    v = json.dumps(_json_safe(v), ensure_ascii=False,
                                   separators=(",", ":"))
                elif isinstance(v, (np.floating, np.integer, np.bool_)):
                    v = _json_safe(v)
                row_out[k] = v
            w.writerow(row_out)


def _mean_std_summary(values):
    arr = np.asarray([float(v) for v in values
                      if v is not None and np.isfinite(float(v))],
                     dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _recon_flat(recon):
    out = {}
    for side in ("train", "val", "test"):
        m = (recon or {}).get(side) or {}
        for k in ("mse", "mae", "rmse", "relative_l2_error",
                  "bce_with_logits", "binary_mismatch_fraction",
                  "valid_fraction", "n_valid_elements", "n_total_elements"):
            out[f"recon_{side}_{k}"] = m.get(k)
    return out


def _protocol_classification_metrics(branch):
    met = (branch.get("metrics") or {})
    test = met.get("test") or {}
    row = {
        "loss_R_Q": branch.get("loss_R_Q"),
        "test_ce": test.get("ce"),
        "test_accuracy": test.get("accuracy"),
        "test_macro_f1_present_classes": test.get(
            "macro_f1_present_classes"),
        "test_class_coverage_fraction": test.get(
            "class_coverage_fraction"),
        "test_no_input_prior_ce": test.get("no_input_prior_ce"),
        "test_no_input_prior_accuracy":
            test.get("no_input_prior_accuracy"),
        "test_no_input_prior_macro_f1_present_classes":
            test.get("no_input_prior_macro_f1_present_classes"),
        "U_Q": branch.get("U_Q"),
        "mlp_test_ce": met.get("mlp_test_ce"),
        "mlp_test_accuracy": met.get("mlp_test_accuracy"),
    }
    val = met.get("val") or {}
    row.update({
        "val_ce": val.get("ce"),
        "val_accuracy": val.get("accuracy"),
        "val_macro_f1_present_classes": val.get(
            "macro_f1_present_classes"),
    })
    return row


def _aux_controls_flat(aux):
    if not aux:
        return {
            "aux_action_only_linear_ce": None,
            "aux_action_only_linear_accuracy": None,
            "aux_action_only_linear_macro_f1": None,
            "aux_joint_XY_linear_ce": None,
            "aux_joint_XY_linear_accuracy": None,
            "aux_joint_XY_linear_macro_f1": None,
            "aux_action_only_mlp_ce": None,
            "aux_action_only_mlp_accuracy": None,
            "aux_joint_XY_mlp_ce": None,
            "aux_joint_XY_mlp_accuracy": None,
            "aux_joint_minus_action_only_ce": None,
            "aux_feature_dim": None,
            "branch_embedding_dim": None,
            "joint_embedding_dim": None,
        }
    def _lin(name):
        return (((aux.get(name) or {}).get("linear") or {}).get(
            "metrics_test_normalized") or {})
    def _mlp(name):
        return (((aux.get(name) or {}).get("mlp") or {}).get(
            "metrics_test_normalized") or {})
    ao, jx = _lin("action_only"), _lin("joint_XY")
    aom, jxm = _mlp("action_only"), _mlp("joint_XY")
    ao_ce, jx_ce = ao.get("ce"), jx.get("ce")
    return {
        "aux_action_only_linear_ce": ao_ce,
        "aux_action_only_linear_accuracy": ao.get("accuracy"),
        "aux_action_only_linear_macro_f1": ao.get(
            "macro_f1_present_classes"),
        "aux_joint_XY_linear_ce": jx_ce,
        "aux_joint_XY_linear_accuracy": jx.get("accuracy"),
        "aux_joint_XY_linear_macro_f1": jx.get(
            "macro_f1_present_classes"),
        "aux_action_only_mlp_ce": aom.get("ce"),
        "aux_action_only_mlp_accuracy": aom.get("accuracy"),
        "aux_joint_XY_mlp_ce": jxm.get("ce"),
        "aux_joint_XY_mlp_accuracy": jxm.get("accuracy"),
        "aux_joint_minus_action_only_ce": (
            None if ao_ce is None or jx_ce is None
            else float(jx_ce - ao_ce)),
        "aux_feature_dim": aux.get("aux_feature_dim"),
        "branch_embedding_dim": aux.get("branch_embedding_dim"),
        "joint_embedding_dim": aux.get("joint_embedding_dim"),
    }


def _expected_folds_from_split_dir(datasets, split_dir=None):
    split_dir = split_dir or os.path.join(
        SD.DEFAULT_PROJECT_ROOT, "experiments", "full_sequence_har", "splits")
    idx = _read_json(os.path.join(split_dir, "split_index.json"))
    out = {}
    for ds in datasets:
        out[ds] = int(idx["datasets"][ds]["n_folds"])
    return out, idx


def _row_common_fields(dataset, fold, pkey, ptype, action, obj_id):
    return {
        "dataset": dataset, "fold": int(fold), "protocol_key": pkey,
        "protocol_type": ptype, "action": ("" if action is None
                                           else str(action)),
        "object_id": obj_id,
    }


def _stage1_result_files(out_root, datasets):
    files = []
    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        if not os.path.isdir(ds_dir):
            continue
        for name in sorted(os.listdir(ds_dir)):
            if not name.startswith("fold_"):
                continue
            p = os.path.join(ds_dir, name, "results.json")
            if os.path.exists(p):
                files.append((ds, int(name.split("_")[-1]), p))
    return files


def aggregate_stage1_formal(out_root, datasets, cache_root=None,
                            split_dir=None):
    out_root = os.path.abspath(out_root)
    agg_dir = os.path.join(out_root, "aggregate")
    os.makedirs(agg_dir, exist_ok=True)
    expected_folds, split_index = _expected_folds_from_split_dir(
        datasets, split_dir)
    coverage_rows = []
    metric_rows = []
    accum = {}
    accum_rank = {}
    protocol_files_loaded = 0
    fold_completed = {ds: [] for ds in datasets}
    fold_missing = {ds: [] for ds in datasets}
    protocol_counts = Counter()
    summary_metrics = [
        "recon_train_mse", "recon_val_mse", "recon_test_mse",
        "recon_train_relative_l2_error", "recon_val_relative_l2_error",
        "recon_test_relative_l2_error", "recon_test_bce_with_logits",
        "test_ce", "test_accuracy", "test_macro_f1_present_classes",
        "test_class_coverage_fraction", "test_no_input_prior_ce",
        "test_no_input_prior_accuracy", "U_Q",
        "mlp_test_ce", "mlp_test_accuracy",
        "aux_action_only_linear_ce", "aux_action_only_linear_accuracy",
        "aux_joint_XY_linear_ce", "aux_joint_XY_linear_accuracy",
        "aux_joint_minus_action_only_ce",
        "aux_action_only_mlp_ce", "aux_joint_XY_mlp_ce",
    ]
    for ds, fold, path in _stage1_result_files(out_root, datasets):
        try:
            fold_res = _read_json(path)
        except Exception:
            continue
        if not fold_res.get("completed"):
            continue
        fold_completed[ds].append(fold)
        for pkey, brief in (fold_res.get("protocol_results") or {}).items():
            pf = brief.get("result_file")
            if not pf or not os.path.exists(pf):
                continue
            try:
                pres = _read_json(pf)
            except Exception:
                continue
            protocol_files_loaded += 1
            psum = pres.get("protocol_summary") or {}
            ptype = pres.get("protocol_type")
            action = pres.get("action")
            protocol_counts[(ds, ptype, action or "")] += 1
            for oid, obj in (pres.get("objects") or {}).items():
                reg = obj.get("registry_entry") or {}
                ckpt = obj.get("checkpoint") or {}
                shared = obj.get("shared_fit") or {}
                sup = obj.get("protocol_common_support") or {}
                cov = obj.get("coverage") or {}
                base = {
                    "dataset": ds, "fold": int(fold),
                    "protocol_key": pkey, "protocol_type": ptype,
                    "action": ("" if action is None else str(action)),
                    "object_id": oid,
                    "object_value_branch": reg.get("value_branch"),
                    "object_axis": reg.get("axis"),
                    "object_operator_family": reg.get("operator_family"),
                    "object_statistical_type": reg.get("statistical_type"),
                    "object_registry_status": reg.get("registry_status"),
                    "object_representative": reg.get("representative"),
                    "derived_equivalence": oid in STAGE1_DERIVED_IDS,
                    "input_key": obj.get("input_key"),
                    "status": obj.get("status"),
                    "evaluated": bool(obj.get("evaluated")),
                    "reason": obj.get("reason"),
                    "n_train": obj.get("n_train"),
                    "n_val": obj.get("n_val"),
                    "n_test": obj.get("n_test"),
                    "common_support_status": sup.get("status"),
                    "common_counts_json": sup.get("common_counts"),
                    "original_counts_json": sup.get("original_counts"),
                    "exclusion_reason_counts_json": sup.get(
                        "exclusion_reason_counts"),
                    "present_reference_classes_json": cov.get(
                        "present_reference_classes"),
                    "mlp_params": None,
                    "checkpoint_saved": bool(ckpt.get(
                        "checkpoint_saved")),
                    "checkpoint_dir": ckpt.get("dir"),
                    "checkpoint_provenance_sha256": ckpt.get(
                        "provenance_sha256"),
                    "checkpoint_selected_epoch": ckpt.get("selected_epoch"),
                    "checkpoint_n_parameters": ckpt.get("n_parameters"),
                    "checkpoint_latent_dim": ckpt.get("latent_dim"),
                    "checkpoint_template": ckpt.get("template"),
                    "seed": ckpt.get("seed"),
                    "shared_fit_id": shared.get("fit_id"),
                    "shared_reused": shared.get("reused"),
                    "shared_reuse_count": shared.get("reuse_count"),
                    "protocol_status": psum.get("status"),
                    "identity_action_cells_with_test": (
                        (psum.get("identity_action_support") or {}).get(
                            "n_cells_with_test")
                        if ptype.startswith("identity") else None),
                    "identity_strata_sufficient": (
                        (psum.get("identity_action_support") or {}).get(
                            "n_strata_sufficient")
                        if ptype.startswith("identity") else None),
                    "identity_strata_insufficient": (
                        (psum.get("identity_action_support") or {}).get(
                            "n_strata_insufficient")
                        if ptype.startswith("identity") else None),
                    "smoke_object_subset": bool(pres.get(
                        "smoke_object_subset")),
                    "protocol_result_file": pf,
                }
                coverage_rows.append(dict(base))
                mrow = dict(base)
                mrow.update(_recon_flat(obj.get("encoder_reconstruction")))
                mrow.update(_protocol_classification_metrics(obj))
                mrow.update(_aux_controls_flat(
                    obj.get("aux_action_controls")))
                tinfo = obj.get("template_info") or {}
                mrow["input_shape_json"] = tinfo.get("input_shape")
                mrow["template"] = tinfo.get("template")
                enc = obj.get("encoder") or {}
                mrow["encoder_latent_dim"] = enc.get("latent_dim")
                mrow["encoder_n_parameters"] = enc.get("n_parameters")
                mrow["encoder_best_epoch"] = enc.get("best_epoch")
                mrow["encoder_best_val_loss"] = enc.get("best_val_loss")
                mrow["encoder_learned_compression"] = enc.get(
                    "learned_compression")
                mrow["encoder_identity_retain"] = enc.get("identity_retain")
                mrow["encoder_fit_labels_used"] = enc.get(
                    "labels_used_for_encoder_fit")
                metric_rows.append(mrow)
                if obj.get("evaluated"):
                    gkey = (ds, ptype, (str(action)
                                        if ptype.startswith("identity")
                                        else "all"), oid)
                    ent = accum.setdefault(gkey, {
                        "n_rows": 0, "n_evaluated": 0,
                        "folds": set(), "protocols": set(),
                        "values": {m: [] for m in summary_metrics},
                        "status_counts": Counter(),
                    })
                    ent["n_rows"] += 1
                    ent["n_evaluated"] += 1
                    ent["folds"].add(int(fold))
                    ent["protocols"].add(pkey)
                    ent["status_counts"][str(obj.get("status"))] += 1
                    for m in summary_metrics:
                        v = mrow.get(m)
                        if v is not None:
                            try:
                                ent["values"][m].append(float(v))
                            except Exception:
                                pass
                    # ranking accumulator across actions for identity types
                    rkey = (ds, ptype, oid)
                    rent = accum_rank.setdefault(rkey, {
                        "n_rows": 0, "values": {m: [] for m in summary_metrics}})
                    rent["n_rows"] += 1
                    for m in summary_metrics:
                        v = mrow.get(m)
                        if v is not None:
                            try:
                                rent["values"][m].append(float(v))
                            except Exception:
                                pass
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage1_coverage_matrix.csv"),
                    coverage_rows)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage1_branch_metrics_rows.csv"),
                    metric_rows)
    summary_rows = []
    for (ds, ptype, action_key, oid), ent in sorted(accum.items()):
        row = {
            "dataset": ds, "protocol_type": ptype,
            "action": action_key, "object_id": oid,
            "n_rows": ent["n_rows"], "n_evaluated": ent["n_evaluated"],
            "n_distinct_folds": len(ent["folds"]),
            "n_protocols": len(ent["protocols"]),
            "status_counts_json": dict(ent["status_counts"]),
        }
        for m in summary_metrics:
            st = _mean_std_summary(ent["values"][m])
            row[f"{m}_mean"] = st["mean"]
            row[f"{m}_std_ddof0"] = st["std"]
            row[f"{m}_n"] = st["n"]
        summary_rows.append(row)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage1_object_protocol_summary.csv"),
                    summary_rows)
    # ranking across actions/rows per dataset x protocol_type x object
    rank_rows = []
    for (ds, ptype, oid), ent in sorted(accum_rank.items()):
        row = {"dataset": ds, "protocol_type": ptype, "object_id": oid,
               "n_rows": ent["n_rows"],
               "registry_entry": _registry_entry_compact(oid)}
        for m in summary_metrics:
            st = _mean_std_summary(ent["values"][m])
            row[f"{m}_mean"] = st["mean"]
            row[f"{m}_std_ddof0"] = st["std"]
            row[f"{m}_n"] = st["n"]
        rank_rows.append(row)
    for ptype in sorted({r["protocol_type"] for r in rank_rows}):
        sub = [r for r in rank_rows if r["protocol_type"] == ptype]
        sub.sort(key=lambda r: (
            r["dataset"],
            -(r["U_Q_mean"] if r["U_Q_mean"] is not None else -1e9),
            -(r["test_accuracy_mean"] if r["test_accuracy_mean"] is not None
              else -1e9),
            r["object_id"]))
        rank_pos = Counter()
        for r in sub:
            rank_pos[r["dataset"]] += 1
            r["rank_within_dataset_by_U_Q_then_accuracy"] = rank_pos[
                r["dataset"]]
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage1_object_ranking_summary.csv"),
                    rank_rows)
    for ds in datasets:
        exp = set(range(expected_folds[ds]))
        got = set(fold_completed[ds])
        fold_missing[ds] = sorted(exp - got)
    totals = {
        "n_rows": len(coverage_rows),
        "n_evaluated": int(sum(1 for r in coverage_rows
                               if r.get("evaluated"))),
        "n_checkpoint_saved": int(sum(
            1 for r in coverage_rows if r.get("checkpoint_saved"))),
        "status_counts": dict(Counter(str(r.get("status"))
                                      for r in coverage_rows)),
        "n_protocol_files": protocol_files_loaded,
    }
    _write_json(os.path.join(agg_dir, "stage1_coverage_summary.json"), {
        "schema": "tactile_stage1_coverage_summary/v1",
        "out_root": out_root,
        "datasets": list(datasets),
        "expected_folds": expected_folds,
        "completed_folds": {ds: sorted(set(fold_completed[ds]))
                            for ds in datasets},
        "missing_folds": fold_missing,
        "protocol_counts": {
            f"{ds}|{ptype}|{act}": cnt
            for (ds, ptype, act), cnt in protocol_counts.items()},
        **totals,
    })
    # native summary outputs if cache root provided
    native_rel = {}
    native_obj_rows = []
    if cache_root:
        for ds in datasets:
            npath = os.path.join(cache_root, ds, "native_summary.json")
            if not os.path.exists(npath):
                continue
            ns = _read_json(npath)
            native_rel[ds] = {
                "n_instances": ns.get("n_instances"),
                "stage1_all_checked_relations_passed": ns.get(
                    "stage1_all_checked_relations_passed"),
                "stage1_relations": ns.get("stage1_relations"),
            }
            for oid, o in (ns.get("stage1_objects") or {}).items():
                native_obj_rows.append({
                    "dataset": ds, "object_id": oid,
                    "status_counts_json": o.get("status_counts"),
                    "reason_counts_json": o.get("reason_counts"),
                    "n_defined_instances": o.get("n_defined_instances"),
                    "coverage_fraction_stats_json": o.get(
                        "coverage_fraction"),
                    "n_valid_elements_sum": o.get("n_valid_elements_sum"),
                    "n_total_elements_sum": o.get("n_total_elements_sum"),
                    "native_summary_path": npath,
                })
        _write_json(os.path.join(agg_dir,
                                 "stage1_relation_checks_summary.json"),
                    native_rel)
        _write_csv_rows(os.path.join(
            agg_dir, "stage1_native_object_coverage_summary.csv"),
            native_obj_rows)
    return {
        "out_dir": agg_dir,
        "n_rows": len(coverage_rows),
        "n_summary_rows": len(summary_rows),
        "n_ranking_rows": len(rank_rows),
        "missing_folds": fold_missing,
        "coverage_summary_file": os.path.join(
            agg_dir, "stage1_coverage_summary.json"),
        "summary_file": os.path.join(
            agg_dir, "stage1_object_protocol_summary.csv"),
        "ranking_file": os.path.join(
            agg_dir, "stage1_object_ranking_summary.csv"),
        "relation_summary_file": (os.path.join(
            agg_dir, "stage1_relation_checks_summary.json")
            if cache_root else None),
    }


def _stage2_expected_roles(pairing_id):
    roles = ["X", "theta", "R", "joint"]
    if pairing_id in SUPTERM_PAIRINGS:
        roles.extend(["theta_mean", "theta_std"])
    return roles


def _delta_columns(deltas):
    d = deltas or {}
    return {
        "Delta_Q_R_vs_X": d.get("Delta_Q_R_vs_X"),
        "Delta_Q_R_given_theta": d.get("Delta_Q_R_given_theta"),
        "Delta_Q_theta_given_R": d.get("Delta_Q_theta_given_R"),
        "Delta_Q_best": d.get("Delta_Q_best"),
        "joint_increment_over_X": d.get("joint_increment_over_X"),
        "joint_increment_over_best_single": d.get(
            "joint_increment_over_best_single"),
    }


def _native_summary_flat(prefix, nr):
    if not nr:
        return {
            f"{prefix}_n_instances": None,
            f"{prefix}_status_counts_json": None,
            f"{prefix}_recovery_status_counts_json": None,
            f"{prefix}_recovery_passed_counts_json": None,
            f"{prefix}_recovery_max_abs_error_max": None,
            f"{prefix}_recovery_max_rel_error_max": None,
            f"{prefix}_epsilon_values_json": None,
            f"{prefix}_n_failed_recovery": None,
            f"{prefix}_state_sums_json": None,
            f"{prefix}_support_coverage_stats_json": None,
            f"{prefix}_support_flag_counts_json": None,
            f"{prefix}_failed_recovery_instances_json": None,
        }
    return {
        f"{prefix}_n_instances": nr.get(
            "n_instances_in_protocol", nr.get("n_instances")),
        f"{prefix}_status_counts_json": nr.get("status_counts"),
        f"{prefix}_recovery_status_counts_json": nr.get(
            "recovery_status_counts"),
        f"{prefix}_recovery_passed_counts_json": nr.get(
            "recovery_passed_counts"),
        f"{prefix}_recovery_max_abs_error_max": nr.get(
            "recovery_max_abs_error_max"),
        f"{prefix}_recovery_max_rel_error_max": nr.get(
            "recovery_max_rel_error_max"),
        f"{prefix}_epsilon_values_json": nr.get("epsilon_values"),
        f"{prefix}_n_failed_recovery": nr.get(
            "n_failed_recovery", len(nr.get(
                "failed_recovery_instances") or [])),
        f"{prefix}_state_sums_json": nr.get("state_sums"),
        f"{prefix}_support_coverage_stats_json": nr.get(
            "support_coverage_fraction_of_mother_valid"),
        f"{prefix}_support_flag_counts_json": nr.get(
            "support_flag_counts", nr.get(
                "support_common_uniform_time_support_counts")),
        f"{prefix}_failed_recovery_instances_json": nr.get(
            "failed_recovery_instances"),
    }


def _branch_core_metrics(obj):
    if obj is None:
        return {}
    met = obj.get("metrics") or {}
    test = met.get("test") or {}
    val = met.get("val") or {}
    ckpt = obj.get("checkpoint") or {}
    tinfo = obj.get("template_info") or {}
    enc = obj.get("encoder") or {}
    return {
        "loss_R_Q": obj.get("loss_R_Q"),
        "U_Q": obj.get("U_Q"),
        "test_ce": test.get("ce"),
        "test_accuracy": test.get("accuracy"),
        "test_macro_f1_present_classes": test.get(
            "macro_f1_present_classes"),
        "test_class_coverage_fraction": test.get(
            "class_coverage_fraction"),
        "test_no_input_prior_ce": test.get("no_input_prior_ce"),
        "test_no_input_prior_accuracy": test.get(
            "no_input_prior_accuracy"),
        "val_ce": val.get("ce"),
        "val_accuracy": val.get("accuracy"),
        "mlp_test_ce": met.get("mlp_test_ce"),
        "mlp_test_accuracy": met.get("mlp_test_accuracy"),
        "template": tinfo.get("template"),
        "input_shape": tinfo.get("input_shape"),
        "latent_dim": enc.get("latent_dim"),
        "n_parameters": enc.get("n_parameters"),
        "best_epoch": enc.get("best_epoch"),
        "checkpoint_saved": bool(ckpt.get("checkpoint_saved")),
        "checkpoint_dir": ckpt.get("dir"),
        "checkpoint_provenance_sha256": ckpt.get("provenance_sha256"),
    }


def aggregate_stage2_formal(out_root, datasets, cache_root=None,
                            split_dir=None):
    out_root = os.path.abspath(out_root)
    agg_dir = os.path.join(out_root, "aggregate")
    os.makedirs(agg_dir, exist_ok=True)
    expected_folds, split_index = _expected_folds_from_split_dir(
        datasets, split_dir)
    coverage_rows = []
    branch_rows = []
    effect_rows = []
    fold_completed = {ds: [] for ds in datasets}
    protocol_files_loaded = 0
    protocol_counts = Counter()
    effects_accum = {}
    branch_accum = {}
    branch_summary_metrics = [
        "loss_R_Q", "U_Q", "test_ce", "test_accuracy",
        "test_macro_f1_present_classes", "test_class_coverage_fraction",
        "test_no_input_prior_ce", "mlp_test_ce", "mlp_test_accuracy",
        "recon_train_mse", "recon_val_mse", "recon_test_mse",
        "recon_train_relative_l2_error", "recon_val_relative_l2_error",
        "recon_test_relative_l2_error", "recon_test_bce_with_logits",
        "aux_action_only_linear_ce", "aux_joint_XY_linear_ce",
        "aux_action_only_mlp_ce", "aux_joint_XY_mlp_ce",
        "aux_joint_minus_action_only_ce",
    ]
    for ds, fold, path in _stage1_result_files(out_root, datasets):
        try:
            fold_res = _read_json(path)
        except Exception:
            continue
        if not fold_res.get("completed"):
            continue
        fold_completed[ds].append(fold)
        for pkey, brief in (fold_res.get("protocol_results") or {}).items():
            pf = brief.get("result_file")
            if not pf or not os.path.exists(pf):
                continue
            try:
                pres = _read_json(pf)
            except Exception:
                continue
            protocol_files_loaded += 1
            psum = pres.get("protocol_summary") or {}
            ptype = pres.get("protocol_type")
            action = pres.get("action")
            protocol_counts[(ds, ptype, action or "")] += 1
            for pid, pr in (pres.get("pairings") or {}).items():
                expected_roles = _stage2_expected_roles(pid)
                branches = pr.get("branches") or {}
                common_sup = pr.get("protocol_common_support") or {}
                nat_common = pr.get("native_recovery_common_support") or {}
                nat_protocol = pr.get("native_recovery_protocol_support") or {}
                nat_ds = pr.get("native_recovery_dataset_summary") or {}
                # branch coverage rows (expected roles even if skipped)
                for role in expected_roles:
                    br = branches.get(role)
                    if br is None:
                        br = {
                            "branch": role, "status": pr.get("status"),
                            "evaluated": False,
                            "reason": pr.get("reason"),
                            "checkpoint": {"checkpoint_saved": False},
                        }
                    ckpt = br.get("checkpoint") or {}
                    shared = br.get("shared_fit") or {}
                    cov = br.get("coverage") or {}
                    tinfo = br.get("template_info") or {}
                    enc = br.get("encoder") or {}
                    cov_row = {
                        "dataset": ds, "fold": int(fold),
                        "protocol_key": pkey, "protocol_type": ptype,
                        "action": ("" if action is None else str(action)),
                        "pairing_id": pid, "branch_role": role,
                        "input_key": br.get("input_key"),
                        "branch_expected": True,
                        "branch_record_present": role in branches,
                        "pairing_status": pr.get("status"),
                        "pairing_evaluated": bool(pr.get("evaluated")),
                        "status": br.get("status"),
                        "evaluated": bool(br.get("evaluated")),
                        "reason": br.get("reason"),
                        "n_train": br.get("n_train"),
                        "n_val": br.get("n_val"),
                        "n_test": br.get("n_test"),
                        "common_support_status": common_sup.get("status"),
                        "common_counts_json": common_sup.get("common_counts"),
                        "original_counts_json": common_sup.get(
                            "original_counts"),
                        "exclusion_reason_counts_json": common_sup.get(
                            "exclusion_reason_counts"),
                        "present_reference_classes_json": cov.get(
                            "present_reference_classes"),
                        "checkpoint_saved": bool(ckpt.get(
                            "checkpoint_saved")),
                        "checkpoint_dir": ckpt.get("dir"),
                        "checkpoint_provenance_sha256": ckpt.get(
                            "provenance_sha256"),
                        "checkpoint_selected_epoch": ckpt.get(
                            "selected_epoch"),
                        "checkpoint_n_parameters": ckpt.get(
                            "n_parameters"),
                        "checkpoint_latent_dim": ckpt.get("latent_dim"),
                        "checkpoint_template": ckpt.get("template"),
                        "template": tinfo.get("template"),
                        "input_shape_json": tinfo.get("input_shape"),
                        "encoder_latent_dim": enc.get("latent_dim"),
                        "encoder_n_parameters": enc.get("n_parameters"),
                        "encoder_best_epoch": enc.get("best_epoch"),
                        "shared_fit_id": shared.get("fit_id"),
                        "shared_reused": shared.get("reused"),
                        "shared_reuse_count": shared.get("reuse_count"),
                        "seed": ckpt.get("seed"),
                        "smoke_pairing_subset": bool(pres.get(
                            "smoke_pairing_subset")),
                        "protocol_result_file": pf,
                    }
                    coverage_rows.append(cov_row)
                    mrow = dict(cov_row)
                    mrow.update(_recon_flat(br.get(
                        "encoder_reconstruction")))
                    mrow.update(_protocol_classification_metrics(br))
                    mrow.update(_aux_controls_flat(
                        br.get("aux_action_controls")))
                    branch_rows.append(mrow)
                    if br.get("evaluated"):
                        bkey = (ds, ptype, (str(action)
                                            if ptype.startswith("identity")
                                            else "all"),
                                pid, role,
                                str(br.get("input_key")))
                        bent = branch_accum.setdefault(bkey, {
                            "n_rows": 0, "n_evaluated": 0,
                            "folds": set(), "values": {
                                m: [] for m in branch_summary_metrics}})
                        bent["n_rows"] += 1
                        bent["n_evaluated"] += 1
                        bent["folds"].add(int(fold))
                        for m in branch_summary_metrics:
                            v = mrow.get(m)
                            if v is not None:
                                try:
                                    bent["values"][m].append(float(v))
                                except Exception:
                                    pass
                # pairing effect row
                erow = {
                    "dataset": ds, "fold": int(fold),
                    "protocol_key": pkey, "protocol_type": ptype,
                    "action": ("" if action is None else str(action)),
                    "pairing_id": pid,
                    "pairing_name": (pr.get("pairing_spec") or {}).get(
                        "name"),
                    "status": pr.get("status"),
                    "evaluated": bool(pr.get("evaluated")),
                    "reason": pr.get("reason"),
                    "grouping": pr.get("grouping"),
                    "common_support_status": common_sup.get("status"),
                    "common_counts_json": common_sup.get("common_counts"),
                    "original_counts_json": common_sup.get(
                        "original_counts"),
                    "exclusion_reason_counts_json": common_sup.get(
                        "exclusion_reason_counts"),
                    "common_support_ids_sha256": common_sup.get(
                        "common_instance_ids_sha256"),
                    "native_recovery_common_json": nat_common,
                    "native_recovery_protocol_json": nat_protocol,
                    "native_recovery_dataset_summary_json": nat_ds,
                    "factor_subterms_json": pr.get("factor_subterms"),
                    "branch_capacity_json": pr.get("branch_capacity"),
                    "labels_isolated_from_encoders": pr.get(
                        "labels_isolated_from_encoders"),
                    "identity_action_controls_comparison_json": pr.get(
                        "identity_action_controls_comparison"),
                    "checkpoint_all_saved": pr.get("checkpoint_all_saved"),
                    "smoke_pairing_subset": bool(pres.get(
                        "smoke_pairing_subset")),
                    "protocol_result_file": pf,
                }
                erow.update(_delta_columns(pr.get("deltas")))
                erow.update(_native_summary_flat("native_common", nat_common))
                erow.update(_native_summary_flat("native_protocol",
                                                  nat_protocol))
                # dataset-level native summary flatten
                if nat_ds:
                    erow.update({
                        "native_dataset_n_instances": nat_ds.get(
                            "n_instances"),
                        "native_dataset_status_counts_json": nat_ds.get(
                            "status_counts"),
                        "native_dataset_recovery_status_counts_json":
                            nat_ds.get("recovery_status_counts"),
                        "native_dataset_recovery_passed_counts_json":
                            nat_ds.get("recovery_passed_counts"),
                        "native_dataset_recovery_max_abs_error_max":
                            nat_ds.get("recovery_max_abs_error_max"),
                        "native_dataset_recovery_max_rel_error_max":
                            nat_ds.get("recovery_max_rel_error_max"),
                        "native_dataset_epsilon_values_json": nat_ds.get(
                            "epsilon_values"),
                        "native_dataset_state_sums_json": nat_ds.get(
                            "state_sums"),
                        "native_dataset_support_coverage_json": nat_ds.get(
                            "support_coverage_fraction_of_mother_valid"),
                        "native_dataset_failed_instances_json": nat_ds.get(
                            "failed_recovery_instances"),
                    })
                for role in expected_roles:
                    core = _branch_core_metrics(branches.get(role))
                    for k, v in core.items():
                        erow[f"{role}_{k}"] = v
                    comp = ((pr.get("identity_action_controls_comparison")
                             or {}).get(role) or {})
                    for tag, tagval in (
                            ("action_only_linear",
                             comp.get("action_only_linear_test")),
                            ("joint_XY_linear",
                             comp.get("joint_XY_linear_test")),
                            ("action_only_mlp",
                             comp.get("action_only_mlp_test")),
                            ("joint_XY_mlp",
                             comp.get("joint_XY_mlp_test"))):
                        if isinstance(tagval, dict):
                            erow[f"{role}_aux_{tag}_ce"] = tagval.get("ce")
                            erow[f"{role}_aux_{tag}_accuracy"] = tagval.get(
                                "accuracy")
                            erow[f"{role}_aux_{tag}_macro_f1"] = tagval.get(
                                "macro_f1_present_classes")
                        else:
                            erow[f"{role}_aux_{tag}_ce"] = None
                            erow[f"{role}_aux_{tag}_accuracy"] = None
                            erow[f"{role}_aux_{tag}_macro_f1"] = None
                # factor subterm alias metrics
                for role in ("theta_mean", "theta_std", "theta_joint"):
                    if role in expected_roles or role == "theta_joint":
                        alias = (pr.get("factor_subterms") or {}).get(role)
                        core = _branch_core_metrics(alias)
                        erow[f"subterm_{role}_status"] = (
                            None if alias is None else alias.get("status"))
                        for k in ("loss_R_Q", "U_Q", "test_ce",
                                  "test_accuracy",
                                  "test_macro_f1_present_classes",
                                  "mlp_test_ce", "checkpoint_saved"):
                            erow[f"subterm_{role}_{k}"] = core.get(k)
                effect_rows.append(erow)
                if pr.get("evaluated"):
                    gkey = (ds, ptype, (str(action)
                                        if ptype.startswith("identity")
                                        else "all"), pid)
                    ent = effects_accum.setdefault(gkey, {
                        "n_rows": 0, "n_evaluated": 0,
                        "folds": set(), "values": {}})
                    ent["n_rows"] += 1
                    ent["n_evaluated"] += 1
                    ent["folds"].add(int(fold))
                    for k, v in erow.items():
                        if isinstance(v, bool):
                            continue
                        if isinstance(v, (int, float, np.integer,
                                          np.floating)):
                            try:
                                fv = float(v)
                            except Exception:
                                continue
                            if np.isfinite(fv):
                                ent["values"].setdefault(k, []).append(fv)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage2_coverage_matrix.csv"),
                    coverage_rows)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage2_branch_metrics_rows.csv"),
                    branch_rows)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage2_pairing_effects_rows.csv"),
                    effect_rows)
    # branch summary
    branch_summary_rows = []
    for (ds, ptype, action_key, pid, role, ikey), ent in sorted(
            branch_accum.items()):
        row = {
            "dataset": ds, "protocol_type": ptype, "action": action_key,
            "pairing_id": pid, "branch_role": role, "input_key": ikey,
            "n_rows": ent["n_rows"], "n_evaluated": ent["n_evaluated"],
            "n_distinct_folds": len(ent["folds"]),
        }
        for m in branch_summary_metrics:
            st = _mean_std_summary(ent["values"][m])
            row[f"{m}_mean"] = st["mean"]
            row[f"{m}_std_ddof0"] = st["std"]
            row[f"{m}_n"] = st["n"]
        branch_summary_rows.append(row)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage2_branch_summary.csv"),
                    branch_summary_rows)
    # pairing summary / joint increments summary
    pairing_summary_rows = []
    joint_increment_rows = []
    for (ds, ptype, action_key, pid), ent in sorted(effects_accum.items()):
        row = {
            "dataset": ds, "protocol_type": ptype, "action": action_key,
            "pairing_id": pid, "n_rows": ent["n_rows"],
            "n_evaluated": ent["n_evaluated"],
            "n_distinct_folds": len(ent["folds"]),
        }
        for m, vals in sorted(ent["values"].items()):
            st = _mean_std_summary(vals)
            row[f"{m}_mean"] = st["mean"]
            row[f"{m}_std_ddof0"] = st["std"]
            row[f"{m}_n"] = st["n"]
        pairing_summary_rows.append(row)
        jrow = dict(row)
        joint_increment_rows.append(jrow)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage2_pairing_summary.csv"),
                    pairing_summary_rows)
    _write_csv_rows(os.path.join(agg_dir,
                                 "stage2_joint_increments_summary.csv"),
                    joint_increment_rows)
    for ds in datasets:
        fold_completed[ds] = sorted(set(fold_completed[ds]))
    missing_folds = {
        ds: sorted(set(range(expected_folds[ds])) -
                   set(fold_completed[ds])) for ds in datasets}
    by_scope = OrderedDict()
    for r in coverage_rows:
        k = f"{r['dataset']}|fold_{r['fold']}|{r['protocol_key']}|{r['pairing_id']}"
        ent = by_scope.setdefault(k, {
            "dataset": r["dataset"], "fold": r["fold"],
            "protocol_key": r["protocol_key"],
            "protocol_type": r["protocol_type"],
            "action": r["action"], "pairing_id": r["pairing_id"],
            "pairing_status": r["pairing_status"],
            "pairing_evaluated": r["pairing_evaluated"],
            "branch_status_counts": Counter(),
            "branches_evaluated": 0, "branches_checkpoint_saved": 0,
            "n_expected_roles": 0})
        ent["n_expected_roles"] += 1
        ent["branch_status_counts"][str(r["status"])] += 1
        if r["evaluated"]:
            ent["branches_evaluated"] += 1
        if r["checkpoint_saved"]:
            ent["branches_checkpoint_saved"] += 1
    for ent in by_scope.values():
        ent["branch_status_counts"] = dict(ent["branch_status_counts"])
    coverage_summary = {
        "schema": "tactile_stage2_coverage_summary/v1",
        "out_root": out_root,
        "datasets": list(datasets),
        "expected_folds": expected_folds,
        "completed_folds": fold_completed,
        "missing_folds": missing_folds,
        "protocol_counts": {
            f"{ds}|{ptype}|{act}": cnt
            for (ds, ptype, act), cnt in protocol_counts.items()},
        "n_branch_rows": len(coverage_rows),
        "n_branches_evaluated": int(sum(
            1 for r in coverage_rows if r.get("evaluated"))),
        "n_branches_checkpoint_saved": int(sum(
            1 for r in coverage_rows if r.get("checkpoint_saved"))),
        "branch_status_counts": dict(Counter(
            str(r.get("status")) for r in coverage_rows)),
        "n_pairing_rows": len(effect_rows),
        "n_pairings_evaluated": int(sum(
            1 for r in effect_rows if r.get("evaluated"))),
        "pairing_status_counts": dict(Counter(
            str(r.get("status")) for r in effect_rows)),
        "n_protocol_files": protocol_files_loaded,
        "completion_matrix": list(by_scope.values()),
    }
    _write_json(os.path.join(agg_dir, "stage2_coverage_summary.json"),
                coverage_summary)
    native_rows = []
    native_out = {}
    if cache_root:
        for ds in datasets:
            npath = os.path.join(cache_root, ds, "native_summary.json")
            if not os.path.exists(npath):
                continue
            ns = _read_json(npath)
            native_out[ds] = {"n_instances": ns.get("n_instances"),
                              "stage2_pairings": ns.get("stage2_pairings")}
            for pid, o in (ns.get("stage2_pairings") or {}).items():
                native_rows.append({
                    "dataset": ds, "pairing_id": pid,
                    "n_instances": o.get("n_instances"),
                    "status_counts_json": o.get("status_counts"),
                    "executed_counts_json": o.get("executed_counts"),
                    "reason_counts_json": o.get("reason_counts"),
                    "recovery_status_counts_json": o.get(
                        "recovery_status_counts"),
                    "recovery_passed_counts_json": o.get(
                        "recovery_passed_counts"),
                    "recovery_reason_counts_json": o.get(
                        "recovery_reason_counts"),
                    "recovery_max_abs_error_max": o.get(
                        "recovery_max_abs_error_max"),
                    "recovery_max_rel_error_max": o.get(
                        "recovery_max_rel_error_max"),
                    "epsilon_values_json": o.get("epsilon_values"),
                    "state_sums_json": o.get("state_sums"),
                    "state_any_true_counts_json": o.get(
                        "state_any_true_counts"),
                    "support_coverage_stats_json": o.get(
                        "support_coverage_fraction_of_mother_valid"),
                    "support_common_uniform_time_support_counts_json":
                        o.get("support_common_uniform_time_support_counts"),
                    "support_pairing_skipped_counts_json": o.get(
                        "support_pairing_skipped_counts"),
                    "failed_recovery_instances_json": o.get(
                        "failed_recovery_instances"),
                    "native_summary_path": npath,
                })
        _write_json(os.path.join(agg_dir,
                                 "stage2_native_recovery_summary.json"),
                    native_out)
        _write_csv_rows(os.path.join(
            agg_dir, "stage2_native_recovery_summary.csv"), native_rows)
    return {
        "out_dir": agg_dir,
        "n_branch_rows": len(coverage_rows),
        "n_pairing_rows": len(effect_rows),
        "n_pairing_summary_rows": len(pairing_summary_rows),
        "missing_folds": missing_folds,
        "coverage_summary_file": os.path.join(
            agg_dir, "stage2_coverage_summary.json"),
        "effects_file": os.path.join(
            agg_dir, "stage2_pairing_effects_rows.csv"),
        "pairing_summary_file": os.path.join(
            agg_dir, "stage2_pairing_summary.csv"),
        "joint_increments_file": os.path.join(
            agg_dir, "stage2_joint_increments_summary.csv"),
        "native_recovery_file": (os.path.join(
            agg_dir, "stage2_native_recovery_summary.json")
            if cache_root else None),
    }


# ---------------------------------------------------------------------------
# Leakage / completion / checkpoint validation
# ---------------------------------------------------------------------------
def validate_feature_version_bundle(feature_meta, *,
                                    analysis_meta=None,
                                    expected_version=None) -> dict:
    """Reject mixing legacy 8-dim and per_timestep_128_v1 analysis artifacts.

    ``feature_meta`` / ``analysis_meta`` may be checkpoint payloads, feature
    index records or PCA/quantizer metadata.  Verification uses
    representation_version, latent_shape and analysis_view together (equal
    dimension numbers alone are not accepted as proof of compatibility).
    """
    errors = []
    records = []
    if isinstance(feature_meta, dict):
        records.append(("feature", feature_meta))
    elif isinstance(feature_meta, (list, tuple)):
        records.extend((f"feature[{i}]", r) for i, r in enumerate(feature_meta))
    if isinstance(analysis_meta, dict):
        records.append(("analysis", analysis_meta))
    elif isinstance(analysis_meta, (list, tuple)):
        records.extend((f"analysis[{i}]", r)
                       for i, r in enumerate(analysis_meta))
    versions = set()
    for name, rec in records:
        if not isinstance(rec, dict):
            continue
        ver = str(rec.get("representation_version") or
                  ENC.REPRESENTATION_VERSION_LEGACY)
        versions.add(ver)
        chk = ENC.validate_representation_record(rec)
        if not chk["valid"]:
            errors.extend(f"{name}: {e}" for e in chk["errors"])
        if expected_version is not None and ver != str(expected_version):
            errors.append(
                f"{name}: representation_version {ver!r} != expected "
                f"{expected_version!r}")
    if len(versions) > 1:
        errors.append(
            f"mixed representation versions in one analysis bundle: "
            f"{sorted(versions)}")
    # explicit legacy-vs-new shape guard: a legacy global 8-dim latent must
    # never be interpreted as new sequence features
    if ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1 in versions:
        for name, rec in records:
            if not isinstance(rec, dict):
                continue
            ver = str(rec.get("representation_version") or
                      ENC.REPRESENTATION_VERSION_LEGACY)
            if ver != ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
                errors.append(
                    f"{name}: legacy record mixed with per_timestep_128_v1")
            ls = rec.get("latent_shape")
            if ls is None or rec.get("analysis_view") != "ordered_flatten":
                errors.append(
                    f"{name}: missing latent_shape or ordered_flatten view")
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "versions": sorted(versions),
    }


def _validate_protocol_result_leakage(stage1_root, stage2_root, datasets,
                                      workers=1):
    errors = []
    n_files = 0
    n_branches = 0
    n_checkpoint_expected = 0
    expected_ckpt_dirs = set()
    status_counts = Counter()
    for stage, root in (("stage1", stage1_root), ("stage2", stage2_root)):
        for ds in datasets:
            ds_dir = os.path.join(root, ds)
            if not os.path.isdir(ds_dir):
                continue
            for fname in sorted(os.listdir(ds_dir)):
                if not fname.startswith("fold_"):
                    continue
                pdir = os.path.join(ds_dir, fname, "protocols")
                if not os.path.isdir(pdir):
                    continue
                for pf in sorted(os.listdir(pdir)):
                    if not pf.endswith(".json"):
                        continue
                    path = os.path.join(pdir, pf)
                    try:
                        pres = _read_json(path)
                    except Exception as exc:
                        errors.append(f"{path}: unreadable: {exc}")
                        continue
                    n_files += 1
                    psum = pres.get("protocol_summary") or {}
                    ptype = pres.get("protocol_type") or psum.get(
                        "protocol_type")
                    held = psum.get("held_out_subject")
                    splits = psum.get("splits") or {}
                    proto_ids = {
                        side: set(str(x) for x in
                                  (splits.get(side) or {}).get(
                                      "instance_ids", []))
                        for side in ("train", "val", "test")}
                    for a, b in (("train", "val"), ("train", "test"),
                                 ("val", "test")):
                        if proto_ids[a] & proto_ids[b]:
                            errors.append(
                                f"{path}: protocol {a}/{b} ids overlap")
                    if ptype == "task_loso":
                        if held is not None:
                            test_sub = set(
                                (splits.get("test") or {}).get(
                                    "subjects", []))
                            src_sub = set(
                                (splits.get("train") or {}).get(
                                    "subjects", [])) | set(
                                (splits.get("val") or {}).get(
                                    "subjects", []))
                            if held in src_sub:
                                errors.append(
                                    f"{path}: held-out subject {held} in "
                                    f"task source split")
                            if not test_sub <= {str(held)}:
                                errors.append(
                                    f"{path}: task test subjects {test_sub} "
                                    f"not limited to held-out {held}")
                        if not (psum.get("protocol_isolation") or {}).get(
                                "test_subject_excluded_from_train_val"):
                            errors.append(
                                f"{path}: task isolation flag false/missing")
                    if ptype and ptype.startswith("identity"):
                        if held is not None:
                            all_sub = set()
                            for side in ("train", "val", "test"):
                                all_sub |= set(
                                    (splits.get(side) or {}).get(
                                        "subjects", []))
                            if str(held) in all_sub:
                                errors.append(
                                    f"{path}: outer held-out subject "
                                    f"{held} appeared in identity splits")
                        tr_sub = set((splits.get("train") or {}).get(
                            "subjects", []))
                        te_sub = set((splits.get("test") or {}).get(
                            "subjects", []))
                        if not te_sub <= tr_sub:
                            errors.append(
                                f"{path}: identity test subjects not in "
                                f"train subjects")
                        iso = psum.get("protocol_isolation_validation") or {}
                        if iso and not iso.get("valid"):
                            errors.append(
                                f"{path}: identity isolation validation "
                                f"invalid: {iso.get('errors')}")
                        sup = psum.get("protocol_support_summary") or {}
                        if sup.get("no_same_recording_train_test_split") \
                                is False:
                            errors.append(
                                f"{path}: identity recording split leak "
                                f"flag false")
                    # branch-like dict entries
                    branch_like = []
                    if stage == "stage1":
                        for oid, obj in (pres.get("objects") or {}).items():
                            branch_like.append((f"object:{oid}", obj))
                    else:
                        for pid, pr in (pres.get("pairings") or {}).items():
                            for role, br in (pr.get("branches") or {}).items():
                                branch_like.append((f"{pid}:{role}", br))
                    for tag, br in branch_like:
                        if not isinstance(br, dict):
                            continue
                        n_branches += 1
                        status_counts[str(br.get("status"))] += 1
                        for flag in ("labels_used_for_encoder_fit",
                                     "test_labels_used_for_fit_or_selection"):
                            if flag in br and br.get(flag) is not False:
                                errors.append(
                                    f"{path}:{tag}: {flag}="
                                    f"{br.get(flag)!r}")
                        enc = br.get("encoder") or {}
                        for flag in ("labels_used_for_encoder_fit",
                                     "identities_used_for_encoder_fit"):
                            if flag in enc and enc.get(flag) is False:
                                pass
                        if br.get("encoder_fit_labels_used") is True:
                            errors.append(f"{path}:{tag}: encoder fit labels "
                                          f"used flag true")
                        ids = br.get("instance_ids") or {}
                        if isinstance(ids, dict):
                            for side in ("train", "val", "test"):
                                s = set(str(x) for x in ids.get(side, []))
                                if not s <= proto_ids[side]:
                                    errors.append(
                                        f"{path}:{tag}: branch {side} ids "
                                        f"not subset of protocol {side}")
                            for a, b in (("train", "val"), ("train", "test"),
                                         ("val", "test")):
                                if set(ids.get(a, [])) & set(ids.get(b, [])):
                                    errors.append(
                                        f"{path}:{tag}: branch {a}/{b} ids "
                                        f"overlap")
                        if br.get("evaluated"):
                            ck = br.get("checkpoint") or {}
                            if not ck.get("checkpoint_saved"):
                                errors.append(
                                    f"{path}:{tag}: evaluated branch has "
                                    f"no saved checkpoint")
                            else:
                                n_checkpoint_expected += 1
                                if ck.get("dir"):
                                    expected_ckpt_dirs.add(os.path.abspath(
                                        ck["dir"]))
                        else:
                            if not br.get("reason") and str(
                                    br.get("status")) != "skipped_protocol_insufficient":
                                errors.append(
                                    f"{path}:{tag}: non-evaluated branch "
                                    f"missing reason")
    return {
        "valid": len(errors) == 0,
        "n_protocol_files": n_files,
        "n_branches_checked": n_branches,
        "n_branch_status_counts": dict(status_counts),
        "n_checkpoint_expected_from_results": n_checkpoint_expected,
        "expected_checkpoint_dirs_set_size": len(expected_ckpt_dirs),
        "errors_count": len(errors),
        "errors": errors[:100],
    }


def _validate_checkpoint_worker(d):
    try:
        return validate_checkpoint_dir(d)
    except Exception as exc:
        return {"dir": d, "valid": False,
                "errors": [f"validator_exception:{type(exc).__name__}: {exc}"]}


def validate_formal_outputs(stage1_root, stage2_root, *, cache_root=None,
                            datasets=None, split_dir=None, workers=8,
                            validate_checkpoints=True, project_root=None):
    project_root = os.path.abspath(project_root or SD.DEFAULT_PROJECT_ROOT)
    stage1_root = os.path.abspath(stage1_root)
    stage2_root = os.path.abspath(stage2_root)
    datasets = list(datasets or [
        "TactileSelfAction", "TactileUnderPressureAction",
        "TactileMovePortAction"])
    split_dir = split_dir or os.path.join(project_root, "experiments",
                                          "full_sequence_har", "splits")
    expected_folds, split_index = _expected_folds_from_split_dir(
        datasets, split_dir)
    errors = []
    fold_summary = {}
    all_checkpoint_dirs = set()
    root_versions = {stage1_root: set(), stage2_root: set()}
    for ds in datasets:
        fold_summary[ds] = {"expected_folds": expected_folds[ds],
                            "stage1_completed": [], "stage2_completed": [],
                            "missing_stage1": [], "missing_stage2": []}
        for fold in range(expected_folds[ds]):
            for stage, root, key in (
                    ("stage1", stage1_root, "stage1_completed"),
                    ("stage2", stage2_root, "stage2_completed")):
                rp = os.path.join(root, ds, f"fold_{fold}", "results.json")
                ok = False
                if os.path.exists(rp):
                    try:
                        r = _read_json(rp)
                        rv = r.get("representation_version")
                        if rv is None:
                            rv = ENC.REPRESENTATION_VERSION_LEGACY
                        root_versions[root].add(str(rv))
                        ok = bool(r.get("completed")) and not any(
                            r.get(k) is not None for k in (
                                "max_objects_smoke_limit",
                                "max_pairings_smoke_limit",
                                "max_protocols_smoke_limit"))
                        if not ok:
                            errors.append(
                                f"{ds} fold {fold} {stage}: results.json "
                                f"not completed or is smoke subset")
                    except Exception as exc:
                        errors.append(
                            f"{ds} fold {fold} {stage}: unreadable results: "
                            f"{exc}")
                if ok:
                    fold_summary[ds][key].append(fold)
                else:
                    fold_summary[ds][f"missing_{stage}"].append(fold)
                # collect checkpoint dirs under this fold
                ckpt_root = os.path.join(root, ds, f"fold_{fold}",
                                         "checkpoints")
                if os.path.isdir(ckpt_root):
                    for dp, dn, fn in os.walk(ckpt_root):
                        if "checkpoint_index.json" in fn:
                            all_checkpoint_dirs.add(os.path.abspath(dp))
    leak = _validate_protocol_result_leakage(
        stage1_root, stage2_root, datasets, workers=workers)
    if not leak["valid"]:
        errors.extend([f"leakage: {e}" for e in leak.get("errors", [])])
    checkpoint_results = []
    checkpoint_errors = []
    if validate_checkpoints and all_checkpoint_dirs:
        dirs = sorted(all_checkpoint_dirs)
        if int(workers) > 1:
            from multiprocessing import get_context
            ctx_mp = get_context("spawn")
            with ctx_mp.Pool(processes=int(workers)) as pool:
                checkpoint_results = pool.map(_validate_checkpoint_worker,
                                              dirs, chunksize=32)
        else:
            checkpoint_results = [_validate_checkpoint_worker(d)
                                  for d in dirs]
        for r in checkpoint_results:
            if not r.get("valid"):
                checkpoint_errors.append(r)
        # verify provenance hashes vs split_index dataset registration
        for r in checkpoint_results:
            d = r.get("dir", "")
            rel = os.path.relpath(d, stage1_root if os.path.commonpath(
                [d, stage1_root]) == stage1_root else stage2_root)
            ds = rel.split(os.sep)[0]
            meta = (split_index.get("datasets") or {}).get(ds) or {}
            if r.get("provenance_split_hash") and meta.get("split_hash") and \
                    r.get("provenance_split_hash") != meta.get("split_hash"):
                checkpoint_errors.append({
                    "dir": d, "valid": False,
                    "errors": ["provenance split_hash != split_index"]})
            if r.get("provenance_task_card_sha256") and \
                    meta.get("task_card_sha256") and \
                    r.get("provenance_task_card_sha256") != meta.get(
                        "task_card_sha256"):
                checkpoint_errors.append({
                    "dir": d, "valid": False,
                    "errors": ["provenance task_card_sha256 != split_index"]})
            if r.get("provenance_cache_manifest_sha256") and \
                    meta.get("cache_manifest_sha256") and \
                    r.get("provenance_cache_manifest_sha256") != meta.get(
                        "cache_manifest_sha256"):
                checkpoint_errors.append({
                    "dir": d, "valid": False,
                    "errors": ["provenance cache_manifest_sha256 != "
                               "split_index"]})
    expected_dirs = set()
    for sroot in (stage1_root, stage2_root):
        for ds in datasets:
            ds_dir = os.path.join(sroot, ds)
            if not os.path.isdir(ds_dir):
                continue
            for fname in os.listdir(ds_dir):
                pdir = os.path.join(ds_dir, fname, "protocols")
                if not os.path.isdir(pdir):
                    continue
                for pf in os.listdir(pdir):
                    if not pf.endswith(".json"):
                        continue
                    try:
                        pres = _read_json(os.path.join(pdir, pf))
                    except Exception:
                        continue
                    for oid, obj in (pres.get("objects") or {}).items():
                        ck = (obj.get("checkpoint") or {})
                        if ck.get("checkpoint_saved") and ck.get("dir"):
                            expected_dirs.add(os.path.abspath(ck["dir"]))
                    for pid, pr in (pres.get("pairings") or {}).items():
                        for role, br in (pr.get("branches") or {}).items():
                            ck = (br.get("checkpoint") or {})
                            if ck.get("checkpoint_saved") and ck.get("dir"):
                                expected_dirs.add(os.path.abspath(ck["dir"]))
    missing_ckpt_dirs = sorted(expected_dirs - all_checkpoint_dirs)
    if missing_ckpt_dirs:
        errors.append(f"{len(missing_ckpt_dirs)} checkpoint dirs referenced "
                      f"by results are missing on disk")
    versions_seen = sorted(set().union(*root_versions.values()))
    if len(versions_seen) > 1:
        errors.append(
            f"mixed representation versions across result roots: "
            f"{versions_seen}")
    for root_i, vs in root_versions.items():
        if len(vs) > 1:
            errors.append(
                f"mixed representation versions in one root {root_i}: "
                f"{sorted(vs)}")
    if checkpoint_errors:
        errors.append(f"{len(checkpoint_errors)} checkpoint validation "
                      f"errors")
    if any(fold_summary[ds]["missing_stage1"] or
           fold_summary[ds]["missing_stage2"] for ds in datasets):
        errors.append("some expected folds incomplete")
    summary = {
        "schema": "tactile_stage1_stage2_validation/v1",
        "valid": len(errors) == 0,
        "errors": errors[:100],
        "n_errors": len(errors),
        "datasets": datasets,
        "fold_summary": fold_summary,
        "leakage_and_protocol_checks": leak,
        "n_checkpoint_dirs_found": len(all_checkpoint_dirs),
        "n_checkpoint_dirs_expected_from_results": len(expected_dirs),
        "n_missing_checkpoint_dirs": len(missing_ckpt_dirs),
        "missing_checkpoint_dirs_sample": missing_ckpt_dirs[:20],
        "checkpoint_validation_enabled": bool(validate_checkpoints),
        "n_checkpoints_validated": len(checkpoint_results),
        "n_checkpoints_valid": int(sum(
            1 for r in checkpoint_results if r.get("valid"))),
        "n_checkpoints_invalid": len(checkpoint_errors),
        "checkpoint_errors_sample": checkpoint_errors[:20],
        "checkpoint_templates": dict(Counter(
            r.get("template") for r in checkpoint_results)),
        "representation_versions_seen": versions_seen,
        "checkpoint_selected_epochs_present": bool(
            checkpoint_results and all(
                r.get("selected_epoch") is not None
                for r in checkpoint_results)),
        "total_branches_checked": leak.get("n_branches_checked"),
        "branch_status_counts": leak.get("n_branch_status_counts"),
    }
    _write_json(os.path.join(stage1_root, "validation_summary.json"),
                summary)
    _write_json(os.path.join(stage2_root, "validation_summary.json"),
                summary)
    return summary
