#!/usr/bin/env python3
"""Formal representative-component experiments on the complete-sequence protocol.

Order per complete native instance (frozen task card, fixed T*=1024):
  1. physical components on the native time axis (tactile_sequence_components);
  2. native physical identity verification;
  3. native-time treatments (N0, N_z, N_H, N_L, N_static_total; for N_s/N_B
     we explicitly separate a formal missing_reference attempt from the
     in-sample bilateral-support relative quasi-static control, never
     claiming a formal independent static reference);
  4. same-rule length adaptation to fixed T;
  5. structure-matched component self-reconstruction encoder fitted on the
     common source-domain train subset only (labels/identities excluded),
     selected on common source-val reconstruction loss, frozen, then linear
     (main) and optional small MLP readouts selected on common source-val CE;
  6. evaluation on common source train/val and common outer held-out test
     instances, plus paired before/after treatment metrics on identical
     common supports.

Reference rules:
  * N_s/N_B in_sample_control rows use the selected 0.2 s bilateral-support
    relative quasi-static reference (B_n, V_B, s_n, frame window) from
    ``experiments/relative_quasi_static_reference_analysis/outputs/``
    ``bilateral_support_relative_qs`` read-only and verified against the
    session index, b_s index and NPZ arrays;
  * missing sessions (B_n/s_n not generated) keep N_s/N_B at
    ``missing_reference`` (no fallback to whole-instance mean, zero or
    another subject); N0/N_z/N_H/N_L/N_static_total and native operators
    compute normally; HAR instances are retained and excluded only from the
    affected treatment's common before/after subset with coverage recorded;
  * formal_missing_independent_reference rows remain explicitly missing;
  * the legacy whole-instance mean reference helper is not used here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, OrderedDict

import numpy as np
import torch

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_component_eval as EV
from domainbed import tactile_sequence_components as SC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_relative_reference as RR
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS
from domainbed import tactile_sequence_treatments as TT

FEATURE_CACHE_SCHEMA = "tactile_sequence_component_feature_cache/v2"
RESULT_SCHEMA = "tactile_sequence_component_experiments/v2"
ENCODER_PROVENANCE_SCHEMA = \
    "tactile_sequence_component_encoder_provenance/v1"
REFERENCE_PROVENANCE_SCHEMA = \
    "tactile_sequence_component_reference_provenance/v1"


def safe_id(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_"
                   for ch in str(s))


def planned_treatments(cid):
    props = TT.component_properties(cid)
    plan = ["N0"]
    if props.get("zscore_mode") not in (None, "spatial_field_metadata"):
        plan.append("N_z")
    if props.get("region_mode") is not None:
        plan.append("N_H")
    if props.get("share_mode") is not None:
        plan.append("N_L")
    if props.get("static_total"):
        plan.append("N_static_total")
    if props.get("amplitude_degree") is not None:
        plan.append("N_s")
    if props.get("static_baseline_mode") is not None:
        plan.append("N_B")
    return list(OrderedDict.fromkeys(plan))


def reference_modes_for(cid, tid):
    if tid in ("N_s", "N_B"):
        return ["formal_missing_independent_reference", "in_sample_control"]
    return ["not_applicable"]


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = list(fieldnames or rows[0].keys())
    seen = set(fields)
    if fieldnames is None:
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    fields.append(k)
                    seen.add(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def _read_csv_if(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sha256_file(path):
    return SD.sha256_file(path) if os.path.exists(path) else None


def _build_encoder_config(args):
    return ENC.merge_encoder_config({
        "latent_dim": int(args.encoder_latent_dim),
        "temporal_hidden": int(args.encoder_temporal_hidden),
        "temporal_hidden2": int(args.encoder_temporal_hidden2),
        "spatial_hidden": int(args.encoder_spatial_hidden),
        "static_hidden": int(args.encoder_static_hidden),
        "decoder_channels": int(args.encoder_decoder_channels),
        "batch_size": int(args.encoder_batch_size),
        "max_epochs": int(args.encoder_max_epochs),
        "max_steps_per_epoch": int(args.encoder_max_steps_per_epoch),
        "lr": float(args.encoder_lr),
        "weight_decay": float(args.encoder_weight_decay),
        "early_stop_patience": int(args.encoder_early_stop_patience),
        "optimizer": "adam",
        "loss_continuous": "mse",
        "loss_binary": "bce_with_logits",
        "lowdim_mode": str(args.lowdim_mode),
        "selection_metric": "source_common_val_reconstruction_loss",
        "labels_used_for_encoder_fit": False,
    })


def _build_readout_config(args):
    return EV.merge_readout_config({
        "steps": int(args.readout_steps),
        "lr": float(args.readout_lr),
        "weight_decay": float(args.readout_weight_decay),
        "eval_every": int(args.readout_eval_every),
        "seed": int(args.seed),
        "nonlinear_readout": bool(not args.no_nonlinear_readout),
        "mlp_steps": int(args.readout_steps),
        "mlp_lr": float(args.readout_lr),
        "labels_used_for_test": False,
        "no_input_prior_source": "common_source_train_labels",
    })


def _restore_check(tid, cid, res, item, mask_v):
    out = {
        "native_restoration_checked": False,
        "native_restoration_exact": None,
        "native_restoration_max_abs_error": None,
        "native_restoration_note": None,
    }
    if res.get("X_tilde") is None:
        out["native_restoration_note"] = "X_tilde unavailable"
        return out
    try:
        rst = TT.restore_treatment(
            tid, cid, res["X_tilde"], res.get("refs") or {},
            res.get("V_tilde"), spec=item["spec"])
        out["native_restoration_checked"] = True
        out["native_restoration_exact"] = (
            bool(rst.get("exact")) if isinstance(rst, dict) else None)
        recX = rst.get("X") if isinstance(rst, dict) else None
        if recX is not None:
            orig = np.asarray(item["X"])
            recX = np.asarray(recX)
            if recX.shape == orig.shape:
                diff = np.abs(recX.astype(np.float64) -
                              orig.astype(np.float64))
                m = np.asarray(mask_v, dtype=bool).reshape(orig.shape)
                good = m & np.isfinite(diff)
                out["native_restoration_max_abs_error"] = (
                    float(diff[good].max()) if good.any() else 0.0)
            else:
                out["native_restoration_note"] = (
                    f"restored shape {recX.shape} != original {orig.shape}")
    except Exception as exc:
        out["native_restoration_note"] = f"restore_exception: {exc}"
    return out


def _reference_provenance_fields(rel_entry):
    status = rel_entry.get("status")
    is_missing = status == "missing_reference"
    ver = rel_entry.get("verification") or {}
    if is_missing:
        content_ok = bool(
            ver.get("B_generated") is False and
            ver.get("V_B_generated") is False and
            ver.get("s_n_generated") is False)
    else:
        content_ok = bool(
            all(v is not False for k, v in ver.items()
                if k.endswith(("_matches", "_matches_session", "_finite"))) and
            ver.get("instance_id_matches") and
            ver.get("dataset_matches") and
            ver.get("subject_matches") and
            ver.get("frame_start_matches_session") and
            ver.get("frame_end_matches_session") and
            ver.get("time_start_matches_session") and
            ver.get("time_end_matches_session") and
            ver.get("s_n_matches_session") and
            ver.get("B_finite"))
    return {
        "reference_selection_status": status,
        "reference_missing_reference": bool(is_missing),
        "reference_missing_reason": rel_entry.get("missing_reason"),
        "reference_array_key": rel_entry.get("array_key"),
        "reference_frame_start": rel_entry.get("frame_start"),
        "reference_frame_end": rel_entry.get("frame_end"),
        "reference_time_start_s": rel_entry.get("time_start_s"),
        "reference_time_end_s": rel_entry.get("time_end_s"),
        "reference_s_n": rel_entry.get("s_n"),
        "reference_B_shape": json.dumps(rel_entry.get("B_shape")),
        "reference_layout": json.dumps(rel_entry.get("layout")),
        "reference_B_present": rel_entry.get("B") is not None,
        "reference_V_B_present": rel_entry.get("V_B") is not None,
        "reference_s_n_present": rel_entry.get("s_n") is not None,
        "reference_b_k_generated": False,
        "reference_content_verification_ok": content_ok,
        "reference_verification": json.dumps(ver, ensure_ascii=False,
                                             sort_keys=True),
        "reference_source_file": (rel_entry.get("source_paths") or {}).get(
            "reference_fields_npz"),
        "reference_independent_of_instance": False,
        "reference_formal_independent_static_reference": False,
    }


def _treatment_status_summary(entries):
    statuses = sorted({str(e.get("treatment_status")) for e in entries})
    if len(statuses) == 1:
        return statuses[0]
    if set(statuses).issubset(set(TT.EVALUABLE_TREATMENT_STATUSES)):
        return "evaluable_mixed:" + "+".join(statuses)
    if "missing_reference" in statuses:
        others = [s for s in statuses if s != "missing_reference"]
        if not others:
            return "missing_reference"
        return "mixed_missing_reference_and_" + "_".join(others)
    return "+".join(statuses)


def _reference_protocol_for_stage(tid, mode, entries):
    if tid in ("N_s", "N_B"):
        if mode == "formal_missing_independent_reference":
            return RR.PROTOCOL_FORMAL_MISSING
        avail = sum(
            1 for e in entries
            if e.get("reference_selection_status") == "available")
        miss = sum(
            1 for e in entries
            if e.get("reference_selection_status") == "missing_reference")
        if avail > 0:
            return RR.PROTOCOL_IN_SAMPLE_REL_QS
        if miss > 0:
            return RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING
        return RR.PROTOCOL_IN_SAMPLE_REL_QS
    return RR.PROTOCOL_NOT_APPLICABLE


def _make_fold_encoder_metadata(encoder_config, readout_config, device, seed):
    return {
        "schema": RESULT_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": int(SPECS.DEFAULT_TARGET_T),
        "encoder_config": dict(encoder_config),
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "readout_config": dict(readout_config),
        "device": str(device),
        "seed": int(seed),
        "pca_removed_as_main_encoder": True,
        "legacy_block16_mean_features_used": False,
        "legacy_pca_linear_used_as_main_encoder": False,
        "encoder_fit_labels_excluded": True,
        "encoder_frozen_before_readout": True,
        "adaptation_loss_separate_from_encoder_recon": True,
        "encoder_object_structure_templates": {
            "spatiotemporal_field": "SpatioTemporalEncoder "
                                    "(per-frame spatial CNN + temporal Conv1d)",
            "time_curve": "TimeCurveEncoder (temporal CNN/TCN)",
            "static_field_or_event_map": "StaticFieldEncoder "
                                         "(small spatial CNN)",
            "low_dim": "LowDimEncoder identity retain (main reference); "
                       "optional learned MLP compression reported separately",
        },
    }


def process_fold(dataset, fold_id, args, out_dir, cache_root, split_dir,
                  project_root, feature_cache_dir, feature_cache_index,
                  encoder_config=None, readout_config=None):
    t_fold = time.time()
    encoder_config = encoder_config or _build_encoder_config(args)
    readout_config = readout_config or _build_readout_config(args)
    device = str(getattr(args, "device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    cache_dir = os.path.join(cache_root, f"T{int(args.T)}", dataset)
    cache = SD.SequenceCache(cache_dir)
    split_file = os.path.join(split_dir, f"{dataset}_split.json")
    spec = SS.load_bound_sequence_split(split_file, cache, verify=True)
    binding = SS.validate_split_against_cache(spec, cache)
    fold = next((f for f in spec["folds"]
                 if int(f["fold"]) == int(fold_id)), None)
    if fold is None:
        raise ValueError(f"{dataset}: fold {fold_id} not in split spec")
    train_idx = [int(i) for i in fold["train_indices"]]
    val_idx = [int(i) for i in fold["val_indices"]]
    test_idx = [int(i) for i in fold["test_indices"]]
    if set(train_idx) & set(val_idx) or \
            (set(train_idx) | set(val_idx)) & set(test_idx):
        raise ValueError(f"{dataset} fold {fold_id}: leakage detected")
    labels_all = np.asarray(cache.meta["y"], dtype=np.int64)
    if args.max_instances_per_split is not None:
        max_n = int(args.max_instances_per_split)
        train_idx = BL.select_balanced_subset(
            train_idx, labels_all, max_n, int(args.seed))
        val_idx = BL.select_balanced_subset(
            val_idx, labels_all, max_n, int(args.seed))
        test_idx = BL.select_balanced_subset(
            test_idx, labels_all, max_n, int(args.seed))
    if not train_idx or not val_idx or not test_idx:
        raise ValueError(
            f"{dataset} fold {fold_id}: empty split side "
            f"(train={len(train_idx)}, val={len(val_idx)}, "
            f"test={len(test_idx)})")
    all_indices = [(int(i), "train") for i in train_idx] + \
                  [(int(i), "val") for i in val_idx] + \
                  [(int(i), "test") for i in test_idx]
    expected_side_counts = {
        "train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}
    ids_all = [str(x) for x in cache.meta["instance_id"]]
    source_id_set = {ids_all[i] for i, s in all_indices
                     if s in ("train", "val")}
    test_id_set = {ids_all[i] for i, s in all_indices if s == "test"}
    if source_id_set & test_id_set:
        raise ValueError(f"{dataset} fold {fold_id}: source/test id overlap")
    rec_info = SD.build_instance_records(dataset, project_root,
                                         include_excluded=False)
    rec_by_id = {r["instance_id"]: r for r in rec_info["included"]}
    missing_recs = sorted({ids_all[i] for i, _ in all_indices} -
                          set(rec_by_id.keys()))
    if missing_recs:
        raise ValueError(f"{dataset} fold {fold_id}: native records missing "
                         f"for {missing_recs[:5]}")
    class_names = [str(c) for c in cache.classes]
    held = fold.get("held_out_identity") or {}
    held_identity = (held.get("subject") if held.get("subject") is not None
                     else f"session_fold_{held.get('fold', fold_id)}")
    components = list(args.components)
    unknown = [c for c in components
               if c not in SC.REPRESENTATIVE_COMPONENTS]
    if unknown:
        raise ValueError(f"Folds requested components outside representative "
                         f"set: {unknown}")

    # Validated positive-space relative reference index (read-only).
    rel_index = RR.BilateralSupportRelativeReferenceIndex(
        output_dir=getattr(args, "relative_reference_dir", None),
        project_root=project_root, verify=True)
    reference_selections = []
    reference_selection_agg = {"available": 0, "missing_reference": 0,
                               "verified_available": 0,
                               "verified_missing": 0}

    combo_records = OrderedDict()
    for cid in components:
        for tid in planned_treatments(cid):
            for mode in reference_modes_for(cid, tid):
                combo_records[(cid, tid, mode)] = []
    identity_agg = OrderedDict()
    any_identity_failed = False
    t0_comp = time.time()
    for k, (gi, side) in enumerate(all_indices):
        iid = ids_all[gi]
        rec = rec_by_id[iid]
        loaded = SD.load_native_sequence(rec, project_root)
        nm = loaded["meta"]
        comps, ctx_native, sensor, refs = SC.compute_native_components(
            loaded, component_ids=components, dataset=dataset,
            project_root=project_root)
        identities = SC.check_native_physical_identities(
            comps, loaded, sensor)
        for name, chk in identities.items():
            if not isinstance(chk, dict) or "passed" not in chk:
                continue
            ag = identity_agg.setdefault(name, {
                "n_instances_checked": 0, "n_passed": 0,
                "max_rel_error": None, "max_abs_error": None})
            ag["n_instances_checked"] += 1
            if chk.get("passed"):
                ag["n_passed"] += 1
            else:
                any_identity_failed = True
            for key in ("max_rel_error", "max_abs_error"):
                v = chk.get(key)
                if v is not None and np.isfinite(v):
                    ag[key] = (float(v) if ag[key] is None
                               else max(ag[key], float(v)))
        rel_entry = rel_index.lookup(dataset, iid)
        sel_record = RR.entry_to_selection_record(rel_entry)
        sel_record["fold"] = int(fold_id)
        reference_selections.append(sel_record)
        if rel_entry["status"] == "available":
            reference_selection_agg["available"] += 1
            if bool(sel_record.get("verification_ok")):
                reference_selection_agg["verified_available"] += 1
        else:
            reference_selection_agg["missing_reference"] += 1
            if bool(sel_record.get("verification_ok")):
                reference_selection_agg["verified_missing"] += 1
        ref_fields = _reference_provenance_fields(rel_entry)

        # Fixed spatial region mask for N_H (deterministic, shared across
        # instances of the dataset).
        rm = sensor.get("region_masks")
        if rm is not None and np.asarray(rm).ndim == 3:
            rm_arr = np.asarray(rm, dtype=bool)
            nh_mask = rm_arr[-1]
            rnames = sensor.get("region_names") or []
            nh_region_name = (str(rnames[-1]) if len(rnames) == len(rm_arr)
                              else f"region_{len(rm_arr) - 1}")
            nh_region_source = "sensor_config_region_masks_last_region"
        else:
            ff_shape = np.shape(comps[components[0]]["X"])
            H_sp, W_sp = int(ff_shape[-2]), int(ff_shape[-1])
            nh_mask = np.zeros((H_sp, W_sp), dtype=bool)
            nh_mask[:, W_sp // 2:] = True
            nh_region_name = "fixed_last_half_columns"
            nh_region_source = "fallback_spatial_half_columns"

        neutral_ctx = SC.build_treatment_context(
            loaded, sensor, reference=None, reference_protocol=None)
        if rel_entry["status"] == "available":
            rel_ctx = SC.build_treatment_context(
                loaded, sensor, reference=rel_entry["reference"],
                reference_protocol=RR.PROTOCOL_IN_SAMPLE_REL_QS)
        else:
            rel_ctx = SC.build_treatment_context(
                loaded, sensor, reference=rel_entry["reference"],
                reference_protocol=RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING)
        split_group = rec.get("split_group", rec["instance_id"])
        label = int(cache.meta["y"][gi])
        for cid in components:
            item = comps[cid]
            spec_item = item["spec"]
            policy = SC.component_adaptation_policy(cid, spec_item)
            native_shape = list(np.shape(item["X"]))
            for tid in planned_treatments(cid):
                for mode in reference_modes_for(cid, tid):
                    if mode == "not_applicable":
                        ctx = neutral_ctx
                        ref_protocol = RR.PROTOCOL_NOT_APPLICABLE
                        analysis_label = "protocol_treatment"
                        entry_ref_fields = dict(ref_fields)
                        entry_ref_fields.update({
                            "reference_selection_status":
                                "not_applicable_no_reference_used",
                            "reference_missing_reference": False,
                            "reference_missing_reason": None,
                            "reference_treatment_requires_static_reference":
                                False,
                        })
                    elif mode == "formal_missing_independent_reference":
                        ctx = neutral_ctx
                        ref_protocol = RR.PROTOCOL_FORMAL_MISSING
                        analysis_label = "formal_missing_reference"
                        entry_ref_fields = {
                            "reference_selection_status":
                                "formal_missing_independent_reference",
                            "reference_missing_reference": True,
                            "reference_missing_reason":
                                "formal_independent_static_reference_not_"
                                "available",
                            "reference_array_key": None,
                            "reference_frame_start": None,
                            "reference_frame_end": None,
                            "reference_time_start_s": None,
                            "reference_time_end_s": None,
                            "reference_s_n": None,
                            "reference_B_shape": None,
                            "reference_layout": None,
                            "reference_B_present": False,
                            "reference_V_B_present": False,
                            "reference_s_n_present": False,
                            "reference_b_k_generated": False,
                            "reference_content_verification_ok": True,
                            "reference_source_file": None,
                            "reference_independent_of_instance": False,
                            "reference_formal_independent_static_reference":
                                False,
                            "reference_treatment_requires_static_reference":
                                True,
                        }
                    else:  # in_sample_control for N_s / N_B
                        ctx = rel_ctx
                        if rel_entry["status"] == "available":
                            ref_protocol = RR.PROTOCOL_IN_SAMPLE_REL_QS
                            analysis_label = (
                                "in_sample_control_only_not_formal_reference")
                        else:
                            ref_protocol = \
                                RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING
                            analysis_label = \
                                "in_sample_control_missing_reference"
                        entry_ref_fields = dict(ref_fields)
                        entry_ref_fields[
                            "reference_treatment_requires_static_reference"] = \
                            True
                    params = None
                    if tid == "N_H":
                        params = {"region_mask": nh_mask,
                                  "region_name": nh_region_name}
                    base_entry = {
                        "instance_id": iid, "global_index": gi,
                        "split_side": side, "subject": rec.get("subject"),
                        "class_name": rec.get("class_name"), "label": label,
                        "component_id": cid, "treatment_id": tid,
                        "reference_mode": mode,
                        "analysis_label": analysis_label,
                        "control_only": bool(mode == "in_sample_control"),
                        "sample_internal_control_used":
                            bool(mode == "in_sample_control"),
                        "formal_static_reference_available":
                            False if tid in ("N_s", "N_B") else None,
                        "reference_protocol": ref_protocol,
                        "reference_is_formal_independent_static_reference":
                            False if tid in ("N_s", "N_B") else None,
                        "reference_independent_of_instance":
                            False if tid in ("N_s", "N_B") else None,
                        "control_only_reference_note": (
                            "in-sample bilateral-support relative quasi-"
                            "static control; not a formal independent static "
                            "reference" if mode == "in_sample_control" else
                            None),
                        "native_shape": json.dumps(native_shape),
                        "adaptation_policy": policy,
                        "region_name": (nh_region_name
                                        if tid == "N_H" else None),
                        "region_mask_n_cells": (int(np.sum(nh_mask))
                                                if tid == "N_H" else None),
                        "region_mask_source": (nh_region_source
                                               if tid == "N_H" else None),
                        **entry_ref_fields,
                    }
                    try:
                        res = SC.apply_sequence_treatment(
                            tid, cid, item, ctx, params=params,
                            shared_split_id=split_group,
                            reference_protocol=ref_protocol)
                    except Exception as exc:  # pragma: no cover
                        combo_records[(cid, tid, mode)].append({
                            **base_entry,
                            "treatment_status": "exception",
                            "applied": False,
                            "X_tilde": None,
                            "reason": f"exception: {exc}",
                            "adapted_available": False,
                            "adaptation_status": None,
                            "adapted_shape": None,
                            "fft_used": False,
                            "encoder_array": None,
                            "encoder_mask": None,
                            "encoder_template_info": None,
                            "encoder_data_usable": False,
                            "encoder_reason": f"exception: {exc}",
                            "feature_reason": f"exception: {exc}",
                            **{k: v for k, v in _restore_check(
                                tid, cid, {"X_tilde": None}, item,
                                np.ones(native_shape, dtype=bool)).items()},
                        })
                        continue
                    status = res.get("status")
                    applied = bool(res.get("applied"))
                    mask_v = (np.asarray(res.get("V_tilde"), dtype=bool)
                              if res.get("V_tilde") is not None
                              else np.ones(np.shape(item["X"]), dtype=bool))
                    restore = _restore_check(tid, cid, res, item, mask_v)
                    ad = None
                    encoder_array = None
                    encoder_mask = None
                    encoder_template_info = None
                    encoder_data_usable = False
                    encoder_reason = None
                    adapted_available = False
                    if res.get("X_tilde") is not None:
                        try:
                            ad = SC.adapt_component_result(
                                cid, spec_item, res["X_tilde"],
                                res["V_tilde"], nm, int(args.T),
                                compute_roundtrip=False)
                            adapted_available = bool(
                                ad.get("adapted_available"))
                            if adapted_available and \
                                    ad.get("X_adapted") is not None:
                                normd = ENC.normalize_adapted_component_data(
                                    cid, spec_item,
                                    ad.get("adaptation_policy"),
                                    ad["X_adapted"], ad.get("V_adapted"))
                                encoder_template_info = normd.get(
                                    "template_info")
                                if normd.get("usable"):
                                    encoder_array = normd["array"]
                                    encoder_mask = normd["mask"]
                                    encoder_data_usable = True
                                else:
                                    encoder_reason = normd.get("reason")
                            else:
                                encoder_reason = (ad.get("reason") or
                                                  ad.get("status"))
                        except Exception as exc:  # pragma: no cover
                            encoder_reason = f"adapt_exception: {exc}"
                    else:
                        encoder_reason = (res.get("reason") or
                                          f"status_{status}_without_X_tilde")
                    if not encoder_data_usable and encoder_reason is None:
                        encoder_reason = "encoder_data_unavailable"
                    entry = {
                        **base_entry,
                        "treatment_status": status,
                        "applied": applied,
                        "reason": res.get("reason"),
                        "adapted_available": adapted_available,
                        "adaptation_status":
                            ad.get("status") if ad else None,
                        "adaptation_policy":
                            ad.get("adaptation_policy") if ad else policy,
                        "adapted_shape": (
                            json.dumps(ad.get("adapted_shape"))
                            if ad and ad.get("adapted_shape") is not None
                            else None),
                        "fft_used": ad.get("fft_used") if ad else False,
                        "encoder_array": encoder_array,
                        "encoder_mask": encoder_mask,
                        "encoder_template_info": encoder_template_info,
                        "encoder_data_usable": bool(encoder_data_usable),
                        "encoder_reason": encoder_reason,
                        "feature_reason": encoder_reason,
                        "reference_protocol": res.get(
                            "reference_protocol", ref_protocol),
                        "reference_is_formal_independent_static_reference":
                            res.get(
                                "reference_is_formal_independent_static_"
                                "reference"),
                        "reference_independent_of_instance":
                            res.get("reference_independent_of_instance"),
                        **restore,
                    }
                    # Preserve explicit missing-reference provenance even if
                    # treatment-level metadata differs.
                    entry.update(entry_ref_fields)
                    combo_records[(cid, tid, mode)].append(entry)
        if (k + 1) % 20 == 0:
            print(json.dumps({
                "dataset": dataset, "fold": int(fold_id),
                "processed_instances": k + 1,
                "total_instances": len(all_indices),
                "split_side": side,
                "elapsed_sec": round(time.time() - t0_comp, 1),
            }, ensure_ascii=False), flush=True)

    fold_dir = os.path.join(out_dir, dataset, f"fold_{int(fold_id)}")
    os.makedirs(fold_dir, exist_ok=True)
    ref_sel_csv = os.path.join(fold_dir, "reference_selections.csv")
    ref_sel_json = os.path.join(fold_dir, "reference_selections.json")
    _write_csv(ref_sel_csv, reference_selections)
    SD._write_json(ref_sel_json, {
        "schema": "tactile_sequence_reference_selections/v1",
        "dataset": dataset, "fold": int(fold_id),
        "n_processed_instances": len(reference_selections),
        "counts": reference_selection_agg,
        "reference_rule": dict(RR.REFERENCE_RULE),
        "missing_reference_rule": dict(RR.MISSING_REFERENCE_RULE),
        "selections": reference_selections,
    })

    # Analyze combos with identical common before/after subsets.
    before_encoder_cache = {}
    combo_results = OrderedDict()
    predictions_rows = []
    stage1_rows_fold_list = []
    stage2_rows = []
    common_subsets_file_records = []
    feature_entries_fold = []
    all_common_status_records = []

    n0_key_by_cid = {cid: (cid, "N0", "not_applicable")
                     for cid in components}
    for (cid, tid, mode), entries in combo_records.items():
        before_entries = combo_records[n0_key_by_cid[cid]]
        result = EV.run_common_pair_experiment(
            (cid, tid, mode), before_entries, entries, class_names,
            encoder_config=encoder_config, readout_config=readout_config,
            device=device, seed=int(args.seed),
            expected_side_counts=expected_side_counts,
            before_encoder_cache=before_encoder_cache)
        combo_results[(cid, tid, mode)] = result
        summary = result["common_summary"]
        flat = result["flat_metrics"]
        common_ids = result["common_ids"]
        status_ok = result["status"] == "ok"

        # Record common-subset identities/hashes inside the fold file.
        common_subsets_file_records.append({
            "component_id": cid, "treatment_id": tid,
            "reference_mode": mode, "status": result["status"],
            "skip_reason": result.get("skip_reason"),
            "common_summary": summary,
            "common_ids": common_ids,
            "branch_input_subsets": result.get("branch_input_subsets"),
            "identity_reused": result.get("identity_reused"),
            "identity_exact_match": result.get("identity_exact_match"),
            "identity_max_abs_diff": result.get("identity_max_abs_diff"),
        })
        all_common_status_records.append({
            "dataset": dataset, "fold": int(fold_id),
            "component_id": cid, "treatment_id": tid,
            "reference_mode": mode, "status": result["status"],
            "skip_reason": result.get("skip_reason"),
            "treatment_status_summary": _treatment_status_summary(entries),
            "common_train_n": summary["train"]["n_common"],
            "common_val_n": summary["val"]["n_common"],
            "common_test_n": summary["test"]["n_common"],
            "common_train_coverage_of_split":
                summary["train"]["common_coverage_of_expected_split"],
            "common_val_coverage_of_split":
                summary["val"]["common_coverage_of_expected_split"],
            "common_test_coverage_of_split":
                summary["test"]["common_coverage_of_expected_split"],
            "n_entries_after_missing_reference": int(sum(
                1 for e in entries
                if str(e.get("treatment_status")) == "missing_reference")),
            "n_entries_after_adapted_unavailable": int(sum(
                1 for e in entries
                if not bool(e.get("adapted_available")))),
        })

        # Build paired prediction rows on the common support (linear
        # readout, after branch main; before branch alongside).
        before_entries_map_by_side = {}
        after_entries_map_by_side = {}
        if status_ok and result.get("branches") is not None:
            before_b = result["branches"]["before"]
            after_b = result["branches"]["after"]
            before_lin = result["branches"]["before_readouts"]["linear"]
            after_lin = result["branches"]["after_readouts"]["linear"]
            for side in EV.SIDES:
                ids_side = common_ids[side]
                before_entries_map = {
                    e["instance_id"]: e for e in before_b[f"{side}_entries"]}
                after_entries_map = {
                    e["instance_id"]: e for e in after_b[f"{side}_entries"]}
                before_entries_map_by_side[side] = before_entries_map
                after_entries_map_by_side[side] = after_entries_map
                if not ids_side:
                    continue
                labels_side = after_b[f"labels_{side}"]
                pred_b = before_lin[f"pred_{side}"]
                pred_a = after_lin[f"pred_{side}"]
                probs_b = before_lin[f"probs_{side}"]
                probs_a = after_lin[f"probs_{side}"]
                for j, iid in enumerate(ids_side):
                    ae = after_entries_map[iid]
                    be = before_entries_map[iid]
                    tl = int(labels_side[j])
                    pb = int(pred_b[j])
                    pa = int(pred_a[j])
                    predictions_rows.append({
                        "dataset": dataset, "fold": int(fold_id),
                        "component_id": cid, "treatment_id": tid,
                        "reference_mode": mode,
                        "analysis_label": ae.get("analysis_label"),
                        "split_side": side,
                        "global_index": int(ae["global_index"]),
                        "instance_id": iid,
                        "subject": ae.get("subject"),
                        "class_name": ae.get("class_name"),
                        "true_label": tl,
                        "before_pred_label": pb,
                        "before_pred_class_name":
                            class_names[pb] if 0 <= pb < len(class_names)
                            else "",
                        "before_prob_true_class": (
                            float(probs_b[j, tl]) if probs_b.size and
                            0 <= tl < probs_b.shape[1] else None),
                        "after_pred_label": pa,
                        "pred_label": pa,
                        "pred_class_name":
                            class_names[pa] if 0 <= pa < len(class_names)
                            else "",
                        "after_prob_true_class": (
                            float(probs_a[j, tl]) if probs_a.size and
                            0 <= tl < probs_a.shape[1] else None),
                        "prob_true_class": (
                            float(probs_a[j, tl]) if probs_a.size and
                            0 <= tl < probs_a.shape[1] else None),
                        "treatment_status": ae.get("treatment_status"),
                        "reference_protocol": ae.get("reference_protocol"),
                        "reference_selection_status":
                            ae.get("reference_selection_status"),
                        "common_subset_member": True,
                        "outer_test_used_for_model_selection": False,
                        "test_label_used_for_fit_or_selection": False,
                    })

        # Feature cache npz per combo (compact embeddings + common subset).
        cdir = os.path.join(feature_cache_dir, dataset,
                            f"fold_{int(fold_id)}")
        os.makedirs(cdir, exist_ok=True)
        fname = f"{safe_id(cid)}__{safe_id(tid)}__{mode}.npz"
        fpath = os.path.join(cdir, fname)
        cache_arrays = {"metadata_json": np.asarray(json.dumps({
            "schema": FEATURE_CACHE_SCHEMA,
            "dataset": dataset, "fold": int(fold_id),
            "component_id": cid, "treatment_id": tid,
            "reference_mode": mode, "status": result["status"],
            "skip_reason": result.get("skip_reason"),
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
            "common_summary": summary,
        }, ensure_ascii=False))}
        for side in EV.SIDES:
            ids_side = common_ids[side]
            cache_arrays[f"common_{side}_instance_id"] = np.asarray(
                ids_side, dtype="<U160")
            cache_arrays[f"common_{side}_global_index"] = np.asarray(
                [int(after_entries_map_by_side[side][iid]["global_index"])
                 for iid in ids_side] if status_ok else [],
                dtype=np.int64)
            if status_ok:
                after_b = result["branches"]["after"]
                before_b = result["branches"]["before"]
                cache_arrays[f"common_{side}_label"] = np.asarray(
                    after_b[f"labels_{side}"], dtype=np.int64)
                cache_arrays[f"embedding_before_{side}"] = np.asarray(
                    before_b[f"z_{side}"], dtype=np.float32)
                cache_arrays[f"embedding_after_{side}"] = np.asarray(
                    after_b[f"z_{side}"], dtype=np.float32)
                before_lin = result["branches"]["before_readouts"]["linear"]
                after_lin = result["branches"]["after_readouts"]["linear"]
                cache_arrays[f"prob_before_{side}"] = np.asarray(
                    before_lin[f"probs_{side}"], dtype=np.float32)
                cache_arrays[f"prob_after_{side}"] = np.asarray(
                    after_lin[f"probs_{side}"], dtype=np.float32)
                cache_arrays[f"pred_before_{side}"] = np.asarray(
                    before_lin[f"pred_{side}"], dtype=np.int64)
                cache_arrays[f"pred_after_{side}"] = np.asarray(
                    after_lin[f"pred_{side}"], dtype=np.int64)
            else:
                cache_arrays[f"common_{side}_label"] = np.zeros(
                    (0,), dtype=np.int64)
                cache_arrays[f"embedding_before_{side}"] = np.zeros(
                    (0, 0), dtype=np.float32)
                cache_arrays[f"embedding_after_{side}"] = np.zeros(
                    (0, 0), dtype=np.float32)
        np.savez(fpath, **cache_arrays)
        n_avail_cache = int(sum(len(common_ids[s]) for s in EV.SIDES))
        try:
            feature_dim = int(flat.get("after_encoder_latent_dim")
                              or 0)
        except (TypeError, ValueError):
            feature_dim = 0
        feature_cache_index.append({
            "dataset": dataset, "fold": int(fold_id),
            "component_id": cid, "treatment_id": tid,
            "reference_mode": mode, "path": fpath,
            "status": result["status"],
            "n_common_available": n_avail_cache,
            "feature_dim": feature_dim,
            "keys": sorted(cache_arrays.keys()),
            "task_version": SPECS.TASK_VERSION,
            "split_hash": spec.get("split_hash"),
            "target_T": int(args.T),
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
            "common_train_n": summary["train"]["n_common"],
            "common_val_n": summary["val"]["n_common"],
            "common_test_n": summary["test"]["n_common"],
        })

        # Aggregate treatment/reference fields for stage rows.
        protocol_counts = Counter(
            str(e.get("reference_protocol")) for e in entries)
        ref_sel_counts = Counter(
            str(e.get("reference_selection_status")) for e in entries)
        status_counts = OrderedDict(
            (k, v) for k, v in sorted(Counter(
                str(e.get("treatment_status")) for e in entries).items()))
        first_adapted = next(
            (e for e in entries if e.get("adapted_shape") is not None),
            entries[0] if entries else {})
        common_all_set = set(str(x) for x in result.get(
            "common_all_ids", []))
        common_entries = [e for e in entries
                          if str(e["instance_id"]) in common_all_set]
        restoration_checked = [
            e for e in common_entries if e.get("native_restoration_checked")]
        restoration_exact = [
            e for e in restoration_checked
            if e.get("native_restoration_exact")]
        restoration_errs = [
            float(e["native_restoration_max_abs_error"])
            for e in restoration_checked
            if e.get("native_restoration_max_abs_error") is not None and
            np.isfinite(e["native_restoration_max_abs_error"])]
        protocol_stage = _reference_protocol_for_stage(tid, mode, entries)
        if tid in ("N_s", "N_B"):
            analysis_label = (
                "formal_missing_reference"
                if mode == "formal_missing_independent_reference"
                else "in_sample_control_only_not_formal_reference")
            control_only = bool(mode == "in_sample_control")
            formal_ref_available = False
            ref_is_formal = False
            ref_indep = False
        else:
            analysis_label = "protocol_treatment"
            control_only = False
            formal_ref_available = None
            ref_is_formal = None
            ref_indep = None

        # Common metadata fields shared by stage1/stage2 rows.
        common_flat = {
            "n_train_expected": expected_side_counts["train"],
            "n_val_expected": expected_side_counts["val"],
            "n_test_expected": expected_side_counts["test"],
            "n_common_train": summary["train"]["n_common"],
            "n_common_val": summary["val"]["n_common"],
            "n_common_test": summary["test"]["n_common"],
            "n_common_all": int(summary.get("all_common_n", 0)),
            "common_all_ids_hash": summary.get("all_common_ids_hash"),
            "common_status": result["status"],
            "metrics_status": flat.get("metrics_status"),
            "skip_reason": result.get("skip_reason"),
            "common_subsets_file": os.path.join(
                fold_dir, "common_subsets.json"),
            "outer_test_evaluated": bool(
                result.get("outer_test_evaluated", False)),
            "outer_test_excluded": False,
            "outer_test_used_for_model_selection": False,
            "outer_test_used_for_encoder_fit": False,
            "test_labels_used_for_fit_or_selection": False,
            "encoder_labels_used_for_fit": False,
            "model_fit_source_domain_only": True,
            "common_branch_subsets_identical": all(
                bool(result.get("branch_input_subsets", {}).get(side, {}).get(
                    "before_equals_after", result.get("status") != "ok"))
                for side in EV.SIDES),
            "seed": int(args.seed),
            "device": str(device),
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
            "readout_type": "linear_probe_on_frozen_component_embedding_"
                            "equal_instance_ce",
            "readout_steps": int(readout_config.get("steps")),
            "readout_lr": float(readout_config.get("lr")),
            "readout_weight_decay": float(
                readout_config.get("weight_decay")),
            "readout_selection": "common_source_val_ce",
            "readout_encoder_frozen": True,
            "nonlinear_readout_evaluated": bool(
                flat.get("after_mlp_readout_evaluated")),
            "adaptation_loss_separate_from_encoder_recon": True,
            "encoder_input_is_adapted": True,
        }
        for side in EV.SIDES:
            s = summary[side]
            common_flat.update({
                f"n_{side}_entries": s["n_before_entries"],
                f"n_{side}_before_usable": s["n_before_usable"],
                f"n_{side}_after_usable": s["n_after_usable"],
                f"n_{side}_before_only_usable": s["n_before_only_usable"],
                f"n_{side}_after_only_usable": s["n_after_only_usable"],
                f"common_{side}_coverage_of_split":
                    s["common_coverage_of_expected_split"],
                f"common_{side}_coverage_of_before_usable":
                    s["common_coverage_of_before_usable"],
                f"common_{side}_coverage_of_after_usable":
                    s["common_coverage_of_after_usable"],
                f"common_{side}_ids_hash": s["common_ids_hash"],
                f"common_{side}_before_usable_ids_hash":
                    s["before_usable_ids_hash"],
                f"common_{side}_after_usable_ids_hash":
                    s["after_usable_ids_hash"],
                f"common_{side}_before_equals_after": True,
                f"common_{side}_before_exclusion_reasons":
                    json.dumps(s["before_exclusion_reason_counts"],
                               ensure_ascii=False),
                f"common_{side}_after_exclusion_reasons":
                    json.dumps(s["after_exclusion_reason_counts"],
                               ensure_ascii=False),
                f"common_{side}_exclusion_reasons":
                    json.dumps(s["common_exclusion_reason_counts"],
                               ensure_ascii=False),
            })

        row_common = {
            "dataset": dataset, "fold": int(fold_id),
            "held_out_identity": held_identity,
            "held_out_type": held.get("type"),
            "task_version": spec.get("task_version"),
            "task_card_sha256": spec.get("task_card_sha256"),
            "split_hash": spec.get("split_hash"),
            "component_id": cid,
            "source_domain_only": True,
            "n_test_excluded": 0,
            **common_flat,
        }
        stage2_row = {
            **row_common,
            "treatment_id": tid,
            "reference_mode": mode,
            "analysis_label": analysis_label,
            "control_only": control_only,
            "sample_internal_control_used":
                bool(mode == "in_sample_control"),
            "formal_static_reference_available": formal_ref_available,
            "reference_protocol": protocol_stage,
            "reference_protocol_counts": json.dumps(dict(protocol_counts),
                                                    ensure_ascii=False),
            "reference_selection_status_counts": json.dumps(
                dict(ref_sel_counts), ensure_ascii=False),
            "reference_is_formal_independent_static_reference":
                ref_is_formal,
            "reference_independent_of_instance": ref_indep,
            "reference_missing_reference_entry_count": int(sum(
                1 for e in entries
                if bool(e.get("reference_missing_reference")))),
            "treatment_status": _treatment_status_summary(entries),
            "treatment_status_counts": json.dumps(dict(status_counts),
                                                  ensure_ascii=False),
            "applied": bool(any(e.get("applied") for e in entries))
            if entries else False,
            "adapted_available": bool(any(
                e.get("adapted_available") for e in entries))
            if entries else False,
            "adaptation_status": first_adapted.get("adaptation_status"),
            "adaptation_policy": first_adapted.get("adaptation_policy"),
            "fft_used": bool(any(e.get("fft_used") for e in entries))
            if entries else False,
            "native_shape": first_adapted.get("native_shape"),
            "adapted_shape": first_adapted.get("adapted_shape"),
            "native_restoration_checked_count": len(restoration_checked),
            "native_restoration_exact_count": len(restoration_exact),
            "native_restoration_all_exact": (
                bool(len(restoration_checked) == len(common_entries) and
                     len(restoration_exact) == len(common_entries))
                if common_entries else None),
            "native_restoration_max_abs_error_max": (
                float(max(restoration_errs)) if restoration_errs else None),
            "native_restoration_stats_support": "common_before_after_support",
            "region_name": first_adapted.get("region_name"),
            "region_mask_n_cells": first_adapted.get("region_mask_n_cells"),
            "region_mask_source": first_adapted.get("region_mask_source"),
            "n_train_available": summary["train"]["n_after_usable"],
            "n_val_available": summary["val"]["n_after_usable"],
            "n_test_available": summary["test"]["n_after_usable"],
            "n_train_missing": int(
                summary["train"]["n_before_entries"] -
                summary["train"]["n_after_usable"]),
            "n_val_missing": int(
                summary["val"]["n_before_entries"] -
                summary["val"]["n_after_usable"]),
            "n_test_missing": int(
                summary["test"]["n_before_entries"] -
                summary["test"]["n_after_usable"]),
            "adaptation_status_counts": json.dumps(dict(Counter(
                str(e.get("adaptation_status")) for e in entries)),
                ensure_ascii=False),
            "feature_reason_counts": json.dumps(dict(Counter(
                str(e.get("encoder_reason") or e.get("feature_reason"))
                for e in entries if e.get("encoder_array") is None)),
                ensure_ascii=False),
            "feature_dim": flat.get("after_encoder_latent_dim"),
            "n_outer_test_common_evaluable": summary["test"]["n_common"],
            "n_test_used": len(test_idx),
            "adaptation_loss_note": (
                "encoder consumes length-adapted component A_k(N_a(X_k)) at "
                "fixed target_T; native derivation/adaptation error (FFT "
                "resample, nearest mask, or no temporal expansion) is not "
                "part of the self-reconstruction loss and is recorded "
                "separately"),
            "encoder_templates_and_config": json.dumps({
                "before_template": flat.get("before_encoder_template"),
                "after_template": flat.get("after_encoder_template"),
                "input_shape": flat.get("after_encoder_input_shape"),
                "latent_dim": flat.get("after_encoder_latent_dim"),
                "n_parameters": flat.get("after_encoder_n_parameters"),
                "loss_type": flat.get("after_encoder_loss_type"),
                "learned_compression":
                    flat.get("after_encoder_learned_compression"),
                "identity_retain":
                    flat.get("after_encoder_identity_retain"),
                "preserves_temporal_order":
                    flat.get("after_encoder_preserves_temporal_order"),
                "time_length": flat.get("after_encoder_time_length"),
            }, ensure_ascii=False),
            "identity_reused": bool(result.get("identity_reused")),
            "identity_exact_match": result.get("identity_exact_match"),
            "identity_max_abs_diff": result.get("identity_max_abs_diff"),
            **flat,
        }
        stage2_rows.append(stage2_row)

        if tid == "N0" and mode == "not_applicable":
            first_entry = next(
                (e for e in entries if e.get("adapted_shape") is not None),
                entries[0] if entries else {})
            feature_dim = flat.get("after_encoder_latent_dim")
            stage1_row = {
                **row_common,
                "component_id": cid,
                "target_T": int(args.T),
                "adaptation_policy": first_entry.get("adaptation_policy"),
                "native_shape": first_entry.get("native_shape"),
                "adapted_shape": first_entry.get("adapted_shape"),
                "outer_test_excluded": False,
                "outer_test_evaluated": bool(
                    result.get("outer_test_evaluated", False)),
                "n_test_excluded": 0,
                "n_test_used": len(test_idx),
                "n_outer_test_common_evaluable":
                    summary["test"]["n_common"],
                "n_train_available": summary["train"]["n_after_usable"],
                "n_val_available": summary["val"]["n_after_usable"],
                "n_test_available": summary["test"]["n_after_usable"],
                "n_train_missing": int(
                    summary["train"]["n_before_entries"] -
                    summary["train"]["n_after_usable"]),
                "n_val_missing": int(
                    summary["val"]["n_before_entries"] -
                    summary["val"]["n_after_usable"]),
                "n_test_missing": int(
                    summary["test"]["n_before_entries"] -
                    summary["test"]["n_after_usable"]),
                "feature_dim": feature_dim,
                "feature_l2_norm_train_mean": None,
                "feature_l2_norm_val_mean": None,
                "native_physical_identity_checks_all_passed":
                    not any_identity_failed,
                "adaptation_status_counts": json.dumps(dict(Counter(
                    str(e.get("adaptation_status")) for e in entries)),
                    ensure_ascii=False),
                "feature_reason_counts": json.dumps(dict(Counter(
                    str(e.get("encoder_reason") or e.get("feature_reason"))
                    for e in entries if e.get("encoder_array") is None)),
                    ensure_ascii=False),
                "adaptation_loss_note": stage2_row["adaptation_loss_note"],
                "encoder_templates_and_config":
                    stage2_row["encoder_templates_and_config"],
                "identity_reused": bool(result.get("identity_reused")),
                "identity_exact_match": result.get("identity_exact_match"),
                "identity_max_abs_diff": result.get("identity_max_abs_diff"),
                **flat,
            }
            stage1_rows_fold_list.append(stage1_row)

    # write outputs per fold
    _write_csv(os.path.join(fold_dir, "predictions.csv"), predictions_rows)
    _write_csv(os.path.join(fold_dir, "stage1_summary.csv"),
               stage1_rows_fold_list)
    _write_csv(os.path.join(fold_dir, "stage2_treatment_pairs.csv"),
               stage2_rows)
    _write_csv(os.path.join(fold_dir, "common_subset_coverage.csv"),
               all_common_status_records)
    common_subsets_path = os.path.join(fold_dir, "common_subsets.json")
    SD._write_json(common_subsets_path, {
        "schema": "tactile_sequence_component_common_subsets/v1",
        "dataset": dataset, "fold": int(fold_id),
        "split_hash": spec.get("split_hash"),
        "rule": (
            "common subset per side = instances where before (N0) and after "
            "(treatment) both have evaluable treatment status in "
            f"{TT.EVALUABLE_TREATMENT_STATUSES}, adapted output available, "
            "and usable finite encoder data with non-empty valid support; "
            "same ordered instance list feeds both branch encoders/readouts; "
            "identity treatments reuse before result after numeric match"),
        "records": common_subsets_file_records,
    })
    phys_identity_path = os.path.join(
        fold_dir, "physical_identity_checks.json")
    SD._write_json(phys_identity_path, {
        "dataset": dataset, "fold": int(fold_id),
        "task_version": SPECS.TASK_VERSION,
        "all_passed": not any_identity_failed,
        "checks": {k: {**v, "all_passed": bool(
            v["n_passed"] == v["n_instances_checked"]) }
            for k, v in identity_agg.items()},
        "n_instances_checked": len(all_indices),
        "split_sides_checked": ["train", "val", "test"],
        "note": "native-time-axis physical identities checked per instance "
                "before length adaptation (all processed fold instances)",
    })
    ref_prov = rel_index.provenance_summary()
    ref_prov_fold = {
        "schema": REFERENCE_PROVENANCE_SCHEMA,
        "dataset": dataset, "fold": int(fold_id),
        "reference_protocol": RR.PROTOCOL_IN_SAMPLE_REL_QS,
        "reference_protocol_missing":
            RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
        "formal_missing_protocol": RR.PROTOCOL_FORMAL_MISSING,
        "independent_of_instance": False,
        "formal_independent_static_reference": False,
        "old_full_instance_mean_reference_used": False,
        "selection_counts_in_this_fold": reference_selection_agg,
        "selections_file_csv": ref_sel_csv,
        "selections_file_json": ref_sel_json,
        "source": ref_prov,
        "rule": dict(RR.REFERENCE_RULE),
        "missing_reference_rule": dict(RR.MISSING_REFERENCE_RULE),
    }
    SD._write_json(os.path.join(fold_dir, "reference_provenance.json"),
                   ref_prov_fold)
    enc_meta = _make_fold_encoder_metadata(
        encoder_config, readout_config, device, int(args.seed))
    fold_result = {
        "schema": RESULT_SCHEMA,
        "dataset": dataset,
        "fold": int(fold_id),
        "fold_hash": fold.get("fold_hash"),
        "split_file": split_file,
        "split_hash": spec.get("split_hash"),
        "split_protocol": spec.get("protocol"),
        "strict_split_cache_binding_validated": True,
        "split_cache_binding": {
            "dataset": binding["dataset"],
            "task_id": binding["task_id"],
            "task_version": binding["task_version"],
            "task_card_sha256": binding["task_card_sha256"],
            "split_hash": binding["split_hash"],
            "cache_manifest_sha256": binding["cache_manifest_sha256"],
            "row_level_binding_verified":
                binding["row_level_binding_verified"],
            "held_out_identity_verified":
                binding["held_out_identity_verified"],
            "instance_id_order_verified":
                binding["instance_id_order_verified"],
        },
        "task_version": spec.get("task_version"),
        "task_card_sha256": spec.get("task_card_sha256"),
        "held_out_identity": held,
        "outer_test_excluded": False,
        "outer_test_evaluated": True,
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "test_labels_used_for_fit_or_selection": False,
        "n_test_excluded": 0,
        "n_source_train_expected": len(train_idx),
        "n_source_val_expected": len(val_idx),
        "n_test_expected": len(test_idx),
        "n_source_train_used": len(train_idx),
        "n_source_val_used": len(val_idx),
        "n_test_used": len(test_idx),
        "max_instances_per_split": args.max_instances_per_split,
        "target_T": int(args.T),
        "selected_components": components,
        "treatment_plan": {cid: planned_treatments(cid)
                           for cid in components},
        "reference_control": {
            "reference_protocol": RR.PROTOCOL_IN_SAMPLE_REL_QS,
            "reference_protocol_missing":
                RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
            "formal_missing_protocol": RR.PROTOCOL_FORMAL_MISSING,
            "independent_of_instance": False,
            "formal_independent_static_reference": False,
            "old_full_instance_mean_reference_used": False,
            "note": (
                "N_s/N_B in_sample_control rows use the selected 0.2 s "
                "bilateral-support relative quasi-static reference (B_n, "
                "V_B, s_n, selected window) verified against the session/b_s/"
                "NPZ reference files; this is an in-sample relative control, "
                "not a formal independent static reference. Missing sessions "
                "keep N_s/N_B at missing_reference with no fallback; other "
                "treatments and native operators compute normally; original "
                "HAR instances are retained and excluded only from the "
                "affected treatment's common subset with coverage recorded."),
            "selection_counts_in_this_fold": reference_selection_agg,
            "selections_file_csv": ref_sel_csv,
            "selections_file_json": ref_sel_json,
            "provenance_file": os.path.join(
                fold_dir, "reference_provenance.json"),
            "source": ref_prov,
        },
        "encoder_provenance": enc_meta,
        "encoder_config": dict(encoder_config),
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "readout_config": dict(readout_config),
        "common_subsets_file": common_subsets_path,
        "common_subsets_summary": {
            "n_combos": len(common_subsets_file_records),
            "n_ok": sum(1 for r in common_subsets_file_records
                        if r["status"] == "ok"),
            "n_insufficient_data": sum(
                1 for r in common_subsets_file_records
                if r["status"] == "insufficient_data"),
        },
        "native_physical_identity_summary": {
            "all_passed": not any_identity_failed,
            "n_checks": len(identity_agg),
            "checks_file": phys_identity_path,
            "checks": {k: {**v, "all_passed": bool(
                v["n_passed"] == v["n_instances_checked"]) }
                for k, v in identity_agg.items()},
        },
        "stage1_rows": stage1_rows_fold_list,
        "stage2_rows": stage2_rows,
        "feature_cache_files": [
            f for f in feature_cache_index
            if f["dataset"] == dataset and int(f["fold"]) == int(fold_id)],
        "status": "completed",
        "device": str(device),
        "seed": int(args.seed),
        "elapsed_sec": float(time.time() - t_fold),
    }
    SD._write_json(os.path.join(fold_dir, "fold_result.json"), fold_result)
    print(json.dumps({
        "completed_dataset": dataset, "fold": int(fold_id),
        "components": len(components),
        "n_source_train_used": fold_result["n_source_train_used"],
        "n_source_val_used": fold_result["n_source_val_used"],
        "n_test_used": fold_result["n_test_used"],
        "stage1_rows": len(stage1_rows_fold_list),
        "stage2_rows": len(stage2_rows),
        "all_physical_identity_checks_passed":
            not any_identity_failed,
        "reference_selection_counts": reference_selection_agg,
        "elapsed_sec": round(fold_result["elapsed_sec"], 2),
    }, ensure_ascii=False), flush=True)
    return fold_result


def aggregate_component_outputs(out_dir, datasets, split_dir,
                                project_root, components):
    out_dir = os.path.abspath(out_dir)
    all_stage1 = []
    all_stage2 = []
    fold_status = []
    feature_index = []
    prediction_rows = []
    coverage_rows = []
    reference_fold_provs = []
    fold_results = []
    for ds in datasets:
        ds_dir = os.path.join(out_dir, ds)
        expected_folds = []
        sp_path = os.path.join(split_dir, f"{ds}_split.json")
        if os.path.exists(sp_path):
            with open(sp_path, encoding="utf-8") as f:
                sp = json.load(f)
            expected_folds = [int(f["fold"]) for f in sp.get("folds", [])]
        done = set()
        if os.path.isdir(ds_dir):
            for name in sorted(os.listdir(ds_dir)):
                if not name.startswith("fold_"):
                    continue
                fr_path = os.path.join(ds_dir, name, "fold_result.json")
                if not os.path.exists(fr_path):
                    continue
                with open(fr_path, encoding="utf-8") as f:
                    fr = json.load(f)
                if fr.get("status") != "completed":
                    continue
                fid = int(fr["fold"])
                done.add(fid)
                fold_results.append(fr)
                all_stage1.extend(fr.get("stage1_rows", []))
                all_stage2.extend(fr.get("stage2_rows", []))
                feature_index.extend(fr.get("feature_cache_files", []))
                prediction_rows.extend(_read_csv_if(
                    os.path.join(ds_dir, name, "predictions.csv")))
                coverage_rows.extend(_read_csv_if(
                    os.path.join(ds_dir, name, "common_subset_coverage.csv")))
                if fr.get("reference_control"):
                    reference_fold_provs.append({
                        "dataset": ds, "fold": fid,
                        **fr["reference_control"],
                    })
                fold_status.append({
                    "dataset": ds, "fold": fid, "status": "completed",
                    "task_version": fr.get("task_version"),
                    "split_hash": fr.get("split_hash"),
                    "held_out_identity": (
                        (fr.get("held_out_identity") or {}).get(
                            "subject", fr.get("held_out_identity"))),
                    "components_executed": ",".join(
                        fr.get("selected_components", [])),
                    "n_source_train_used": fr.get("n_source_train_used"),
                    "n_source_val_used": fr.get("n_source_val_used"),
                    "n_test_used": fr.get("n_test_used"),
                    "n_test_excluded": fr.get("n_test_excluded"),
                    "outer_test_evaluated": fr.get(
                        "outer_test_evaluated"),
                    "outer_test_excluded": fr.get("outer_test_excluded"),
                    "elapsed_sec": fr.get("elapsed_sec"),
                    "task_card_sha256": fr.get("task_card_sha256"),
                    "encoder_config_hash": fr.get("encoder_config_hash"),
                })
        for fid in expected_folds:
            if fid not in done:
                fold_status.append({
                    "dataset": ds, "fold": fid, "status": "pending",
                    "task_version": SPECS.TASK_VERSION,
                    "split_hash": None, "held_out_identity": None,
                    "components_executed": "",
                    "n_source_train_used": None,
                    "n_source_val_used": None,
                    "n_test_used": None,
                    "n_test_excluded": None,
                    "outer_test_evaluated": None,
                    "outer_test_excluded": None,
                    "elapsed_sec": None,
                    "task_card_sha256": None,
                    "encoder_config_hash": None,
                })
    _write_csv(os.path.join(out_dir, "stage1_summary.csv"), all_stage1)
    _write_csv(os.path.join(out_dir, "stage2_treatment_pairs.csv"),
               all_stage2)
    _write_csv(os.path.join(out_dir, "per_instance_readout_predictions.csv"),
               prediction_rows)
    _write_csv(os.path.join(out_dir, "completion_matrix.csv"),
               fold_status)
    _write_csv(os.path.join(out_dir, "common_subset_coverage.csv"),
               coverage_rows)
    SD._write_json(os.path.join(out_dir, "common_subset_coverage.json"), {
        "schema": "tactile_sequence_component_common_subset_coverage/v1",
        "n_rows": len(coverage_rows),
        "rows": coverage_rows,
    })
    SD._write_json(os.path.join(out_dir, "stage1_summary.json"), {
        "schema": RESULT_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "scope": "source_domain_fit_with_common_outer_test_evaluation_"
                 "after_freeze",
        "source_domain_only": True,
        "model_fit_source_domain_only": True,
        "outer_test_evaluated": True,
        "outer_test_excluded": False,
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "test_labels_used_for_fit_or_selection": False,
        "encoder_fit_labels_excluded": True,
        "legacy_block16_mean_features_used": False,
        "legacy_pca_linear_used_as_main_encoder": False,
        "n_rows": len(all_stage1),
        "rows": all_stage1,
    })
    SD._write_json(os.path.join(out_dir, "stage2_treatment_pairs.json"), {
        "schema": RESULT_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "scope": "source_domain_fit_with_common_outer_test_evaluation_"
                 "after_freeze",
        "source_domain_only": True,
        "model_fit_source_domain_only": True,
        "outer_test_evaluated": True,
        "outer_test_excluded": False,
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "test_labels_used_for_fit_or_selection": False,
        "static_reference_note": (
            "N_s/N_B rows are split into formal_missing_reference and "
            "in_sample_control_only_not_formal_reference; in_sample_control "
            "uses the selected 0.2 s bilateral-support relative quasi-static "
            "reference (in-sample relative control, not a formal independent "
            "static reference). Missing-reference sessions keep N_s/N_B at "
            "missing_reference with no fallback (no whole-instance mean, zero "
            "or other-subject reference); independent treatments compute "
            "normally; before/after comparisons use identical common "
            "train/val/test supports and record counts/coverage/exclusion "
            "reasons/hashes. Identity treatments reuse before results after "
            "numeric match; empty common supports are marked "
            "insufficient_data."),
        "n_rows": len(all_stage2),
        "rows": all_stage2,
    })
    SD._write_json(os.path.join(out_dir, "feature_cache_index.json"), {
        "schema": FEATURE_CACHE_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "n_files": len(feature_index),
        "files": feature_index,
    })
    # Reference provenance aggregate.
    ref_rule = None
    ref_missing_rule = None
    ref_source_summary = None
    if reference_fold_provs:
        first = reference_fold_provs[0]
        ref_rule = first.get("source", {}).get("rule") if isinstance(
            first.get("source"), dict) else None
        ref_missing_rule = first.get("source", {}).get(
            "missing_reference_rule") if isinstance(
                first.get("source"), dict) else None
        ref_source_summary = first.get("source")
    ref_agg_counts = Counter()
    for fp in reference_fold_provs:
        for k, v in (fp.get("selection_counts_in_this_fold") or {}).items():
            ref_agg_counts[k] += int(v or 0)
    SD._write_json(os.path.join(out_dir, "reference_provenance.json"), {
        "schema": REFERENCE_PROVENANCE_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "reference_protocol": RR.PROTOCOL_IN_SAMPLE_REL_QS,
        "reference_protocol_missing": RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING,
        "formal_missing_protocol": RR.PROTOCOL_FORMAL_MISSING,
        "source_dir": os.path.join(
            project_root, RR.RELATIVE_REFERENCE_SUBDIR),
        "source_files": {
            "session_reference_index": os.path.join(
                project_root, RR.RELATIVE_REFERENCE_SUBDIR,
                RR.SESSION_INDEX_NAME),
            "b_s_index": os.path.join(
                project_root, RR.RELATIVE_REFERENCE_SUBDIR,
                RR.B_S_INDEX_NAME),
            "reference_fields_npz": os.path.join(
                project_root, RR.RELATIVE_REFERENCE_SUBDIR,
                RR.REFERENCE_NPZ_NAME),
        },
        "source_summary": ref_source_summary,
        "reference_rule": ref_rule or dict(RR.REFERENCE_RULE),
        "missing_reference_rule":
            ref_missing_rule or dict(RR.MISSING_REFERENCE_RULE),
        "independent_of_instance": False,
        "formal_independent_static_reference": False,
        "old_full_instance_mean_reference_used": False,
        "aggregate_selection_counts_across_completed_folds":
            dict(ref_agg_counts),
        "fold_reference_provenance": reference_fold_provs,
        "note": (
            "Selected reference entries are read from the verified "
            "bilateral_support_relative_qs files and written per fold to "
            "reference_selections.csv/json; verification checks instance_id, "
            "dataset, subject, frame interval, time interval, B_n shape, "
            "s_n=sum(B_n), finite values and V_B consistency. Missing "
            "sessions have no B_n/s_n/b_k generated."),
    })
    # Encoder provenance aggregate.
    template_rows = {}
    for r in all_stage1 + all_stage2:
        for prefix in ("", "before_", "after_"):
            tpl = r.get(f"{prefix}encoder_template")
            if tpl is None:
                continue
            key = (
                str(r.get("dataset")), str(r.get("component_id")),
                prefix.strip("_") or "n0_after", str(tpl),
                str(r.get(f"{prefix}encoder_input_shape")),
                str(r.get(f"{prefix}encoder_latent_dim")),
            )
            rec = template_rows.setdefault(key, {
                "dataset": r.get("dataset"), "component_id":
                    r.get("component_id"), "branch": prefix.strip("_") or
                    "n0_after", "template": tpl,
                "input_shape": r.get(f"{prefix}encoder_input_shape"),
                "latent_dim": r.get(f"{prefix}encoder_latent_dim"),
                "n_parameters": r.get(f"{prefix}encoder_n_parameters"),
                "loss_type": r.get(f"{prefix}encoder_loss_type"),
                "learned_compression":
                    r.get(f"{prefix}encoder_learned_compression"),
                "identity_retain":
                    r.get(f"{prefix}encoder_identity_retain"),
                "preserves_temporal_order":
                    r.get(f"{prefix}encoder_preserves_temporal_order"),
                "time_length": r.get(f"{prefix}encoder_time_length"),
                "encoder_config": r.get(f"{prefix}encoder_config"),
                "n_rows": 0,
            })
            rec["n_rows"] += 1
    first_fr = fold_results[0] if fold_results else {}
    SD._write_json(os.path.join(out_dir, "encoder_provenance.json"), {
        "schema": ENCODER_PROVENANCE_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "encoder_config": first_fr.get("encoder_config"),
        "encoder_config_hash": first_fr.get("encoder_config_hash"),
        "readout_config": first_fr.get("readout_config"),
        "device": first_fr.get("device"),
        "seed": first_fr.get("seed"),
        "encoder_templates": list(template_rows.values()),
        "legacy_block16_mean_features_used": False,
        "legacy_pca_linear_used_as_main_encoder": False,
        "pca_removed_as_main_encoder": True,
        "labels_used_for_encoder_fit": False,
        "identities_used_for_encoder_fit": False,
        "encoder_selected_on": "common_source_val_reconstruction_loss",
        "readout_selected_on": "common_source_val_ce",
        "encoder_frozen_before_readout": True,
        "adaptation_loss_separate_from_encoder_recon": True,
        "adaptation_loss_note": (
            "Encoder inputs are length-adapted component outputs "
            "A_k(N_a(X_k)) at fixed target_T=1024; native derivation and "
            "adaptation errors (FFT resampling for continuous fields/curves, "
            "nearest native samples for binary masks, no temporal expansion "
            "for static/low-dimensional/event objects) are recorded "
            "separately from encoder self-reconstruction error."),
        "self_reconstruction_metric_definitions": {
            "continuous": "MSE/MAE/RMSE/relative L2 error in original "
                          "component units on valid support; training MSE on "
                          "source-common-train-standardized values",
            "binary": "BCE-with-logits on valid support plus thresholded "
                      "mismatch fraction",
            "low_dim": "direct identity retention (zero reconstruction "
                       "error); optional learned MLP reported separately",
        },
        "notes": (
            "No block-16 temporal mean compression and no PCA linear "
            "classifier are used as the main encoder/readout. Each component "
            "uses a structure-matched template trained by source-train "
            "self-reconstruction without labels/identities, selected on "
            "source common-val reconstruction loss, frozen, then linear "
            "(main) and optional MLP readout."),
    })
    completed_by_ds = {}
    completed_components = set()
    for r in fold_status:
        if r["status"] == "completed":
            completed_by_ds.setdefault(r["dataset"], set()).add(
                int(r["fold"]))
            for cid in str(r.get("components_executed") or "").split(","):
                if cid:
                    completed_components.add(
                        (r["dataset"], int(r["fold"]), cid))
    queue_tasks = []
    for ds in datasets:
        sp_path = os.path.join(split_dir, f"{ds}_split.json")
        fold_ids = []
        if os.path.exists(sp_path):
            with open(sp_path, encoding="utf-8") as f:
                sp = json.load(f)
            fold_ids = [int(f["fold"]) for f in sp.get("folds", [])]
        for fid in fold_ids:
            for cid in components:
                queue_tasks.append({
                    "dataset": ds, "fold": fid,
                    "component_id": cid,
                    "planned_treatments": planned_treatments(cid),
                    "status": ("completed"
                               if (ds, fid, cid) in completed_components
                               else "pending"),
                    "task_version": SPECS.TASK_VERSION,
                    "target_T": SPECS.DEFAULT_TARGET_T,
                })
    resume_by_ds = {}
    for ds in datasets:
        sp_path = os.path.join(split_dir, f"{ds}_split.json")
        if not os.path.exists(sp_path):
            continue
        with open(sp_path, encoding="utf-8") as f:
            sp = json.load(f)
        all_f = [int(f["fold"]) for f in sp.get("folds", [])]
        missing = sorted(set(all_f) - completed_by_ds.get(ds, set()))
        if missing:
            resume_by_ds[ds] = {
                "missing_folds": missing,
                "example_command":
                    f"PYTHONPATH=DomainBed "
                    f"{sys.executable} "
                    f"DomainBed/domainbed/scripts/"
                    f"run_tactile_sequence_component_experiments.py "
                    f"--project_root {project_root} --datasets {ds} "
                    f"--folds {' '.join(str(x) for x in missing)} "
                    f"--resume --no_aggregate",
            }
    SD._write_json(os.path.join(out_dir, "completion_matrix.json"), {
        "schema": RESULT_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "outer_test_evaluated": True,
        "outer_test_excluded": False,
        "outer_test_used_for_model_selection": False,
        "rows": fold_status,
        "n_folds_completed": sum(1 for r in fold_status
                                 if r["status"] == "completed"),
        "n_folds_pending": sum(1 for r in fold_status
                               if r["status"] == "pending"),
        "resume_by_dataset": resume_by_ds,
        "note": "selected representative components run on named folds only; "
                "pending folds are resumable via the queue commands; no full "
                "45-component matrix is claimed",
    })
    SD._write_json(os.path.join(out_dir, "queue.json"), {
        "schema": "tactile_sequence_component_queue/v1",
        "task_version": SPECS.TASK_VERSION,
        "components": list(components),
        "target_T": SPECS.DEFAULT_TARGET_T,
        "n_tasks": len(queue_tasks),
        "n_completed_tasks": sum(1 for t in queue_tasks
                                 if t["status"] == "completed"),
        "n_pending_tasks": sum(1 for t in queue_tasks
                               if t["status"] == "pending"),
        "tasks": queue_tasks,
        "resume_by_dataset": resume_by_ds,
    })
    return {"n_stage1": len(all_stage1), "n_stage2": len(all_stage2),
            "n_predictions": len(prediction_rows),
            "n_common_coverage_rows": len(coverage_rows),
            "n_folds_completed": sum(1 for r in fold_status
                                     if r["status"] == "completed")}


def _write_run_manifest(out_dir, args, project_root, start_time, summary):
    script_path = os.path.abspath(__file__)
    modules = {}
    for name, mod in (
            ("run_tactile_sequence_component_experiments", sys.modules[
                __name__]),
            ("tactile_sequence_components", SC),
            ("tactile_sequence_component_encoders", ENC),
            ("tactile_sequence_component_eval", EV),
            ("tactile_sequence_relative_reference", RR),
            ("tactile_sequence_treatments", TT),
            ("tactile_sequence_data", SD)):
        p = getattr(mod, "__file__", None)
        modules[name] = {
            "path": os.path.abspath(p) if p else None,
            "sha256": _sha256_file(p) if p else None,
        }
    SD._write_json(os.path.join(out_dir, "run_manifest.json"), {
        "schema": "tactile_sequence_component_run_manifest/v1",
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "argv": list(sys.argv),
        "args": vars(args),
        "project_root": project_root,
        "out_dir": out_dir,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": getattr(args, "device", "cpu"),
        "started_at_unix": float(start_time),
        "finished_at_unix": float(time.time()),
        "elapsed_sec": float(time.time() - start_time),
        "modules": modules,
        "summary": summary,
        "reference_rule": dict(RR.REFERENCE_RULE),
        "missing_reference_rule": dict(RR.MISSING_REFERENCE_RULE),
        "encoder_config_hash": ENC.encoder_config_hash(
            _build_encoder_config(args)),
        "legacy_pca_removed_as_main_encoder": True,
        "labels_used_for_encoder_fit": False,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--components", nargs="+",
                    default=list(SC.REPRESENTATIVE_COMPONENTS))
    ap.add_argument("--T", type=int, default=SPECS.DEFAULT_TARGET_T)
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--cache_root", default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--feature_cache_dir", default=None)
    ap.add_argument("--relative_reference_dir", default=None,
                    help="directory of bilateral_support_relative_qs outputs "
                         "(read-only; default under project_root)")
    ap.add_argument("--max_instances_per_split", type=int, default=None)
    # Encoder configuration (structure-matched self-reconstruction).
    ap.add_argument("--encoder_latent_dim", type=int, default=8)
    ap.add_argument("--encoder_temporal_hidden", type=int, default=8)
    ap.add_argument("--encoder_temporal_hidden2", type=int, default=16)
    ap.add_argument("--encoder_spatial_hidden", type=int, default=4)
    ap.add_argument("--encoder_static_hidden", type=int, default=8)
    ap.add_argument("--encoder_decoder_channels", type=int, default=8)
    ap.add_argument("--encoder_batch_size", type=int, default=16)
    ap.add_argument("--encoder_max_epochs", type=int, default=4)
    ap.add_argument("--encoder_max_steps_per_epoch", type=int, default=12)
    ap.add_argument("--encoder_lr", type=float, default=0.01)
    ap.add_argument("--encoder_weight_decay", type=float, default=1e-4)
    ap.add_argument("--encoder_early_stop_patience", type=int, default=2)
    ap.add_argument("--lowdim_mode", default="identity_retain",
                    choices=["identity_retain", "mlp_compression"])
    # Readout configuration (frozen encoder).
    ap.add_argument("--readout_steps", type=int, default=300)
    ap.add_argument("--readout_lr", type=float, default=0.05)
    ap.add_argument("--readout_weight_decay", type=float, default=1e-2)
    ap.add_argument("--readout_eval_every", type=int, default=25)
    ap.add_argument("--no_nonlinear_readout", action="store_true",
                    help="skip the optional small MLP readout")
    ap.add_argument("--pca_max_components", type=int, default=None,
                    help="deprecated/ignored: PCA is no longer the main "
                         "component encoder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--torch_num_threads", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_feature_cache", action="store_true")
    ap.add_argument("--no_aggregate", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()
    if int(args.T) != int(SPECS.DEFAULT_TARGET_T):
        raise ValueError(
            f"formal component experiments require fixed T="
            f"{SPECS.DEFAULT_TARGET_T}; got {args.T}")
    torch.set_num_threads(max(1, int(args.torch_num_threads)))
    project_root = os.path.abspath(args.project_root)
    out_dir = os.path.abspath(
        args.out_dir or os.path.join(project_root, "experiments",
                                     "full_sequence_har",
                                     "formal_components"))
    split_dir = os.path.abspath(
        args.split_dir or os.path.join(project_root, "experiments",
                                       "full_sequence_har", "splits"))
    cache_root = os.path.abspath(args.cache_root)
    feature_cache_dir = os.path.abspath(
        args.feature_cache_dir or os.path.join(
            out_dir, "component_feature_cache"))
    os.makedirs(out_dir, exist_ok=True)
    start_time = time.time()
    encoder_config = _build_encoder_config(args)
    readout_config = _build_readout_config(args)
    if args.aggregate_only:
        summary = aggregate_component_outputs(
            out_dir, args.datasets, split_dir, project_root,
            list(args.components))
        _write_run_manifest(out_dir, args, project_root, start_time,
                            {"aggregate_only": True, **summary})
        print(json.dumps({"aggregate_only": True, **summary},
                         ensure_ascii=False))
        return
    feature_cache_index = []
    for ds in args.datasets:
        for fid in args.folds:
            fold_result_path = os.path.join(
                out_dir, ds, f"fold_{int(fid)}", "fold_result.json")
            if args.resume and os.path.exists(fold_result_path):
                try:
                    with open(fold_result_path, encoding="utf-8") as f:
                        old = json.load(f)
                    if old.get("status") == "completed" and \
                            old.get("schema") == RESULT_SCHEMA and \
                            old.get("task_version") == SPECS.TASK_VERSION and \
                            int(old.get("target_T", -1)) == int(args.T) and \
                            old.get("encoder_config_hash") == \
                            ENC.encoder_config_hash(encoder_config) and \
                            set(args.components).issubset(
                                set(old.get("selected_components", []))):
                        feature_cache_index.extend(
                            old.get("feature_cache_files", []))
                        print(json.dumps({
                            "resume_skip_completed": ds,
                            "fold": int(fid)}, ensure_ascii=False),
                            flush=True)
                        continue
                except Exception:
                    pass
            fr = process_fold(
                ds, int(fid), args, out_dir, cache_root, split_dir,
                project_root, feature_cache_dir, feature_cache_index,
                encoder_config=encoder_config,
                readout_config=readout_config)
            feature_cache_index.extend(fr.get("feature_cache_files", []))
    if not args.no_aggregate:
        summary = aggregate_component_outputs(
            out_dir, args.datasets, split_dir, project_root,
            list(args.components))
        _write_run_manifest(out_dir, args, project_root, start_time, summary)
        print(json.dumps({"finished": True, **summary},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
