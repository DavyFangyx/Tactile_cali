#!/usr/bin/env python3
"""Run EMG complete-sequence Stage-1/Stage-2 component experiments.

Protocol summary per outer fold:
  * split is instance-level LOSO bound to the complete-trial cache;
  * each component encoder (structure-matched self-reconstruction) is fitted
    on the common source-train subset only, selected on common source-val
    reconstruction loss, frozen before all readouts;
  * Stage-1 outputs: action Y readout (cross-subject outer test primary,
    source_val auxiliary), identity S readout (source_val), physical attribute
    readouts, conditional S|Y / Y|S, directed frozen-embedding recovery,
    combination increments, linear/action-conditioned CKA, and exact native
    operator identity aggregation;
  * Stage-2 outputs: common-subset paired before/after component x treatment
    comparisons with identical encoder templates/budgets/seed; missing
    reference / not-applicable treatment states are explicit (no fabricated
    references); identity treatments reuse before results after numeric match;
  * info-space schema/status outputs for the fold (PCA full SVD, PCA95
    k-means k=5 + k=3/10 sensitivity, exact hypergeometric F/C, task anchors,
    cluster x action composition, coverage/status/figures, before/after
    relation rows for applied treatments).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, OrderedDict

import numpy as np

_DOMAINBED = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _DOMAINBED not in sys.path:
    sys.path.insert(0, _DOMAINBED)

import torch

from domainbed import component_analysis as CA
from domainbed import emg_sequence_components as COMP
from domainbed import emg_sequence_data as SD
from domainbed import emg_sequence_info_space as IS
from domainbed import emg_sequence_specs as SPECS
from domainbed import emg_sequence_splits as SS
from domainbed import emg_sequence_treatments as TR
from domainbed import tactile_sequence_baseline as TBL
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_component_eval as EV

GPU_WHITELIST_PHYSICAL = (5, 6, 7)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_csv(path, rows, fieldnames=None):
    SD.write_csv(path, rows, fieldnames=fieldnames)


def _read_csv_if(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_id(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_"
                   for ch in str(s))


def gpu_guard(device: str):
    if not str(device).startswith("cuda"):
        return {"guard_ok": True, "device": str(device)}
    cvd = str(os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if not cvd:
        return {"guard_ok": False,
                "reason": "CUDA device requested but CUDA_VISIBLE_DEVICES is "
                          "unset; whitelist is physical [5,6,7]"}
    tokens = [t.strip() for t in cvd.split(",") if t.strip()]
    if any(not t.isdigit() for t in tokens):
        return {"guard_ok": False,
                "reason": f"non-numeric CUDA_VISIBLE_DEVICES={cvd!r}"}
    ids = [int(t) for t in tokens]
    ok = bool(ids) and all(i in GPU_WHITELIST_PHYSICAL for i in ids)
    return {"guard_ok": ok, "visible_physical_ids": ids,
            "whitelist": list(GPU_WHITELIST_PHYSICAL),
            "reason": None if ok else f"visible ids {ids} outside whitelist"}


def _infer_emg_template(component_id, spec, policy, shape):
    shape = tuple(int(x) for x in shape)
    out_cfg = str(spec.get("output_config", ""))
    kind = str(spec.get("kind", "continuous"))
    if policy in ("continuous_fft_resample_time",
                  "spectral_fixed_frequency_grid"):
        if len(shape) < 1:
            raise ValueError(f"{component_id}: empty time/axis input shape")
        template = "TimeCurveEncoder"
        time_length = int(shape[0])
        flat_channels = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        axis_role = ("frequency_hz"
                     if policy == "spectral_fixed_frequency_grid"
                     else "time")
        return {
            "component_id": component_id, "policy": policy,
            "output_config": out_cfg, "spec_kind": kind,
            "template": template, "input_shape": list(shape),
            "time_length": time_length,
            "spatial_shape": None,
            "flat_channels": flat_channels,
            "n_channels": flat_channels,
            "is_binary": False, "loss_type": "mse",
            "learned_compression": True, "lowdim_mode": None,
            "preserves_temporal_order": True, "temporal_encoder": True,
            "axis_role": axis_role,
            "axis_semantics": (
                "explicit fixed frequency-grid axis (Hz) adapted from native "
                "complete-trial spectrum" if axis_role == "frequency_hz"
                else "complete-trial time axis resampled to fixed T"),
            "note": ("structure-matched CNN over the full adapted "
                     f"{axis_role} sequence"),
        }
    if policy == "static_lowdim_no_temporal_expansion":
        flat = int(np.prod(shape)) if shape else 1
        return {
            "component_id": component_id, "policy": policy,
            "output_config": out_cfg, "spec_kind": kind,
            "template": "LowDimEncoder", "input_shape": list(shape),
            "time_length": None, "spatial_shape": None,
            "flat_channels": flat, "n_channels": flat,
            "is_binary": False, "loss_type": "none_identity_retain",
            "learned_compression": False, "lowdim_mode": "identity_retain",
            "preserves_temporal_order": False, "temporal_encoder": False,
            "axis_role": "static_channels",
            "axis_semantics": "native complete-trial scalar/channel vector; "
                              "no temporal expansion",
            "note": "low-dimensional vector/scalar identity-retain reference "
                    "(no learned compression in main path)",
        }
    raise ValueError(f"unsupported EMG adaptation policy {policy!r}")


def normalize_emg_adapted(component_id, spec, policy, X, V):
    if X is None:
        return {"usable": False, "reason": "adapted_output_missing",
                "array": None, "mask": None, "template_info": None}
    arr = np.asarray(X)
    if arr.size == 0:
        return {"usable": False, "reason": "empty_adapted_output",
                "array": None, "mask": None, "template_info": None}
    mask = None if V is None else np.asarray(V, dtype=bool)
    if mask is not None and mask.shape != arr.shape:
        return {"usable": False,
                "reason": f"validity_shape_mismatch:{mask.shape}!={arr.shape}",
                "array": None, "mask": None, "template_info": None}
    try:
        ti = _infer_emg_template(component_id, spec, policy, arr.shape)
    except Exception as exc:
        return {"usable": False, "reason": f"template_error:{exc}",
                "array": None, "mask": None, "template_info": None}
    finite = np.isfinite(arr)
    if mask is None:
        if not bool(finite.all()):
            return {"usable": False, "reason": "nonfinite_adapted_values",
                    "array": None, "mask": None, "template_info": ti}
        arr_clean = arr.astype(np.float32)
        mask_out = None
    else:
        if not bool(mask.any()):
            return {"usable": False, "reason": "no_valid_adapted_elements",
                    "array": None, "mask": None, "template_info": ti}
        if not bool(finite[mask].all()):
            return {"usable": False,
                    "reason": "nonfinite_adapted_values_in_valid_support",
                    "array": None, "mask": None, "template_info": ti}
        arr_clean = np.where(mask, arr, 0.0).astype(np.float32)
        mask_out = None if bool(mask.all()) else mask.copy()
    return {
        "usable": True, "reason": None, "array": arr_clean,
        "mask": mask_out, "template_info": ti,
        "valid_fraction": (1.0 if mask is None else float(mask.mean())),
        "n_valid_elements": int(arr_clean.size if mask is None
                                else mask.sum()),
        "n_total_elements": int(arr_clean.size),
    }


def _make_entry(component_id, tid, gi, side, rec, spec, policy, Xarr, Varr,
                treatment_status="identity", adapted_available=True,
                adaptation_status="adapted"):
    norm = normalize_emg_adapted(component_id, spec, policy, Xarr, Varr)
    entry = {
        "instance_id": rec["instance_id"],
        "global_index": int(gi),
        "split_side": side,
        "subject": rec.get("subject"),
        "class_name": rec.get("class_name"),
        "label": int(rec.get("label", -1)),
        "component_id": component_id,
        "treatment_id": tid,
        "reference_mode": "not_applicable",
        "reference_protocol": "not_applicable_no_reference_used",
        "treatment_status": treatment_status,
        "adapted_available": bool(adapted_available),
        "adaptation_status": adaptation_status,
        "adaptation_policy": policy,
        "encoder_array": norm["array"],
        "encoder_mask": norm["mask"],
        "encoder_template_info": norm["template_info"],
        "encoder_data_usable": bool(norm["usable"]),
        "encoder_reason": norm["reason"],
        "feature_reason": norm["reason"],
        "spec": spec,
        "native_shape": spec.get("native_shape_pattern"),
        "adapted_shape": list(np.shape(Xarr)) if Xarr is not None else None,
    }
    return entry, norm


def _classification_metrics_from_probe(probe, X, y, n_classes):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return {"loss": float("nan"), "acc": float("nan"),
                "balanced_acc": float("nan"), "macro_f1": float("nan"),
                "n": 0, "classes_present": [],
                "per_class_recall": {}}
    Xs = ((X - probe["mean"]) / probe["std"]).astype(np.float32)
    model = probe["model"]
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(torch.from_numpy(Xs).to(device))
        loss = float(torch.nn.functional.cross_entropy(
            logits, torch.as_tensor(y, device=device)).item())
        pred = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
    acc = float((pred == y).mean())
    present = sorted(set(int(v) for v in y.tolist()))
    recalls, f1s = [], []
    for c in present:
        tp = int(np.sum((pred == c) & (y == c)))
        fn = int(np.sum((pred != c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)
    return {
        "loss": loss, "acc": acc,
        "balanced_acc": float(np.mean(recalls)) if recalls else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "n": int(len(y)), "classes_present": present,
        "per_class_recall": {str(c): recalls[i]
                             for i, c in enumerate(present)},
    }


def _baseline_metrics_constant(ytr, yte, n_classes):
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    probs = (counts + 1e-6) / (counts.sum() + 1e-6 * n_classes)
    pred_c = int(probs.argmax()) if len(probs) else 0
    if len(yte) == 0:
        return {"loss": float("nan"), "acc": float("nan"),
                "balanced_acc": float("nan"), "macro_f1": float("nan")}
    loss = float(-np.mean(np.log(probs[yte])))
    acc = float((yte == pred_c).mean())
    present = sorted(set(int(v) for v in yte.tolist()))
    recalls = [1.0 if c == pred_c else 0.0 for c in present]
    f1s = list(recalls)
    return {"loss": loss, "acc": acc,
            "balanced_acc": float(np.mean(recalls)) if recalls
            else float("nan"),
            "macro_f1": float(np.mean(f1s)) if f1s else float("nan")}


def _fit_eval_target(Xtr, Xte, ytr, yte, target, family, probe_cfg):
    if target["kind"] == "classification":
        probe = CA.fit_classifier_probe(
            Xtr, ytr, target["n_classes"], family=family,
            steps=probe_cfg["steps"], lr=probe_cfg["lr"],
            seed=probe_cfg["seed"], device=probe_cfg["device"],
            hidden=probe_cfg["hidden"])
        res = _classification_metrics_from_probe(
            probe, Xte, yte, target["n_classes"])
        base = _baseline_metrics_constant(ytr, yte, target["n_classes"])
        ncls = max(1, int(target["n_classes"]))
        chance = {
            "chance_acc": 1.0 / ncls,
            "chance_balanced_acc": 1.0 / ncls,
            "chance_macro_f1": 1.0 / ncls,
            "chance_loss": float(np.log(ncls)),
        }
        return res, base, chance
    probe = CA.fit_regression_probe(
        Xtr, ytr, family=family, steps=probe_cfg["steps"],
        lr=probe_cfg["lr"], seed=probe_cfg["seed"],
        device=probe_cfg["device"], hidden=probe_cfg["hidden"])
    res = CA.eval_regression_probe(probe, Xte, yte)
    base = CA.empty_regression_baseline(ytr, yte)
    chance = {"chance_acc": float("nan"),
              "chance_balanced_acc": float("nan"),
              "chance_macro_f1": float("nan"),
              "chance_loss": float("nan")}
    return res, base, chance


def _protect_cuda(device):
    g = gpu_guard(device)
    if not g.get("guard_ok"):
        raise RuntimeError(
            f"GPU whitelist guard failed: {g.get('reason')}; only physical "
            f"GPUs {GPU_WHITELIST_PHYSICAL} are allowed")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch CUDA unavailable")
    return g


def _load_recovery_plan(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"targets": {}, "include_self": True,
            "include_combo_all_others": False}


def _mean_std(vals):
    vals = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(vals)),
            "std": float(np.std(vals)), "n": len(vals)}


# ---------------------------------------------------------------------------
# Main fold processing
# ---------------------------------------------------------------------------
def process_fold(dataset, fold_id, args, out_dir, cache_dir, split_file,
                 project_root, encoder_config, readout_config,
                 probe_config, recovery_plan):
    t_fold = time.time()
    device = str(args.device)
    guard = _protect_cuda(device)
    cache = SD.EmgSequenceCache(cache_dir)
    split_spec = SS.load_emg_split(split_file)
    binding = None
    if not args.skip_split_binding_validation:
        binding = SS.validate_split_against_cache(split_spec, cache,
                                                  verify_hash=True)
    fold = next((f for f in split_spec["folds"]
                 if int(f["fold"]) == int(fold_id)), None)
    if fold is None:
        raise ValueError(f"fold {fold_id} not in split spec {split_file}")
    train_idx = [int(i) for i in fold["train_indices"]]
    val_idx = [int(i) for i in fold["val_indices"]]
    test_idx = [int(i) for i in fold["test_indices"]]
    if set(train_idx) & set(val_idx) or \
            (set(train_idx) | set(val_idx)) & set(test_idx):
        raise ValueError(f"fold {fold_id}: split leakage detected")
    labels_all = np.asarray(cache.meta["y"], dtype=np.int64)
    if args.max_train is not None:
        train_idx = TBL.select_balanced_subset(
            train_idx, labels_all, int(args.max_train), int(args.seed))
    if args.max_val is not None:
        val_idx = TBL.select_balanced_subset(
            val_idx, labels_all, int(args.max_val), int(args.seed))
    if args.max_test is not None:
        test_idx = TBL.select_balanced_subset(
            test_idx, labels_all, int(args.max_test), int(args.seed))
    if not train_idx or not val_idx or not test_idx:
        raise ValueError(f"fold {fold_id}: empty split side")
    idx_by_side = {"train": train_idx, "val": val_idx, "test": test_idx}
    side_by_gi = {}
    for side, idxs in idx_by_side.items():
        for gi in idxs:
            side_by_gi[int(gi)] = side
    all_gis = train_idx + val_idx + test_idx
    expected_side_counts = {
        "train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}
    classes = list(cache.classes)
    held = fold.get("held_out_identity") or {}
    held_subject = held.get("subject")
    source_subjects = [str(s) for s in split_spec["scope_subjects"]
                       if str(s) != str(held_subject)]
    subj_to_cls = {s: i for i, s in enumerate(source_subjects)}
    selections = list(args.components) if args.components else list(
        COMP.ALL_COMPONENTS)
    for cid in selections:
        if cid not in cache.component_ids:
            raise KeyError(f"component {cid} not in cache")
        if cid not in COMP.COMPONENT_SPECS:
            raise KeyError(f"component {cid} not in component registry")
    stage1_rows = []
    stage2_rows = []
    readout_rows, cond_rows, combo_rows, rec_rows, cka_rows = [], [], [], [], []
    prediction_rows = []
    common_coverage_rows = []
    operator_rows = []
    feature_index = []
    feature_payloads = {}
    stage2_feature_payloads = []
    before_encoder_cache = {}
    n0_entries_by_cid = {}
    stage1_result_by_cid = {}

    # ---------------- exact native operator identity rows ----------------
    op_npz_path = os.path.join(out_dir, "operator_checks",
                               "native_operator_metrics.npz")
    if os.path.exists(op_npz_path):
        opz = np.load(op_npz_path)
        opmeta = {k: opz[k] for k in opz.files}
        opz.close()
        for rel_key in sorted(OpK for OpK in opmeta
                              if OpK.endswith("__max_abs_err")):
            rel = rel_key[:-len("__max_abs_err")]
            for side, idxs in idx_by_side.items():
                idxs_arr = np.asarray(idxs, dtype=np.int64)
                errs = opmeta.get(f"{rel}__max_abs_err")
                fails = opmeta.get(f"{rel}__n_fail")
                valids = opmeta.get(f"{rel}__n_valid")
                operator_rows.append({
                    "dataset": dataset, "fold": int(fold_id),
                    "eval_scope": {"train": "source_train",
                                   "val": "source_val",
                                   "test": "cross_test"}[side],
                    "relation": rel,
                    "n_instances": int(len(idxs_arr)),
                    "n_valid_elements": int(np.sum(
                        valids[idxs_arr])) if valids is not None else None,
                    "n_fail": int(np.sum(
                        fails[idxs_arr])) if fails is not None else None,
                    "max_abs_error": float(np.max(
                        errs[idxs_arr])) if errs is not None and
                    len(idxs_arr) else None,
                    "mean_abs_error": float(np.mean(
                        errs[idxs_arr])) if errs is not None and
                    len(idxs_arr) else None,
                    "probe_family": "exact_operator_float64",
                    "role": "analytic_reference",
                    "status": "verified_native_float64",
                })

    # ---------------- Stage 1 per component ----------------
    for cid in selections:
        t_comp = time.time()
        Xall, Vall = cache.get_component(cid, with_valid=True)
        spec_item = dict(COMP.COMPONENT_SPECS[cid])
        policy = spec_item["adaptation_policy"]
        entries = []
        for side in ("train", "val", "test"):
            for gi in idx_by_side[side]:
                rec = cache.instances[gi]
                entry, norm = _make_entry(
                    cid, "N0", gi, side, rec, spec_item, policy,
                    Xall[gi], Vall[gi], treatment_status="identity",
                    adapted_available=True,
                    adaptation_status="adapted")
                # if native adaptation unavailable in metadata, mark unusable
                if not rec.get("component_adaptation_status", {}).get(
                        cid, {}).get("adapted_available", True):
                    entry["adapted_available"] = False
                    entry["encoder_data_usable"] = False
                    entry["encoder_reason"] = "adaptation_unavailable_in_cache"
                entries.append(entry)
        n0_entries_by_cid[cid] = entries
        result = EV.run_common_pair_experiment(
            (cid, "N0", "not_applicable"), entries, entries, classes,
            encoder_config=encoder_config, readout_config=readout_config,
            device=device, seed=int(args.seed),
            expected_side_counts=expected_side_counts,
            before_encoder_cache=before_encoder_cache)
        stage1_result_by_cid[cid] = result
        summary = result["common_summary"]
        flat = result["flat_metrics"]
        first_meta = cache.instances[all_gis[0]]
        spec_dump = {
            k: spec_item.get(k) for k in (
                "component_id", "physical_group", "output_config", "unit",
                "adaptation_policy", "native_shape_pattern",
                "adapted_tail_shape", "frequency_grid", "complex_representation",
                "adapted_axis_role")}
        common_flat = {}
        for sname in ("train", "val", "test"):
            s = summary[sname]
            common_flat.update({
                f"n_{sname}_entries": s["n_before_entries"],
                f"n_{sname}_before_usable": s["n_before_usable"],
                f"n_{sname}_after_usable": s["n_after_usable"],
                f"n_common_{sname}": s["n_common"],
                f"common_{sname}_coverage_of_split":
                    s["common_coverage_of_expected_split"],
                f"common_{sname}_ids_hash": s["common_ids_hash"],
                f"n_{sname}_expected": expected_side_counts[sname],
                f"common_{sname}_exclusion_reasons":
                    json.dumps(s["common_exclusion_reason_counts"],
                               ensure_ascii=False),
            })
        row = {
            "dataset": dataset, "fold": int(fold_id),
            "held_out_identity": held_subject,
            "held_out_type": held.get("type"),
            "task_version": split_spec.get("task_version"),
            "task_card_sha256": split_spec.get("task_card_sha256"),
            "split_hash": split_spec.get("split_hash"),
            "component_id": cid,
            "source_domain_only": True,
            "target_T": int(cache.target_T),
            "adaptation_policy": policy,
            "native_shape_pattern": json.dumps(
                spec_item.get("native_shape_pattern")),
            "adapted_shape": json.dumps(
                spec_dump.get("adapted_tail_shape")),
            "frequency_axis_role": spec_dump.get("adapted_axis_role"),
            "frequency_grid": spec_dump.get("frequency_grid"),
            "component_spec": json.dumps(spec_dump, ensure_ascii=False),
            "outer_test_evaluated": bool(result.get("outer_test_evaluated",
                                                    False)),
            "outer_test_used_for_model_selection": False,
            "outer_test_used_for_encoder_fit": False,
            "test_labels_used_for_fit_or_selection": False,
            "encoder_labels_used_for_fit": False,
            "common_status": result["status"],
            "metrics_status": flat.get("metrics_status"),
            "skip_reason": result.get("skip_reason"),
            "identity_reused": bool(result.get("identity_reused")),
            "identity_exact_match": result.get("identity_exact_match"),
            "identity_max_abs_diff": result.get("identity_max_abs_diff"),
            "device": device, "seed": int(args.seed),
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
            "native_operator_identity_summary": (
                "native complete-trial float64 identities aggregated in "
                "operator_recovery/ native_operator_metrics.npz"),
            "elapsed_component_sec": None,
            **common_flat,
            **flat,
        }
        row["elapsed_component_sec"] = float(time.time() - t_comp)
        stage1_rows.append(row)

        # feature cache + payload
        if result["status"] == "ok" and result.get("branches") is not None:
            before_b = result["branches"]["before"]
            cdir = os.path.join(out_dir, "features",
                                f"fold_{int(fold_id)}")
            os.makedirs(cdir, exist_ok=True)
            fname = f"{safe_id(cid)}__N0__not_applicable.npz"
            fpath = os.path.join(cdir, fname)
            common_ids = result["common_ids"]
            cache_arrays = {"metadata_json": np.asarray(json.dumps({
                "schema": SPECS.FEATURE_CACHE_SCHEMA,
                "dataset": dataset, "fold": int(fold_id),
                "component_id": cid, "treatment_id": "N0",
                "reference_mode": "not_applicable",
                "status": result["status"],
                "encoder_config_hash":
                    ENC.encoder_config_hash(encoder_config),
                "common_summary": summary,
            }, ensure_ascii=False))}
            payload = {"component_id": cid, "treatment_id": "N0",
                       "branch": "before",
                       "ids_by_side": {}, "global_index_by_side": {},
                       "embedding_by_side": {}}
            for side in EV.SIDES:
                ids_side = common_ids[side]
                entries_side = before_b[f"{side}_entries"]
                gi_side = [int(e["global_index"]) for e in entries_side]
                labels_side = before_b[f"labels_{side}"]
                z_side = before_b[f"z_{side}"]
                cache_arrays[f"common_{side}_instance_id"] = np.asarray(
                    ids_side, dtype="<U160")
                cache_arrays[f"common_{side}_global_index"] = np.asarray(
                    gi_side, dtype=np.int64)
                cache_arrays[f"common_{side}_label"] = np.asarray(
                    labels_side, dtype=np.int64)
                cache_arrays[f"embedding_before_{side}"] = np.asarray(
                    z_side, dtype=np.float32)
                cache_arrays[f"embedding_after_{side}"] = np.asarray(
                    z_side, dtype=np.float32)
                payload["ids_by_side"][side] = list(ids_side)
                payload["global_index_by_side"][side] = gi_side
                payload["embedding_by_side"][side] = np.asarray(
                    z_side, dtype=np.float32)
            np.savez(fpath, **cache_arrays)
            feature_index.append({
                "dataset": dataset, "fold": int(fold_id),
                "component_id": cid, "treatment_id": "N0",
                "reference_mode": "not_applicable", "path": fpath,
                "status": result["status"],
                "n_common_available": int(sum(
                    len(common_ids[s]) for s in EV.SIDES)),
                "feature_dim": int(flat.get("after_encoder_latent_dim") or 0),
                "task_version": split_spec.get("task_version"),
                "split_hash": split_spec.get("split_hash"),
                "target_T": int(cache.target_T),
                "encoder_config_hash":
                    ENC.encoder_config_hash(encoder_config),
            })
            feature_payloads[cid] = payload
        # per-instance linear-readout predictions on common support
        if result["status"] == "ok" and result.get("branches") is not None:
            before_b = result["branches"]["before"]
            before_lin = result["branches"]["before_readouts"]["linear"]
            for side in EV.SIDES:
                ids_side = result["common_ids"][side]
                if not ids_side:
                    continue
                emap = {e["instance_id"]: e for e in
                        before_b[f"{side}_entries"]}
                labels_side = before_b[f"labels_{side}"]
                preds_side = before_lin[f"pred_{side}"]
                probs_side = before_lin[f"probs_{side}"]
                for jj, iid in enumerate(ids_side):
                    e = emap[iid]
                    tl = int(labels_side[jj])
                    pl = int(preds_side[jj])
                    prediction_rows.append({
                        "dataset": dataset, "fold": int(fold_id),
                        "component_id": cid, "treatment_id": "N0",
                        "reference_mode": "not_applicable",
                        "split_side": side,
                        "global_index": int(e["global_index"]),
                        "instance_id": iid,
                        "subject": e.get("subject"),
                        "class_name": e.get("class_name"),
                        "true_label": tl,
                        "pred_label": pl,
                        "pred_class_name": (classes[pl]
                                            if 0 <= pl < len(classes)
                                            else ""),
                        "prob_true_class": (float(probs_side[jj, tl])
                                            if probs_side.size and
                                            0 <= tl < probs_side.shape[1]
                                            else None),
                        "treatment_status": e.get("treatment_status"),
                        "common_subset_member": True,
                        "outer_test_used_for_model_selection": False,
                        "test_label_used_for_fit_or_selection": False,
                    })
        common_coverage_rows.append({
            "dataset": dataset, "fold": int(fold_id),
            "component_id": cid, "treatment_id": "N0",
            "reference_mode": "not_applicable", "status": result["status"],
            "skip_reason": result.get("skip_reason"),
            "common_train_n": summary["train"]["n_common"],
            "common_val_n": summary["val"]["n_common"],
            "common_test_n": summary["test"]["n_common"],
            "common_train_coverage_of_split":
                summary["train"]["common_coverage_of_expected_split"],
            "common_val_coverage_of_split":
                summary["val"]["common_coverage_of_expected_split"],
            "common_test_coverage_of_split":
                summary["test"]["common_coverage_of_expected_split"],
            "treatment_status_summary": json.dumps({"identity": len(entries)}),
        })

        # Build embedding maps aligned by global index for extra analysis
        if result["status"] == "ok" and result.get("branches") is not None:
            before_b = result["branches"]["before"]
            zmap = {}
            for side in EV.SIDES:
                entries_side = before_b[f"{side}_entries"]
                z_side = before_b[f"z_{side}"]
                labs_side = before_b[f"labels_{side}"]
                for j, e in enumerate(entries_side):
                    gi = int(e["global_index"])
                    zmap[gi] = {
                        "z": np.asarray(z_side[j], dtype=np.float64),
                        "label": int(labs_side[j]),
                        "side": side,
                        "subject": e.get("subject"),
                        "instance_id": e["instance_id"],
                    }
            # -------- Stage1 readouts (action / subject / physical) --------
            phys_targets = {}
            for tname in ("total_power_A_tot", "rms_mean_active_channel",
                          "peak_to_rms_mean_active",
                          "left_right_asym_mean_muscle"):
                if tname in cache.refs:
                    vals = np.asarray(cache.refs[tname], dtype=np.float64)
                    if vals.ndim > 1:
                        vals = vals.reshape(len(vals), -1)[:, 0]
                    phys_targets[tname] = vals
            # target definitions
            action_vals = np.asarray(cache.meta["y"], dtype=np.int64)
            subj_str = np.asarray([str(x) for x in
                                   cache.meta["subject"].tolist()])
            subj_vals = np.asarray(
                [subj_to_cls.get(s, -1) for s in subj_str], dtype=np.int64)
            target_defs = {
                "action": {
                    "kind": "classification", "values": action_vals,
                    "n_classes": len(classes), "class_names": classes,
                    "metric": "acc", "scopes": ["source_val", "cross_test"],
                },
                "subject": {
                    "kind": "classification", "values": subj_vals,
                    "n_classes": len(source_subjects),
                    "class_names": source_subjects, "metric":
                        "balanced_acc", "scopes": ["source_val"],
                    "exclude_missing": True,
                },
            }
            for tname, arr in phys_targets.items():
                target_defs[f"physical:{tname}"] = {
                    "kind": "regression", "values": arr.reshape(-1, 1),
                    "n_classes": None, "class_names": None,
                    "metric": "mae", "scopes": ["source_val", "cross_test"],
                    "exclude_missing": True,
                }
            train_gis = [gi for gi in sorted(zmap.keys())
                         if zmap[gi]["side"] == "train"]
            val_gis = [gi for gi in sorted(zmap.keys())
                       if zmap[gi]["side"] == "val"]
            test_gis = [gi for gi in sorted(zmap.keys())
                        if zmap[gi]["side"] == "test"]
            scope_gis = {"source_val": val_gis, "cross_test": test_gis}
            for tname, tgt in target_defs.items():
                vals = tgt["values"]
                tr_use = [gi for gi in train_gis
                          if (not tgt.get("exclude_missing") or
                              (np.isfinite(vals[gi]).all()
                               if tgt["kind"] == "regression"
                               else int(vals[gi]) >= 0))]
                if target_defs[tname]["kind"] == "classification":
                    ytr = np.asarray([int(vals[gi]) for gi in tr_use],
                                     dtype=np.int64)
                else:
                    ytr = np.asarray([vals[gi] for gi in tr_use],
                                     dtype=np.float32)
                if len(tr_use) < 2:
                    continue
                Ztr = np.stack([zmap[gi]["z"] for gi in tr_use], axis=0)
                for scope_name in tgt["scopes"]:
                    ev_gis = [gi for gi in scope_gis.get(scope_name, [])
                              if gi in zmap and (
                                  not tgt.get("exclude_missing") or
                                  (np.isfinite(vals[gi]).all()
                                   if tgt["kind"] == "regression"
                                   else int(vals[gi]) >= 0))]
                    if not ev_gis:
                        continue
                    Zte = np.stack([zmap[gi]["z"] for gi in ev_gis],
                                   axis=0)
                    if tgt["kind"] == "classification":
                        yte = np.asarray([int(vals[gi]) for gi in ev_gis],
                                         dtype=np.int64)
                    else:
                        yte = np.asarray([vals[gi] for gi in ev_gis],
                                         dtype=np.float32)
                    for family in args.probe_families:
                        res_p, base_p, chance_p = _fit_eval_target(
                            Ztr, Zte, ytr, yte, tgt, family, probe_config)
                        readout_rows.append({
                            "dataset": dataset, "fold": int(fold_id),
                            "eval_scope": scope_name, "target": tname,
                            "target_kind": tgt["kind"],
                            "component": cid, "probe_family": family,
                            "n_train": int(len(tr_use)),
                            "n_eval": int(len(ev_gis)),
                            "dim_z": int(Ztr.shape[1]),
                            "loss": res_p["loss"],
                            "metric_name": tgt["metric"],
                            "metric": res_p.get(tgt["metric"]),
                            "baseline_loss": base_p["loss"],
                            "baseline_metric": base_p.get(tgt["metric"]),
                            "U_Q": (base_p["loss"] - res_p["loss"])
                            if np.isfinite(base_p["loss"]) and
                            np.isfinite(res_p["loss"]) else None,
                            "standardization": "train_mean_std_fixed",
                            "n_classes": tgt["n_classes"],
                            "n_eval_classes_present": (
                                len(res_p.get("classes_present", []))
                                if tgt["kind"] == "classification" else None),
                            "acc": res_p.get("acc"),
                            "balanced_acc": res_p.get("balanced_acc"),
                            "macro_f1": res_p.get("macro_f1"),
                            "baseline_acc": base_p.get("acc"),
                            "baseline_balanced_acc":
                                base_p.get("balanced_acc"),
                            "baseline_macro_f1": base_p.get("macro_f1"),
                            **chance_p,
                        })
            # -------- conditional S|Y and Y|S on source_val --------
            if val_gis and train_gis:
                y_all = action_vals
                s_all = subj_vals
                tr_y = y_all[train_gis]
                tr_s = s_all[train_gis]
                tr_y_set = set(int(x) for x in tr_y.tolist() if x >= 0)
                tr_s_set = set(int(x) for x in tr_s.tolist() if x >= 0)
                OHY_tr = np.eye(len(classes), dtype=np.float32)[
                    np.clip(tr_y, 0, len(classes) - 1)]
                OHS_tr = np.eye(len(source_subjects), dtype=np.float32)[
                    np.clip(tr_s, 0, len(source_subjects) - 1)]
                keep_mask = np.array([
                    (int(y_all[gi]) in tr_y_set and
                     int(s_all[gi]) in tr_s_set and int(y_all[gi]) >= 0 and
                     int(s_all[gi]) >= 0) for gi in val_gis], dtype=bool)
                n_keep = int(keep_mask.sum())
                if n_keep > 0 and len(tr_y) > 0:
                    ev_g = [gi for gi, k in zip(val_gis, keep_mask) if k]
                    yte_y = y_all[ev_g]
                    yte_s = s_all[ev_g]
                    OHY_te = np.eye(len(classes), dtype=np.float32)[yo] \
                        if False else np.eye(len(classes), dtype=np.float32)[
                            yte_y]
                    OHS_te = np.eye(len(source_subjects),
                                    dtype=np.float32)[yte_s]
                    ztr_c = np.stack([zmap[gi]["z"] for gi in train_gis],
                                     axis=0).astype(np.float32)
                    zte_c = np.stack([zmap[gi]["z"] for gi in ev_g],
                                     axis=0).astype(np.float32)
                    for family in args.probe_families:
                        for cond_name, base_tr, full_tr, base_te, full_te, \
                                ybase_tr, ybase_te, ncls in (
                            ("S|Y", OHY_tr,
                             np.concatenate([OHY_tr, ztr_c], axis=1),
                             OHY_te,
                             np.concatenate([OHY_te, zte_c], axis=1),
                             tr_s, yte_s, len(source_subjects)),
                            ("Y|S", OHS_tr,
                             np.concatenate([OHS_tr, ztr_c], axis=1),
                             OHS_te,
                             np.concatenate([OHS_te, zte_c], axis=1),
                             tr_y, yte_y, len(classes)),
                        ):
                            p_b = CA.fit_classifier_probe(
                                base_tr, ybase_tr, ncls, family=family,
                                steps=probe_config["steps"],
                                lr=probe_config["lr"],
                                seed=probe_config["seed"],
                                device=probe_config["device"],
                                hidden=probe_config["hidden"])
                            p_f = CA.fit_classifier_probe(
                                full_tr, ybase_tr, ncls, family=family,
                                steps=probe_config["steps"],
                                lr=probe_config["lr"],
                                seed=probe_config["seed"],
                                device=probe_config["device"],
                                hidden=probe_config["hidden"])
                            rb = _classification_metrics_from_probe(
                                p_b, base_te, ybase_te, ncls)
                            rf = _classification_metrics_from_probe(
                                p_f, full_te, ybase_te, ncls)
                            cond_rows.append({
                                "dataset": dataset, "fold": int(fold_id),
                                "eval_scope": "source_val",
                                "condition": cond_name, "component": cid,
                                "probe_family": family,
                                "n_train": int(len(train_gis)),
                                "n_eval": int(n_keep),
                                "n_filtered_out": int(len(val_gis) - n_keep),
                                "base_loss": rb["loss"],
                                "full_loss": rf["loss"],
                                "increment": rb["loss"] - rf["loss"]
                                if np.isfinite(rb["loss"]) and
                                np.isfinite(rf["loss"]) else None,
                                "base_acc": rb["acc"],
                                "full_acc": rf["acc"],
                                "base_balanced_acc": rb["balanced_acc"],
                                "full_balanced_acc": rf["balanced_acc"],
                                "standardization": "train_mean_std_fixed",
                            })

    # ---------------- Stage 1 combination / recovery / CKA --------
    # Helper: collect embeddings per component for given global indices.
    def _zmap_for(cid):
        res = stage1_result_by_cid.get(cid)
        if res is None or res.get("status") != "ok" or \
                res.get("branches") is None:
            return {}
        before_b = res["branches"]["before"]
        out = {}
        for side in EV.SIDES:
            entries_side = before_b[f"{side}_entries"]
            z_side = before_b[f"z_{side}"]
            labs_side = before_b[f"labels_{side}"]
            for j, e in enumerate(entries_side):
                gi = int(e["global_index"])
                out[gi] = {
                    "z": np.asarray(z_side[j], dtype=np.float64),
                    "label": int(labs_side[j]),
                    "side": side, "subject": e.get("subject"),
                    "instance_id": e["instance_id"]}
        return out

    zmaps = {cid: _zmap_for(cid) for cid in selections}
    action_vals = np.asarray(cache.meta["y"], dtype=np.int64)
    subj_str = np.asarray([str(x) for x in cache.meta["subject"].tolist()])
    subj_vals = np.asarray([subj_to_cls.get(s, -1) for s in subj_str],
                           dtype=np.int64)

    # combination components default: core components intersect selections
    combo_ids = (list(args.combination_components)
                 if args.combination_components else
                 [c for c in COMP.CORE_COMPONENTS if c in selections])
    combo_ids = [c for c in combo_ids if c in zmaps and zmaps[c]]
    combo_targets = [("action", "cross_test"), ("subject", "source_val")]
    if len(combo_ids) >= 2:
        for tname, scope_name in combo_targets:
            if tname == "action":
                vals = action_vals
                kind = "classification"
                ncls = len(classes)
            else:
                vals = subj_vals
                kind = "classification"
                ncls = len(source_subjects)
            for i in range(len(combo_ids)):
                for j in range(i + 1, len(combo_ids)):
                    ci, cj = combo_ids[i], combo_ids[j]
                    # common support for this pair: eval side + train
                    common_tr = sorted(
                        set(zmaps[ci]) & set(zmaps[cj]) &
                        {gi for gi in zmaps[ci]
                         if zmaps[ci][gi]["side"] == "train"} &
                        {gi for gi in zmaps[cj]
                         if zmaps[cj][gi]["side"] == "train"})
                    common_ev = sorted(
                        {gi for gi in set(zmaps[ci]) & set(zmaps[cj])
                         if zmaps[ci][gi]["side"] ==
                         ("val" if scope_name == "source_val" else "test")})
                    common_tr = [gi for gi in common_tr
                                 if int(vals[gi]) >= 0]
                    common_ev = [gi for gi in common_ev
                                 if int(vals[gi]) >= 0]
                    if len(common_tr) < 3 or not common_ev:
                        continue
                    ytr = np.asarray([int(vals[gi]) for gi in common_tr],
                                     dtype=np.int64)
                    yte = np.asarray([int(vals[gi]) for gi in common_ev],
                                     dtype=np.int64)
                    Ztr_i = np.stack([zmaps[ci][gi]["z"]
                                      for gi in common_tr], axis=0)
                    Zte_i = np.stack([zmaps[ci][gi]["z"]
                                      for gi in common_ev], axis=0)
                    Ztr_j = np.stack([zmaps[cj][gi]["z"]
                                      for gi in common_tr], axis=0)
                    Zte_j = np.stack([zmaps[cj][gi]["z"]
                                      for gi in common_ev], axis=0)
                    tgt_def = {
                        "kind": "classification",
                        "values": vals, "n_classes": ncls,
                        "class_names": (classes if tname == "action"
                                        else source_subjects),
                        "metric": ("acc" if tname == "action"
                                   else "balanced_acc")}
                    single_res = {}
                    for c_single, Ztr_s, Zte_s in (
                            (ci, Ztr_i, Zte_i), (cj, Ztr_j, Zte_j)):
                        res_s, _, _ = _fit_eval_target(
                            Ztr_s, Zte_s, ytr, yte, tgt_def, "linear",
                            probe_config)
                        single_res[c_single] = res_s
                    Ztr_ij = np.concatenate([Ztr_i, Ztr_j], axis=1)
                    Zte_ij = np.concatenate([Zte_i, Zte_j], axis=1)
                    res_ij, _, _ = _fit_eval_target(
                        Ztr_ij, Zte_ij, ytr, yte, tgt_def, "linear",
                        probe_config)
                    best_single_loss = min(single_res[ci]["loss"],
                                           single_res[cj]["loss"])
                    for base_c, add_c in ((ci, cj), (cj, ci)):
                        rb = single_res[base_c]
                        combo_rows.append({
                            "dataset": dataset, "fold": int(fold_id),
                            "eval_scope": scope_name,
                            "target": tname,
                            "target_kind": kind,
                            "probe_family": "linear",
                            "base_component": base_c,
                            "added_component": add_c,
                            "pair": f"{ci}+{cj}",
                            "n_train": int(len(common_tr)),
                            "n_eval": int(len(common_ev)),
                            "R_A_loss": rb["loss"],
                            "R_A_metric": rb.get(tgt_def["metric"]),
                            "R_Aj_loss": res_ij["loss"],
                            "R_Aj_metric": res_ij.get(tgt_def["metric"]),
                            "delta_loss": rb["loss"] - res_ij["loss"]
                            if np.isfinite(rb["loss"]) and
                            np.isfinite(res_ij["loss"]) else None,
                            "delta_metric": (
                                res_ij.get(tgt_def["metric"]) -
                                rb.get(tgt_def["metric"])
                                if res_ij.get(tgt_def["metric"]) is not None
                                and rb.get(tgt_def["metric"]) is not None
                                else None),
                            "delta_best_loss": best_single_loss -
                                res_ij["loss"]
                            if np.isfinite(res_ij["loss"]) else None,
                            "delta_best_metric": (
                                res_ij.get(tgt_def["metric"]) -
                                max(single_res[ci].get(tgt_def["metric"], -np.inf),
                                    single_res[cj].get(tgt_def["metric"], -np.inf))
                                if res_ij.get(tgt_def["metric"]) is not None
                                else None),
                        })

    # directed learned recovery on cross_test (primary) and source_val
    recovery_scopes = (["source_val", "cross_test"]
                       if args.recovery_both_scopes else ["cross_test"])
    if recovery_plan.get("targets"):
        for tname, entry_plan in recovery_plan["targets"].items():
            if tname not in cache.component_ids or \
                    tname not in selections:
                continue
            spec_j = COMP.COMPONENT_SPECS[tname]
            kind_j = "binary" if spec_j.get("kind") == "binary" else \
                "continuous"
            Xall_j, Vall_j = cache.get_component(tname, with_valid=True)
            for scope_name in recovery_scopes:
                eval_side = "val" if scope_name == "source_val" else "test"
                tr_gis = sorted({gi for c in zmaps.values()
                                 for gi, m in c.items()
                                 if m["side"] == "train"})
                ev_gis = sorted({gi for c in zmaps.values()
                                 for gi, m in c.items()
                                 if m["side"] == eval_side})
                if not tr_gis or not ev_gis:
                    continue
                Xtr_j = Xall_j[np.asarray(tr_gis, dtype=np.int64)]
                Vtr_j = Vall_j[np.asarray(tr_gis, dtype=np.int64)]
                Xte_j = Xall_j[np.asarray(ev_gis, dtype=np.int64)]
                Vte_j = Vall_j[np.asarray(ev_gis, dtype=np.int64)]
                base_rec = CA.empty_recovery_baseline(
                    Xtr_j, Vtr_j, Xte_j, Vte_j, kind_j)
                rec_rows.append({
                    "dataset": dataset, "fold": int(fold_id),
                    "eval_scope": scope_name, "target": tname,
                    "target_kind": kind_j,
                    "target_shape": json.dumps(list(np.shape(Xall_j[0]))),
                    "probe_family": "", "source_role": "none",
                    "source_components": "", "source_dim": 0,
                    "n_train": int(len(tr_gis)),
                    "n_eval": int(len(ev_gis)),
                    "n_valid_eval": base_rec["n_valid"],
                    "loss": base_rec["loss"], "mae": base_rec["mae"],
                    "r2": base_rec["r2"], "acc": base_rec["acc"],
                    "baseline_no_input_loss": base_rec["loss"],
                    "gain_over_none": 0.0,
                    "loss_ratio_to_none": 1.0 if base_rec["loss"] not in
                    (0, None) else None,
                })
                source_sets = []
                if recovery_plan.get("include_self", True) and \
                        tname in zmaps and zmaps[tname]:
                    source_sets.append(("self", [tname]))
                for k in entry_plan.get("others", []):
                    if k in zmaps and zmaps[k] and k != tname:
                        source_sets.append(("other", [k]))
                for parts in entry_plan.get("combos", []):
                    parts = [p for p in parts if p in zmaps and zmaps[p]]
                    if len(parts) >= 2:
                        source_sets.append(("combo", parts))
                seen = set()
                uniq_sets = []
                for role, parts in source_sets:
                    key = (role, tuple(parts))
                    if key not in seen:
                        seen.add(key)
                        uniq_sets.append((role, parts))
                for family in args.recovery_families:
                    for role, parts in uniq_sets:
                        # common gi where all sources available on side
                        tr_common = sorted(
                            set.intersection(*[
                                {gi for gi, m in zmaps[p].items()
                                 if m["side"] == "train"} for p in parts]))
                        ev_common = sorted(
                            set.intersection(*[
                                {gi for gi, m in zmaps[p].items()
                                 if m["side"] == eval_side}
                                for p in parts]))
                        if len(tr_common) < 3 or not ev_common:
                            continue
                        Ztr_A = np.concatenate([
                            np.stack([zmaps[p][gi]["z"] for gi in tr_common],
                                     axis=0) for p in parts], axis=1)
                        Zte_A = np.concatenate([
                            np.stack([zmaps[p][gi]["z"] for gi in ev_common],
                                     axis=0) for p in parts], axis=1)
                        Xtr_p = Xall_j[np.asarray(tr_common, dtype=np.int64)]
                        Vtr_p = Vall_j[np.asarray(tr_common, dtype=np.int64)]
                        Xte_p = Xall_j[np.asarray(ev_common, dtype=np.int64)]
                        Vte_p = Vall_j[np.asarray(ev_common, dtype=np.int64)]
                        rec = CA.fit_masked_recovery(
                            Ztr_A, Xtr_p, Vtr_p, kind_j, family=family,
                            steps=args.recovery_steps, lr=probe_config["lr"],
                            seed=probe_config["seed"], device=device,
                            hidden=probe_config["hidden"])
                        res = CA.eval_masked_recovery(
                            rec, Zte_A, Xte_p, Vte_p)
                        ratio = (res["loss"] / base_rec["loss"]
                                 if base_rec["loss"] not in (0.0, None)
                                 and np.isfinite(base_rec["loss"]) and
                                 base_rec["loss"] > 0 else None)
                        rec_rows.append({
                            "dataset": dataset, "fold": int(fold_id),
                            "eval_scope": scope_name, "target": tname,
                            "target_kind": kind_j,
                            "target_shape": json.dumps(
                                list(np.shape(Xall_j[0]))),
                            "probe_family": family,
                            "source_role": role,
                            "source_components": "+".join(parts),
                            "source_dim": int(Ztr_A.shape[1]),
                            "n_train": int(len(tr_common)),
                            "n_eval": int(len(ev_common)),
                            "n_valid_eval": res["n_valid"],
                            "loss": res["loss"], "mae": res["mae"],
                            "r2": res["r2"], "acc": res["acc"],
                            "baseline_no_input_loss": base_rec["loss"],
                            "gain_over_none": base_rec["loss"] - res["loss"]
                            if np.isfinite(res["loss"]) and
                            np.isfinite(base_rec["loss"]) else None,
                            "loss_ratio_to_none": ratio,
                        })

    # CKA across selected components
    for scope_name in ("source_val", "cross_test"):
        eval_side = "val" if scope_name == "source_val" else "test"
        for i in range(len(selections)):
            for j in range(i, len(selections)):
                ci, cj = selections[i], selections[j]
                if not zmaps.get(ci) or not zmaps.get(cj):
                    continue
                common_ev = sorted(
                    {gi for gi, m in zmaps[ci].items()
                     if m["side"] == eval_side} &
                    {gi for gi, m in zmaps[cj].items()
                     if m["side"] == eval_side})
                if len(common_ev) < 2:
                    continue
                if args.max_cka_samples and len(common_ev) > \
                        int(args.max_cka_samples):
                    sel = np.unique(np.linspace(
                        0, len(common_ev) - 1,
                        int(args.max_cka_samples)).round().astype(int))
                    common_ev = [common_ev[k] for k in sel]
                za = np.stack([zmaps[ci][gi]["z"] for gi in common_ev],
                              axis=0)
                zb = np.stack([zmaps[cj][gi]["z"] for gi in common_ev],
                              axis=0)
                ycka = np.asarray([int(action_vals[gi])
                                   for gi in common_ev], dtype=np.int64)
                v = CA.linear_cka(za, zb)
                vac, nac = CA.action_conditioned_cka(za, zb, ycka)
                cka_rows.append({
                    "dataset": dataset, "fold": int(fold_id),
                    "eval_scope": scope_name,
                    "component_i": ci, "component_j": cj,
                    "cka_linear": v,
                    "cka_action_conditioned": vac,
                    "n_action_classes_used": nac,
                    "n_samples": int(len(common_ev)),
                })

    # ---------------- Stage 2 treatments ----------------
    jobs = list(args.stage2_jobs)
    for cid in selections:
        # Synthetic N0 stage2 row from Stage1 result
        res0 = stage1_result_by_cid.get(cid)
        if res0 is not None:
            summary = res0["common_summary"]
            stage2_rows.append({
                "dataset": dataset, "fold": int(fold_id),
                "held_out_identity": held_subject,
                "task_version": split_spec.get("task_version"),
                "task_card_sha256": split_spec.get("task_card_sha256"),
                "split_hash": split_spec.get("split_hash"),
                "component_id": cid, "treatment_id": "N0",
                "reference_mode": "not_applicable",
                "analysis_label": "protocol_treatment",
                "control_only": False,
                "sample_internal_control_used": False,
                "formal_static_reference_available": None,
                "reference_protocol": "not_applicable_no_reference_used",
                "reference_is_formal_independent_static_reference": None,
                "reference_independent_of_instance": None,
                "reference_missing_reference_entry_count": 0,
                "treatment_status": "identity",
                "treatment_status_counts": json.dumps({"identity":
                                                       len(n0_entries_by_cid[cid])}),
                "applied": True, "adapted_available": True,
                "adaptation_status": "adapted",
                "adaptation_policy":
                    COMP.COMPONENT_SPECS[cid]["adaptation_policy"],
                "fft_used": True if cid in (
                    "wave.raw", "wave.centered", "wave.u", "env.e",
                    "env.v_env", "env.xi", "wave.abs_v", "wave.square_z",
                    "wave.group_left", "wave.complement_left",
                    "wave.group_right", "wave.complement_right",
                    "coord.G", "coord.eta") else False,
                "native_shape": json.dumps(
                    COMP.COMPONENT_SPECS[cid].get("native_shape_pattern")),
                "adapted_shape": json.dumps(
                    COMP.COMPONENT_SPECS[cid].get("adapted_tail_shape")),
                "native_restoration_checked_count": len(
                    n0_entries_by_cid[cid]),
                "native_restoration_exact_count": len(
                    n0_entries_by_cid[cid]),
                "native_restoration_all_exact": True,
                "native_restoration_max_abs_error_max": 0.0,
                "n_common_train": summary["train"]["n_common"],
                "n_common_val": summary["val"]["n_common"],
                "n_common_test": summary["test"]["n_common"],
                "common_status": res0["status"],
                "metrics_status": res0["flat_metrics"].get("metrics_status"),
                "skip_reason": res0.get("skip_reason"),
                "identity_reused": True, "identity_exact_match": True,
                "identity_max_abs_diff": 0.0,
                "outer_test_evaluated": bool(
                    res0.get("outer_test_evaluated", False)),
                "outer_test_used_for_model_selection": False,
                "outer_test_used_for_encoder_fit": False,
                "test_labels_used_for_fit_or_selection": False,
                "encoder_labels_used_for_fit": False,
                "device": device, "seed": int(args.seed),
                "encoder_config_hash": ENC.encoder_config_hash(
                    encoder_config),
                **res0["flat_metrics"],
            })
    for job in jobs:
        cid = job["component_id"]
        tid = job["treatment_id"]
        if cid not in selections:
            continue
        key = f"{cid}__{tid}"
        trec = cache.treatments.get(key)
        if trec is None:
            continue
        st_app = trec.get("applicability_status")
        missing_ref = bool(trec.get("missing_reference", False))
        base_row = {
            "dataset": dataset, "fold": int(fold_id),
            "held_out_identity": held_subject,
            "task_version": split_spec.get("task_version"),
            "task_card_sha256": split_spec.get("task_card_sha256"),
            "split_hash": split_spec.get("split_hash"),
            "component_id": cid, "treatment_id": tid,
            "reference_mode": "not_applicable",
            "treatment_status": trec.get("treatment_status"),
            "treatment_status_counts": json.dumps(
                trec.get("per_instance_status_counts", {})),
            "adaptation_status": trec.get("treatment_status"),
            "adaptation_policy": trec.get("adaptation_policy"),
            "fft_used": None,
            "native_restoration_checked_count":
                trec.get("restoration_checked_count"),
            "native_restoration_exact_count":
                trec.get("restoration_exact_count"),
            "native_restoration_all_exact": (
                None if trec.get("restoration_checked_count") in (None, 0)
                else trec.get("restoration_exact_count")
                == trec.get("restoration_checked_count")
            ),
            "native_restoration_max_abs_error_max":
                trec.get("restoration_max_abs_error_max"),
            "restore_formula": trec.get("restore_formula"),
            "formula": trec.get("formula"),
            "removed_quantity_keys": json.dumps(
                trec.get("removed_quantity_keys")),
            "reference_source": None,
            "device": device, "seed": int(args.seed),
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        }
        if missing_ref or st_app in ("missing_reference", "not_applicable"):
            row = {
                **base_row,
                "analysis_label": ("formal_missing_reference"
                                   if missing_ref else st_app),
                "control_only": False,
                "sample_internal_control_used": False,
                "formal_static_reference_available": False
                if missing_ref else None,
                "reference_protocol": (
                    "missing_reference_no_external_static_reference"
                    if missing_ref else "not_applicable"),
                "reference_is_formal_independent_static_reference": False
                if missing_ref else None,
                "reference_independent_of_instance": False
                if missing_ref else None,
                "reference_missing_reference_entry_count":
                    0,
                "reference_missing_reason": trec.get("reason"),
                "common_status": ("missing_reference" if missing_ref
                                  else "not_applicable"),
                "metrics_status": ("unavailable_missing_reference"
                                   if missing_ref
                                   else "unavailable_not_applicable"),
                "skip_reason": trec.get("reason"),
                "applied": False, "adapted_available": False,
                "n_common_train": 0, "n_common_val": 0, "n_common_test": 0,
                "outer_test_evaluated": False,
                "outer_test_used_for_model_selection": False,
                "outer_test_used_for_encoder_fit": False,
                "test_labels_used_for_fit_or_selection": False,
                "encoder_labels_used_for_fit": False,
                "identity_reused": False,
                "mae": None, "r2": None, "loss": None,
            }
            stage2_rows.append(row)
            common_coverage_rows.append({
                "dataset": dataset, "fold": int(fold_id),
                "component_id": cid, "treatment_id": tid,
                "reference_mode": "not_applicable",
                "status": row["common_status"],
                "skip_reason": trec.get("reason"),
                "common_train_n": 0, "common_val_n": 0, "common_test_n": 0,
            })
            continue
        # applied treatment with adapted cache
        Xt_all, Vt_all = cache.get_treatment(cid, tid, with_valid=True)
        spec_item = dict(COMP.COMPONENT_SPECS[cid])
        policy = spec_item["adaptation_policy"]
        after_entries = []
        for side in ("train", "val", "test"):
            for gi in idx_by_side[side]:
                rec = cache.instances[gi]
                # per-instance status from treatment manifest summary
                status_i = "applied"
                adapted_avail = bool(np.asarray(Vt_all[gi], dtype=bool).any())
                entry, _ = _make_entry(
                    cid, tid, gi, side, rec, spec_item, policy,
                    Xt_all[gi], Vt_all[gi],
                    treatment_status=status_i,
                    adapted_available=adapted_avail,
                    adaptation_status=("adapted" if adapted_avail
                                       else "unavailable"))
                if not adapted_avail:
                    entry["encoder_data_usable"] = False
                    entry["encoder_reason"] = "treated_adaptation_unavailable"
                after_entries.append(entry)
        before_entries = n0_entries_by_cid[cid]
        result = EV.run_common_pair_experiment(
            (cid, tid, "not_applicable"), before_entries, after_entries,
            classes, encoder_config=encoder_config,
            readout_config=readout_config, device=device,
            seed=int(args.seed), expected_side_counts=expected_side_counts,
            before_encoder_cache=before_encoder_cache)
        summary = result["common_summary"]
        flat = result["flat_metrics"]
        row = {
            **base_row,
            "analysis_label": "protocol_treatment",
            "control_only": False,
            "sample_internal_control_used": False,
            "formal_static_reference_available": None,
            "reference_protocol": "not_applicable_no_reference_used",
            "reference_is_formal_independent_static_reference": None,
            "reference_independent_of_instance": None,
            "reference_missing_reference_entry_count": 0,
            "reference_missing_reason": None,
            "applied": bool(any(e.get("treatment_status") == "applied"
                                for e in after_entries)),
            "adapted_available": bool(any(e.get("adapted_available")
                                          for e in after_entries)),
            "native_shape": json.dumps(
                spec_item.get("native_shape_pattern")),
            "adapted_shape": json.dumps(
                trec.get("shape", spec_item.get("adapted_tail_shape"))),
            "n_common_train": summary["train"]["n_common"],
            "n_common_val": summary["val"]["n_common"],
            "n_common_test": summary["test"]["n_common"],
            "common_status": result["status"],
            "metrics_status": flat.get("metrics_status"),
            "skip_reason": result.get("skip_reason"),
            "identity_reused": bool(result.get("identity_reused")),
            "identity_exact_match": result.get("identity_exact_match"),
            "identity_max_abs_diff": result.get("identity_max_abs_diff"),
            "outer_test_evaluated": bool(
                result.get("outer_test_evaluated", False)),
            "outer_test_used_for_model_selection": False,
            "outer_test_used_for_encoder_fit": False,
            "test_labels_used_for_fit_or_selection": False,
            "encoder_labels_used_for_fit": False,
            **flat,
        }
        stage2_rows.append(row)
        if result["status"] == "ok" and result.get("branches") is not None:
            before_b2 = result["branches"]["before"]
            after_b2 = result["branches"]["after"]
            before_lin2 = result["branches"]["before_readouts"]["linear"]
            after_lin2 = result["branches"]["after_readouts"]["linear"]
            for side in EV.SIDES:
                ids_side = result["common_ids"][side]
                if not ids_side:
                    continue
                bmap = {e["instance_id"]: e for e in
                        before_b2[f"{side}_entries"]}
                amap = {e["instance_id"]: e for e in
                        after_b2[f"{side}_entries"]}
                labels_side = after_b2[f"labels_{side}"]
                pred_b = before_lin2[f"pred_{side}"]
                pred_a = after_lin2[f"pred_{side}"]
                probs_b = before_lin2[f"probs_{side}"]
                probs_a = after_lin2[f"probs_{side}"]
                for jj, iid in enumerate(ids_side):
                    ae = amap[iid]
                    be = bmap[iid]
                    tl = int(labels_side[jj])
                    pb = int(pred_b[jj])
                    pa = int(pred_a[jj])
                    prediction_rows.append({
                        "dataset": dataset, "fold": int(fold_id),
                        "component_id": cid, "treatment_id": tid,
                        "reference_mode": "not_applicable",
                        "split_side": side,
                        "global_index": int(ae["global_index"]),
                        "instance_id": iid,
                        "subject": ae.get("subject"),
                        "class_name": ae.get("class_name"),
                        "true_label": tl,
                        "before_pred_label": pb,
                        "before_pred_class_name": (
                            classes[pb] if 0 <= pb < len(classes) else ""),
                        "before_prob_true_class": (
                            float(probs_b[jj, tl]) if probs_b.size and
                            0 <= tl < probs_b.shape[1] else None),
                        "after_pred_label": pa,
                        "pred_label": pa,
                        "pred_class_name": (
                            classes[pa] if 0 <= pa < len(classes) else ""),
                        "after_prob_true_class": (
                            float(probs_a[jj, tl]) if probs_a.size and
                            0 <= tl < probs_a.shape[1] else None),
                        "prob_true_class": (
                            float(probs_a[jj, tl]) if probs_a.size and
                            0 <= tl < probs_a.shape[1] else None),
                        "treatment_status": ae.get("treatment_status"),
                        "common_subset_member": True,
                        "outer_test_used_for_model_selection": False,
                        "test_label_used_for_fit_or_selection": False,
                    })
        common_coverage_rows.append({
            "dataset": dataset, "fold": int(fold_id),
            "component_id": cid, "treatment_id": tid,
            "reference_mode": "not_applicable",
            "status": result["status"],
            "skip_reason": result.get("skip_reason"),
            "common_train_n": summary["train"]["n_common"],
            "common_val_n": summary["val"]["n_common"],
            "common_test_n": summary["test"]["n_common"],
            "common_train_coverage_of_split":
                summary["train"]["common_coverage_of_expected_split"],
            "common_val_coverage_of_split":
                summary["val"]["common_coverage_of_expected_split"],
            "common_test_coverage_of_split":
                summary["test"]["common_coverage_of_expected_split"],
            "treatment_status_summary": json.dumps(
                dict(Counter(str(e.get("treatment_status"))
                             for e in after_entries))),
        })
        if result["status"] == "ok" and result.get("branches") is not None:
            cdir = os.path.join(out_dir, "features",
                                f"fold_{int(fold_id)}")
            os.makedirs(cdir, exist_ok=True)
            fname = f"{safe_id(cid)}__{safe_id(tid)}__not_applicable.npz"
            fpath = os.path.join(cdir, fname)
            common_ids = result["common_ids"]
            before_b = result["branches"]["before"]
            after_b = result["branches"]["after"]
            cache_arrays = {"metadata_json": np.asarray(json.dumps({
                "schema": SPECS.FEATURE_CACHE_SCHEMA,
                "dataset": dataset, "fold": int(fold_id),
                "component_id": cid, "treatment_id": tid,
                "reference_mode": "not_applicable",
                "status": result["status"],
                "encoder_config_hash":
                    ENC.encoder_config_hash(encoder_config),
                "common_summary": summary,
            }, ensure_ascii=False))}
            payload = {"component_id": cid, "treatment_id": tid,
                       "branch": "before_after",
                       "common_ids_by_side": common_ids,
                       "global_index_by_side": {},
                       "label_by_side": {},
                       "embedding_before_by_side": {},
                       "embedding_after_by_side": {}}
            for side in EV.SIDES:
                ids_side = common_ids[side]
                before_side = before_b[f"{side}_entries"]
                after_side = after_b[f"{side}_entries"]
                gi_before = [int(e["global_index"]) for e in before_side]
                gi_after = [int(e["global_index"]) for e in after_side]
                cache_arrays[f"common_{side}_instance_id"] = np.asarray(
                    ids_side, dtype="<U160")
                cache_arrays[f"common_{side}_global_index"] = np.asarray(
                    gi_after, dtype=np.int64)
                cache_arrays[f"common_{side}_label"] = np.asarray(
                    after_b[f"labels_{side}"], dtype=np.int64)
                cache_arrays[f"embedding_before_{side}"] = np.asarray(
                    before_b[f"z_{side}"], dtype=np.float32)
                cache_arrays[f"embedding_after_{side}"] = np.asarray(
                    after_b[f"z_{side}"], dtype=np.float32)
                payload["global_index_by_side"][side] = gi_after
                payload["label_by_side"][side] = np.asarray(
                    after_b[f"labels_{side}"], dtype=np.int64)
                payload["embedding_before_by_side"][side] = np.asarray(
                    before_b[f"z_{side}"], dtype=np.float32)
                payload["embedding_after_by_side"][side] = np.asarray(
                    after_b[f"z_{side}"], dtype=np.float32)
            np.savez(fpath, **cache_arrays)
            feature_index.append({
                "dataset": dataset, "fold": int(fold_id),
                "component_id": cid, "treatment_id": tid,
                "reference_mode": "not_applicable", "path": fpath,
                "status": result["status"],
                "n_common_available": int(sum(
                    len(common_ids[s]) for s in EV.SIDES)),
                "feature_dim": int(flat.get("after_encoder_latent_dim") or 0),
                "task_version": split_spec.get("task_version"),
                "split_hash": split_spec.get("split_hash"),
                "target_T": int(cache.target_T),
                "encoder_config_hash":
                    ENC.encoder_config_hash(encoder_config),
            })
            stage2_feature_payloads.append(payload)

    # ---------------- Write per-fold outputs ----------------
    fold_dir = os.path.join(out_dir, "results", f"fold_{int(fold_id)}")
    os.makedirs(fold_dir, exist_ok=True)
    _write_csv(os.path.join(fold_dir, "predictions.csv"), prediction_rows)
    _write_csv(os.path.join(fold_dir, "stage1_summary.csv"), stage1_rows)
    _write_csv(os.path.join(fold_dir, "stage2_treatment_pairs.csv"),
               stage2_rows)
    _write_csv(os.path.join(fold_dir, "readout.csv"), readout_rows)
    _write_csv(os.path.join(fold_dir, "conditional_readouts.csv"),
               cond_rows)
    _write_csv(os.path.join(fold_dir, "combination_increments.csv"),
               combo_rows)
    _write_csv(os.path.join(fold_dir, "recovery.csv"), rec_rows)
    _write_csv(os.path.join(fold_dir, "cka_matrix.csv"), cka_rows)
    _write_csv(os.path.join(fold_dir, "operator_recovery.csv"),
               operator_rows)
    _write_csv(os.path.join(fold_dir, "common_subset_coverage.csv"),
               common_coverage_rows)
    SD.write_json(os.path.join(fold_dir, "feature_cache_index.json"), {
        "schema": SPECS.FEATURE_CACHE_SCHEMA,
        "dataset": dataset, "fold": int(fold_id),
        "task_version": split_spec.get("task_version"),
        "split_hash": split_spec.get("split_hash"),
        "target_T": int(cache.target_T),
        "n_files": len(feature_index), "files": feature_index,
    })
    fold_result = {
        "schema": SPECS.RESULT_SCHEMA,
        "dataset": dataset, "fold": int(fold_id),
        "task_version": split_spec.get("task_version"),
        "task_card_sha256": split_spec.get("task_card_sha256"),
        "split_hash": split_spec.get("split_hash"),
        "held_out_identity": held,
        "held_out_subject": held_subject,
        "strict_split_cache_binding_validated": bool(binding),
        "split_cache_binding": binding,
        "outer_test_excluded": False,
        "outer_test_evaluated": True,
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "test_labels_used_for_fit_or_selection": False,
        "encoder_labels_used_for_fit": False,
        "n_source_train_expected": expected_side_counts["train"],
        "n_source_val_expected": expected_side_counts["val"],
        "n_test_expected": expected_side_counts["test"],
        "target_T": int(cache.target_T),
        "selected_components": selections,
        "encoder_config": dict(encoder_config),
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "readout_config": dict(readout_config),
        "probe_config": dict(probe_config),
        "stage1_rows": stage1_rows,
        "stage2_rows": stage2_rows,
        "feature_cache_files": feature_index,
        "device": device, "seed": int(args.seed),
        "gpu_guard": guard,
        "elapsed_sec": float(time.time() - t_fold),
        "status": "completed",
    }
    SD.write_json(os.path.join(fold_dir, "fold_result.json"), fold_result)

    # ---------------- Info-space analysis for the fold ----------------
    if not args.skip_info_space and feature_payloads:
        info_dir = os.path.join(out_dir, "info_space",
                                f"fold_{int(fold_id)}")
        info_entries = []
        for cid, pay in feature_payloads.items():
            info_entries.append({
                "component_id": cid, "treatment_id": "N0",
                "branch": "before",
                "ids_by_side": pay["ids_by_side"],
                "global_index_by_side": pay["global_index_by_side"],
                "embedding_by_side": pay["embedding_by_side"],
            })
        info_summary = IS.run_info_space_fold(
            info_dir, fold_id=int(fold_id), split_spec=split_spec,
            cache=cache, feature_entries=info_entries,
            treatment_scope="stage1_N0", seed=int(args.seed))
        # before/after relation rows for applied Stage2 treatments
        ba_rows = _compute_before_after_relations(
            partition_info := {
                "fold_id": int(fold_id), "split_spec": split_spec,
                "cache": cache, "classes": classes,
                "source_subjects": source_subjects},
            stage2_feature_payloads, seed=int(args.seed))
        _write_csv(os.path.join(info_dir, "before_after_relations.csv"),
                   ba_rows)
        SD.write_json(os.path.join(info_dir, "info_space_summary.json"), {
            "schema": "emg_sequence_info_space_summary/v1",
            **info_summary,
            "n_before_after_relation_rows": len(ba_rows),
        })
        fold_result["info_space"] = {**info_summary,
                                     "n_before_after_relation_rows":
                                         len(ba_rows)}
    SD.write_json(os.path.join(fold_dir, "fold_result.json"), fold_result)

    # ---------------- optional feature cache payload save ----------------
    if args.save_embedding_payloads:
        npz_dir = os.path.join(fold_dir, "embedding_payloads")
        os.makedirs(npz_dir, exist_ok=True)
        for cid, pay in feature_payloads.items():
            arrs = {}
            for side, arr in pay["embedding_by_side"].items():
                arrs[f"{side}_embedding"] = arr
                arrs[f"{side}_global_index"] = np.asarray(
                    pay["global_index_by_side"][side], dtype=np.int64)
                arrs[f"{side}_instance_id"] = np.asarray(
                    pay["ids_by_side"][side], dtype="<U128")
            np.savez(os.path.join(npz_dir, f"{safe_id(cid)}.npz"), **arrs)
    print(json.dumps({
        "completed_dataset": dataset, "fold": int(fold_id),
        "components": len(selections),
        "stage1_rows": len(stage1_rows),
        "stage2_rows": len(stage2_rows),
        "readout_rows": len(readout_rows),
        "conditional_rows": len(cond_rows),
        "combination_rows": len(combo_rows),
        "recovery_rows": len(rec_rows),
        "cka_rows": len(cka_rows),
        "n_source_train_used": len(train_idx),
        "n_source_val_used": len(val_idx),
        "n_test_used": len(test_idx),
        "device": device,
        "elapsed_sec": round(float(time.time() - t_fold), 2),
    }, ensure_ascii=False), flush=True)
    return fold_result


def _compute_before_after_relations(fold_ctx, payloads, seed=0, k_main=5):
    """Compute compact before/after discrete relation rows for applied jobs."""
    if not payloads:
        return []
    fold_id = fold_ctx["fold_id"]
    split_spec = fold_ctx["split_spec"]
    classes = fold_ctx["classes"]
    source_subjects = fold_ctx["source_subjects"]
    subj_to_cls = {s: i for i, s in enumerate(source_subjects)}
    cache = fold_ctx["cache"]
    rows = []
    for pay in payloads:
        cid = pay["component_id"]
        tid = pay["treatment_id"]
        gib = {s: np.asarray(pay["global_index_by_side"].get(s, []),
                             dtype=np.int64) for s in EV.SIDES}
        if len(gib["train"]) < 3:
            continue
        for scope in ("source_val", "cross_test"):
            side = "val" if scope == "source_val" else "test"
            z_tr_b = np.asarray(pay["embedding_before_by_side"].get("train"),
                                dtype=np.float64)
            z_tr_a = np.asarray(pay["embedding_after_by_side"].get("train"),
                                dtype=np.float64)
            if z_tr_b.size == 0 or z_tr_a.size == 0:
                continue
            pca_b = IS.fit_pca_full_svd(z_tr_b)
            pca_a = IS.fit_pca_full_svd(z_tr_a)
            km_b = IS.fit_kmeans_pca95(pca_b, z_tr_b, k_main, seed=seed) \
                if pca_b.get("status") == "ok" else {
                    "status": pca_b.get("status"), "reason": "pca_unavailable"}
            km_a = IS.fit_kmeans_pca95(pca_a, z_tr_a, k_main, seed=seed) \
                if pca_a.get("status") == "ok" else {
                    "status": pca_a.get("status"), "reason": "pca_unavailable"}
            ev_gis = gib[side]
            labs = np.asarray(pay["label_by_side"].get(side, []),
                              dtype=np.int64)
            if len(ev_gis) == 0 or not (km_b.get("status") == "ok" and
                                        km_a.get("status") == "ok"):
                continue
            zb = np.asarray(pay["embedding_before_by_side"].get(side),
                            dtype=np.float64)
            za = np.asarray(pay["embedding_after_by_side"].get(side),
                            dtype=np.float64)
            cl_b = IS.predict_kmeans(km_b, pca_b, zb)
            cl_a = IS.predict_kmeans(km_a, pca_a, za)
            # subject labels for source_val
            s_lab = np.full(len(ev_gis), -1, dtype=np.int64)
            if scope == "source_val":
                subj_meta = {str(x): i for i, x in enumerate(
                    np.asarray(cache.meta["subject"]).tolist())}
                # encode source subject class ids
                raw_s = np.asarray(cache.meta["subject"])
                for j, gi in enumerate(ev_gis):
                    s_lab[j] = subj_to_cls.get(str(raw_s[int(gi)]), -1)
            for tgt_name, tgt_lab in (
                    ("target:action_Y", labs),
                    ("target:subject_S", s_lab)):
                if np.any(tgt_lab < 0):
                    continue
                r_b = IS.relation_scores(cl_b, tgt_lab)
                r_a = IS.relation_scores(cl_a, tgt_lab)
                for direction, sl, tl in (
                        ("component_to_target", None, None),):
                    status = "ok" if (r_b["status"] == "ok" and
                                      r_a["status"] == "ok") else (
                        f"before:{r_b['status']};after:{r_a['status']}")
                    rows.append({
                        "dataset": SPECS.DATASET, "fold": int(fold_id),
                        "split_hash": split_spec.get("split_hash"),
                        "scope": scope, "component_id": cid,
                        "treatment_id": tid,
                        "before_node":
                            f"cluster:{cid}:N0:before:k{k_main}",
                        "after_node":
                            f"cluster:{cid}:{tid}:before_after:k{k_main}",
                        "source_node": "component_cluster",
                        "target_node": tgt_name,
                        "n_pair_before": r_b["n_pair"],
                        "n_pair_after": r_a["n_pair"],
                        "F_before": r_b["F"], "F_after": r_a["F"],
                        "expected_F_before": r_b["expected_F"],
                        "expected_F_after": r_a["expected_F"],
                        "C_before": r_b["C"], "C_after": r_a["C"],
                        "delta_F": (r_a["F"] - r_b["F"]
                                    if r_a["F"] is not None and
                                    r_b["F"] is not None else None),
                        "delta_C": (r_a["C"] - r_b["C"]
                                    if r_a["C"] is not None and
                                    r_b["C"] is not None else None),
                        "status": status,
                        "reason": (r_b.get("reason") or r_a.get("reason")),
                        "split_hash_binding": "same_common_support_"
                                              "train_val_test",
                    })
    return rows


def aggregate_results(out_dir, split_dir, datasets):
    out_dir = os.path.abspath(out_dir)
    all_s1, all_s2, all_ro, all_cond, all_combo, all_rec, all_cka = \
        [], [], [], [], [], [], []
    all_op, all_cov, all_pred = [], [], []
    completion = []
    for ds in datasets:
        sp_path = os.path.join(split_dir, f"{ds}_split.json")
        expected_folds = []
        if os.path.exists(sp_path):
            with open(sp_path, encoding="utf-8") as f:
                sp = json.load(f)
            expected_folds = [int(f["fold"]) for f in sp.get("folds", [])]
        done = set()
        res_dir = os.path.join(out_dir, "results")
        if os.path.isdir(res_dir):
            for name in sorted(os.listdir(res_dir)):
                if not name.startswith("fold_"):
                    continue
                fr_path = os.path.join(res_dir, name, "fold_result.json")
                if not os.path.exists(fr_path):
                    continue
                with open(fr_path, encoding="utf-8") as f:
                    fr = json.load(f)
                if fr.get("status") != "completed":
                    continue
                fid = int(fr["fold"])
                done.add(fid)
                all_s1.extend(fr.get("stage1_rows", []))
                all_s2.extend(fr.get("stage2_rows", []))
                all_ro.extend(_read_csv_if(os.path.join(
                    res_dir, name, "readout.csv")))
                all_cond.extend(_read_csv_if(os.path.join(
                    res_dir, name, "conditional_readouts.csv")))
                all_combo.extend(_read_csv_if(os.path.join(
                    res_dir, name, "combination_increments.csv")))
                all_rec.extend(_read_csv_if(os.path.join(
                    res_dir, name, "recovery.csv")))
                all_cka.extend(_read_csv_if(os.path.join(
                    res_dir, name, "cka_matrix.csv")))
                all_op.extend(_read_csv_if(os.path.join(
                    res_dir, name, "operator_recovery.csv")))
                all_cov.extend(_read_csv_if(os.path.join(
                    res_dir, name, "common_subset_coverage.csv")))
                all_pred.extend(_read_csv_if(os.path.join(
                    res_dir, name, "predictions.csv")))
                completion.append({
                    "dataset": ds, "fold": fid, "status": "completed",
                    "task_version": fr.get("task_version"),
                    "split_hash": fr.get("split_hash"),
                    "held_out_identity": fr.get("held_out_subject"),
                    "components_executed": ",".join(
                        fr.get("selected_components", [])),
                    "n_source_train_used": fr.get("n_source_train_expected"),
                    "n_source_val_used": fr.get("n_source_val_expected"),
                    "n_test_used": fr.get("n_test_expected"),
                    "device": fr.get("device"),
                    "elapsed_sec": fr.get("elapsed_sec"),
                    "encoder_config_hash": fr.get("encoder_config_hash"),
                    "task_card_sha256": fr.get("task_card_sha256"),
                })
        for fid in expected_folds:
            if fid not in done:
                completion.append({
                    "dataset": ds, "fold": fid, "status": "pending",
                    "task_version": None, "split_hash": None,
                    "held_out_identity": None, "components_executed": "",
                    "n_source_train_used": None, "n_source_val_used": None,
                    "n_test_used": None, "device": None,
                    "elapsed_sec": None, "encoder_config_hash": None,
                    "task_card_sha256": None,
                })
    _write_csv(os.path.join(out_dir, "stage1_summary.csv"), all_s1)
    _write_csv(os.path.join(out_dir, "stage2_treatment_pairs.csv"), all_s2)
    _write_csv(os.path.join(out_dir, "readout.csv"), all_ro)
    _write_csv(os.path.join(out_dir, "conditional_readouts.csv"), all_cond)
    _write_csv(os.path.join(out_dir, "combination_increments.csv"),
               all_combo)
    _write_csv(os.path.join(out_dir, "recovery.csv"), all_rec)
    _write_csv(os.path.join(out_dir, "cka_matrix.csv"), all_cka)
    _write_csv(os.path.join(out_dir, "operator_recovery.csv"), all_op)
    _write_csv(os.path.join(out_dir, "common_subset_coverage.csv"), all_cov)
    _write_csv(os.path.join(out_dir, "completion_matrix.csv"), completion)
    _write_csv(os.path.join(out_dir, "per_instance_readout_predictions.csv"),
               all_pred)
    SD.write_json(os.path.join(out_dir, "stage1_summary.json"), {
        "schema": SPECS.RESULT_SCHEMA, "dataset": SPECS.DATASET,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "n_rows": len(all_s1), "rows": all_s1,
    })
    SD.write_json(os.path.join(out_dir, "stage2_treatment_pairs.json"), {
        "schema": SPECS.RESULT_SCHEMA, "dataset": SPECS.DATASET,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "n_rows": len(all_s2), "rows": all_s2,
        "reference_note": "no external rest/MVC/static reference exists in "
                          "EMG v1; reference-dependent treatments recorded "
                          "as missing_reference, never fabricated",
    })
    SD.write_json(os.path.join(out_dir, "completion_matrix.json"), {
        "schema": "emg_sequence_completion_matrix/v1",
        "dataset": SPECS.DATASET,
        "n_completed_folds": sum(1 for c in completion
                                 if c["status"] == "completed"),
        "n_pending_folds": sum(1 for c in completion
                               if c["status"] == "pending"),
        "rows": completion,
    })
    return {
        "n_stage1_rows": len(all_s1),
        "n_stage2_rows": len(all_s2),
        "n_readout_rows": len(all_ro),
        "n_conditional_rows": len(all_cond),
        "n_combination_rows": len(all_combo),
        "n_recovery_rows": len(all_rec),
        "n_cka_rows": len(all_cka),
        "n_operator_recovery_rows": len(all_op),
        "n_completed_folds": sum(1 for c in completion
                                 if c["status"] == "completed"),
        "n_pending_folds": sum(1 for c in completion
                               if c["status"] == "pending"),
    }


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
        "optimizer": "adam", "loss_continuous": "mse",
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


def main():
    ap = argparse.ArgumentParser()
    default_out = os.path.join(SD.PROJECT_ROOT, "experiments",
                               "emg_full_sequence_har_20261220")
    ap.add_argument("--out_dir", default=default_out)
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--fold", "--folds", dest="folds", nargs="+",
                    type=int, default=[0])
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--stage2_jobs_json", default=None)
    ap.add_argument("--recovery_plan_json", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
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
    ap.add_argument("--lowdim_mode", default="identity_retain")
    ap.add_argument("--readout_steps", type=int, default=300)
    ap.add_argument("--readout_lr", type=float, default=0.05)
    ap.add_argument("--readout_weight_decay", type=float, default=1e-2)
    ap.add_argument("--readout_eval_every", type=int, default=25)
    ap.add_argument("--no_nonlinear_readout", action="store_true")
    ap.add_argument("--probe_families", nargs="+", default=["linear", "mlp"])
    ap.add_argument("--probe_steps", type=int, default=100)
    ap.add_argument("--probe_lr", type=float, default=0.01)
    ap.add_argument("--probe_hidden", type=int, default=64)
    ap.add_argument("--recovery_families", nargs="+", default=["linear"])
    ap.add_argument("--recovery_steps", type=int, default=100)
    ap.add_argument("--recovery_both_scopes", action="store_true")
    ap.add_argument("--combination_components", nargs="+", default=None)
    ap.add_argument("--max_cka_samples", type=int, default=256)
    ap.add_argument("--skip_info_space", action="store_true")
    ap.add_argument("--skip_split_binding_validation", action="store_true")
    ap.add_argument("--save_embedding_payloads", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    ap.add_argument("--torch_num_threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(max(1, int(args.torch_num_threads)))
    out_dir = os.path.abspath(args.out_dir)
    cache_dir = os.path.abspath(args.cache_dir or os.path.join(
        out_dir, "cache", f"{SPECS.DATASET}_T{SPECS.DEFAULT_TARGET_T}"))
    split_dir = os.path.join(out_dir, "splits")
    split_file = args.split_file or os.path.join(
        split_dir, f"{SPECS.DATASET}_split.json")
    if args.stage2_jobs_json is None:
        cand = os.path.join(out_dir, "configs",
                            "emg_sequence_stage2_jobs.json")
        if os.path.exists(cand):
            args.stage2_jobs_json = cand
    if args.stage2_jobs_json and os.path.exists(args.stage2_jobs_json):
        with open(args.stage2_jobs_json, encoding="utf-8") as f:
            jd = json.load(f)
        args.stage2_jobs = list(jd.get("jobs", jd))
    else:
        args.stage2_jobs = []
    if args.recovery_plan_json is None:
        cand = os.path.join(out_dir, "configs",
                            "emg_recovery_plan_v2.json")
        if os.path.exists(cand):
            args.recovery_plan_json = cand
    recovery_plan = _load_recovery_plan(args.recovery_plan_json)
    encoder_config = _build_encoder_config(args)
    readout_config = _build_readout_config(args)
    probe_config = {
        "steps": int(args.probe_steps), "lr": float(args.probe_lr),
        "hidden": int(args.probe_hidden), "seed": int(args.seed),
        "device": str(args.device),
    }
    os.makedirs(out_dir, exist_ok=True)
    if args.aggregate_only:
        summary = aggregate_results(out_dir, split_dir, [SPECS.DATASET])
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    guard = _protect_cuda(args.device)
    folds = [int(x) for x in args.folds]
    fold_results = []
    for fold_id in folds:
        status_path = os.path.join(out_dir, "status",
                                   f"fold_{fold_id}_status.json")
        SD.write_json(status_path, {
            "status": "running", "fold": fold_id,
            "device": str(args.device), "gpu_guard": guard,
            "started_unix": time.time(),
        })
        try:
            fr = process_fold(
                SPECS.DATASET, fold_id, args, out_dir, cache_dir, split_file,
                SD.PROJECT_ROOT, encoder_config, readout_config,
                probe_config, recovery_plan)
            fold_results.append({
                "fold": fold_id, "status": "completed",
                "elapsed_sec": fr["elapsed_sec"]})
            SD.write_json(status_path, {
                "status": "completed", "fold": fold_id,
                "device": str(args.device), "gpu_guard": guard,
                "elapsed_sec": fr["elapsed_sec"],
                "finished_unix": time.time(),
            })
        except Exception as exc:
            SD.write_json(status_path, {
                "status": "failed", "fold": fold_id,
                "device": str(args.device), "gpu_guard": guard,
                "error": repr(exc), "finished_unix": time.time(),
            })
            raise
    agg = aggregate_results(out_dir, split_dir, [SPECS.DATASET])
    SD.write_json(os.path.join(out_dir, "status",
                               "experiment_run_status.json"), {
        "status": "completed",
        "folds": folds,
        "fold_results": fold_results,
        "aggregate": agg,
        "device": str(args.device),
        "gpu_guard": guard,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "encoder_config": encoder_config,
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "readout_config": readout_config,
        "probe_config": probe_config,
        "args": vars(args),
    })
    print(json.dumps({"folds": folds, "aggregate": agg},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
