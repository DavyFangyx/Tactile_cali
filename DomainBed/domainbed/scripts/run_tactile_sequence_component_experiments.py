#!/usr/bin/env python3
"""Formal representative-component experiments on the complete-sequence protocol.

Order per complete native instance (frozen task card, fixed T*=1024):
  1. physical components on the native time axis (tactile_sequence_components);
  2. native physical identity verification;
  3. native-time treatments (N0, N_z, N_H, N_L, N_static_total; for N_s/N_B
     we explicitly separate a formal missing_reference attempt from an
     in-sample-control-only run, never claiming a formal independent static
     reference);
  4. same-rule length adaptation to fixed T;
  5. source-domain train/val instance-level minimal self-reconstruction
     encoder, linear label readout and paired before/after treatment metrics.

Only source-domain train/val rows from the strictly bound sequence split are
used; the outer held-out test subject is excluded from all component
computation in this entry (recorded explicitly).  No legacy 0.5 s window
results are read or produced.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, OrderedDict

import numpy as np
import torch

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_components as SC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS
from domainbed import tactile_sequence_treatments as TT

BLOCK_COUNT = 16
FEATURE_CACHE_SCHEMA = "tactile_sequence_component_feature_cache/v1"
RESULT_SCHEMA = "tactile_sequence_component_experiments/v1"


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


def _block_means(arr, K=BLOCK_COUNT):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    if arr.shape[0] == 0:
        return np.zeros(1, dtype=np.float32)
    T = int(arr.shape[0])
    C = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
    M = arr.reshape(T, C)
    k = min(int(K), T)
    edges = np.linspace(0, T, k + 1).astype(int)
    blocks = []
    for i in range(k):
        lo = int(edges[i])
        hi = int(edges[i + 1])
        if hi <= lo:
            hi = min(T, lo + 1)
        blocks.append(M[lo:hi].mean(axis=0))
    return np.stack(blocks, axis=0).reshape(-1).astype(np.float32)


def extract_features(cid, spec, X_adapted, policy):
    arr = np.asarray(X_adapted)
    if arr.ndim >= 1 and arr.shape[0] == 1:
        arr = arr[0]
    if policy in ("continuous_fft_resample", "binary_nearest_native"):
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        if arr.ndim == 1:
            arr = arr[:, None]
        # block temporal means of the shared-time-adapted component
        return _block_means(arr, BLOCK_COUNT)
    if policy in ("static_or_lowdim_no_temporal_expansion",
                  "event_native_time_axis"):
        vec = np.asarray(arr, dtype=np.float32).reshape(-1)
        return vec if vec.size else np.zeros(1, dtype=np.float32)
    raise ValueError(f"{cid}: unsupported adaptation policy {policy}")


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


def pca_and_readout(Xtr, ytr, Xva, yva, class_names, seed=0,
                    max_k=16, readout_steps=300, readout_lr=0.05):
    """Minimal linear PCA self-reconstruction encoder + linear readout."""
    if len(Xtr) == 0 or len(Xva) == 0:
        return None
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xva = np.asarray(Xva, dtype=np.float64)
    if Xtr.shape[1] == 0:
        Xtr = np.zeros((Xtr.shape[0], 1), dtype=np.float64)
        Xva = np.zeros((Xva.shape[0], 1), dtype=np.float64)
    mu = Xtr.mean(axis=0)
    Xc = Xtr - mu
    Xvc = Xva - mu
    # economy SVD on train matrix only (no val data used to fit encoder)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    sv = s ** 2
    total_var = float(sv.sum())
    dim = int(Xtr.shape[1])
    max_possible = min(
        (Xtr.shape[0] - 1) if Xtr.shape[0] > 1 else 1,
        (dim - 1) if dim > 1 else 1,
        Vt.shape[0])
    k = max(1, int(min(int(max_k), max_possible)))
    V = Vt[:k]
    Ztr = Xc @ V.T
    Zva = Xvc @ V.T
    rec_tr = Ztr @ V + mu
    rec_va = Zva @ V + mu
    eps = 1e-12
    rel_tr = float(np.linalg.norm(Xtr - rec_tr) /
                   max(np.linalg.norm(Xtr), eps))
    rel_va = float(np.linalg.norm(Xva - rec_va) /
                   max(np.linalg.norm(Xva), eps))
    centered_rel_va = float(
        np.linalg.norm(Xvc - Zva @ V) / max(np.linalg.norm(Xvc), eps))
    centered_rel_tr = float(
        np.linalg.norm(Xc - Ztr @ V) / max(np.linalg.norm(Xc), eps))
    explained = (float(sv[:k].sum() / total_var)
                 if total_var > 0 else None)
    effective_rank = (float((sv.sum() ** 2) / max(float((sv ** 2).sum()),
                                                  1e-30))
                      if total_var > 0 else None)
    std = Ztr.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    Ztr_n = Ztr / std
    Zva_n = Zva / std

    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    linear = torch.nn.Linear(k, len(class_names))
    opt = torch.optim.Adam(linear.parameters(), lr=float(readout_lr),
                           weight_decay=1e-2)
    Xtr_t = torch.from_numpy(Ztr_n.astype(np.float32))
    ytr_t = torch.as_tensor(np.asarray(ytr, dtype=np.int64))
    ones = torch.ones(len(ytr_t), dtype=torch.float32)
    final_loss = None
    for _ in range(int(readout_steps)):
        opt.zero_grad()
        logits = linear(Xtr_t)
        loss = BL.weighted_cross_entropy(logits, ytr_t, ones)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    linear.eval()
    with torch.no_grad():
        prob_tr = torch.softmax(linear(Xtr_t), dim=1).numpy()
        prob_va = torch.softmax(
            linear(torch.from_numpy(Zva_n.astype(np.float32))),
            dim=1).numpy()
    pred_tr = prob_tr.argmax(axis=1).astype(np.int64)
    pred_va = prob_va.argmax(axis=1).astype(np.int64)
    metrics_tr = BL.classification_metrics(ytr, pred_tr, class_names)
    metrics_va = BL.classification_metrics(yva, pred_va, class_names)
    return {
        "pca_k": k,
        "pca_max_k": int(max_k),
        "pca_mean": mu.astype(np.float32),
        "pca_components": V.astype(np.float32),
        "pca_singular_values": s.astype(np.float64),
        "pca_std_for_readout": std.astype(np.float32),
        "pca_explained_variance_ratio": explained,
        "pca_effective_rank_train": effective_rank,
        "self_recon_train_rel_error": rel_tr,
        "self_recon_val_rel_error": rel_va,
        "self_recon_train_centered_rel_error": centered_rel_tr,
        "self_recon_val_centered_rel_error": centered_rel_va,
        "readout_steps": int(readout_steps),
        "readout_lr": float(readout_lr),
        "readout_train_loss_final": final_loss,
        "readout_train_metrics": metrics_tr,
        "readout_val_metrics": metrics_va,
        "pred_train": pred_tr,
        "pred_val": pred_va,
        "prob_train": prob_tr.astype(np.float32),
        "prob_val": prob_va.astype(np.float32),
        "embedding_train": Ztr.astype(np.float32),
        "embedding_val": Zva.astype(np.float32),
    }


def _flatten_encoder_metrics(res):
    if res is None:
        return {
            "pca_k": None,
            "pca_explained_variance_ratio": None,
            "pca_effective_rank_train": None,
            "self_recon_train_rel_error": None,
            "self_recon_val_rel_error": None,
            "self_recon_val_centered_rel_error": None,
            "label_readout_train_loss_final": None,
            "label_readout_train_accuracy": None,
            "label_readout_val_accuracy": None,
            "label_readout_val_macro_f1_present_classes": None,
            "label_readout_val_missing_classes": None,
            "label_readout_train_missing_classes": None,
        }
    mt = res["readout_train_metrics"]
    mv = res["readout_val_metrics"]
    return {
        "pca_k": res["pca_k"],
        "pca_explained_variance_ratio":
            res["pca_explained_variance_ratio"],
        "pca_effective_rank_train": res["pca_effective_rank_train"],
        "self_recon_train_rel_error":
            res["self_recon_train_rel_error"],
        "self_recon_val_rel_error": res["self_recon_val_rel_error"],
        "self_recon_val_centered_rel_error":
            res["self_recon_val_centered_rel_error"],
        "label_readout_train_loss_final":
            res["readout_train_loss_final"],
        "label_readout_train_accuracy": mt["accuracy"],
        "label_readout_val_accuracy": mv["accuracy"],
        "label_readout_val_macro_f1_present_classes":
            mv["macro_f1_present_classes"],
        "label_readout_val_missing_classes": ",".join(
            mv["class_coverage"]["missing_reference_classes"]),
        "label_readout_train_missing_classes": ",".join(
            mt["class_coverage"]["missing_reference_classes"]),
    }


def _paired_vs_n0(res_t, res_n0, class_names):
    empty = {
        "paired_vs_N0_n_common_val": 0,
        "paired_vs_N0_val_accuracy_delta": None,
        "paired_vs_N0_val_macro_f1_delta": None,
        "paired_vs_N0_prediction_agreement": None,
        "paired_vs_N0_prediction_change_fraction": None,
        "paired_vs_N0_feature_relative_distance_mean": None,
        "paired_vs_N0_feature_relative_distance_median": None,
        "paired_vs_N0_feature_norm_ratio": None,
    }
    if res_t is None or res_n0 is None or \
            res_t.get("pca") is None or res_n0.get("pca") is None:
        return empty
    common_val = [i for i in res_n0["val_ids"]
                  if i in res_t.get("pred_val_by_id", {}) and
                  i in res_n0.get("pred_val_by_id", {})]
    if not common_val:
        return empty
    y = [int(res_n0["label_by_id"][i]) for i in common_val]
    p0 = [int(res_n0["pred_val_by_id"][i]) for i in common_val]
    pt = [int(res_t["pred_val_by_id"][i]) for i in common_val]
    m0 = BL.classification_metrics(y, p0, class_names)
    mt = BL.classification_metrics(y, pt, class_names)
    agreement = float(np.mean(np.asarray(p0) == np.asarray(pt)))
    feature_rel = []
    norm0 = []
    normt = []
    for i in common_val:
        f0 = res_n0["feature_by_id"].get(i)
        ft = res_t["feature_by_id"].get(i)
        if f0 is None or ft is None or f0.shape != ft.shape:
            continue
        f0 = f0.astype(np.float64)
        ft = ft.astype(np.float64)
        n0 = float(np.linalg.norm(f0))
        norm0.append(n0)
        normt.append(float(np.linalg.norm(ft)))
        feature_rel.append(float(np.linalg.norm(ft - f0) /
                                 max(n0, 1e-8)))
    return {
        "paired_vs_N0_n_common_val": len(common_val),
        "paired_vs_N0_val_accuracy_delta":
            (float(mt["accuracy"] - m0["accuracy"])
             if mt["accuracy"] is not None and m0["accuracy"] is not None
             else None),
        "paired_vs_N0_val_macro_f1_delta":
            (float(mt["macro_f1_present_classes"] -
                   m0["macro_f1_present_classes"])
             if mt["macro_f1_present_classes"] is not None and
             m0["macro_f1_present_classes"] is not None else None),
        "paired_vs_N0_prediction_agreement": agreement,
        "paired_vs_N0_prediction_change_fraction": 1.0 - agreement,
        "paired_vs_N0_feature_relative_distance_mean":
            float(np.mean(feature_rel)) if feature_rel else None,
        "paired_vs_N0_feature_relative_distance_median":
            float(np.median(feature_rel)) if feature_rel else None,
        "paired_vs_N0_feature_norm_ratio":
            (float(np.mean(normt) / max(np.mean(norm0), 1e-8))
             if norm0 and normt else None),
    }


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


def process_fold(dataset, fold_id, args, out_dir, cache_root, split_dir,
                  project_root, feature_cache_dir, feature_cache_index):
    t_fold = time.time()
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
    if not train_idx or not val_idx:
        raise ValueError(
            f"{dataset} fold {fold_id}: empty source train/val "
            f"(train={len(train_idx)}, val={len(val_idx)})")
    source_indices = [(int(i), "train") for i in train_idx] + \
                     [(int(i), "val") for i in val_idx]
    ids_all = [str(x) for x in cache.meta["instance_id"]]
    source_id_set = {ids_all[i] for i, _ in source_indices}
    test_id_set = {ids_all[i] for i in test_idx}
    if source_id_set & test_id_set:
        raise ValueError(f"{dataset} fold {fold_id}: source/test id overlap")
    rec_info = SD.build_instance_records(dataset, project_root,
                                         include_excluded=False)
    rec_by_id = {r["instance_id"]: r for r in rec_info["included"]}
    missing_recs = sorted(source_id_set - set(rec_by_id.keys()))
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
    combo_records = OrderedDict()
    for cid in components:
        for tid in planned_treatments(cid):
            for mode in reference_modes_for(cid, tid):
                combo_records[(cid, tid, mode)] = []
    identity_agg = OrderedDict()
    any_identity_failed = False
    control_ref_note = None
    all_rows_counts = []
    t0_comp = time.time()
    for k, (gi, side) in enumerate(source_indices):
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
        ref_control, ref_info = SC.make_in_sample_reference_control(
            loaded["X"], loaded["V"])
        if control_ref_note is None:
            control_ref_note = ref_info
        # Fixed spatial region mask for N_H (last configured layout region;
        # deterministic, shared across instances of the dataset).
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
        control_ctx = SC.build_treatment_context(
            loaded, sensor, reference=ref_control,
            reference_protocol="in_sample_full_instance_mean_control")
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
                        ref_protocol = (
                            "not_applicable_no_static_reference_used")
                    elif mode == "formal_missing_independent_reference":
                        ctx = neutral_ctx
                        ref_protocol = (
                            "formal_missing_reference_no_independent_"
                            "static_reference_available")
                    else:
                        ctx = control_ctx
                        ref_protocol = (
                            "in_sample_full_instance_mean_control")
                    params = None
                    if tid == "N_H":
                        params = {"region_mask": nh_mask,
                                  "region_name": nh_region_name}
                    try:
                        res = SC.apply_sequence_treatment(
                            tid, cid, item, ctx, params=params,
                            shared_split_id=split_group,
                            reference_protocol=ref_protocol)
                    except Exception as exc:  # pragma: no cover
                        combo_records[(cid, tid, mode)].append({
                            "instance_id": iid, "global_index": gi,
                            "split_side": side, "subject": rec.get("subject"),
                            "class_name": rec.get("class_name"), "label": label,
                            "features": None, "treatment_status":
                                f"exception: {exc}",
                            "applied": False, "reference_protocol": ref_protocol,
                            "reference_is_formal_independent_static_"
                            "reference": None,
                            "control_only": mode == "in_sample_control",
                            "sample_internal_control_used":
                                mode == "in_sample_control",
                            "formal_static_reference_available":
                                False if tid in ("N_s", "N_B") else None,
                            "analysis_label": "exception",
                            "adaptation_status": None,
                            "adaptation_policy": policy,
                            "adapted_available": False, "fft_used": False,
                            "native_shape": json.dumps(native_shape),
                            "adapted_shape": None,
                            "feature_reason": f"exception: {exc}",
                            "native_restoration_checked": False,
                            "native_restoration_exact": None,
                            "native_restoration_max_abs_error": None,
                            "native_restoration_note": None,
                            "reference_control_note": ref_info.get("note"),
                        })
                        continue
                    status = res.get("status")
                    applied = bool(res.get("applied"))
                    mask_v = (np.asarray(res.get("V_tilde"),
                                         dtype=bool)
                              if res.get("V_tilde") is not None
                              else np.ones(np.shape(item["X"]), dtype=bool))
                    restore = _restore_check(
                        tid, cid, res, item, mask_v)
                    ad = None
                    features = None
                    feat_reason = None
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
                                vec = extract_features(
                                    cid, spec_item, ad["X_adapted"],
                                    ad["adaptation_policy"])
                                if np.all(np.isfinite(vec)):
                                    features = np.asarray(
                                        vec, dtype=np.float32)
                                else:
                                    feat_reason = "nonfinite_features"
                            else:
                                feat_reason = (ad.get("reason") or
                                               ad.get("status"))
                        except Exception as exc:  # pragma: no cover
                            feat_reason = f"adapt_exception: {exc}"
                    else:
                        feat_reason = (res.get("reason") or
                                       f"status_{status}_without_X_tilde")
                    if tid in ("N_s", "N_B"):
                        analysis_label = (
                            "formal_missing_reference"
                            if mode == "formal_missing_independent_reference"
                            else "in_sample_control_only_not_formal_reference")
                    else:
                        analysis_label = "protocol_treatment"
                    combo_records[(cid, tid, mode)].append({
                        "instance_id": iid, "global_index": gi,
                        "split_side": side, "subject": rec.get("subject"),
                        "class_name": rec.get("class_name"), "label": label,
                        "features": features,
                        "treatment_status": status,
                        "applied": applied,
                        "reference_protocol": res.get("reference_protocol"),
                        "reference_is_formal_independent_static_reference":
                            res.get("reference_is_formal_independent_"
                                    "static_reference"),
                        "control_only": bool(mode == "in_sample_control"),
                        "sample_internal_control_used":
                            bool(mode == "in_sample_control"),
                        "formal_static_reference_available":
                            False if tid in ("N_s", "N_B") else None,
                        "analysis_label": analysis_label,
                        "adaptation_status":
                            ad.get("status") if ad else None,
                        "adaptation_policy":
                            ad.get("adaptation_policy") if ad else policy,
                        "adapted_available": adapted_available,
                        "fft_used": ad.get("fft_used") if ad else False,
                        "native_shape": json.dumps(native_shape),
                        "adapted_shape": (
                            json.dumps(ad.get("adapted_shape"))
                            if ad and ad.get("adapted_shape") is not None
                            else None),
                        "feature_reason": feat_reason,
                        "reference_control_note": ref_info.get("note"),
                        "region_name": (nh_region_name
                                        if tid == "N_H" else None),
                        "region_mask_n_cells": (int(np.sum(nh_mask))
                                                if tid == "N_H" else None),
                        "region_mask_source": (nh_region_source
                                               if tid == "N_H" else None),
                        **restore,
                    })
        all_rows_counts.append((gi, side))
        if (k + 1) % 20 == 0:
            print(json.dumps({
                "dataset": dataset, "fold": int(fold_id),
                "processed_source_instances": k + 1,
                "total_source_instances": len(source_indices),
                "elapsed_sec": round(time.time() - t0_comp, 1),
            }, ensure_ascii=False), flush=True)
    fold_dir = os.path.join(out_dir, dataset, f"fold_{int(fold_id)}")
    os.makedirs(fold_dir, exist_ok=True)
    # analyze combos
    combo_results = OrderedDict()
    predictions_rows = []
    stage1_rows_fold_list = []
    stage2_encoder_rows = OrderedDict()
    for (cid, tid, mode), entries in combo_records.items():
        train_entries = [e for e in entries
                         if e["split_side"] == "train" and
                         e["features"] is not None]
        val_entries = [e for e in entries
                       if e["split_side"] == "val" and
                       e["features"] is not None]
        n_train_missing = sum(
            1 for e in entries if e["split_side"] == "train" and
            e["features"] is None)
        n_val_missing = sum(
            1 for e in entries if e["split_side"] == "val" and
            e["features"] is None)
        res_pca = None
        if train_entries and val_entries:
            Xtr = np.stack([e["features"] for e in train_entries])
            Xva = np.stack([e["features"] for e in val_entries])
            if Xtr.shape[1] != Xva.shape[1]:
                raise ValueError(
                    f"{dataset} fold {fold_id} {cid}/{tid}/{mode}: feature "
                    f"dim mismatch {Xtr.shape[1]} vs {Xva.shape[1]}")
            ytr = [int(e["label"]) for e in train_entries]
            yva = [int(e["label"]) for e in val_entries]
            res_pca = pca_and_readout(
                Xtr, ytr, Xva, yva, class_names,
                seed=int(args.seed), max_k=int(args.pca_max_components),
                readout_steps=int(args.readout_steps),
                readout_lr=float(args.readout_lr))
            if res_pca is not None:
                res_pca["train_entries"] = train_entries
                res_pca["val_entries"] = val_entries
                res_pca["pred_train_by_id"] = {
                    e["instance_id"]: int(p)
                    for e, p in zip(train_entries,
                                    res_pca["pred_train"])}
                res_pca["pred_val_by_id"] = {
                    e["instance_id"]: int(p)
                    for e, p in zip(val_entries, res_pca["pred_val"])}
                res_pca["prob_train_by_id"] = {
                    e["instance_id"]: float(res_pca["prob_train"][j,
                        int(e["label"])]) if 0 <= int(e["label"]) <
                    res_pca["prob_train"].shape[1] else None
                    for j, e in enumerate(train_entries)}
                res_pca["prob_val_by_id"] = {
                    e["instance_id"]: float(res_pca["prob_val"][j,
                        int(e["label"])]) if 0 <= int(e["label"]) <
                    res_pca["prob_val"].shape[1] else None
                    for j, e in enumerate(val_entries)}
                for side_tag, entries_side, preds, probs in (
                        ("train", train_entries, res_pca["pred_train"],
                         res_pca["prob_train"]),
                        ("val", val_entries, res_pca["pred_val"],
                         res_pca["prob_val"])):
                    for j, e in enumerate(entries_side):
                        tl = int(e["label"])
                        pl = int(preds[j])
                        predictions_rows.append({
                            "dataset": dataset, "fold": int(fold_id),
                            "component_id": cid, "treatment_id": tid,
                            "reference_mode": mode,
                            "analysis_label": e.get("analysis_label"),
                            "split_side": side_tag,
                            "global_index": int(e["global_index"]),
                            "instance_id": e["instance_id"],
                            "subject": e.get("subject"),
                            "class_name": e.get("class_name"),
                            "true_label": tl, "pred_label": pl,
                            "pred_class_name":
                                class_names[pl] if 0 <= pl <
                                len(class_names) else "",
                            "prob_true_class": (float(probs[j, tl])
                                                if probs.size and
                                                0 <= tl < probs.shape[1]
                                                else None),
                            "treatment_status": e["treatment_status"],
                            "outer_test_used_for_model_selection": False,
                        })
        feature_by_id = {
            e["instance_id"]: e["features"] for e in entries
            if e["features"] is not None}
        label_by_id = {e["instance_id"]: int(e["label"])
                       for e in entries}
        res_obj = {
            "pca": res_pca,
            "entries": entries,
            "n_train_available": len(train_entries),
            "n_val_available": len(val_entries),
            "n_train_missing": int(n_train_missing),
            "n_val_missing": int(n_val_missing),
            "val_ids": [e["instance_id"] for e in val_entries],
            "feature_by_id": feature_by_id,
            "label_by_id": label_by_id,
        }
        if res_pca is not None:
            res_obj["pred_val_by_id"] = res_pca["pred_val_by_id"]
        combo_results[(cid, tid, mode)] = res_obj
        # feature cache npz
        if not args.no_feature_cache and entries:
            avail = [e for e in entries if e["features"] is not None]
            cdir = os.path.join(feature_cache_dir, dataset,
                                f"fold_{int(fold_id)}")
            os.makedirs(cdir, exist_ok=True)
            fname = (f"{safe_id(cid)}__{safe_id(tid)}__{mode}.npz")
            fpath = os.path.join(cdir, fname)
            arrays = {
                "features": (np.stack([e["features"] for e in avail])
                             if avail else np.zeros((0, 0), np.float32)),
                "instance_ids": np.asarray(
                    [e["instance_id"] for e in avail], dtype="<U128"),
                "global_index": np.asarray(
                    [e["global_index"] for e in avail], dtype=np.int64),
                "split_side": np.asarray(
                    [e["split_side"] for e in avail], dtype="<U8"),
                "label": np.asarray(
                    [e["label"] for e in avail], dtype=np.int64),
                "subject": np.asarray(
                    [str(e.get("subject")) for e in avail], dtype="<U16"),
                "class_name": np.asarray(
                    [str(e.get("class_name")) for e in avail], dtype="<U64"),
            }
            if res_pca is not None:
                arrays["pca_mean"] = res_pca["pca_mean"]
                arrays["pca_components"] = res_pca["pca_components"]
                arrays["pca_std_for_readout"] = res_pca[
                    "pca_std_for_readout"]
                arrays["embedding_train"] = res_pca["embedding_train"]
                arrays["embedding_val"] = res_pca["embedding_val"]
            np.savez(fpath, **arrays)
            feature_cache_index.append({
                "dataset": dataset, "fold": int(fold_id),
                "component_id": cid, "treatment_id": tid,
                "reference_mode": mode, "path": fpath,
                "n_available": len(avail),
                "feature_dim": (int(avail[0]["features"].shape[0])
                                if avail else 0),
                "keys": sorted(arrays.keys()),
                "task_version": SPECS.TASK_VERSION,
                "split_hash": spec.get("split_hash"),
                "target_T": int(args.T),
            })
        # stage 1 row for N0
        first_entry = next(
            (e for e in entries if e.get("adapted_shape") is not None),
            entries[0] if entries else {})
        enc_flat = _flatten_encoder_metrics(res_pca)
        if tid == "N0" and mode == "not_applicable":
            n_train_exp = len(train_idx)
            n_val_exp = len(val_idx)
            stage1_row = {
                "dataset": dataset, "fold": int(fold_id),
                "held_out_identity": held_identity,
                "adaptation_status_counts": json.dumps(dict(
                    Counter(str(e.get("adaptation_status"))
                            for e in entries)), ensure_ascii=False),
                "feature_reason_counts": json.dumps(dict(
                    Counter(str(e.get("feature_reason")) for e in entries
                            if e.get("features") is None)),
                    ensure_ascii=False),
                "held_out_type": held.get("type"),
                "task_version": spec.get("task_version"),
                "task_card_sha256": spec.get("task_card_sha256"),
                "split_hash": spec.get("split_hash"),
                "component_id": cid,
                "target_T": int(args.T),
                "adaptation_policy": first_entry.get(
                    "adaptation_policy"),
                "native_shape": first_entry.get("native_shape"),
                "adapted_shape": first_entry.get("adapted_shape"),
                "outer_test_excluded": True,
                "n_test_excluded": len(test_idx),
                "n_train_expected": n_train_exp,
                "n_val_expected": n_val_exp,
                "n_train_available": len(train_entries),
                "n_val_available": len(val_entries),
                "n_train_missing": int(n_train_missing),
                "n_val_missing": int(n_val_missing),
                "feature_dim": (int(train_entries[0]["features"].shape[0])
                                if train_entries else None),
                "feature_l2_norm_train_mean": (
                    float(np.mean([
                        np.linalg.norm(e["features"].astype(np.float64))
                        for e in train_entries]))
                    if train_entries else None),
                "feature_l2_norm_val_mean": (
                    float(np.mean([
                        np.linalg.norm(e["features"].astype(np.float64))
                        for e in val_entries]))
                    if val_entries else None),
                "native_physical_identity_checks_all_passed":
                    not any_identity_failed,
                "source_domain_only": True,
                "outer_test_used_for_model_selection": False,
                "seed": int(args.seed),
                "device": "cpu",
                **enc_flat,
            }
        # stage 2 encoder fields saved for later paired construction
        stage2_encoder_rows[(cid, tid, mode)] = {
            "enc_flat": enc_flat,
            "res_obj": res_obj,
            "first_entry": first_entry,
        }
        # write stage1 row per component into a list (attach outside)
        if tid == "N0" and mode == "not_applicable":
            stage1_rows_fold_list.append(stage1_row)
    # stage 2 rows with paired deltas vs N0
    stage2_rows = []
    for (cid, tid, mode), obj in stage2_encoder_rows.items():
        entries = obj["res_obj"]["entries"]
        first_entry = obj["first_entry"]
        res_pca = obj["res_obj"]["pca"]
        status_counts = OrderedDict()
        for e in entries:
            key = str(e.get("treatment_status"))
            status_counts[key] = status_counts.get(key, 0) + 1
        restoration_checked = [e for e in entries
                               if e.get("native_restoration_checked")]
        restoration_exact = [e for e in restoration_checked
                             if e.get("native_restoration_exact")]
        restoration_errs = [
            float(e["native_restoration_max_abs_error"])
            for e in restoration_checked
            if e.get("native_restoration_max_abs_error") is not None and
            np.isfinite(e["native_restoration_max_abs_error"])]
        n0_key = (cid, "N0", "not_applicable")
        n0_obj = combo_results.get(n0_key)
        paired = _paired_vs_n0(obj["res_obj"], n0_obj, class_names)
        if tid == "N0" and mode == "not_applicable":
            paired = {
                "paired_vs_N0_n_common_val":
                    len(obj["res_obj"]["val_ids"]),
                "paired_vs_N0_val_accuracy_delta": 0.0,
                "paired_vs_N0_val_macro_f1_delta": 0.0,
                "paired_vs_N0_prediction_agreement": 1.0,
                "paired_vs_N0_prediction_change_fraction": 0.0,
                "paired_vs_N0_feature_relative_distance_mean": 0.0,
                "paired_vs_N0_feature_relative_distance_median": 0.0,
                "paired_vs_N0_feature_norm_ratio": 1.0,
            }
        if tid in ("N_s", "N_B"):
            if mode == "formal_missing_independent_reference":
                analysis_label = "formal_missing_reference"
            else:
                analysis_label = (
                    "in_sample_control_only_not_formal_reference")
            control_only = bool(mode == "in_sample_control")
            formal_ref_available = False
        else:
            analysis_label = "protocol_treatment"
            control_only = False
            formal_ref_available = None
        # canonical treatment status for this combo (most frequent / first)
        first_status = (entries[0].get("treatment_status")
                        if entries else None)
        stage2_rows.append({
            "dataset": dataset, "fold": int(fold_id),
            "held_out_identity": held_identity,
            "held_out_type": held.get("type"),
            "task_version": spec.get("task_version"),
            "task_card_sha256": spec.get("task_card_sha256"),
            "split_hash": spec.get("split_hash"),
            "component_id": cid,
            "treatment_id": tid,
            "reference_mode": mode,
            "analysis_label": analysis_label,
            "control_only": control_only,
            "sample_internal_control_used":
                bool(mode == "in_sample_control"),
            "formal_static_reference_available": formal_ref_available,
            "reference_protocol": (
                first_entry.get("reference_protocol")
                if first_entry else None),
            "reference_is_formal_independent_static_reference": (
                first_entry.get(
                    "reference_is_formal_independent_static_reference")
                if first_entry else None),
            "reference_control_note": (
                first_entry.get("reference_control_note")
                if first_entry else None),
            "treatment_status": first_status,
            "treatment_status_counts": json.dumps(status_counts,
                                                  ensure_ascii=False),
            "applied": bool(any(e.get("applied") for e in entries))
            if entries else False,
            "adapted_available": bool(any(
                e.get("adapted_available") for e in entries))
            if entries else False,
            "adaptation_status": (
                first_entry.get("adaptation_status")
                if first_entry else None),
            "adaptation_policy": (
                first_entry.get("adaptation_policy")
                if first_entry else None),
            "fft_used": bool(any(e.get("fft_used") for e in entries))
            if entries else False,
            "native_shape": (
                first_entry.get("native_shape")
                if first_entry else None),
            "adapted_shape": (
                first_entry.get("adapted_shape")
                if first_entry else None),
            "native_restoration_checked_count": len(restoration_checked),
            "native_restoration_exact_count": len(restoration_exact),
            "native_restoration_all_exact": (
                bool(len(restoration_checked) == len(entries) and
                     len(restoration_exact) == len(entries))
                if entries else None),
            "native_restoration_max_abs_error_max": (
                float(max(restoration_errs)) if restoration_errs else None),
            "region_name": (first_entry.get("region_name")
                            if first_entry else None),
            "region_mask_n_cells": (first_entry.get("region_mask_n_cells")
                                    if first_entry else None),
            "region_mask_source": (first_entry.get("region_mask_source")
                                   if first_entry else None),
            "n_train_available": obj["res_obj"]["n_train_available"],
            "n_val_available": obj["res_obj"]["n_val_available"],
            "n_train_missing": obj["res_obj"]["n_train_missing"],
            "n_val_missing": obj["res_obj"]["n_val_missing"],
            "adaptation_status_counts": json.dumps(dict(Counter(
                str(e.get("adaptation_status")) for e in entries)),
                ensure_ascii=False),
            "feature_reason_counts": json.dumps(dict(Counter(
                str(e.get("feature_reason")) for e in entries
                if e.get("features") is None)), ensure_ascii=False),
            "feature_dim": next(
                (int(e["features"].shape[0]) for e in entries
                 if e["features"] is not None), None),
            "source_domain_only": True,
            "outer_test_excluded": True,
            "n_test_excluded": len(test_idx),
            "outer_test_used_for_model_selection": False,
            "seed": int(args.seed),
            "device": "cpu",
            **obj["enc_flat"],
            **paired,
        })
    # write outputs per fold
    _write_csv(os.path.join(fold_dir, "predictions.csv"), predictions_rows)
    _write_csv(os.path.join(fold_dir, "stage1_summary.csv"),
               stage1_rows_fold_list)
    _write_csv(os.path.join(fold_dir, "stage2_treatment_pairs.csv"),
               stage2_rows)
    phys_identity_path = os.path.join(
        fold_dir, "physical_identity_checks.json")
    SD._write_json(phys_identity_path, {
        "dataset": dataset, "fold": int(fold_id),
        "task_version": SPECS.TASK_VERSION,
        "all_passed": not any_identity_failed,
        "checks": {k: {**v, "all_passed": bool(
            v["n_passed"] == v["n_instances_checked"]) }
            for k, v in identity_agg.items()},
        "note": "native-time-axis physical identities checked per instance "
                "before length adaptation",
    })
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
        "outer_test_excluded": True,
        "n_test_excluded": len(test_idx),
        "n_source_train_expected": len(train_idx),
        "n_source_val_expected": len(val_idx),
        "n_source_train_used": sum(1 for _, s in source_indices
                                   if s == "train"),
        "n_source_val_used": sum(1 for _, s in source_indices
                                 if s == "val"),
        "max_instances_per_split": args.max_instances_per_split,
        "target_T": int(args.T),
        "selected_components": components,
        "treatment_plan": {cid: planned_treatments(cid)
                           for cid in components},
        "reference_control": {
            "reference_protocol":
                "in_sample_full_instance_mean_control",
            "is_formal_independent_static_reference": False,
            "note": "N_s/N_B in-sample control rows are explicitly labelled "
                    "control-only; formal independent static reference "
                    "thresholds for new complete-instance ranges are not "
                    "frozen, and formal-attempt rows record missing_reference",
            "info": control_ref_note,
        },
        "pca_config": {"max_components": int(args.pca_max_components),
                       "feature_block_count": BLOCK_COUNT,
                       "fitted_on": "source_domain_train_only"},
        "readout_config": {
            "type": "linear probe on PCA embedding (equal-instance CE)",
            "steps": int(args.readout_steps), "lr": float(args.readout_lr),
            "weight_decay": 1e-2, "seed": int(args.seed),
            "fitted_on": "source_domain_train_only",
            "eval": "source_domain_val_only; outer test excluded",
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
        "device": "cpu",
        "seed": int(args.seed),
        "elapsed_sec": float(time.time() - t_fold),
    }
    SD._write_json(os.path.join(fold_dir, "fold_result.json"), fold_result)
    print(json.dumps({
        "completed_dataset": dataset, "fold": int(fold_id),
        "components": len(components),
        "n_source_train_used": fold_result["n_source_train_used"],
        "n_source_val_used": fold_result["n_source_val_used"],
        "n_test_excluded": len(test_idx),
        "stage1_rows": len(stage1_rows_fold_list),
        "stage2_rows": len(stage2_rows),
        "all_physical_identity_checks_passed":
            not any_identity_failed,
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
                all_stage1.extend(fr.get("stage1_rows", []))
                all_stage2.extend(fr.get("stage2_rows", []))
                feature_index.extend(fr.get("feature_cache_files", []))
                prediction_rows.extend(_read_csv_if(
                    os.path.join(ds_dir, name, "predictions.csv")))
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
                    "n_test_excluded": fr.get("n_test_excluded"),
                    "elapsed_sec": fr.get("elapsed_sec"),
                    "task_card_sha256": fr.get("task_card_sha256"),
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
                    "n_test_excluded": None, "elapsed_sec": None,
                    "task_card_sha256": None,
                })
    _write_csv(os.path.join(out_dir, "stage1_summary.csv"), all_stage1)
    _write_csv(os.path.join(out_dir, "stage2_treatment_pairs.csv"),
               all_stage2)
    _write_csv(os.path.join(out_dir, "per_instance_readout_predictions.csv"),
               prediction_rows)
    _write_csv(os.path.join(out_dir, "completion_matrix.csv"),
               fold_status)
    SD._write_json(os.path.join(out_dir, "stage1_summary.json"), {
        "schema": RESULT_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "scope": "source_domain_train_val_only_outer_test_excluded",
        "source_domain_only": True,
        "outer_test_used_for_model_selection": False,
        "n_rows": len(all_stage1),
        "rows": all_stage1,
    })
    SD._write_json(os.path.join(out_dir, "stage2_treatment_pairs.json"), {
        "schema": RESULT_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": SPECS.DEFAULT_TARGET_T,
        "scope": "source_domain_train_val_only_outer_test_excluded",
        "source_domain_only": True,
        "outer_test_used_for_model_selection": False,
        "static_reference_note":
            "N_s/N_B rows are split into formal_missing_reference and "
            "in_sample_control_only_not_formal_reference; formal independent "
            "static reference thresholds for new complete-instance ranges "
            "are not frozen and no result is labelled as a formal static "
            "reference",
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
            "n_folds_completed": sum(1 for r in fold_status
                                     if r["status"] == "completed")}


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
    ap.add_argument("--max_instances_per_split", type=int, default=None)
    ap.add_argument("--pca_max_components", type=int, default=16)
    ap.add_argument("--readout_steps", type=int, default=300)
    ap.add_argument("--readout_lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_feature_cache", action="store_true")
    ap.add_argument("--no_aggregate", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()
    if int(args.T) != int(SPECS.DEFAULT_TARGET_T):
        raise ValueError(
            f"formal component experiments require fixed T="
            f"{SPECS.DEFAULT_TARGET_T}; got {args.T}")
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
    if args.aggregate_only:
        summary = aggregate_component_outputs(
            out_dir, args.datasets, split_dir, project_root,
            list(args.components))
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
                            old.get("task_version") == SPECS.TASK_VERSION and \
                            int(old.get("target_T", -1)) == int(args.T) and \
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
                project_root, feature_cache_dir, feature_cache_index)
            feature_cache_index.extend(fr.get("feature_cache_files", []))
    if not args.no_aggregate:
        # rebuild feature index from completed fold results for aggregation
        summary = aggregate_component_outputs(
            out_dir, args.datasets, split_dir, project_root,
            list(args.components))
        print(json.dumps({"finished": True, **summary},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
