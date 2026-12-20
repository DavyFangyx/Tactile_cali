"""EMG Stage-2 component x treatment before/after comparison pipeline.

Mirrors tactile Stage-2 semantics:
  * treatment generates treated component cache with explicit validity,
    removed quantities and exact restoration relation; missing references or
    non-applicable combinations are skipped and recorded (never zero-filled);
  * per outer fold both before and after encoders share the same encoder
    template and the same source-domain common-evaluable train/val subset
    (test split excluded from encoder/probe fitting);
  * outputs tactile-compatible results.csv / restoration.csv / manifest.json
    / config.json plus empty recovery_before_after.csv / combination_changes.csv
    / physical_readout.csv / reference_control.csv with headers and recorded
    counts/skip reasons.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

from domainbed import component_analysis as CA
from domainbed import emg_components as EC
from domainbed import emg_treatments as ET
from domainbed import networks
from domainbed.lib import splits
from domainbed.scripts import pretrain_component_encoder as TPT

COVERAGE_FIELDS = [
    "n_total", "n_evaluable", "n_train_total", "n_train_evaluable",
    "n_eval_total", "n_eval_evaluable", "coverage", "coverage_train",
    "coverage_eval",
]
ENCODER_SUBSET_FIELDS = [
    "n_train_encoder", "n_val_encoder",
    "encoder_train_indices_hash", "encoder_val_indices_hash",
    "coverage_train_encoder", "coverage_val_encoder",
]
RESULT_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "n_train", "n_eval", "R_empty_loss",
    "R_before_loss", "R_after_loss", "U_Q_before", "U_Q_after", "delta_U_Q",
    "metric_name", "metric_before", "metric_after", "baseline_metric_before",
    "baseline_metric_after", "cross_subject", "B_cross", "split_hash",
    "encoder_retrained_before", "encoder_retrained_after",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS + [
    "acc_before", "acc_after", "balanced_acc_before", "balanced_acc_after",
    "macro_f1_before", "macro_f1_after", "chance_metric",
    "loss_before", "loss_after", "baseline_loss_before",
]
RESTORATION_FIELDS = [
    "dataset", "fold", "component", "treatment", "status", "restore_formula",
    "restore_exact", "restore_approximate", "max_abs_error", "n_valid",
    "removed_quantity_keys", "reference_source", "reference_units",
    "independent_static_objects_not_duplicated", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS + ["n_valid_elements"]
PHYSICAL_READOUT_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "n_train", "n_eval", "feature_dim",
    "R_empty_loss", "R_before_loss", "R_after_loss", "U_Q_before",
    "U_Q_after", "delta_U_Q", "metric_before", "metric_after", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
RECOVERY_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "source_role", "n_train", "n_eval",
    "n_valid_eval", "loss", "mae", "r2", "baseline_no_input_loss",
    "gain_over_none", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
COMBO_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind",
    "probe_family", "target_component", "partner_component", "treatment",
    "before_R_base", "before_R_pair", "after_R_base", "after_R_pair",
    "before_delta_j_given_i", "after_delta_j_given_i",
    "delta_change_combo_given_i", "before_delta_i_given_j",
    "after_delta_i_given_j", "delta_change_combo_given_j", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
REFERENCE_CONTROL_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "control", "reference_feature_dim",
    "n_train", "n_eval", "loss", "U_Q", "metric", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _hash_indices(idx):
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def _cap_indices(idx, cap):
    idx = np.asarray(idx, dtype=np.int64)
    if cap is None or len(idx) <= cap:
        return idx
    sel = np.unique(np.linspace(0, len(idx) - 1, cap).round().astype(int))
    return idx[sel]


def sample_validity_mask(V):
    V = np.asarray(V, dtype=bool)
    if V.ndim == 0:
        return V.reshape(1)
    if V.ndim == 1:
        return V.copy()
    return V.reshape(V.shape[0], -1).any(axis=1)


def _coverage_fraction(num, den):
    return float(num) / float(den) if den else None


def _coverage_fields(common_all, train_raw, train_used, eval_raw, eval_used):
    common_b = np.asarray(common_all, dtype=bool)
    return {
        "n_total": int(len(common_b)),
        "n_evaluable": int(common_b.sum()),
        "n_train_total": int(len(train_raw)),
        "n_train_evaluable": int(len(train_used)),
        "n_eval_total": int(len(eval_raw)),
        "n_eval_evaluable": int(len(eval_used)),
        "coverage": _coverage_fraction(int(common_b.sum()), len(common_b)),
        "coverage_train": _coverage_fraction(len(train_used), len(train_raw)),
        "coverage_eval": _coverage_fraction(len(eval_used), len(eval_raw)),
    }


def _encoder_subset_fields(train_used, val_used, train_raw, val_raw):
    return {
        "n_train_encoder": int(len(train_used)),
        "n_val_encoder": int(len(val_used)),
        "encoder_train_indices_hash": _hash_indices(train_used),
        "encoder_val_indices_hash": _hash_indices(val_used),
        "coverage_train_encoder": _coverage_fraction(
            len(train_used), len(train_raw)),
        "coverage_val_encoder": _coverage_fraction(
            len(val_used), len(val_raw)),
    }


def _classification_metrics_from_probe(probe, X, y, n_classes):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.int64)
    Xs = ((X - probe["mean"]) / probe["std"]).astype(np.float32)
    model = probe["model"]
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(torch.from_numpy(Xs).to(device))
        loss = float(torch.nn.functional.cross_entropy(
            logits, torch.as_tensor(y, device=device)).item())
        pred = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
    acc = float((pred == y).mean()) if len(y) else float("nan")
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
        "n": int(len(y)),
    }


def _constant_baseline(ytr, yte, n_classes):
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    probs = (counts + 1e-6) / (counts.sum() + 1e-6 * n_classes)
    pred_c = int(probs.argmax())
    loss = float(-np.mean(np.log(probs[yte])))
    acc = float((yte == pred_c).mean())
    present = sorted(set(int(v) for v in yte.tolist()))
    rec = [1.0 if c == pred_c else 0.0 for c in present]
    f1 = [1.0 if c == pred_c else 0.0 for c in present]
    return {
        "loss": loss, "acc": acc,
        "balanced_acc": float(np.mean(rec)) if rec else float("nan"),
        "macro_f1": float(np.mean(f1)) if f1 else float("nan"),
    }


def _write_skipped_outputs(out_dir, dataset, component_id, treatment_id,
                           status, reason, split_spec, split_file,
                           source_cache_dir, fold_ids, spec, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, "results.csv"), [], RESULT_FIELDS)
    _write_csv(os.path.join(out_dir, "restoration.csv"), [],
               RESTORATION_FIELDS)
    _write_csv(os.path.join(out_dir, "physical_readout.csv"), [],
               PHYSICAL_READOUT_FIELDS)
    _write_csv(os.path.join(out_dir, "recovery_before_after.csv"), [],
               RECOVERY_FIELDS)
    _write_csv(os.path.join(out_dir, "combination_changes.csv"), [],
               COMBO_FIELDS)
    _write_csv(os.path.join(out_dir, "reference_control.csv"), [],
               REFERENCE_CONTROL_FIELDS)
    manifest = {
        "dataset": dataset, "component_id": component_id,
        "treatment_id": treatment_id,
        "treatment": {
            "treatment_id": treatment_id,
            "treatment_name": ET.TREATMENT_SPECS[treatment_id]["name"],
            "component_id": component_id,
            "status": status,
            "applicability_reason": reason,
            "source_component_cache": os.path.abspath(source_cache_dir),
            "reference": {"source": None, "units": None,
                          "available_conditions": None,
                          "missing_reference": status == "missing_reference"},
            "shared_split_id": split_spec["hash"],
            "encoder_retrained": False,
        },
        "status": status, "skipped": True, "skip_reason": reason,
        "insufficient_data": False, "skipped_folds": [], "folds": fold_ids,
        "coverage": {"coverage": None, "n_total": None, "n_evaluable": 0,
                     "treatment_status": status},
        "evaluability_rule": "treatment status applied/identity/degenerate "
                             "required; missing_reference/not_applicable "
                             "samples are unavailable (never zero-filled)",
        "source": {"source_component_cache": os.path.abspath(source_cache_dir),
                   "source_component_spec": {
                       k: spec.get(k) for k in (
                           "component_id", "output_config", "kind", "shape",
                           "unit", "physical_group")}},
        "reference": {"static_references": {
            "status": "missing_reference" if status ==
            "missing_reference" else "not_supplied",
            "note": "no external rest/MVC/fixed reference in EMG v1; "
                    "zero reference not fabricated"}},
        "split_file": split_file, "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "fold_tracking": {}, "encoder_retrained": False,
        "encoders_retrained": {"before": False, "after": False},
        "formal_loso": True, "leaks_test_env": False,
        "files": {"results": "results.csv",
                  "restoration": "restoration.csv",
                  "physical_readout": "physical_readout.csv",
                  "recovery_before_after": "recovery_before_after.csv",
                  "combination_changes": "combination_changes.csv",
                  "reference_control": "reference_control.csv"},
        "counts": {"results": 0, "restoration": 0, "physical_readout": 0,
                   "recovery_before_after": 0, "combination_changes": 0,
                   "reference_control": 0},
        "notes": ["Treatment is unavailable: recorded as skipped; no "
                  "fabricated reference or zero baseline was created."],
        "treatment_generation": extra or {},
    }
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    _save_json(os.path.join(out_dir, "config.json"), {
        "component_id": component_id, "treatment_id": treatment_id,
        "treatment_info": manifest["treatment"],
        "component_spec": {k: spec.get(k) for k in (
            "component_id", "output_config", "kind", "shape", "unit",
            "physical_group", "operator_chain", "params")},
        "source_component_cache": os.path.abspath(source_cache_dir),
        "split_file": split_file, "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "folds": fold_ids, "status": status,
    })
    return manifest


def generate_emg_treated_cache(source_cache, component_id, treatment_id,
                               out_dir, shared_split_id=None,
                               reference_protocol=None):
    tid = ET.normalize_treatment_id(treatment_id)
    X, V = source_cache.get_component(component_id)
    spec = dict(source_cache.spec(component_id))
    res = ET.apply_emg_treatment(tid, component_id, X, V, spec)
    if not res["applied"]:
        return {
            "written": False, "status": res["status"],
            "reason": res["reason"], "result": res,
            "cache_dir": None,
        }
    os.makedirs(out_dir, exist_ok=True)
    for fn in ("meta.npz", "sensor.npz", "refs.npz"):
        sp = os.path.join(source_cache.cache_dir, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(out_dir, fn))
    pup = os.path.join(source_cache.cache_dir, "phase_undefined.npy")
    if os.path.exists(pup):
        shutil.copy2(pup, os.path.join(out_dir, "phase_undefined.npy"))
    safe = component_id.replace("/", "_")
    cdir = os.path.join(out_dir, "components", safe)
    os.makedirs(cdir, exist_ok=True)
    np.save(os.path.join(cdir, "X.npy"), res["X_tilde"])
    np.save(os.path.join(cdir, "V.npy"), res["V_tilde"].astype(np.uint8))
    # restoration check on full cache common valid support
    _, restore_info = ET.restoration_check(
        tid, component_id, X, V, res["X_tilde"], res["V_tilde"],
        res["refs"], res["removed"], spec=spec)
    # save removed quantities
    rq = {}
    for k, val in res["removed"].items():
        if np.ndim(val) > 0:
            a = np.asarray(val)
            # large removed fields come from float32 cached X; store float32
            if a.size > 1_000_000 and a.dtype == np.float64:
                a = a.astype(np.float32)
            rq[f"removed__{k}"] = a
    rq.update({f"refs__{k}": np.asarray(v) for k, v in res["refs"].items()
               if k != "mask"})
    np.savez(os.path.join(out_dir, "treatment_references.npz"), **rq)
    tspec = dict(spec)
    tspec.update({
        "component_id": component_id,
        "shape": list(res["X_tilde"].shape[1:]),
        "dtype": str(res["X_tilde"].dtype),
        "n_samples": int(res["X_tilde"].shape[0]),
        "path": os.path.join("components", safe),
        "X_file": "X.npy", "V_file": "V.npy",
        "n_valid": int(res["V_tilde"].sum()),
        "n_elements": int(res["V_tilde"].size),
        "is_treatment_result": True,
        "treatment_id": tid,
        "treatment_status": res["status"],
        "source_component_id": component_id,
        "source_component_spec": {k: spec.get(k) for k in (
            "component_id", "physical_group", "output_config", "kind",
            "unit", "operator_chain", "params")},
        "unit": res["meta"].get("output_unit", spec.get("unit")),
        "source_unit": spec.get("unit"),
        "recovery_relation": res["restore"],
        "treatment_formula": res["formula"],
        "treatment_reason": res["reason"],
        "shared_split_id": shared_split_id,
        "amplitude_degree": res["meta"].get("amplitude_degree"),
    })
    manifest = {
        "cache_version": 2,
        "schema": {"version": 2, "meta_file": "meta.npz",
                   "sensor_file": "sensor.npz", "refs_file": "refs.npz",
                   "component_files": "components/<id>/{X.npy,V.npy}",
                   "validity": "V_k same shape as X_k; invalid values "
                               "stored 0 but must be read via V_k",
                   "treated_removed_file": "treatment_references.npz"},
        "dataset": source_cache.dataset,
        "base_dataset": source_cache.manifest.get("base_dataset"),
        "task_type": "emg_components_treated",
        "source_cache": source_cache.manifest.get("source_cache"),
        "source_component_cache": os.path.abspath(source_cache.cache_dir),
        "n_windows": int(res["X_tilde"].shape[0]),
        "config": source_cache.manifest.get("config", {}),
        "sensor_layout": source_cache.manifest.get("sensor_layout", {}),
        "treatment": {
            "treatment_id": tid, "component_id": component_id,
            "treatment_name": ET.TREATMENT_SPECS[tid]["name"],
            "status": res["status"],
            "source_component_cache": os.path.abspath(source_cache.cache_dir),
            "reference": {"source": res["meta"].get("reference_source"),
                          "units": res["meta"].get("reference_units"),
                          "available_conditions": res["meta"].get(
                              "reference_available_conditions"),
                          "metadata": res["meta"].get("reference"),
                          "missing_reference": False},
            "reference_protocol": reference_protocol,
            "configuration": res["meta"].get("params", {}),
            "shared_split_id": shared_split_id,
            "metadata": res["meta"],
            "restore": res["restore"],
            "restoration_check": restore_info,
            "removed_quantities": res["meta"].get("removed_quantities"),
            "removed_quantity_keys": res["meta"].get("removed_quantity_keys"),
            "treatment_references_file": "treatment_references.npz",
            "encoder_retrained": False,
        },
        "components": {component_id: tspec},
        "selected_components": [component_id],
        "core_components": [component_id],
        "physical_groups": source_cache.manifest.get("physical_groups", {}),
        "units_note": source_cache.manifest.get("units_note", ""),
    }
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    return {
        "written": True, "status": res["status"],
        "reason": res["reason"], "result": res,
        "cache_dir": out_dir, "manifest": manifest,
        "restore_info": restore_info,
    }


def _train_branch(cache, component_id, train_idx, val_idx, out_dir, args,
                  device, tag):
    """Train one component encoder/decoder branch and save encoder index."""
    os.makedirs(out_dir, exist_ok=True)
    spec = dict(cache.spec(component_id))
    spec["component_id"] = component_id
    spec["params"] = dict(spec.get("params", {}))
    if spec.get("output_config") == "low_dim":
        spec["params"]["encoder_type"] = args.lowdim_encoder
    kind = spec["kind"]
    hparams = {
        "tactile_component_latent_dim": args.latent_dim,
        "tactile_lowdim_encoder": args.lowdim_encoder,
        "tactile_lowdim_hidden": args.lowdim_hidden,
    }
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    enc = networks.build_component_encoder(
        spec, latent_dim=args.latent_dim, hparams=hparams).to(device)
    dec = networks.ComponentDecoder(
        spec, latent_dim=args.latent_dim, hparams=hparams).to(device)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=args.lr,
                           weight_decay=args.weight_decay) \
        if params else None
    step_losses = []
    global_step = 0
    enc.train()
    dec.train()
    for epoch in range(args.epochs):
        perm = np.random.permutation(train_idx)
        for s in range(0, len(perm), args.batch_size):
            if args.max_steps is not None and global_step >= args.max_steps:
                break
            bidx = perm[s:s + args.batch_size]
            xt, vt = TPT._batch_tensors(cache, component_id, bidx, device)
            if opt is not None:
                opt.zero_grad()
            pred = dec(enc(xt))
            loss, n_valid = TPT.masked_reconstruction_loss(
                pred, xt, vt, kind, args.continuous_loss, args.huber_delta)
            if opt is not None and torch.is_tensor(loss) and \
                    loss.requires_grad:
                loss.backward()
                opt.step()
            global_step += 1
            step_losses.append(float(loss.detach().item()))
            if args.max_steps is not None and global_step >= args.max_steps:
                break
        if args.max_steps is not None and global_step >= args.max_steps:
            break
    # validation loss
    enc.eval()
    dec.eval()
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(val_idx), args.batch_size):
            bidx = val_idx[s:s + args.batch_size]
            xt, vt = TPT._batch_tensors(cache, component_id, bidx, device)
            pred = dec(enc(xt))
            loss, n_valid = TPT.masked_reconstruction_loss(
                pred, xt, vt, kind, args.continuous_loss, args.huber_delta)
            if n_valid > 0:
                total_loss += float(loss.item()) * n_valid
                total_n += n_valid
    val_loss = (total_loss / total_n) if total_n > 0 else float("nan")
    train_loss = float(np.mean(step_losses)) if step_losses else float("nan")
    safe = component_id.replace("/", "_")
    fname = f"encoder_{safe}.pt"
    ckpt = {
        "component_id": component_id, "spec": spec,
        "latent_dim": args.latent_dim,
        "lowdim_encoder": args.lowdim_encoder,
        "lowdim_hidden": args.lowdim_hidden,
        "encoder_state_dict": enc.state_dict(),
        "decoder_state_dict": dec.state_dict(),
    }
    torch.save(ckpt, os.path.join(out_dir, fname))
    index = {
        "dataset": cache.dataset,
        "split_hash": getattr(args, "_split_hash", None),
        "training_mode": "stage2_fold_branch",
        "formal_loso": True, "leaks_test_env": False,
        "latent_dim": args.latent_dim,
        "lowdim_encoder": args.lowdim_encoder,
        "lowdim_hidden": args.lowdim_hidden,
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "components": {component_id: {
            "file": fname, "component_id": component_id,
            "latent_dim": args.latent_dim,
            "lowdim_encoder": args.lowdim_encoder,
            "lowdim_hidden": args.lowdim_hidden,
            "spec": spec, "kind": kind,
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
            "final_train_loss": train_loss, "final_val_loss": val_loss,
        }},
    }
    _save_json(os.path.join(out_dir, "index.json"), index)
    _save_json(os.path.join(out_dir, "config.json"), {
        "branch": tag, "component_id": component_id,
        "dataset": cache.dataset,
        "components_dir": os.path.abspath(cache.cache_dir),
        "split_hash": getattr(args, "_split_hash", None),
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "encoder_hyperparameters": {
            "latent_dim": int(args.latent_dim),
            "lowdim_encoder": args.lowdim_encoder,
            "lowdim_hidden": int(args.lowdim_hidden),
            "epochs": int(args.epochs), "max_steps": args.max_steps,
            "batch_size": int(args.batch_size), "lr": args.lr,
            "weight_decay": args.weight_decay,
            "continuous_loss": args.continuous_loss,
            "huber_delta": args.huber_delta, "seed": int(args.seed),
            "target_scale": "none",
        },
        "final_train_loss": train_loss, "final_val_loss": val_loss,
        "encoder_frozen_at_save": True,
    })
    return {
        "encoder_dir": os.path.abspath(out_dir),
        "train_loss": train_loss, "val_loss": val_loss,
        "global_step": global_step,
        "index": index,
    }


def compare_before_after(original_cache, treated_cache, component_id,
                         treatment_id, split_spec, out_dir, split_file,
                         args, fold_ids=None):
    tid = ET.normalize_treatment_id(treatment_id)
    dataset = original_cache.dataset
    os.makedirs(out_dir, exist_ok=True)
    tinfo = treated_cache.manifest.get("treatment") or {}
    treated_status = tinfo.get("status", "applied")
    folds_all = split_spec["folds"]
    if fold_ids is None:
        fold_ids = [0]
    if fold_ids == ["all"]:
        fold_ids = [f["fold"] for f in folds_all]
    fold_ids = [int(x) for x in fold_ids]
    orig_spec = original_cache.spec(component_id)
    before_valid_all = original_cache.sample_valid_mask(component_id)
    after_valid_all = treated_cache.sample_valid_mask(component_id)
    common_all = before_valid_all & after_valid_all
    meta = original_cache.meta
    y_all = np.asarray(meta["label_id"], dtype=np.int64)
    subj_all = np.asarray(meta["subject"], dtype=np.int64)
    scope_subjects = split_spec.get("subjects")
    if scope_subjects is None:
        scope_subjects = sorted(set(subj_all.tolist()))
    scope_subjects = [int(s) for s in scope_subjects]
    subj_to_id = {s: i for i, s in enumerate(scope_subjects)}
    s_all = np.array([subj_to_id.get(int(s), -1) for s in subj_all],
                     dtype=np.int64)
    targets = {
        "action": {"name": "action", "kind": "classification",
                   "values": y_all, "n_classes": 4, "metric": "acc"},
        "subject": {"name": "subject", "kind": "classification",
                    "values": s_all, "n_classes": len(scope_subjects),
                    "metric": "balanced_acc"},
    }
    result_rows, restore_rows = [], []
    phys_rows, recovery_rows, combo_rows, refctrl_rows = [], [], [], []
    fold_tracking = {}
    restore_info = tinfo.get("restoration_check", {})
    restore_spec = (treated_cache.manifest.get("components") or {}).get(
        component_id, {}).get("recovery_relation", {})
    for fold_id in fold_ids:
        fold = splits.get_fold(split_spec, fold_id)
        train_idx = _cap_indices(fold["train"], args.max_train)
        val_idx = _cap_indices(fold["val"], args.max_val)
        test_idx = _cap_indices(fold["test"], args.max_test)
        # leakage guard: test split never enters train/val
        test_env = int(fold["test_env"])
        test_all = set(split_spec["envs"][test_env]["in_indices"]) | set(
            split_spec["envs"][test_env]["out_indices"])
        if (set(train_idx.tolist()) | set(val_idx.tolist())) & test_all:
            raise ValueError("test split indices leak into train/val")
        train_eval = train_idx[common_all[train_idx]]
        val_eval = val_idx[common_all[val_idx]]
        test_eval = test_idx[common_all[test_idx]]
        enc_fields = _encoder_subset_fields(train_eval, val_eval, train_idx,
                                            val_idx)
        fold_tracking[str(fold_id)] = {
            "fold": fold_id,
            "n_train": int(len(train_idx)),
            "n_train_evaluable": int(len(train_eval)),
            "n_val": int(len(val_idx)),
            "n_val_evaluable": int(len(val_eval)),
            "n_test": int(len(test_idx)),
            "n_test_evaluable": int(len(test_eval)),
            "skipped": False,
            **enc_fields,
        }
        if len(train_eval) == 0 or len(val_eval) == 0 or len(test_eval) == 0:
            fold_tracking[str(fold_id)].update({
                "skipped": True, "status": "insufficient_data",
                "reason": "empty common-evaluable train/val/test subset"})
            continue
        enc_before_dir = os.path.join(out_dir, "encoders_before",
                                      f"fold{fold_id}")
        enc_after_dir = os.path.join(out_dir, "encoders_after",
                                     f"fold{fold_id}")
        args._split_hash = split_spec["hash"]
        identity_control = False
        if tid == "N0" and treated_status == "identity":
            # verify exact equality on fold indices then reuse checkpoint
            idxs = np.concatenate([train_idx, val_idx, test_idx])
            same = True
            for s in range(0, len(idxs), 128):
                bi = idxs[s:s + 128]
                Xb, Vb = original_cache.get_component(component_id, bi)
                Xa, Va = treated_cache.get_component(component_id, bi)
                if not (np.array_equal(Xb, Xa) and np.array_equal(Vb, Va)):
                    same = False
                    break
            if same:
                identity_control = True
        before_info = _train_branch(
            original_cache, component_id, train_eval, val_eval,
            enc_before_dir, args, torch.device(args.device), "before")
        if identity_control:
            after_info = before_info
            enc_after_dir = enc_before_dir
            after_retrained = False
        else:
            after_info = _train_branch(
                treated_cache, component_id, train_eval, val_eval,
                enc_after_dir, args, torch.device(args.device), "after")
            after_retrained = True
        z_b_tr = CA.encode_components(
            original_cache, [component_id], train_eval, enc_before_dir,
            args.latent_dim, args.device)[0][component_id]
        z_a_tr = z_b_tr if identity_control else CA.encode_components(
            treated_cache, [component_id], train_eval, enc_after_dir,
            args.latent_dim, args.device)[0][component_id]
        for scope_name, idx_s, _ in [
                ("source_val", val_idx, None),
                ("cross_test", test_idx, None)]:
            if len(idx_s) == 0:
                continue
            eval_idx = idx_s[common_all[idx_s]]
            if len(eval_idx) == 0:
                continue
            z_b_te = CA.encode_components(
                original_cache, [component_id], eval_idx, enc_before_dir,
                args.latent_dim, args.device)[0][component_id]
            z_a_te = z_b_te if identity_control else CA.encode_components(
                treated_cache, [component_id], eval_idx, enc_after_dir,
                args.latent_dim, args.device)[0][component_id]
            cov = _coverage_fields(common_all, train_idx, train_eval, idx_s,
                                   eval_idx)
            cov.update(enc_fields)
            for tname, target in targets.items():
                vals = target["values"]
                ytr = vals[train_eval]
                yte = vals[eval_idx]
                for family in args.probe_families:
                    probe_b = CA.fit_classifier_probe(
                        z_b_tr, ytr, target["n_classes"], family=family,
                        steps=args.probe_steps, lr=args.probe_lr,
                        seed=args.seed, device=args.device,
                        hidden=args.hidden)
                    res_b = _classification_metrics_from_probe(
                        probe_b, z_b_te, yte, target["n_classes"])
                    if identity_control:
                        probe_a, res_a = probe_b, res_b
                    else:
                        probe_a = CA.fit_classifier_probe(
                            z_a_tr, ytr, target["n_classes"], family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device,
                            hidden=args.hidden)
                        res_a = _classification_metrics_from_probe(
                            probe_a, z_a_te, yte, target["n_classes"])
                    base = _constant_baseline(ytr, yte, target["n_classes"])
                    u_b = base["loss"] - res_b["loss"]
                    u_a = base["loss"] - res_a["loss"]
                    delta_u = u_a - u_b
                    metric_name = target["metric"]
                    m_b = res_b.get(metric_name)
                    m_a = res_a.get(metric_name)
                    b_cross = (delta_u if scope_name == "cross_test" and
                               tname == "action" else float("nan"))
                    result_rows.append({
                        "dataset": dataset, "fold": fold_id,
                        "eval_scope": scope_name, "target": tname,
                        "target_kind": "classification",
                        "component": component_id, "treatment": tid,
                        "probe_family": family,
                        "n_train": int(len(train_eval)),
                        "n_eval": int(len(eval_idx)),
                        "R_empty_loss": base["loss"],
                        "R_before_loss": res_b["loss"],
                        "R_after_loss": res_a["loss"],
                        "U_Q_before": u_b, "U_Q_after": u_a,
                        "delta_U_Q": delta_u,
                        "metric_name": metric_name,
                        "metric_before": m_b, "metric_after": m_a,
                        "baseline_metric_before": base.get(metric_name),
                        "baseline_metric_after": base.get(metric_name),
                        "cross_subject": True, "B_cross": b_cross,
                        "split_hash": split_spec["hash"],
                        "encoder_retrained_before": True,
                        "encoder_retrained_after": bool(after_retrained),
                        **cov,
                        "acc_before": res_b["acc"],
                        "acc_after": res_a["acc"],
                        "balanced_acc_before": res_b["balanced_acc"],
                        "balanced_acc_after": res_a["balanced_acc"],
                        "macro_f1_before": res_b["macro_f1"],
                        "macro_f1_after": res_a["macro_f1"],
                        "chance_metric": 1.0 / float(target["n_classes"]),
                        "loss_before": res_b["loss"],
                        "loss_after": res_a["loss"],
                        "baseline_loss_before": base["loss"],
                    })
        restore_rows.append({
            "dataset": dataset, "fold": fold_id,
            "component": component_id, "treatment": tid,
            "status": treated_status,
            "restore_formula": restore_spec.get("formula", ""),
            "restore_exact": restore_spec.get("exact", True),
            "restore_approximate": restore_spec.get("approximate", False),
            "max_abs_error": restore_info.get("max_abs_error"),
            "n_valid": restore_info.get("n_valid"),
            "removed_quantity_keys": ",".join(
                tinfo.get("removed_quantity_keys") or []),
            "reference_source": None, "reference_units": None,
            "independent_static_objects_not_duplicated": True,
            "split_hash": split_spec["hash"],
            **_coverage_fields(common_all, train_idx, train_eval, test_idx,
                               test_eval),
            **enc_fields,
            "n_valid_elements": restore_info.get("n_valid_elements"),
        })
        fold_tracking[str(fold_id)].update({
            "encoder_retrained_before": True,
            "encoder_retrained_after": bool(after_retrained),
            "encoder_reused_for_identity": bool(identity_control),
            "before_train_loss": before_info["train_loss"],
            "before_val_loss": before_info["val_loss"],
            "after_train_loss": after_info["train_loss"],
            "after_val_loss": after_info["val_loss"],
            "before_encoder_dir": before_info["encoder_dir"],
            "after_encoder_dir": after_info["encoder_dir"],
        })
    _write_csv(os.path.join(out_dir, "results.csv"), result_rows,
               RESULT_FIELDS)
    _write_csv(os.path.join(out_dir, "restoration.csv"), restore_rows,
               RESTORATION_FIELDS)
    _write_csv(os.path.join(out_dir, "physical_readout.csv"), phys_rows,
               PHYSICAL_READOUT_FIELDS)
    _write_csv(os.path.join(out_dir, "recovery_before_after.csv"),
               recovery_rows, RECOVERY_FIELDS)
    _write_csv(os.path.join(out_dir, "combination_changes.csv"), combo_rows,
               COMBO_FIELDS)
    _write_csv(os.path.join(out_dir, "reference_control.csv"), refctrl_rows,
               REFERENCE_CONTROL_FIELDS)
    dataset_cov = {
        "n_total": int(len(common_all)),
        "n_evaluable": int(common_all.sum()),
        "n_before_valid": int(before_valid_all.sum()),
        "n_after_valid": int(after_valid_all.sum()),
        "coverage": _coverage_fraction(int(common_all.sum()),
                                       len(common_all)),
        "evaluability_rule": "sample evaluable iff treatment status in "
                             "(applied, identity, degenerate) and both "
                             "before/after V have at least one valid element; "
                             "common subset used",
        "treatment_status": treated_status,
    }
    manifest = {
        "dataset": dataset, "component_id": component_id,
        "treatment_id": tid, "treatment": tinfo,
        "status": treated_status,
        "skipped": False, "skip_reason": None,
        "insufficient_data": False, "skipped_folds": [],
        "folds": fold_ids, "fold_tracking": fold_tracking,
        "coverage": dataset_cov,
        "evaluability_rule": dataset_cov["evaluability_rule"],
        "source": {
            "source_component_cache": os.path.abspath(
                original_cache.cache_dir),
            "treated_component_cache": os.path.abspath(
                treated_cache.cache_dir),
            "source_component_spec": {k: orig_spec.get(k) for k in (
                "component_id", "output_config", "kind", "shape", "unit",
                "physical_group")},
        },
        "reference": {
            "static_references": {
                "status": "not_supplied",
                "note": "EMG v1 has no external rest/MVC/fixed reference; "
                        "reference treatments are missing_reference"},
            "treatment_reference": tinfo.get("reference"),
            "reference_control_available": False,
        },
        "split_file": split_file, "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "encoder_retrained": True,
        "encoders_retrained": {
            "before": True,
            "after": any(v.get("encoder_retrained_after")
                         for v in fold_tracking.values() if not v.get("skipped")),
            "same_template": True,
            "common_evaluable_subset": True,
            "train_val_indices_identical_before_after": True,
            "config": {
                "latent_dim": int(args.latent_dim),
                "lowdim_encoder": args.lowdim_encoder,
                "lowdim_hidden": int(args.lowdim_hidden),
                "epochs": int(args.epochs), "max_steps": args.max_steps,
                "batch_size": int(args.batch_size), "lr": args.lr,
                "weight_decay": args.weight_decay,
                "continuous_loss": args.continuous_loss,
                "huber_delta": args.huber_delta, "seed": int(args.seed),
                "target_scale": "none",
            },
        },
        "formal_loso": True, "leaks_test_env": False,
        "encoder_training_protocol": (
            "per outer fold before and after encoders use the same template "
            "and identical common before/after evaluable source train/val "
            "indices (test split excluded); probes fit on source train and "
            "evaluate source_val/cross_test; N0 strict identity reuses the "
            "before checkpoint so delta is exactly zero"),
        "probe_config": {
            "families": args.probe_families, "steps": int(args.probe_steps),
            "lr": args.probe_lr, "hidden": int(args.hidden),
            "seed": int(args.seed),
            "input_standardization": "train_mean_std_fixed",
        },
        "physical_analysis": False,
        "physical_readout_skipped_reason":
            "not_applicable_emg_v1: physical direct-space comparison not "
            "part of this EMG Stage-2 run; physical targets are Stage-1 "
            "readout targets",
        "combo_partner_ids": [],
        "files": {"results": "results.csv",
                  "restoration": "restoration.csv",
                  "physical_readout": "physical_readout.csv",
                  "recovery_before_after": "recovery_before_after.csv",
                  "combination_changes": "combination_changes.csv",
                  "reference_control": "reference_control.csv"},
        "counts": {"results": len(result_rows),
                   "restoration": len(restore_rows),
                   "physical_readout": len(phys_rows),
                   "recovery_before_after": len(recovery_rows),
                   "combination_changes": len(combo_rows),
                   "reference_control": len(refctrl_rows)},
        "notes": [
            "delta_U_Q = U_Q(after) - U_Q(before); positive means the "
            "treatment increases information about the target under the "
            "same probe/baseline.",
            "B_cross = delta_U_Q for cross_test action (R_before - R_after); "
            "positive means improved cross-subject action prediction.",
            "Before/after encoders are retrained per fold on source train/val "
            "only; test split is never used for fitting or selection.",
            "Treatment restoration is verified numerically in restoration.csv "
            "on common valid support; missing_reference/not_applicable "
            "treatments are skipped without fabricated zero references.",
        ],
    }
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    _save_json(os.path.join(out_dir, "config.json"), {
        "component_id": component_id, "treatment_id": tid,
        "treatment_info": tinfo, "component_spec": {
            k: orig_spec.get(k) for k in (
                "component_id", "output_config", "kind", "shape", "unit",
                "physical_group", "operator_chain", "params")},
        "source_component_cache": os.path.abspath(original_cache.cache_dir),
        "treated_component_cache": os.path.abspath(treated_cache.cache_dir),
        "split_file": split_file, "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "folds": fold_ids,
        "probe_config": manifest["probe_config"],
        "encoder_config": manifest["encoders_retrained"]["config"],
        "formal_loso": True, "leaks_test_env": False,
    })
    return manifest


def write_skipped_manifest_only(out_dir, original_cache, component_id,
                                treatment_id, split_spec, split_file,
                                fold_ids, reason=None):
    tid = ET.normalize_treatment_id(treatment_id)
    st, rsn = ET.applicability(component_id, tid)
    spec = original_cache.spec(component_id)
    return _write_skipped_outputs(
        out_dir, original_cache.dataset, component_id, tid, st,
        reason or rsn, split_spec, split_file, original_cache.cache_dir,
        fold_ids, spec)
