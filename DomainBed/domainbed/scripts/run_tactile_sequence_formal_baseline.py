#!/usr/bin/env python3
"""Formal complete-sequence HAR baseline (frozen task card, fixed T*=1024).

Trains the fixed-length complete-sequence baseline
(``tactile_sequence_baseline.FullSequenceClassifier``) on every LOSO fold of
the frozen instance-level split for all source-domain train/val complete
instances.  Model selection uses only the source-domain validation loss;
the outer held-out test fold is evaluated once at the selected best
checkpoint and is never used for model or T selection.

All split indices are consumed only after strict row-level validation
against the actual sequence cache (``validate_split_against_cache``).
Duration ``D_n`` is visible to the full-field baseline through the duration
embedding; each complete instance contributes one equal-weight CE row.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import time
from collections import Counter, OrderedDict

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS

ALLOWED_CUDA_DEVICES_DEFAULT = "5,6,7"


def _class_coverage_from_meta(cache, indices, class_names):
    counts = {str(c): 0 for c in class_names}
    for i in indices:
        cn = str(cache.meta["class_name"][int(i)])
        counts[cn] = counts.get(cn, 0) + 1
    n = int(len(indices))
    present = [c for c in class_names if counts.get(str(c), 0) > 0]
    missing = [c for c in class_names if counts.get(str(c), 0) == 0]
    return {
        "n_instances": n,
        "per_class_counts": counts,
        "present_classes": present,
        "missing_classes": missing,
        "n_present_classes": len(present),
        "n_missing_classes": len(missing),
    }


def _eval_model(model, X, y, duration, device, batch_size=16):
    model.eval()
    losses = []
    preds = []
    probs = []
    with torch.no_grad():
        for s in range(0, len(y), batch_size):
            xb = torch.from_numpy(
                np.asarray(X[s:s + batch_size], dtype=np.float32)).to(device)
            yb = torch.as_tensor(y[s:s + batch_size], dtype=torch.long,
                                 device=device)
            db = torch.as_tensor(duration[s:s + batch_size],
                                 dtype=torch.float32, device=device)
            logits = model(xb, db)
            loss = BL.weighted_cross_entropy(
                logits, yb, torch.ones(len(yb), dtype=torch.float32,
                                       device=device))
            losses.append(float(loss.item()) * len(yb))
            p = torch.softmax(logits, dim=1)
            preds.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())
            probs.append(p.detach().cpu().numpy())
    n = max(1, len(y))
    prob_arr = (np.concatenate(probs, axis=0) if probs else
                np.zeros((0, model.num_classes), dtype=np.float32))
    return (float(sum(losses) / n), np.asarray(preds, dtype=np.int64),
            prob_arr)


def _write_predictions_csv(path, cache, indices, y_true, y_pred, probs,
                           class_names, fold, held_identity, side):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["dataset", "fold", "held_out_identity", "split_side",
              "global_index", "instance_id", "subject", "class_name",
              "true_label", "pred_label", "pred_class_name",
              "duration_support_sec", "prob_true_class",
              "outer_test_used_for_selection"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for j, gi in enumerate(indices):
            gi = int(gi)
            m = cache.metadata(gi)
            tl = int(y_true[j])
            pl = int(y_pred[j])
            w.writerow({
                "dataset": cache.dataset,
                "fold": int(fold),
                "held_out_identity": held_identity,
                "split_side": side,
                "global_index": gi,
                "instance_id": m.get("instance_id",
                                     str(cache.meta["instance_id"][gi])),
                "subject": m.get("subject", str(cache.meta["subject"][gi])),
                "class_name": m.get("class_name",
                                    str(cache.meta["class_name"][gi])),
                "true_label": tl,
                "pred_label": pl,
                "pred_class_name": (class_names[pl]
                                    if 0 <= pl < len(class_names) else ""),
                "duration_support_sec": float(
                    cache.meta["duration_support_sec"][gi]),
                "prob_true_class": (float(probs[j, tl])
                                    if probs.size and
                                    0 <= tl < probs.shape[1] else None),
                "outer_test_used_for_selection": False,
            })


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = list(fieldnames or rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _parse_cuda_device_and_check(args):
    device_str = str(args.device)
    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"requested device {device_str} unavailable: "
                               f"torch.cuda.is_available() is False")
        if ":" in device_str:
            idx = int(device_str.split(":")[1])
        else:
            idx = 0
        allowed = {int(x) for x in str(args.allowed_cuda_devices).split(",")
                   if str(x).strip() != ""}
        if idx not in allowed:
            raise ValueError(
                f"CUDA device index {idx} is not in allowed physical GPU "
                f"set {sorted(allowed)} (this task permits only existing "
                f"physical GPUs 5,6,7); pass --device cuda:5/6/7")
        return torch.device(f"cuda:{idx}")
    return torch.device(device_str)


def _set_determinism(seed):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    settings = {
        "seed": int(seed),
        "torch_manual_seed": True,
        "numpy_seed": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms_requested": True,
        "deterministic_algorithms_warn_only": True,
        "cublas_workspace_config": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"),
    }
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    return settings


def train_one_fold(dataset, fold_id, cache, spec, binding, split_file,
                   out_root, args, device):
    t_fold = time.time()
    fold = next((f for f in spec["folds"]
                 if int(f["fold"]) == int(fold_id)), None)
    if fold is None:
        raise ValueError(f"{dataset}: fold {fold_id} not in split spec")
    train_indices = [int(i) for i in fold["train_indices"]]
    val_indices = [int(i) for i in fold["val_indices"]]
    test_indices = [int(i) for i in fold["test_indices"]]
    if not train_indices or not val_indices:
        raise ValueError(
            f"{dataset} fold {fold_id}: empty train or val source split "
            f"(train={len(train_indices)}, val={len(val_indices)})")
    if set(train_indices) & set(val_indices) or \
            (set(train_indices) | set(val_indices)) & set(test_indices):
        raise ValueError(f"{dataset} fold {fold_id}: split leakage detected")
    class_names = [str(c) for c in cache.classes]
    labels_all = np.asarray(cache.meta["y"], dtype=np.int64)
    dur_all = np.asarray(cache.meta["duration_support_sec"],
                         dtype=np.float64)
    Xtr = np.asarray(cache.X[np.asarray(train_indices, dtype=np.int64)],
                     dtype=np.float32)
    ytr = labels_all[np.asarray(train_indices, dtype=np.int64)]
    dtr = dur_all[np.asarray(train_indices, dtype=np.int64)].astype(
        np.float32)
    Xva = np.asarray(cache.X[np.asarray(val_indices, dtype=np.int64)],
                     dtype=np.float32)
    yva = labels_all[np.asarray(val_indices, dtype=np.int64)]
    dva = dur_all[np.asarray(val_indices, dtype=np.int64)].astype(np.float32)
    Xte = np.asarray(cache.X[np.asarray(test_indices, dtype=np.int64)],
                     dtype=np.float32)
    yte = labels_all[np.asarray(test_indices, dtype=np.int64)]
    dte = dur_all[np.asarray(test_indices, dtype=np.int64)].astype(np.float32)

    fold_dir = os.path.join(out_root, dataset, f"fold_{int(fold_id)}")
    os.makedirs(fold_dir, exist_ok=True)
    det_settings = _set_determinism(args.seed)
    seed = int(args.seed)
    algorithm = getattr(args, "algorithm", "ERM")
    previous_result = os.path.join(fold_dir, "results.json")
    if os.path.exists(previous_result):
        with open(previous_result, encoding="utf-8") as f:
            previous_algorithm = json.load(f).get("algorithm", "ERM")
        if previous_algorithm != algorithm:
            raise ValueError(
                f"Refusing to overwrite {previous_algorithm} results with {algorithm}")
    model_kwargs = dict(
        feature_dim=args.feature_dim, hidden_dim=args.hidden_dim,
        temporal_stride=args.temporal_stride, duration_dim=16,
        use_duration=not args.no_duration, dropout=args.dropout)
    domain_names = sorted(set(str(cache.meta["subject"][i])
                              for i in train_indices))
    domain_index = {s: i for i, s in enumerate(domain_names)}
    domains_train = np.asarray(
        [domain_index[str(cache.meta["subject"][i])] for i in train_indices],
        dtype=np.int64)
    if algorithm == "DANN":
        if device.type == "cuda":
            torch.cuda.set_device(device)
        model = BL.make_full_sequence_dann(
            cache.input_shape, cache.num_classes, domain_names, dataset,
            model_kwargs=model_kwargs,
            hparam_overrides=json.loads(getattr(args, "dann_hparams", "{}"))).to(device)
        optimizer = None
        held_subjects = set(str(cache.meta["subject"][i]) for i in test_indices)
        if set(domain_names) & held_subjects:
            raise ValueError("Test subject appears in DANN source domains")
    else:
        model = BL.FullSequenceClassifier(
            cache.input_shape, cache.num_classes, **model_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
    effective_lr = float(model.hparams["lr_g"] if algorithm == "DANN" else args.lr)
    rng = np.random.RandomState(seed + int(fold_id))
    history = []
    best = {
        "epoch": -1,
        "val_loss": float("inf"),
        "val_accuracy": None,
        "val_macro_f1": None,
        "checkpoint_path": None,
    }
    epochs_no_improve = 0
    step_times = []
    epoch_times = []
    finite_losses = True
    epochs_completed = 0
    t_train0 = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(train_indices))
        batch_losses = []
        for s in range(0, len(perm), int(args.batch_size)):
            bidx = perm[s:s + int(args.batch_size)]
            xb = torch.from_numpy(
                np.ascontiguousarray(Xtr[bidx], dtype=np.float32)).to(device)
            yb = torch.as_tensor(ytr[bidx], dtype=torch.long, device=device)
            db = torch.as_tensor(dtr[bidx], dtype=torch.float32,
                                 device=device)
            t_step = time.time()
            if algorithm == "DANN":
                with torch.no_grad():
                    loss = BL.weighted_cross_entropy(model(xb, db), yb)
                update_metrics = model.update_source(
                    xb, yb, db, domains_train[bidx])
                if not all(np.isfinite(v) for v in update_metrics.values()):
                    raise FloatingPointError(f"Nonfinite DANN loss: {update_metrics}")
            else:
                logits = model(xb, db)
                loss = BL.weighted_cross_entropy(
                    logits, yb, torch.ones(len(yb), dtype=torch.float32,
                                           device=device))
            if not bool(torch.isfinite(loss).item()):
                finite_losses = False
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            step_times.append(time.time() - t_step)
            batch_losses.append(float(loss.item()) * len(yb))
        train_loss_ep = float(sum(batch_losses) / max(1, len(perm)))
        val_loss_ep, val_pred_ep, _ = _eval_model(
            model, Xva, yva, dva, device, batch_size=args.batch_size)
        val_metrics_ep = BL.classification_metrics(
            yva, val_pred_ep, class_names)
        if not np.isfinite(val_loss_ep):
            finite_losses = False
        epochs_completed = epoch
        rec = {
            "epoch": int(epoch),
            "train_loss": train_loss_ep,
            "val_loss": float(val_loss_ep),
            "val_accuracy": val_metrics_ep["accuracy"],
            "val_macro_f1_present_classes":
                val_metrics_ep["macro_f1_present_classes"],
            "val_missing_classes": ",".join(
                val_metrics_ep["class_coverage"]["missing_reference_classes"]),
            "lr": effective_lr,
            "epoch_time_sec": float(time.time() - t_ep),
            "is_best": False,
        }
        improved = bool(val_loss_ep < best["val_loss"] - 1e-12)
        if improved:
            best.update({
                "epoch": int(epoch),
                "val_loss": float(val_loss_ep),
                "val_accuracy": val_metrics_ep["accuracy"],
                "val_macro_f1":
                    val_metrics_ep["macro_f1_present_classes"],
                "checkpoint_path": os.path.join(fold_dir,
                                                "best_model.pt"),
            })
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": int(epoch),
                "val_loss": float(val_loss_ep),
                "fold": int(fold_id),
                "dataset": dataset,
                "task_version": SPECS.TASK_VERSION,
                "task_card_sha256": spec.get("task_card_sha256"),
                "split_hash": spec.get("split_hash"),
                "fold_hash": fold.get("fold_hash"),
                "selection_criterion": "source_domain_val_loss_only",
                "outer_test_used_for_selection": False,
            }, best["checkpoint_path"])
            rec["is_best"] = True
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        history.append(rec)
        epoch_times.append(time.time() - t_ep)
        if int(args.epochs) > 1 and ((epoch % args.log_every) == 0 or
                                     epoch == 1 or
                                     epoch == int(args.epochs)):
            print(json.dumps({
                "dataset": dataset, "fold": int(fold_id), "epoch": int(epoch),
                "train_loss": round(train_loss_ep, 6),
                "val_loss": round(float(val_loss_ep), 6),
                "val_acc": val_metrics_ep["accuracy"],
                "val_macro_f1":
                    val_metrics_ep["macro_f1_present_classes"],
                "best_epoch": best["epoch"],
                "epochs_no_improve": epochs_no_improve,
            }, ensure_ascii=False), flush=True)
        if args.patience > 0 and epochs_no_improve >= int(args.patience):
            break
    train_elapsed = time.time() - t_train0
    # restore best source-val checkpoint for final source val / outer test eval
    ckpt = torch.load(best["checkpoint_path"], map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    train_loss_best, train_pred_best, _ = _eval_model(
        model, Xtr, ytr, dtr, device, batch_size=args.batch_size)
    val_loss_best, val_pred_best, val_prob_best = _eval_model(
        model, Xva, yva, dva, device, batch_size=args.batch_size)
    test_loss_best, test_pred_best, test_prob_best = _eval_model(
        model, Xte, yte, dte, device, batch_size=args.batch_size)
    train_metrics_best = BL.classification_metrics(
        ytr, train_pred_best, class_names)
    val_metrics_best = BL.classification_metrics(
        yva, val_pred_best, class_names)
    test_metrics_best = BL.classification_metrics(
        yte, test_pred_best, class_names)
    held = fold.get("held_out_identity") or {}
    held_identity = held.get("subject")
    if held_identity is None:
        held_identity = f"session_fold_{held.get('fold', fold_id)}"
    _write_csv(os.path.join(fold_dir, "train_curve.csv"), history)
    _write_predictions_csv(
        os.path.join(fold_dir, "val_predictions.csv"), cache,
        val_indices, yva, val_pred_best, val_prob_best, class_names,
        fold_id, held_identity, "source_val")
    _write_predictions_csv(
        os.path.join(fold_dir, "outer_test_predictions.csv"), cache,
        test_indices, yte, test_pred_best, test_prob_best, class_names,
        fold_id, held_identity,
        "outer_test_evaluated_at_best_val_checkpoint_not_used_for_selection")
    ckpt_sha = SD.sha256_file(best["checkpoint_path"])
    result = {
        "dataset": dataset,
        "algorithm": algorithm,
        "alignment_protocol": (
            "source_subjects_only_whole_feature_DANN" if algorithm == "DANN"
            else "source_only_ERM"),
        "target_data_used_for_adaptation": False,
        "domain_training": ({
            "domain_names": domain_names,
            "domain_to_index": domain_index,
            "generator_steps": model.generator_steps,
            "discriminator_steps": model.discriminator_steps,
            "hparams": model.config()["dann_hparams"],
        } if algorithm == "DANN" else None),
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
            "n_instances": binding["n_instances"],
            "row_level_binding_verified":
                binding["row_level_binding_verified"],
            "held_out_identity_verified":
                binding["held_out_identity_verified"],
            "instance_id_order_verified":
                binding["instance_id_order_verified"],
        },
        "task_id": cache.manifest.get("task_id"),
        "task_version": cache.task_version,
        "task_card_sha256": cache.manifest.get("task_card_sha256"),
        "task_card_status": cache.manifest.get("task_card_status"),
        "task_card_boundary_verified":
            cache.manifest.get("task_card_boundary_verified"),
        "cache_dir": cache.cache_dir,
        "cache_manifest_sha256": cache.manifest.get("manifest_sha256"),
        "target_T": int(cache.target_T),
        "T_selection": "fixed 1024 from protocol first version; not tuned "
                       "on outer test",
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_T_selection": False,
        "outer_test_evaluated_after_model_selection": True,
        "source_domain_only_model_selection": True,
        "model_selection_criterion": "minimum source-domain validation loss",
        "held_out_identity": held,
        "n_train": len(train_indices),
        "n_val": len(val_indices),
        "n_test_outer": len(test_indices),
        "source_train_class_coverage":
            _class_coverage_from_meta(cache, train_indices, class_names),
        "source_val_class_coverage":
            _class_coverage_from_meta(cache, val_indices, class_names),
        "outer_test_class_coverage":
            _class_coverage_from_meta(cache, test_indices, class_names),
        "duration_input": {
            "use_duration": not args.no_duration,
            "duration_visible_to_complete_field_baseline":
                not args.no_duration,
            "definition": "D_n = N_native / native_hz support; preserved "
                          "true duration (seconds) supplied to model",
            "train_seconds_range": [float(dtr.min()), float(dtr.max())],
            "val_seconds_range": [float(dva.min()), float(dva.max())],
            "outer_test_seconds_range": [float(dte.min()), float(dte.max())],
            "train_median_sec": float(np.median(dtr)),
            "val_median_sec": float(np.median(dva)),
        },
        "model_config": model.config(),
        "n_parameters": BL.count_parameters(model),
        "instance_weight_policy":
            "one complete instance = one row; equal per-instance weight in "
            "CE; no window replication",
        "training_config": {
            "epochs_requested": int(args.epochs),
            "epochs_completed": int(epochs_completed),
            "early_stopping_patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "lr": effective_lr,
            "weight_decay": float(args.weight_decay),
            "dropout": float(args.dropout),
            "optimizer": "Adam",
            "grad_clip_norm": None if algorithm == "DANN" else 5.0,
            "seed": seed,
            "determinism_settings": det_settings,
            "selection_criterion": "minimum source-domain val loss",
        },
        "best_checkpoint": {
            **best,
            "sha256": ckpt_sha,
            "bytes": int(os.path.getsize(best["checkpoint_path"])),
            "selection_criterion": "minimum source-domain val loss "
                                   "(outer test not used)",
        },
        "source_val_metrics_at_best_checkpoint": val_metrics_best,
        "outer_test_metrics_at_best_checkpoint": test_metrics_best,
        "train_metrics_at_best_checkpoint": train_metrics_best,
        "source_val_loss_at_best_checkpoint": float(val_loss_best),
        "outer_test_loss_at_best_checkpoint": float(test_loss_best),
        "train_loss_at_best_checkpoint": float(train_loss_best),
        "finite_losses": bool(finite_losses),
        "train_history": history,
        "timing": {
            "train_loop_sec": float(train_elapsed),
            "fold_total_sec": float(time.time() - t_fold),
            "step_time_sec_mean": (float(np.mean(step_times))
                                   if step_times else None),
            "step_time_sec_total": (float(np.sum(step_times))
                                    if step_times else None),
            "epoch_time_sec_mean": (float(np.mean(epoch_times))
                                    if epoch_times else None),
        },
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device_name": (torch.cuda.get_device_name(device)
                             if device.type == "cuda" else None),
        "max_rss_kb": int(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss),
        "completed": True,
    }
    SD._write_json(os.path.join(fold_dir, "results.json"), result)
    SD._write_json(os.path.join(fold_dir, "run_meta.json"), {
        "args": vars(args),
        "dataset": dataset,
        "fold": int(fold_id),
        "cache_manifest_sha256": cache.manifest.get("manifest_sha256"),
        "split_hash": spec.get("split_hash"),
        "fold_hash": fold.get("fold_hash"),
        "strict_split_cache_binding_validated": True,
    })
    return result


def _fold_result_summary_row(r):
    held = r.get("held_out_identity") or {}
    val_m = r.get("source_val_metrics_at_best_checkpoint") or {}
    test_m = r.get("outer_test_metrics_at_best_checkpoint") or {}
    return {
        "algorithm": r.get("algorithm", "ERM"),
        "dataset": r["dataset"],
        "task_version": r["task_version"],
        "task_card_sha256": r["task_card_sha256"],
        "T": int(r["target_T"]),
        "split_hash": r.get("split_hash"),
        "fold": int(r["fold"]),
        "fold_hash": r.get("fold_hash"),
        "held_out_type": held.get("type"),
        "held_out_identity": (held.get("subject")
                              if held.get("subject") is not None
                              else f"session_fold_{held.get('fold', r['fold'])}"),
        "n_train": int(r["n_train"]),
        "n_val": int(r["n_val"]),
        "n_test_outer": int(r["n_test_outer"]),
        "epochs_completed": r["training_config"]["epochs_completed"],
        "best_epoch": r["best_checkpoint"]["epoch"],
        "selection_criterion": r["model_selection_criterion"],
        "best_val_loss": r["best_checkpoint"]["val_loss"],
        "best_val_accuracy": r["best_checkpoint"]["val_accuracy"],
        "best_val_macro_f1_present_classes":
            r["best_checkpoint"]["val_macro_f1"],
        "final_source_val_loss":
            r.get("source_val_loss_at_best_checkpoint"),
        "final_source_val_accuracy": val_m.get("accuracy"),
        "final_source_val_macro_f1_present_classes":
            val_m.get("macro_f1_present_classes"),
        "outer_test_loss": r.get("outer_test_loss_at_best_checkpoint"),
        "outer_test_accuracy": test_m.get("accuracy"),
        "outer_test_macro_f1_present_classes":
            test_m.get("macro_f1_present_classes"),
        "train_missing_classes": ",".join(
            ((r.get("source_train_class_coverage") or {}).get(
                "missing_classes") or [])),
        "val_missing_classes": ",".join(
            ((r.get("source_val_class_coverage") or {}).get(
                "missing_classes") or [])),
        "outer_test_missing_classes": ",".join(
            ((r.get("outer_test_class_coverage") or {}).get(
                "missing_classes") or [])),
        "duration_used": bool(
            r["duration_input"]["use_duration"]),
        "device": r["device"],
        "seed": r["training_config"]["seed"],
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_T_selection": False,
        "outer_test_evaluated_after_model_selection": True,
        "completed": bool(r.get("completed", False)),
        "wall_time_sec": r["timing"]["fold_total_sec"],
    }


def _mean_std(values):
    arr = np.asarray([v for v in values if v is not None and
                      np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None,
                "max": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def aggregate_formal_baseline(out_root, datasets, expected_folds_by_dataset=None,
                              task_version=SPECS.TASK_VERSION):
    out_root = os.path.abspath(out_root)
    all_rows = []
    dataset_summaries = OrderedDict()
    completion_rows = []
    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        fold_results = []
        if os.path.isdir(ds_dir):
            for name in sorted(os.listdir(ds_dir)):
                if not name.startswith("fold_"):
                    continue
                p = os.path.join(ds_dir, name, "results.json")
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as f:
                        fold_results.append(json.load(f))
        fold_results.sort(key=lambda r: int(r["fold"]))
        rows = [_fold_result_summary_row(r) for r in fold_results]
        all_rows.extend(rows)
        expected = (list(expected_folds_by_dataset.get(ds, []))
                    if expected_folds_by_dataset else
                    sorted(int(r["fold"]) for r in fold_results))
        completed_folds = sorted(int(r["fold"]) for r in fold_results)
        missing_folds = sorted(set(int(x) for x in expected) -
                               set(completed_folds))
        _write_csv(os.path.join(ds_dir, "fold_metrics.csv"), rows)
        SD._write_json(os.path.join(ds_dir, "fold_metrics.json"), {
            "dataset": ds,
            "task_version": task_version,
            "n_folds_expected": len(expected),
            "n_folds_completed": len(completed_folds),
            "completed_folds": completed_folds,
            "missing_folds": missing_folds,
            "runs": rows,
        })
        ds_summary = {
            "dataset": ds,
            "task_version": task_version,
            "n_folds_expected": len(expected),
            "n_folds_completed": len(completed_folds),
            "completed_folds": completed_folds,
            "missing_folds": missing_folds,
            "completion_fraction": (float(len(completed_folds) / len(expected))
                                    if expected else None),
            "aggregation": "mean/std across completed LOSO folds "
                           "(ddof=0 population std reported)",
            "metrics": {},
            "T_fixed": 1024,
            "outer_test_used_for_model_selection": False,
            "outer_test_used_for_T_selection": False,
            "outer_test_note": "outer test metrics are evaluated once at the "
                               "source-val-selected best checkpoint; they "
                               "are reported separately and were never used "
                               "for model or T selection",
        }
        metric_keys = [
            "best_val_loss", "best_val_accuracy",
            "best_val_macro_f1_present_classes",
            "final_source_val_loss", "final_source_val_accuracy",
            "final_source_val_macro_f1_present_classes",
            "outer_test_loss", "outer_test_accuracy",
            "outer_test_macro_f1_present_classes",
            "epochs_completed", "best_epoch", "wall_time_sec",
        ]
        for k in metric_keys:
            ds_summary["metrics"][k] = _mean_std([r.get(k) for r in rows])
        # aggregate class coverage over folds (counts of folds where class
        # missing / present in source val/train/outer test)
        ds_summary["class_coverage_by_fold"] = {
            "source_val": [
                {"fold": r["fold"],
                 "missing_classes": [x for x in str(
                     r["val_missing_classes"]).split(",") if x]}
                for r in rows],
            "source_train": [
                {"fold": r["fold"],
                 "missing_classes": [x for x in str(
                     r["train_missing_classes"]).split(",") if x]}
                for r in rows],
            "outer_test": [
                {"fold": r["fold"],
                 "missing_classes": [x for x in str(
                     r["outer_test_missing_classes"]).split(",") if x]}
                for r in rows],
        }
        dataset_summaries[ds] = ds_summary
        completion_rows.append({
            "dataset": ds,
            "n_folds_expected": len(expected),
            "n_folds_completed": len(completed_folds),
            "n_folds_missing": len(missing_folds),
            "completed_folds": ",".join(str(x) for x in completed_folds),
            "missing_folds": ",".join(str(x) for x in missing_folds),
            "completion_fraction": ds_summary["completion_fraction"],
            "task_version": task_version,
        })
    if all_rows:
        shared_fields = [k for k in all_rows[0].keys()
                         if k in ("dataset", "fold", "held_out_identity")]
        _write_csv(os.path.join(out_root, "all_fold_metrics.csv"), all_rows)
    _write_csv(os.path.join(out_root, "summary_by_dataset.csv"), [{
        "dataset": ds,
        "task_version": s["task_version"],
        "n_folds_expected": s["n_folds_expected"],
        "n_folds_completed": s["n_folds_completed"],
        "n_folds_missing": len(s["missing_folds"]),
        "completion_fraction": s["completion_fraction"],
        "T_fixed": 1024,
        "source_val_loss_mean": s["metrics"]["final_source_val_loss"]["mean"],
        "source_val_loss_std": s["metrics"]["final_source_val_loss"]["std"],
        "source_val_accuracy_mean":
            s["metrics"]["final_source_val_accuracy"]["mean"],
        "source_val_accuracy_std":
            s["metrics"]["final_source_val_accuracy"]["std"],
        "source_val_macro_f1_mean":
            s["metrics"]["final_source_val_macro_f1_present_classes"]["mean"],
        "source_val_macro_f1_std":
            s["metrics"]["final_source_val_macro_f1_present_classes"]["std"],
        "outer_test_loss_mean":
            s["metrics"]["outer_test_loss"]["mean"],
        "outer_test_loss_std": s["metrics"]["outer_test_loss"]["std"],
        "outer_test_accuracy_mean":
            s["metrics"]["outer_test_accuracy"]["mean"],
        "outer_test_accuracy_std":
            s["metrics"]["outer_test_accuracy"]["std"],
        "outer_test_macro_f1_mean":
            s["metrics"]["outer_test_macro_f1_present_classes"]["mean"],
        "outer_test_macro_f1_std":
            s["metrics"]["outer_test_macro_f1_present_classes"]["std"],
        "missing_folds": ",".join(str(x) for x in s["missing_folds"]),
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_T_selection": False,
    } for ds, s in dataset_summaries.items()])
    SD._write_json(os.path.join(out_root, "summary_by_dataset.json"), {
        "task_version": task_version,
        "T_fixed": 1024,
        "datasets": dataset_summaries,
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_T_selection": False,
    })
    _write_csv(os.path.join(out_root, "completion_matrix.csv"),
               completion_rows)
    total_expected = sum(r["n_folds_expected"] for r in completion_rows)
    total_completed = sum(r["n_folds_completed"] for r in completion_rows)
    SD._write_json(os.path.join(out_root, "completion_matrix.json"), {
        "task_version": task_version,
        "T_fixed": 1024,
        "rows": completion_rows,
        "total_folds_expected": int(total_expected),
        "total_folds_completed": int(total_completed),
        "total_folds_missing": int(total_expected - total_completed),
        "all_expected_folds_complete": bool(
            total_expected == total_completed),
    })
    return {
        "datasets": dataset_summaries,
        "completion_rows": completion_rows,
        "total_folds_expected": int(total_expected),
        "total_folds_completed": int(total_completed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=["ERM", "DANN"], default="ERM")
    ap.add_argument("--dann_hparams", default="{}",
                    help="JSON overrides of registered DomainBed DANN hparams")
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--folds", nargs="+", type=int, default=None,
                    help="fold ids to run; default all folds in split")
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--cache_root", default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--target_T", type=int, default=SPECS.DEFAULT_TARGET_T)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="ERM learning rate; DANN uses registered lr_g/lr_d "
                         "(override through --dann_hparams)")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--feature_dim", type=int, default=64)
    ap.add_argument("--hidden_dim", type=int, default=32)
    ap.add_argument("--temporal_stride", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--no_duration", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allowed_cuda_devices",
                    default=ALLOWED_CUDA_DEVICES_DEFAULT)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--aggregate_only", action="store_true")
    ap.add_argument("--no_aggregate", action="store_true",
                    help="skip per-dataset/final summary aggregation (for "
                         "sharded parallel runs; run --aggregate_only after "
                         "all fold shards finish)")
    args = ap.parse_args()
    project_root = os.path.abspath(args.project_root)
    out_root = os.path.abspath(
        args.out_dir or os.path.join(project_root, "experiments",
                                     "full_sequence_har",
                                     ("stage3_global_dann" if args.algorithm == "DANN"
                                      else "formal_baseline")))
    split_dir = os.path.abspath(
        args.split_dir or os.path.join(project_root, "experiments",
                                       "full_sequence_har", "splits"))
    cache_root = os.path.abspath(args.cache_root)
    os.makedirs(out_root, exist_ok=True)
    if int(args.target_T) != int(SPECS.DEFAULT_TARGET_T) and not \
            args.aggregate_only:
        raise ValueError(
            f"formal baseline protocol fixes T={SPECS.DEFAULT_TARGET_T}; "
            f"sensitivity T={args.target_T} must not be mixed into main "
            f"table")
    # expected fold sets from split specs (for completion matrix)
    expected_folds_by_dataset = OrderedDict()
    for ds in args.datasets:
        sp_path = os.path.join(split_dir, f"{ds}_split.json")
        if os.path.exists(sp_path):
            with open(sp_path, encoding="utf-8") as f:
                sp = json.load(f)
            expected_folds_by_dataset[ds] = [int(x["fold"])
                                             for x in sp.get("folds", [])]
    if args.aggregate_only:
        agg = aggregate_formal_baseline(
            out_root, args.datasets, expected_folds_by_dataset)
        print(json.dumps({"aggregate_only": True,
                          "total_folds_completed":
                              agg["total_folds_completed"],
                          "total_folds_expected":
                              agg["total_folds_expected"]},
                         ensure_ascii=False))
        return
    device = _parse_cuda_device_and_check(args)
    os.makedirs(os.path.join(out_root, "logs"), exist_ok=True)
    run_manifest = {
        "algorithm": args.algorithm,
        "alignment_protocol": (
            "source_subjects_only_whole_feature_DANN"
            if args.algorithm == "DANN" else "source_only_ERM"),
        "target_data_used_for_adaptation": False,
        "args": vars(args),
        "device_resolved": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": (torch.cuda.get_device_name(device)
                             if device.type == "cuda" else None),
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "T_fixed": int(args.target_T),
        "started_unix": time.time(),
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_T_selection": False,
    }
    SD._write_json(os.path.join(out_root, "run_manifest.json"), run_manifest)
    for ds in args.datasets:
        cache_dir = os.path.join(cache_root, f"T{int(args.target_T)}", ds)
        cache = SD.SequenceCache(cache_dir)
        split_file = os.path.join(split_dir, f"{ds}_split.json")
        spec = SS.load_bound_sequence_split(split_file, cache, verify=True)
        binding = SS.validate_split_against_cache(spec, cache)
        if spec["task_version"] != cache.task_version or \
                spec["task_card_sha256"] != cache.manifest.get(
                    "task_card_sha256"):
            raise ValueError(f"{ds}: split/cache task version or card hash "
                             f"mismatch after binding")
        folds = ([int(x) for x in args.folds] if args.folds is not None
                 else sorted(int(f["fold"]) for f in spec["folds"]))
        print(json.dumps({
            "start_dataset": ds, "folds": folds,
            "split_hash": spec["split_hash"],
            "task_version": spec["task_version"],
            "task_card_sha256": spec["task_card_sha256"],
            "strict_split_cache_binding_validated": True,
            "device": str(device),
        }, ensure_ascii=False), flush=True)
        for fid in folds:
            res = train_one_fold(
                ds, int(fid), cache, spec, binding, split_file,
                out_root, args, device)
            print(json.dumps({
                "done_dataset": ds, "fold": int(fid),
                "best_epoch": res["best_checkpoint"]["epoch"],
                "val_loss": res["source_val_loss_at_best_checkpoint"],
                "val_accuracy":
                    res["source_val_metrics_at_best_checkpoint"]["accuracy"],
                "val_macro_f1":
                    res["source_val_metrics_at_best_checkpoint"][
                        "macro_f1_present_classes"],
                "outer_test_accuracy":
                    res["outer_test_metrics_at_best_checkpoint"]["accuracy"],
                "outer_test_macro_f1":
                    res["outer_test_metrics_at_best_checkpoint"][
                        "macro_f1_present_classes"],
                "fold_time_sec": res["timing"]["fold_total_sec"],
                "outer_test_used_for_model_selection": False,
            }, ensure_ascii=False), flush=True)
        if not args.no_aggregate:
            aggregate_formal_baseline(
                out_root, [ds], expected_folds_by_dataset)
    if not args.no_aggregate:
        agg = aggregate_formal_baseline(
            out_root, args.datasets, expected_folds_by_dataset)
        print(json.dumps({
            "finished_unix": time.time(),
            "total_folds_expected": agg["total_folds_expected"],
            "total_folds_completed": agg["total_folds_completed"],
            "out_dir": out_root,
        }, ensure_ascii=False), flush=True)
    else:
        print(json.dumps({
            "finished_unix": time.time(),
            "no_aggregate": True,
            "out_dir": out_root,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
