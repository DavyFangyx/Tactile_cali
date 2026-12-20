#!/usr/bin/env python3
"""Minimal complete-sequence baseline smoke training (source domain only).

This is a separate full-sequence entry, not the legacy 0.5 s window
classifier.  It trains on source-domain train/val splits from the new
instance-level split spec for a small/representative subset with a small
number of steps, reporting sequence-level metrics and explicit smoke flags.
The outer test fold is never evaluated and is never used to choose T.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import time

import numpy as np
import torch

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS


def _eval_model(model, X, y, duration, device, batch_size=16):
    model.eval()
    losses = []
    preds = []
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
            preds.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())
    n = max(1, len(y))
    return float(sum(losses) / n), np.asarray(preds, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache_root", default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--Ts", nargs="+", type=int,
                    default=list(SPECS.SENSITIVITY_TS))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_train_instances", type=int, default=32)
    ap.add_argument("--max_val_instances", type=int, default=16)
    ap.add_argument("--feature_dim", type=int, default=64)
    ap.add_argument("--hidden_dim", type=int, default=32)
    ap.add_argument("--temporal_stride", type=int, default=8)
    ap.add_argument("--no_duration", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    args = ap.parse_args()
    project_root = os.path.abspath(args.project_root)
    out_root = os.path.abspath(
        args.out_dir or os.path.join(project_root, "experiments",
                                     "full_sequence_har", "baseline_smoke"))
    split_file = args.split_file or os.path.join(
        project_root, "experiments", "full_sequence_har", "splits",
        f"{args.dataset}_split.json")
    device = torch.device(args.device)
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {args.device} unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    all_runs = []
    for T in args.Ts:
        cache_dir = os.path.join(args.cache_root, f"T{T}", args.dataset)
        cache = SD.SequenceCache(cache_dir)
        # Strict row-level binding: never use split indices until the spec is
        # verified against the actual cache manifest and meta rows.
        spec = SS.load_bound_sequence_split(split_file, cache, verify=True)
        binding = SS.validate_split_against_cache(spec, cache)
        if spec["task_version"] != cache.task_version:
            raise ValueError(
                f"split task_version {spec['task_version']} != cache "
                f"task_version {cache.task_version}")
        fold = next((f for f in spec["folds"]
                     if int(f["fold"]) == int(args.fold)), None)
        if fold is None:
            raise ValueError(f"fold {args.fold} not in split spec")
        train_pool = [int(i) for i in fold["train_indices"]]
        val_pool = [int(i) for i in fold["val_indices"]]
        labels_all = np.asarray(cache.meta["y"], dtype=np.int64)
        train_sel = BL.select_balanced_subset(
            train_pool, labels_all, args.max_train_instances, args.seed)
        val_sel = BL.select_balanced_subset(
            val_pool, labels_all, args.max_val_instances, args.seed)
        if not train_sel or not val_sel:
            raise ValueError(
                f"empty selected train/val for {args.dataset} fold "
                f"{args.fold}: train={len(train_sel)} val={len(val_sel)}")
        t_load = time.time()
        Xtr = np.asarray(cache.X[train_sel], dtype=np.float32)
        ytr = labels_all[np.asarray(train_sel, dtype=np.int64)]
        dtr = np.asarray(cache.meta["duration_support_sec"][
            np.asarray(train_sel, dtype=np.int64)], dtype=np.float32)
        Xva = np.asarray(cache.X[val_sel], dtype=np.float32)
        yva = labels_all[np.asarray(val_sel, dtype=np.int64)]
        dva = np.asarray(cache.meta["duration_support_sec"][
            np.asarray(val_sel, dtype=np.int64)], dtype=np.float32)
        load_sec = time.time() - t_load
        model = BL.FullSequenceClassifier(
            cache.input_shape, cache.num_classes,
            feature_dim=args.feature_dim, hidden_dim=args.hidden_dim,
            temporal_stride=args.temporal_stride,
            duration_dim=16, use_duration=not args.no_duration,
            dropout=args.dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        rng = np.random.RandomState(args.seed + int(T) + int(args.fold))
        class_names = [str(c) for c in cache.classes]
        # initial metrics
        val_loss0, val_pred0 = _eval_model(
            model, Xva, yva, dva, device)
        val_metrics0 = BL.classification_metrics(yva, val_pred0, class_names)
        train_loss0, train_pred0 = _eval_model(
            model, Xtr, ytr, dtr, device)
        train_metrics0 = BL.classification_metrics(ytr, train_pred0,
                                                   class_names)
        curve = [{
            "T": int(T), "step": 0, "train_loss": train_loss0,
            "val_loss": val_loss0, "val_accuracy": val_metrics0["accuracy"],
            "step_time_sec": 0.0, "grad_norm": None,
        }]
        param_before = np.concatenate([
            p.detach().cpu().numpy().ravel() for p in model.parameters()])
        step_times = []
        for step in range(1, int(args.steps) + 1):
            model.train()
            bs = min(int(args.batch_size), len(train_sel))
            bidx = rng.choice(len(train_sel), size=bs, replace=False)
            xb = torch.from_numpy(np.asarray(Xtr[bidx], dtype=np.float32)).to(
                device)
            yb = torch.as_tensor(ytr[bidx], dtype=torch.long, device=device)
            db = torch.as_tensor(dtr[bidx], dtype=torch.float32,
                                 device=device)
            t0 = time.time()
            logits = model(xb, db)
            loss = BL.weighted_cross_entropy(
                logits, yb, torch.ones(bs, dtype=torch.float32,
                                       device=device))
            optimizer.zero_grad()
            loss.backward()
            grad_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_sq += float(p.grad.detach().pow(2).sum().item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            dt = time.time() - t0
            step_times.append(dt)
            curve.append({
                "T": int(T), "step": int(step),
                "train_loss": float(loss.item()),
                "val_loss": None, "val_accuracy": None,
                "step_time_sec": float(dt),
                "grad_norm": float(grad_sq ** 0.5),
            })
        train_loss1, train_pred1 = _eval_model(
            model, Xtr, ytr, dtr, device)
        val_loss1, val_pred1 = _eval_model(
            model, Xva, yva, dva, device)
        train_metrics1 = BL.classification_metrics(ytr, train_pred1,
                                                   class_names)
        val_metrics1 = BL.classification_metrics(yva, val_pred1,
                                                 class_names)
        curve.append({
            "T": int(T), "step": int(args.steps) + 1,
            "train_loss": train_loss1, "val_loss": val_loss1,
            "val_accuracy": val_metrics1["accuracy"],
            "step_time_sec": 0.0, "grad_norm": None,
        })
        param_after = np.concatenate([
            p.detach().cpu().numpy().ravel() for p in model.parameters()])
        param_delta = float(np.sqrt(np.mean(
            (param_after - param_before) ** 2)))
        # coverage of full source pools and selected subsets
        def _cov(indices):
            c = {name: 0 for name in class_names}
            for i in indices:
                cn = class_names[int(labels_all[i])] if \
                    int(labels_all[i]) < len(class_names) else str(
                        labels_all[i])
                c[cn] = c.get(cn, 0) + 1
            return {"n_instances": len(indices),
                    "per_class_counts": c,
                    "present_classes": [k for k, v in c.items() if v > 0],
                    "missing_classes": [k for k, v in c.items() if v == 0]}
        T_dir = os.path.join(out_root, args.dataset, f"T{T}")
        os.makedirs(T_dir, exist_ok=True)
        with open(os.path.join(T_dir, "train_curve.csv"), "w",
                  encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
            w.writeheader()
            for r in curve:
                w.writerow(r)
        with open(os.path.join(T_dir, "val_predictions.csv"), "w",
                  encoding="utf-8", newline="") as f:
            fields = ["global_index", "instance_id", "subject", "class_name",
                      "true_label", "pred_label", "pred_class_name",
                      "duration_support_sec"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for j, gi in enumerate(val_sel):
                m = cache.metadata(gi)
                w.writerow({
                    "global_index": int(gi),
                    "instance_id": m.get("instance_id"),
                    "subject": m.get("subject"),
                    "class_name": m.get("class_name"),
                    "true_label": int(yva[j]),
                    "pred_label": int(val_pred1[j]),
                    "pred_class_name": class_names[int(val_pred1[j])]
                    if int(val_pred1[j]) < len(class_names) else "",
                    "duration_support_sec": float(dva[j]),
                })
        run = {
            "dataset": args.dataset,
            "task_id": cache.manifest.get("task_id"),
            "task_version": cache.task_version,
            "task_card_sha256": cache.manifest.get("task_card_sha256"),
            "task_card_status": cache.manifest.get("task_card_status"),
            "task_card_boundary_verified":
                cache.manifest.get("task_card_boundary_verified"),
            "cache_dir": cache_dir,
            "cache_manifest_sha256": cache.manifest.get("manifest_sha256"),
            "split_file": split_file,
            "split_hash": spec.get("split_hash"),
            "strict_split_cache_binding_validated": True,
            "split_cache_binding": {
                "dataset": binding["dataset"],
                "task_id": binding["task_id"],
                "task_version": binding["task_version"],
                "task_card_sha256": binding["task_card_sha256"],
                "split_hash": binding["split_hash"],
                "cache_manifest_sha256":
                    binding["cache_manifest_sha256"],
                "n_instances": binding["n_instances"],
                "row_level_binding_verified":
                    binding["row_level_binding_verified"],
                "held_out_identity_verified":
                    binding["held_out_identity_verified"],
                "instance_id_order_verified":
                    binding["instance_id_order_verified"],
            },
            "fold": int(args.fold),
            "fold_hash": fold.get("fold_hash"),
            "held_out_identity": fold.get("held_out_identity"),
            "outer_test_used_for_T_selection": False,
            "outer_test_evaluated": False,
            "source_domain_only": True,
            "smoke": True,
            "full_training": False,
            "full_source_train_instances": len(train_pool),
            "full_source_val_instances": len(val_pool),
            "selected_train_instances": len(train_sel),
            "selected_val_instances": len(val_sel),
            "source_train_class_coverage": _cov(train_pool),
            "source_val_class_coverage": _cov(val_pool),
            "selected_train_class_coverage": _cov(train_sel),
            "selected_val_class_coverage": _cov(val_sel),
            "target_T": int(T),
            "input_shape": list(cache.input_shape),
            "resample_method": cache.method,
            "duration_input": {
                "use_duration": not args.no_duration,
                "duration_visible_to_complete_field_baseline":
                    not args.no_duration,
                "train_duration_sec_range": [float(dtr.min()),
                                             float(dtr.max())],
                "val_duration_sec_range": [float(dva.min()),
                                           float(dva.max())],
            },
            "model_config": model.config(),
            "n_parameters": BL.count_parameters(model),
            "instance_weight_policy":
                "one complete instance = one row; equal per-instance weight "
                "in CE (no window replication)",
            "train_curve": curve,
            "step_time_sec": {
                "n": len(step_times),
                "mean": float(np.mean(step_times)) if step_times else None,
                "total": float(np.sum(step_times)) if step_times else None,
            },
            "initial": {
                "train_loss": train_loss0, "train_metrics": train_metrics0,
                "val_loss": val_loss0, "val_metrics": val_metrics0,
            },
            "final": {
                "train_loss": train_loss1, "train_metrics": train_metrics1,
                "val_loss": val_loss1, "val_metrics": val_metrics1,
            },
            "parameters_changed_rmse": param_delta,
            "finite_losses": bool(
                all(np.isfinite(r["train_loss"]) and
                    (r["val_loss"] is None or np.isfinite(r["val_loss"]))
                    for r in curve)),
            "load_time_sec": float(load_sec),
            "device": str(device),
            "torch_version": torch.__version__,
            "max_rss_kb": int(resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss),
        }
        SD._write_json(os.path.join(T_dir, "results.json"), run)
        SD._write_json(os.path.join(T_dir, "run_meta.json"), {
            "args": vars(args), "T": int(T),
            "cache_manifest_sha256": cache.manifest.get("manifest_sha256"),
            "split_hash": spec.get("split_hash"),
        })
        all_runs.append(run)
        print(json.dumps({
            "dataset": args.dataset, "T": int(T),
            "selected_train": len(train_sel), "selected_val": len(val_sel),
            "initial_val_loss": val_loss0, "final_val_loss": val_loss1,
            "initial_val_acc": val_metrics0["accuracy"],
            "final_val_acc": val_metrics1["accuracy"],
            "final_val_macro_f1": val_metrics1[
                "macro_f1_present_classes"],
            "parameters_changed_rmse": param_delta,
            "finite_losses": run["finite_losses"],
            "device": str(device),
        }, ensure_ascii=False), flush=True)
    # summary CSV/JSON across Ts for this script invocation
    rows = []
    for r in all_runs:
        rows.append({
            "dataset": r["dataset"], "target_T": r["target_T"],
            "fold": r["fold"], "split_hash": r["split_hash"],
            "smoke": True, "full_training": False,
            "selected_train": r["selected_train_instances"],
            "selected_val": r["selected_val_instances"],
            "source_train_instances": r["full_source_train_instances"],
            "source_val_instances": r["full_source_val_instances"],
            "initial_val_loss": r["initial"]["val_loss"],
            "final_val_loss": r["final"]["val_loss"],
            "initial_val_accuracy": r["initial"]["val_metrics"]["accuracy"],
            "final_val_accuracy": r["final"]["val_metrics"]["accuracy"],
            "final_val_macro_f1":
                r["final"]["val_metrics"]["macro_f1_present_classes"],
            "val_missing_classes": ",".join(
                r["final"]["val_metrics"]["class_coverage"][
                    "missing_reference_classes"]),
            "parameters_changed_rmse": r["parameters_changed_rmse"],
            "finite_losses": r["finite_losses"],
            "step_time_mean_sec": r["step_time_sec"]["mean"],
            "n_parameters": r["n_parameters"],
            "device": r["device"],
            "outer_test_used_for_T_selection": False,
            "task_version": r["task_version"],
            "task_card_boundary_verified": r["task_card_boundary_verified"],
        })
    if rows:
        sum_path = os.path.join(out_root, args.dataset, "summary.csv")
        os.makedirs(os.path.dirname(sum_path), exist_ok=True)
        with open(sum_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for row in rows:
                w.writerow(row)
        SD._write_json(os.path.join(out_root, args.dataset,
                                    "summary.json"), {
            "dataset": args.dataset,
            "note": "source-domain smoke baseline; small subset and few "
                    "steps; not a full benchmark result; outer test not used",
            "runs": rows,
        })


if __name__ == "__main__":
    main()
