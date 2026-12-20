#!/usr/bin/env python3
"""EMG Stage-1 frozen-encoder analysis (tactile-compatible protocol/schema).

Reuses ``component_analysis`` probe/recovery/CKA helpers and the tactile
analysis output layout:
  readout.csv, conditional_readouts.csv, combination_increments.csv,
  recovery.csv, cka_matrix.csv, summary.json, config.json
plus:
  operator_recovery.csv (exact float64 operator identities with common valid
  support), and extended classification metrics (balanced accuracy, macro F1,
  cross-entropy, chance baselines) alongside the tactile core columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from domainbed import component_analysis as CA
from domainbed import emg_components as EC
from domainbed.lib import splits


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_conv)


def _json_conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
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


def _cap_indices(idx, cap):
    idx = np.asarray(idx, dtype=np.int64)
    if cap is None or len(idx) <= cap:
        return idx
    sel = np.unique(np.linspace(0, len(idx) - 1, cap).round().astype(int))
    return idx[sel]


def _validate_encoder_dir_for_fold(encoder_dir, fold_id, fold, cache,
                                   split_spec):
    """EMG version of tactile formal per-fold encoder validation."""
    ip = os.path.join(encoder_dir, "index.json")
    if not os.path.exists(ip):
        raise FileNotFoundError(
            f"Missing encoder index.json in {encoder_dir}; run "
            f"emg_pretrain_component_encoder.py --fold {fold_id} first.")
    with open(ip, encoding="utf-8") as f:
        idx = json.load(f)
    if idx.get("formal_loso") is not True or idx.get("training_mode") != \
            "loso_fold":
        raise ValueError(
            f"Encoder {encoder_dir} is not a verified formal per-fold "
            f"encoder (training_mode={idx.get('training_mode')!r}, "
            f"formal_loso={idx.get('formal_loso')!r})")
    if int(idx.get("fold")) != int(fold_id):
        raise ValueError(f"Encoder fold {idx.get('fold')} != requested {fold_id}")
    if idx.get("dataset") != cache.dataset:
        raise ValueError("Encoder dataset mismatch")
    if str(idx.get("split_hash")) != str(split_spec["hash"]):
        raise ValueError(
            f"Encoder split_hash {idx.get('split_hash')} != analysis "
            f"split_hash {split_spec['hash']}")
    if int(idx.get("test_env")) != int(fold["test_env"]):
        raise ValueError("Encoder test_env ordinal mismatch")
    expected_name = fold.get("test_env_name") or split_spec["envs"][
        int(fold["test_env"])]["env_name"]
    got_name = idx.get("test_env_name") or idx.get("excluded_test_env_name")
    if str(got_name) != str(expected_name):
        raise ValueError(
            f"Encoder held-out identity {got_name!r} != {expected_name!r}")
    return encoder_dir, {
        "training_mode": idx.get("training_mode"),
        "formal_loso": True, "fold": int(idx.get("fold")),
        "test_env": int(idx.get("test_env")),
        "held_out_env_name": got_name,
        "dataset": idx.get("dataset"),
        "split_hash": idx.get("split_hash"),
        "leaks_test_env": bool(idx.get("leaks_test_env")),
        "diagnostic_override": False,
    }


def _resolve_encoder_dir(root_or_dir, fold_id, fold, cache, split_spec):
    root = os.path.abspath(root_or_dir)
    if "{fold}" in root:
        cand = root.format(fold=int(fold_id))
    elif os.path.exists(os.path.join(root, "index.json")):
        cand = root
    else:
        cand = os.path.join(root, f"fold{int(fold_id)}")
    return _validate_encoder_dir_for_fold(cand, fold_id, fold, cache,
                                         split_spec)


def _subject_scope(split_spec, meta):
    subs = split_spec.get("subjects")
    if subs is None:
        subs = sorted(set(np.asarray(meta["subject"]).tolist()))
    subs = [int(s) for s in subs]
    return subs


def _build_targets(cache, split_spec, physical_targets):
    meta = cache.meta
    y = np.asarray(meta["label_id"], dtype=np.int64)
    subj = np.asarray(meta["subject"], dtype=np.int64)
    scope_subjects = _subject_scope(split_spec, meta)
    subj_to_id = {int(s): i for i, s in enumerate(scope_subjects)}
    s_ids = np.array([subj_to_id.get(int(s), -1) for s in subj],
                     dtype=np.int64)
    targets = {
        "action": {
            "name": "action", "kind": "classification", "values": y,
            "n_classes": 4, "metric": "acc",
            "class_names": ["still", "back", "forward", "halfsquat"],
        },
        "subject": {
            "name": "subject", "kind": "classification", "values": s_ids,
            "n_classes": len(scope_subjects), "metric": "balanced_acc",
            "class_names": [f"S{s}" for s in scope_subjects],
        },
    }
    for key in (physical_targets or []):
        if key not in cache.refs:
            print(f"  [skip missing physical target ref: {key}]")
            continue
        arr = np.asarray(cache.refs[key], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        targets[f"physical:{key}"] = {
            "name": f"physical:{key}", "kind": "regression",
            "values": arr, "metric": "mae",
        }
    return targets, scope_subjects


def _classification_metrics_from_probe(probe, X, y, n_classes):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return {"loss": float("nan"), "acc": float("nan"),
                "balanced_acc": float("nan"), "macro_f1": float("nan"),
                "n": 0, "classes_present": [], "per_class_recall": {}}
    Xs = ((X - probe["mean"]) / probe["std"]).astype(np.float32)
    model = probe["model"]
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(torch.from_numpy(Xs).to(device))
        loss = float(F.cross_entropy(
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
    bal = float(np.mean(recalls)) if recalls else float("nan")
    macro_f1 = float(np.mean(f1s)) if f1s else float("nan")
    return {"loss": loss, "acc": acc, "balanced_acc": bal,
            "macro_f1": macro_f1, "n": int(len(y)),
            "classes_present": present,
            "per_class_recall": {str(c): recalls[i]
                                 for i, c in enumerate(present)}}


def _baseline_metrics_constant(ytr, yte, n_classes):
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    probs = (counts + 1e-6) / (counts.sum() + 1e-6 * n_classes)
    pred_c = int(probs.argmax())
    if len(yte) == 0:
        return {"loss": float("nan"), "acc": float("nan"),
                "balanced_acc": float("nan"), "macro_f1": float("nan")}
    loss = float(-np.mean(np.log(probs[yte])))
    acc = float((yte == pred_c).mean())
    present = sorted(set(int(v) for v in yte.tolist()))
    recalls, f1s = [], []
    for c in present:
        rec = 1.0 if c == pred_c else 0.0
        prec = 1.0 if c == pred_c else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)
    return {"loss": loss, "acc": acc,
            "balanced_acc": float(np.mean(recalls)) if recalls else float("nan"),
            "macro_f1": float(np.mean(f1s)) if f1s else float("nan")}


def _fit_eval_target(Xtr, Xte, ytr, yte, target, family, args):
    if target["kind"] == "classification":
        probe = CA.fit_classifier_probe(
            Xtr, ytr, target["n_classes"], family=family,
            steps=args.probe_steps, lr=args.probe_lr, seed=args.seed,
            device=args.device, hidden=args.hidden)
        res = _classification_metrics_from_probe(
            probe, Xte, yte, target["n_classes"])
        base = _baseline_metrics_constant(ytr, yte, target["n_classes"])
        chance = {
            "chance_acc": 1.0 / float(target["n_classes"]),
            "chance_balanced_acc": 1.0 / float(target["n_classes"]),
            "chance_macro_f1": 1.0 / float(target["n_classes"]),
            "chance_loss": float(math.log(target["n_classes"])),
        }
        return res, base, chance
    probe = CA.fit_regression_probe(
        Xtr, ytr, family=family, steps=args.probe_steps, lr=args.probe_lr,
        seed=args.seed, device=args.device, hidden=args.hidden)
    res = CA.eval_regression_probe(probe, Xte, yte)
    base = CA.empty_regression_baseline(ytr, yte)
    chance = {"chance_acc": float("nan"),
              "chance_balanced_acc": float("nan"),
              "chance_macro_f1": float("nan"),
              "chance_loss": float("nan")}
    return res, base, chance


def _recovery_plan(args, encode_ids, cache):
    if args.recovery_plan_json:
        with open(args.recovery_plan_json, encoding="utf-8") as f:
            plan = json.load(f)
        return plan
    targets = list(args.recovery_targets) if args.recovery_targets else \
        list(encode_ids)
    plan = {"targets": {}, "include_self": True,
            "include_combo_all_others": bool(args.recovery_combo_all_others)}
    combos = []
    for sdef in (args.recovery_combo_sources or []):
        parts = [p for p in sdef.split("+") if p]
        if len(parts) >= 2 and all(p in encode_ids for p in parts):
            combos.append(parts)
    for tj in targets:
        if tj not in cache.component_ids:
            continue
        others = [c for c in encode_ids if c != tj]
        plan["targets"][tj] = {"others": others, "combos": combos}
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", required=True)
    ap.add_argument("--encoder_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+",
                    default=["readout", "conditional", "combination",
                             "recovery", "cka", "operator_recovery"])
    ap.add_argument("--probe_families", nargs="+", default=["linear", "mlp"],
                    choices=["linear", "mlp"])
    ap.add_argument("--probe_steps", type=int, default=100)
    ap.add_argument("--probe_lr", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--physical_targets", nargs="+",
                    default=["window_mean_total_power_A_tot"])
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--combination_components", nargs="+", default=None)
    ap.add_argument("--combination_targets", nargs="+",
                    default=["action", "subject"])
    ap.add_argument("--recovery_plan_json", default=None)
    ap.add_argument("--recovery_targets", nargs="+", default=None)
    ap.add_argument("--recovery_families", nargs="+", default=["linear"],
                    choices=["linear", "mlp"])
    ap.add_argument("--recovery_steps", type=int, default=100)
    ap.add_argument("--recovery_combo_sources", nargs="+", default=None)
    ap.add_argument("--recovery_combo_all_others", action="store_true")
    ap.add_argument("--operator_metrics_path", default=None)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--max_cka_samples", type=int, default=256)
    ap.add_argument("--max_relation_samples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cache = EC.EMGComponentCache(args.components_dir)
    dataset = cache.dataset
    os.makedirs(args.out_dir, exist_ok=True)
    split_spec = splits.load_split_spec(args.split_file)
    split_path = os.path.abspath(args.split_file)
    splits.validate_no_group_leakage(split_spec, cache.meta)
    # strong EMG validation using meta arrays
    ec_meta = {k: cache.meta[k] for k in (
        "trial_id", "subject", "condition", "start_sample", "end_sample",
        "label_id", "label_name", "tactile_label_id", "intra_split")}
    split_report = EC.validate_emg_split_spec(split_spec, ec_meta)
    out_split = os.path.join(args.out_dir, "split_spec.json")
    if os.path.abspath(out_split) != split_path:
        splits.save_split_spec(out_split, split_spec)

    ids = list(args.components) if args.components else list(
        cache.manifest.get("core_components", cache.component_ids))
    available = set(cache.component_ids)
    for cid in ids:
        if cid not in available:
            raise KeyError(f"Component {cid} not in cache")
    encode_ids = list(ids)
    recovery_targets = []
    if "recovery" in args.tasks:
        full_plan = _recovery_plan(args, encode_ids, cache)
        recovery_targets = [t for t in full_plan["targets"]
                            if t in available]
        for t in recovery_targets:
            if t not in encode_ids:
                encode_ids.append(t)
    else:
        full_plan = {"targets": {}}

    folds_all = split_spec["folds"]
    if args.folds == ["all"]:
        fold_ids = [f["fold"] for f in folds_all]
    else:
        fold_ids = [int(x) for x in args.folds]
    targets, scope_subjects = _build_targets(
        cache, split_spec, args.physical_targets)
    y_all = targets["action"]["values"]
    s_all = targets["subject"]["values"]

    # operator window metrics (optional)
    om_path = args.operator_metrics_path
    op_metrics = None
    if "operator_recovery" in args.tasks:
        if not om_path:
            om_path = (cache.manifest.get("operator_checks") or {}).get(
                "window_metrics_file")
        if om_path and os.path.exists(om_path):
            z = np.load(om_path)
            op_metrics = {k: z[k] for k in z.files}
        else:
            print("  [operator recovery skipped: window metrics file missing]")

    readout_rows, cond_rows, combo_rows, rec_rows, cka_rows = [], [], [], [], []
    op_rows = []
    encoded_info = {}
    relation_data = {}
    encoder_dirs, encoder_modes = {}, {}
    combo_ids = list(args.combination_components) if \
        args.combination_components else list(ids)

    for fold_id in fold_ids:
        fold = splits.get_fold(split_spec, fold_id)
        train_idx = _cap_indices(fold["train"], args.max_train)
        val_idx = _cap_indices(fold["val"], args.max_val)
        test_idx = _cap_indices(fold["test"], args.max_test)
        if len(train_idx) == 0 or (len(val_idx) == 0 and len(test_idx) == 0):
            print(f"  [skip fold {fold_id}: empty split]")
            continue
        encoder_dir, enc_meta = _resolve_encoder_dir(
            args.encoder_dir, fold_id, fold, cache, split_spec)
        encoder_dirs[str(fold_id)] = os.path.abspath(encoder_dir)
        encoder_modes[str(fold_id)] = enc_meta
        print(f"Fold {fold_id}: train={len(train_idx)} val={len(val_idx)} "
              f"test={len(test_idx)} encoder={encoder_dir} "
              f"mode={enc_meta['training_mode']}", flush=True)
        ztr, info = CA.encode_components(
            cache, encode_ids, train_idx, encoder_dir,
            args.latent_dim, args.device)
        zva = CA.encode_components(
            cache, encode_ids, val_idx, encoder_dir,
            args.latent_dim, args.device)[0] if len(val_idx) else {}
        zte = CA.encode_components(
            cache, encode_ids, test_idx, encoder_dir,
            args.latent_dim, args.device)[0] if len(test_idx) else {}
        encoded_info[str(fold_id)] = info
        scopes = []
        if len(val_idx):
            scopes.append(("source_val", val_idx, zva))
        if len(test_idx):
            scopes.append(("cross_test", test_idx, zte))

        # operator exact recovery per scope
        if "operator_recovery" in args.tasks and op_metrics is not None:
            op_scopes = [("train", train_idx)] + [
                (sn, ix) for sn, ix, _z in scopes]
            for scope_name, idx_s in op_scopes:
                for row in EC.aggregate_operator_metrics(op_metrics, idx_s):
                    row = dict(row)
                    row.update({"dataset": dataset, "fold": fold_id,
                                "eval_scope": scope_name,
                                "probe_family": "exact_operator_float64",
                                "role": "analytic_reference",
                                "source": "+".join(row.get("sources", [])),
                                "status": "applied" if row["n_fail"] == 0
                                else "applied_with_excluded_or_mismatch"})
                    op_rows.append(row)

        # ---------------- readout ----------------
        if "readout" in args.tasks:
            for tname, target in targets.items():
                vals = target["values"]
                ytr = vals[train_idx]
                for scope_name, idx_s, zs in scopes:
                    yte = vals[idx_s]
                    for family in args.probe_families:
                        for cid in ids:
                            res, base, chance = _fit_eval_target(
                                ztr[cid], zs[cid], ytr, yte, target,
                                family, args)
                            row = {
                                "dataset": dataset, "fold": fold_id,
                                "run_tag": os.path.basename(
                                    os.path.normpath(args.out_dir)),
                                "eval_scope": scope_name, "target": tname,
                                "target_kind": target["kind"],
                                "component": cid,
                                "probe_family": family,
                                "n_train": int(len(train_idx)),
                                "n_eval": int(len(idx_s)),
                                "dim_z": int(ztr[cid].shape[1]),
                                "loss": res["loss"],
                                "metric_name": target["metric"],
                                "metric": res.get(target["metric"]),
                                "baseline_loss": base["loss"],
                                "baseline_metric": base.get(target["metric"]),
                                "U_Q": (base["loss"] - res["loss"])
                                if np.isfinite(base["loss"]) and
                                np.isfinite(res["loss"]) else float("nan"),
                                "standardization": "train_mean_std_fixed",
                                "n_classes": target.get("n_classes"),
                                "n_eval_classes_present": (
                                    len(res.get("classes_present", []))
                                    if target["kind"] == "classification"
                                    else None),
                                "acc": res.get("acc"),
                                "balanced_acc": res.get("balanced_acc"),
                                "macro_f1": res.get("macro_f1"),
                                "baseline_acc": base.get("acc"),
                                "baseline_balanced_acc": base.get(
                                    "balanced_acc"),
                                "baseline_macro_f1": base.get("macro_f1"),
                                **chance,
                            }
                            readout_rows.append(row)

        # ---------------- conditional readouts ----------------
        if "conditional" in args.tasks:
            ytr_y = y_all[train_idx]
            str_y = s_all[train_idx]
            tr_y_set = set(ytr_y.tolist())
            tr_s_set = set(str_y.tolist())
            oh_n_y = targets["action"]["n_classes"]
            oh_n_s = targets["subject"]["n_classes"]
            OHY_tr = np.eye(oh_n_y, dtype=np.float32)[ytr_y]
            OHS_tr = np.eye(oh_n_s, dtype=np.float32)[str_y]
            for scope_name, idx_s, zs in scopes:
                yte_y = y_all[idx_s]
                ste_y = s_all[idx_s]
                OHY_te = np.eye(oh_n_y, dtype=np.float32)[yte_y]
                OHS_te = np.eye(oh_n_s, dtype=np.float32)[ste_y]
                keep = np.array(
                    [(int(yy) in tr_y_set and int(ss) in tr_s_set)
                     for yy, ss in zip(yte_y.tolist(), ste_y.tolist())],
                    dtype=bool)
                n_keep = int(keep.sum())
                if n_keep == 0:
                    continue
                for family in args.probe_families:
                    for cid in ids:
                        ztr_c = ztr[cid]
                        zte_c = zs[cid][keep]
                        # S | Y
                        p_base_s = CA.fit_classifier_probe(
                            OHY_tr, str_y, oh_n_s, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device,
                            hidden=args.hidden)
                        p_full_s = CA.fit_classifier_probe(
                            np.concatenate([OHY_tr, ztr_c], axis=1),
                            str_y, oh_n_s, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device,
                            hidden=args.hidden)
                        rb_s = _classification_metrics_from_probe(
                            p_base_s, OHY_te[keep], ste_y[keep], oh_n_s)
                        rf_s = _classification_metrics_from_probe(
                            p_full_s, np.concatenate(
                                [OHY_te[keep], zte_c], axis=1),
                            ste_y[keep], oh_n_s)
                        cond_rows.append({
                            "dataset": dataset, "fold": fold_id,
                            "eval_scope": scope_name,
                            "condition": "S|Y", "component": cid,
                            "probe_family": family,
                            "n_train": int(len(train_idx)),
                            "n_eval": n_keep,
                            "n_filtered_out": int(len(idx_s) - n_keep),
                            "base_loss": rb_s["loss"],
                            "full_loss": rf_s["loss"],
                            "increment": rb_s["loss"] - rf_s["loss"],
                            "base_acc": rb_s["acc"], "full_acc": rf_s["acc"],
                            "base_balanced_acc": rb_s["balanced_acc"],
                            "full_balanced_acc": rf_s["balanced_acc"],
                            "standardization": "train_mean_std_fixed",
                        })
                        # Y | S
                        p_base_y = CA.fit_classifier_probe(
                            OHS_tr, ytr_y, oh_n_y, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device,
                            hidden=args.hidden)
                        p_full_y = CA.fit_classifier_probe(
                            np.concatenate([OHS_tr, ztr_c], axis=1),
                            ytr_y, oh_n_y, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device,
                            hidden=args.hidden)
                        rb_y = _classification_metrics_from_probe(
                            p_base_y, OHS_te[keep], yte_y[keep], oh_n_y)
                        rf_y = _classification_metrics_from_probe(
                            p_full_y, np.concatenate(
                                [OHS_te[keep], zte_c], axis=1),
                            yte_y[keep], oh_n_y)
                        cond_rows.append({
                            "dataset": dataset, "fold": fold_id,
                            "eval_scope": scope_name,
                            "condition": "Y|S", "component": cid,
                            "probe_family": family,
                            "n_train": int(len(train_idx)),
                            "n_eval": n_keep,
                            "n_filtered_out": int(len(idx_s) - n_keep),
                            "base_loss": rb_y["loss"],
                            "full_loss": rf_y["loss"],
                            "increment": rb_y["loss"] - rf_y["loss"],
                            "base_acc": rb_y["acc"], "full_acc": rf_y["acc"],
                            "base_balanced_acc": rb_y["balanced_acc"],
                            "full_balanced_acc": rf_y["balanced_acc"],
                            "standardization": "train_mean_std_fixed",
                        })

        # ---------------- combination increments ----------------
        if "combination" in args.tasks and len(combo_ids) >= 2:
            scope_name, idx_s, zs = scopes[-1]
            for tname in args.combination_targets:
                if tname not in targets:
                    continue
                target = targets[tname]
                vals = target["values"]
                ytr = vals[train_idx]
                yte = vals[idx_s]
                for family in args.probe_families:
                    single_res = {}
                    for cid in combo_ids:
                        res, _, _ = _fit_eval_target(
                            ztr[cid], zs[cid], ytr, yte, target, family, args)
                        single_res[cid] = res
                    for i in range(len(combo_ids)):
                        for j in range(i + 1, len(combo_ids)):
                            ci, cj = combo_ids[i], combo_ids[j]
                            Xtr_ij = np.concatenate([ztr[ci], ztr[cj]],
                                                    axis=1)
                            Xte_ij = np.concatenate([zs[ci], zs[cj]], axis=1)
                            res_ij, _, _ = _fit_eval_target(
                                Xtr_ij, Xte_ij, ytr, yte, target, family,
                                args)
                            for base_c, add_c in ((ci, cj), (cj, ci)):
                                r_base = single_res[base_c]
                                combo_rows.append({
                                    "dataset": dataset, "fold": fold_id,
                                    "eval_scope": scope_name,
                                    "target": tname,
                                    "target_kind": target["kind"],
                                    "probe_family": family,
                                    "base_component": base_c,
                                    "added_component": add_c,
                                    "pair": f"{ci}+{cj}",
                                    "n_train": int(len(train_idx)),
                                    "n_eval": int(len(idx_s)),
                                    "R_A_loss": r_base["loss"],
                                    "R_A_metric": r_base.get(
                                        target["metric"]),
                                    "R_Aj_loss": res_ij["loss"],
                                    "R_Aj_metric": res_ij.get(
                                        target["metric"]),
                                    "delta_loss": r_base["loss"] -
                                    res_ij["loss"],
                                    "delta_metric": (res_ij.get(
                                        target["metric"]) -
                                        r_base.get(target["metric"]))
                                    if res_ij.get(target["metric"]) is not None
                                    and r_base.get(target["metric"]) is not
                                    None else float("nan"),
                                })

        # ---------------- learned recovery ----------------
        if "recovery" in args.tasks and len(scopes):
            scope_name, idx_s, zs = scopes[-1]
            for tj in recovery_targets:
                spec_j = cache.spec(tj)
                kind_j = spec_j["kind"]
                Xtr_j, Vtr_j = cache.get_component(tj, train_idx,
                                                   with_valid=True)
                Xte_j, Vte_j = cache.get_component(tj, idx_s,
                                                   with_valid=True)
                base_rec = CA.empty_recovery_baseline(
                    Xtr_j, Vtr_j, Xte_j, Vte_j, kind_j)
                rec_rows.append({
                    "dataset": dataset, "fold": fold_id,
                    "eval_scope": scope_name, "target": tj,
                    "target_kind": kind_j,
                    "target_shape": json.dumps(spec_j["shape"]),
                    "probe_family": "",
                    "source_role": "none", "source_components": "",
                    "source_dim": 0,
                    "n_train": int(len(train_idx)),
                    "n_eval": int(len(idx_s)),
                    "n_valid_eval": base_rec["n_valid"],
                    "loss": base_rec["loss"], "mae": base_rec["mae"],
                    "r2": base_rec["r2"], "acc": base_rec["acc"],
                    "baseline_no_input_loss": base_rec["loss"],
                    "gain_over_none": 0.0,
                    "loss_ratio_to_none": 1.0 if base_rec["loss"] not in
                    (0, None) else float("nan"),
                    "const": "",
                })
                entry = full_plan["targets"][tj]
                source_sets = []
                if full_plan.get("include_self", True) and tj in encode_ids:
                    source_sets.append(("self", [tj]))
                for k in entry.get("others", []):
                    if k in encode_ids and k != tj:
                        source_sets.append(("other", [k]))
                for parts in entry.get("combos", []):
                    parts = [p for p in parts if p in encode_ids]
                    if len(parts) >= 2:
                        source_sets.append(("combo", parts))
                if full_plan.get("include_combo_all_others", False):
                    oth = [c for c in encode_ids if c != tj]
                    if len(oth) >= 2:
                        source_sets.append(("combo_all_others", oth))
                # dedupe source sets
                seen = set()
                uniq_sets = []
                for role, parts in source_sets:
                    key = (role, tuple(parts))
                    if key not in seen:
                        seen.add(key)
                        uniq_sets.append((role, parts))
                for family in args.recovery_families:
                    for role, parts in uniq_sets:
                        Ztr_A = np.concatenate([ztr[p] for p in parts], axis=1)
                        Zte_A = np.concatenate([zs[p] for p in parts], axis=1)
                        rec = CA.fit_masked_recovery(
                            Ztr_A, Xtr_j, Vtr_j, kind_j, family=family,
                            steps=args.recovery_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device,
                            hidden=args.hidden)
                        res = CA.eval_masked_recovery(
                            rec, Zte_A, Xte_j, Vte_j)
                        ratio = (res["loss"] / base_rec["loss"]
                                 if base_rec["loss"] not in (0.0, None)
                                 and np.isfinite(base_rec["loss"]) and
                                 base_rec["loss"] > 0 else float("nan"))
                        rec_rows.append({
                            "dataset": dataset, "fold": fold_id,
                            "eval_scope": scope_name, "target": tj,
                            "target_kind": kind_j,
                            "target_shape": json.dumps(spec_j["shape"]),
                            "probe_family": family,
                            "source_role": role,
                            "source_components": "+".join(parts),
                            "source_dim": int(Ztr_A.shape[1]),
                            "n_train": int(len(train_idx)),
                            "n_eval": int(len(idx_s)),
                            "n_valid_eval": res["n_valid"],
                            "loss": res["loss"], "mae": res["mae"],
                            "r2": res["r2"], "acc": res["acc"],
                            "baseline_no_input_loss": base_rec["loss"],
                            "gain_over_none": base_rec["loss"] - res["loss"],
                            "loss_ratio_to_none": ratio,
                            "const": "",
                        })

        # ---------------- CKA ----------------
        if "cka" in args.tasks:
            scope_name, idx_s, zs = scopes[-1]
            cka_idx = _cap_indices(idx_s, args.max_cka_samples)
            pos = np.searchsorted(idx_s, cka_idx)
            y_cka = y_all[cka_idx]
            for a in range(len(ids)):
                for b in range(a, len(ids)):
                    ci, cj = ids[a], ids[b]
                    za, zb = zs[ci][pos], zs[cj][pos]
                    v = CA.linear_cka(za, zb)
                    vac, nac = CA.action_conditioned_cka(za, zb, y_cka)
                    cka_rows.append({
                        "dataset": dataset, "fold": fold_id,
                        "eval_scope": scope_name,
                        "component_i": ci, "component_j": cj,
                        "cka_linear": v,
                        "cka_action_conditioned": vac,
                        "n_action_classes_used": nac,
                        "n_samples": int(len(pos)),
                    })
            rel_n = min(len(pos), args.max_relation_samples)
            if rel_n > 0:
                key = f"fold{fold_id}_{scope_name}"
                relation_data[key] = {
                    "component_ids": list(ids),
                    "sample_indices": cka_idx[:rel_n].tolist(),
                    "distance": {
                        ci: CA.sample_relation_matrix(
                            zs[ci][pos][:rel_n], metric="euclidean")
                        for ci in ids},
                }

    # ---------------- write outputs ----------------
    _write_csv(os.path.join(args.out_dir, "readout.csv"), readout_rows, [
        "dataset", "fold", "run_tag", "eval_scope", "target", "target_kind",
        "component", "probe_family", "n_train", "n_eval", "dim_z", "loss",
        "metric_name", "metric", "baseline_loss", "baseline_metric", "U_Q",
        "standardization", "n_classes", "n_eval_classes_present", "acc",
        "balanced_acc", "macro_f1", "baseline_acc", "baseline_balanced_acc",
        "baseline_macro_f1", "chance_acc", "chance_balanced_acc",
        "chance_macro_f1", "chance_loss"])
    _write_csv(os.path.join(args.out_dir, "conditional_readouts.csv"),
               cond_rows, [
        "dataset", "fold", "eval_scope", "condition", "component",
        "probe_family", "n_train", "n_eval", "n_filtered_out", "base_loss",
        "full_loss", "increment", "base_acc", "full_acc",
        "base_balanced_acc", "full_balanced_acc", "standardization"])
    _write_csv(os.path.join(args.out_dir, "combination_increments.csv"),
               combo_rows, [
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "probe_family", "base_component", "added_component", "pair",
        "n_train", "n_eval", "R_A_loss", "R_A_metric", "R_Aj_loss",
        "R_Aj_metric", "delta_loss", "delta_metric"])
    _write_csv(os.path.join(args.out_dir, "recovery.csv"), rec_rows, [
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "target_shape", "probe_family", "source_role", "source_components",
        "source_dim", "n_train", "n_eval", "n_valid_eval", "loss", "mae",
        "r2", "acc", "baseline_no_input_loss", "gain_over_none",
        "loss_ratio_to_none", "const"])
    _write_csv(os.path.join(args.out_dir, "cka_matrix.csv"), cka_rows, [
        "dataset", "fold", "eval_scope", "component_i", "component_j",
        "cka_linear", "cka_action_conditioned", "n_action_classes_used",
        "n_samples"])
    _write_csv(os.path.join(args.out_dir, "operator_recovery.csv"), op_rows, [
        "dataset", "fold", "eval_scope", "relation", "formula", "sources",
        "target", "source", "probe_family", "role", "status", "n_windows",
        "n_valid_elements", "n_common_elements", "n_fail", "max_abs_error",
        "mean_abs_error", "coverage"])
    if relation_data:
        np.savez_compressed(
            os.path.join(args.out_dir, "sample_relations.npz"),
            **{f"{k}__{cid}": rel["distance"][cid]
               for k, rel in relation_data.items()
               for cid in rel["component_ids"]})
    summary = {
        "dataset": dataset,
        "components_dir": os.path.abspath(args.components_dir),
        "encoder_root": os.path.abspath(args.encoder_dir),
        "encoder_dir": (next(iter(encoder_dirs.values()))
                        if len(encoder_dirs) == 1 else
                        os.path.abspath(args.encoder_dir)),
        "encoder_dirs": encoder_dirs,
        "encoder_modes": encoder_modes,
        "split_file": split_path, "split_hash": split_spec["hash"],
        "split_protocol": split_spec["protocol"],
        "split_validation": split_report,
        "folds": fold_ids,
        "subject_scope": scope_subjects,
        "num_classes_action": targets["action"]["n_classes"],
        "num_classes_subject": targets["subject"]["n_classes"],
        "physical_targets": [t for t in targets if t.startswith("physical:")],
        "components": ids,
        "tasks": args.tasks,
        "probe_config": {
            "families": args.probe_families, "steps": args.probe_steps,
            "lr": args.probe_lr, "hidden": args.hidden, "seed": args.seed,
            "input_standardization": "train_mean_std_fixed",
            "recovery_families": args.recovery_families,
            "recovery_steps": args.recovery_steps,
            "recovery_plan": full_plan,
            "metrics": {
                "action": ["acc", "balanced_acc", "macro_f1", "loss"],
                "subject": ["balanced_acc", "macro_f1", "acc", "loss"],
                "chance": "uniform 1/n_classes; train-prior baseline also "
                          "reported as baseline_*",
            },
        },
        "encoded_info": encoded_info,
        "counts": {
            "readout": len(readout_rows),
            "conditional": len(cond_rows),
            "combination": len(combo_rows),
            "recovery": len(rec_rows),
            "cka": len(cka_rows),
            "operator_recovery": len(op_rows),
        },
        "operator_recovery_relations": EC.OPERATOR_RELATIONS,
        "notes": [
            "Cross_test evaluates on the held-out outer fold (unseen subject "
            "for action_inter, held-out time block for action_intra, "
            "held-out posture for identity); source_val on validation split.",
            "Probes fit only on fit split latents; validation/test are never "
            "used for fitting or model selection.",
            "Exact operator identities are computed in float64 during cache "
            "build and aggregated on common valid support; undefined entries "
            "are counted in n_fail/excluded, never treated as zero truth.",
            "Recovery loss is masked by target validity V_j; raw error "
            "scales differ across targets.",
        ],
    }
    _save_json(os.path.join(args.out_dir, "summary.json"), summary)
    _save_json(os.path.join(args.out_dir, "config.json"), {
        "args": vars(args),
        "component_specs": {
            cid: {k: cache.spec(cid).get(k) for k in (
                "component_id", "physical_group", "output_config", "kind",
                "unit", "operator_chain", "shape", "params")}
            for cid in encode_ids},
        "split_file": split_path, "split_hash": split_spec["hash"],
        "split_protocol": split_spec["protocol"],
        "encoder_root": os.path.abspath(args.encoder_dir),
        "encoder_dirs": encoder_dirs, "encoder_modes": encoder_modes,
        "recovery_plan": full_plan,
        "probe_config": summary["probe_config"],
    })
    print(f"EMG analysis outputs -> {args.out_dir}: readout="
          f"{len(readout_rows)} cond={len(cond_rows)} combo="
          f"{len(combo_rows)} rec={len(rec_rows)} op_rec="
          f"{len(op_rows)} cka={len(cka_rows)}", flush=True)


if __name__ == "__main__":
    main()
