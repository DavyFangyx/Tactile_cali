#!/usr/bin/env python3
"""Stage-1 tactile component analysis entry point.

Loads frozen component encoders (from pretrain_component_encoder.py) and a
shared split spec, then computes:
  - linear / small-MLP readout of action Y, subject S, physical variables
  - conditional readouts S|Y and Y|S
  - directed combination increments Delta_Q(j|A)
  - directed cross-component recovery H_{j<-A}(Z_A)->X_j with
    no-input / self / other / combination baselines
  - sample relationship CKA

Outputs unified CSV/JSON/config into --out_dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from domainbed import tactile_components as TC
from domainbed import component_analysis as CA
from domainbed.lib import splits


def _save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_conv)


def _json_conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _cap_indices(idx, cap):
    idx = np.asarray(idx, dtype=np.int64)
    if cap is None or len(idx) <= cap:
        return idx
    sel = np.unique(np.linspace(0, len(idx) - 1, cap).round().astype(int))
    return idx[sel]


def _validate_encoder_dir_for_fold(encoder_dir, fold_id, fold,
                                   allow_diagnostic_encoder=False,
                                   expected_dataset=None,
                                   expected_split_hash=None,
                                   expected_env_name=None):
    """Validate that an encoder directory belongs to the requested outer fold.

    Returns ``(encoder_dir, metadata)``.  Per-fold LOSO encoders must match
    fold number, test environment ordinal, dataset, split history hash, and
    actual held-out environment identity (not just an ordinal).  Pooled
    all-data diagnostic or legacy/unverified checkpoint directories are
    rejected unless ``allow_diagnostic_encoder`` is explicitly set.
    """
    index_path = os.path.join(encoder_dir, "index.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"Missing encoder index.json in {encoder_dir}. Expected a "
            f"per-fold encoder directory (e.g. <components_dir>/"
            f"pretrained_encoders/fold{fold_id}). Run "
            f"pretrain_component_encoder.py --fold {fold_id} first.")
    with open(index_path, encoding="utf-8") as f:
        idx = json.load(f)
    mode = idx.get("training_mode")
    formal = idx.get("formal_loso")
    leaks = idx.get("leaks_test_env")
    if formal is True and mode == "loso_fold":
        enc_fold = idx.get("fold")
        enc_test_env = idx.get("test_env")
        if enc_fold != fold_id:
            raise ValueError(
                f"Encoder {encoder_dir} was pretrained for fold {enc_fold} "
                f"but analysis requests fold {fold_id}; use per-fold encoder "
                f"directories (pretrained_encoders/fold{{k}}) or a matching "
                f"--encoder_dir.")
        if enc_test_env is not None and \
                int(enc_test_env) != int(fold["test_env"]):
            raise ValueError(
                f"Encoder {encoder_dir} excluded test_env {enc_test_env} but "
                f"split fold {fold_id} has test_env {fold['test_env']} "
                f"(split mismatch).")
        if expected_dataset is not None and \
                idx.get("dataset") != expected_dataset:
            raise ValueError(
                f"Encoder {encoder_dir} dataset={idx.get('dataset')!r} does "
                f"not match analysis dataset={expected_dataset!r}.")
        if expected_split_hash is not None:
            enc_hash = idx.get("split_hash")
            if not enc_hash:
                raise ValueError(
                    f"Encoder {encoder_dir} index lacks split_hash; cannot "
                    f"verify split compatibility.")
            if str(enc_hash) != str(expected_split_hash):
                raise ValueError(
                    f"Encoder {encoder_dir} split_hash={enc_hash} does not "
                    f"match analysis split_hash={expected_split_hash}.")
        if expected_env_name is not None:
            enc_env_name = idx.get("test_env_name",
                                   idx.get("excluded_test_env_name"))
            if enc_env_name is None:
                raise ValueError(
                    f"Encoder {encoder_dir} index lacks held-out environment "
                    f"identity (test_env_name/excluded_test_env_name); cannot "
                    f"verify fold identity.")
            if str(enc_env_name) != str(expected_env_name):
                raise ValueError(
                    f"Encoder {encoder_dir} excluded held-out environment "
                    f"{enc_env_name!r} but analysis fold expects "
                    f"{expected_env_name!r} (environment order/identity "
                    f"mismatch even if fold ordinal matches).")
        return encoder_dir, {
            "training_mode": mode, "formal_loso": True,
            "fold": enc_fold, "test_env": enc_test_env,
            "dataset": idx.get("dataset"),
            "split_hash": idx.get("split_hash"),
            "held_out_env_name": idx.get("test_env_name",
                                         idx.get("excluded_test_env_name")),
            "leaks_test_env": False,
            "diagnostic_override": False,
        }
    # Pooled diagnostic or legacy unverified encoder: only explicit opt-in.
    if not allow_diagnostic_encoder:
        raise ValueError(
            f"Encoder {encoder_dir} is not a verified per-fold LOSO encoder "
            f"(training_mode={mode!r}, fold={idx.get('fold')!r}). Formal "
            f"analysis requires encoders trained with --fold {fold_id}. "
            f"For non-official diagnostics only, pass "
            f"--allow_diagnostic_encoder explicitly.")
    return encoder_dir, {
        "training_mode": mode or "legacy_unverified_non_official",
        "formal_loso": False,
        "fold": idx.get("fold"), "test_env": idx.get("test_env"),
        "leaks_test_env": bool(leaks if leaks is not None else True),
        "diagnostic_override": True,
    }


def resolve_fold_encoder_dir(encoder_root, fold_id, fold,
                             allow_diagnostic_encoder=False,
                             expected_dataset=None,
                             expected_split_hash=None,
                             expected_env_name=None):
    """Resolve per-fold encoder directory under a root or explicit dir.

    Convention: ``<root>/fold{k}/index.json``.  ``encoder_root`` may contain
    ``{fold}`` as a format placeholder.  A single encoder directory with
    ``index.json`` is accepted only when its recorded fold matches (or with
    ``allow_diagnostic_encoder`` for non-official diagnostics).
    """
    enc_root = os.path.abspath(encoder_root)
    if "{fold}" in enc_root:
        candidate = enc_root.format(fold=int(fold_id))
    elif os.path.exists(os.path.join(enc_root, "index.json")):
        candidate = enc_root
    else:
        candidate = os.path.join(enc_root, f"fold{int(fold_id)}")
    return _validate_encoder_dir_for_fold(
        candidate, int(fold_id), fold,
        allow_diagnostic_encoder=allow_diagnostic_encoder,
        expected_dataset=expected_dataset,
        expected_split_hash=expected_split_hash,
        expected_env_name=expected_env_name)


def _encode_both(cache, ids, train_idx, val_idx, test_idx, encoder_dir,
                 latent_dim, device):
    ztr, info = CA.encode_components(cache, ids, train_idx, encoder_dir,
                                     latent_dim, device)
    zva = {}
    zte = {}
    if len(val_idx):
        zva, _ = CA.encode_components(cache, ids, val_idx, encoder_dir,
                                      latent_dim, device)
    if len(test_idx):
        zte, _ = CA.encode_components(cache, ids, test_idx, encoder_dir,
                                      latent_dim, device)
    return ztr, zva, zte, info


def _build_targets(cache, physical_targets):
    meta = cache.meta
    y = np.asarray(meta["y"], dtype=np.int64)
    domains = np.asarray(meta["domain"])
    subjects = sorted(set(domains.tolist()))
    subj_to_id = {s: i for i, s in enumerate(subjects)}
    s_ids = np.array([subj_to_id[s] for s in domains.tolist()], dtype=np.int64)
    num_classes_y = int(
        cache.manifest.get("source_cache", {}).get("num_classes", 0))
    if num_classes_y <= 0:
        num_classes_y = int(y.max()) + 1
    targets = {
        "action": {
            "name": "action", "kind": "classification", "values": y,
            "n_classes": num_classes_y, "metric": "acc"},
        "subject": {
            "name": "subject", "kind": "classification", "values": s_ids,
            "n_classes": len(subjects), "metric": "acc"},
    }
    for key in (physical_targets or []):
        if key not in cache.refs:
            print(f"  [skip missing physical target ref: {key}]")
            continue
        arr = np.asarray(cache.refs[key], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        # flatten extra dims (last dims treated as multi-output target)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        targets[f"physical:{key}"] = {
            "name": f"physical:{key}", "kind": "regression",
            "values": arr, "metric": "mae"}
    return targets, subjects


def _fit_eval_readout(Xtr, Xte, target_vals_tr, target_vals_te, target,
                      family, args):
    if target["kind"] == "classification":
        probe = CA.fit_classifier_probe(
            Xtr, target_vals_tr, target["n_classes"], family=family,
            steps=args.probe_steps, lr=args.probe_lr, seed=args.seed,
            device=args.device)
        res = CA.eval_classifier_probe(
            probe, Xte, target_vals_te, target["n_classes"])
        base = CA.empty_classifier_baseline(
            target_vals_tr, target_vals_te, target["n_classes"])
        return res, base
    probe = CA.fit_regression_probe(
        Xtr, target_vals_tr, family=family, steps=args.probe_steps,
        lr=args.probe_lr, seed=args.seed, device=args.device)
    res = CA.eval_regression_probe(probe, Xte, target_vals_te)
    base = CA.empty_regression_baseline(target_vals_tr, target_vals_te)
    return res, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", default=None)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--encoder_dir", default=None,
                    help="Pretrained per-fold encoder root (containing "
                         "fold{k}/index.json) or a single fold encoder dir; "
                         "defaults to <components_dir>/pretrained_encoders")
    ap.add_argument("--allow_diagnostic_encoder", action="store_true",
                    help="NON-OFFICIAL diagnostic override: allow pooled "
                         "all-data or legacy/unverified encoders in analysis "
                         "(recorded in outputs; not valid for formal LOSO)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+",
                    default=["readout", "conditional", "combination",
                             "recovery", "cka"],
                    choices=["readout", "conditional", "combination",
                             "recovery", "cka"])
    ap.add_argument("--probe_families", nargs="+", default=["linear", "mlp"],
                    choices=["linear", "mlp"])
    ap.add_argument("--probe_steps", type=int, default=100)
    ap.add_argument("--probe_lr", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--physical_targets", nargs="+",
                    default=["window_mean_total_load"])
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--recovery_targets", nargs="+", default=None)
    ap.add_argument("--recovery_families", nargs="+", default=["linear"],
                    choices=["linear", "mlp"])
    ap.add_argument("--recovery_steps", type=int, default=100)
    ap.add_argument("--recovery_combo_sources", nargs="+", default=None,
                    help="Combination source sets as 'a+b' component ids")
    ap.add_argument("--max_cka_samples", type=int, default=256)
    ap.add_argument("--max_relation_samples", type=int, default=128)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.components_dir is None:
        if not (args.data_dir and args.dataset):
            raise SystemExit("Specify --components_dir or --data_dir+--dataset")
        args.components_dir = os.path.join(
            args.data_dir, f"{args.dataset}_components")
    cache = TC.ComponentCache(args.components_dir)
    dataset = cache.dataset
    out_dir = args.out_dir or os.path.join(args.components_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    encoder_root = args.encoder_dir or os.path.join(
        args.components_dir, "pretrained_encoders")
    ids = list(args.components) if args.components else \
        list(cache.manifest.get("selected_components", cache.component_ids))
    available = set(cache.component_ids)
    for cid in ids:
        if cid not in available:
            raise KeyError(f"Component {cid} not in cache ({sorted(available)})")
    recovery_targets = list(args.recovery_targets) if args.recovery_targets \
        else (list(ids) if "recovery" in args.tasks else [])
    encode_ids = list(ids)
    for cid in recovery_targets:
        if cid not in encode_ids:
            if cid not in available:
                raise KeyError(f"Recovery target {cid} not in cache")
            encode_ids.append(cid)

    # shared split
    if args.split_file:
        split_spec = splits.load_split_spec(args.split_file)
        split_path = os.path.abspath(args.split_file)
    else:
        env_candidates = cache.manifest.get("source_cache", {}).get(
            "environments")
        env_names = splits.infer_env_names(dataset, cache.meta, env_candidates)
        split_spec = splits.build_shared_split_spec(
            dataset, cache.meta, env_names=env_names,
            holdout_fraction=cache.manifest.get("config", {}).get(
                "holdout_fraction", 0.2),
            trial_seed=args.seed)
        split_path = os.path.join(out_dir, "split_spec.json")
        splits.save_split_spec(split_path, split_spec)
    splits.validate_no_group_leakage(split_spec, cache.meta)
    out_split_copy = os.path.join(out_dir, "split_spec.json")
    if os.path.abspath(out_split_copy) != os.path.abspath(split_path):
        splits.save_split_spec(out_split_copy, split_spec)
    folds_all = split_spec["folds"]
    if args.folds == ["all"]:
        fold_ids = [f["fold"] for f in folds_all]
    else:
        fold_ids = [int(x) for x in args.folds]

    targets, subjects = _build_targets(cache, args.physical_targets)
    y_all = targets["action"]["values"]
    s_all = targets["subject"]["values"]

    feats_rows = []
    cond_rows = []
    combo_rows = []
    rec_rows = []
    cka_rows = []
    encoded_info = {}
    relation_data = {}
    encoder_dirs = {}
    encoder_modes = {}

    for fold_id in fold_ids:
        fold = splits.get_fold(split_spec, fold_id)
        train_idx = _cap_indices(fold["train"], args.max_train)
        val_idx = _cap_indices(fold["val"], args.max_val)
        test_idx = _cap_indices(fold["test"], args.max_test)
        if len(train_idx) == 0 or (len(val_idx) == 0 and len(test_idx) == 0):
            print(f"  [skip fold {fold_id}: empty train/val/test "
                  f"({len(train_idx)}/{len(val_idx)}/{len(test_idx)})]")
            continue
        fold_env_name = split_spec["env_names"][int(fold["test_env"])] \
            if "env_names" in split_spec else None
        encoder_dir, enc_meta = resolve_fold_encoder_dir(
            encoder_root, fold_id, fold,
            allow_diagnostic_encoder=args.allow_diagnostic_encoder,
            expected_dataset=dataset,
            expected_split_hash=split_spec["hash"],
            expected_env_name=fold_env_name)
        encoder_dirs[str(fold_id)] = os.path.abspath(encoder_dir)
        encoder_modes[str(fold_id)] = enc_meta
        print(f"Fold {fold_id}: train={len(train_idx)} val={len(val_idx)} "
              f"test={len(test_idx)} encoder={encoder_dir} "
              f"mode={enc_meta['training_mode']}")
        ztr, zva, zte, info = _encode_both(
            cache, encode_ids, train_idx, val_idx, test_idx, encoder_dir,
            args.latent_dim, args.device)
        encoded_info[str(fold_id)] = info
        scopes = []
        if len(val_idx):
            scopes.append(("source_val", val_idx, zva))
        if len(test_idx):
            scopes.append(("cross_test", test_idx, zte))

        # ---------------- readout ----------------
        if "readout" in args.tasks:
            for tname, target in targets.items():
                vals = target["values"]
                ytr = vals[train_idx]
                for scope_name, idx_s, zs in scopes:
                    yte = vals[idx_s]
                    for family in args.probe_families:
                        for cid in ids:
                            res, base = _fit_eval_readout(
                                ztr[cid], zs[cid], ytr, yte, target,
                                family, args)
                            row = {
                                "dataset": dataset, "fold": fold_id,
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
                                "standardization":
                                    "train_mean_std_fixed",
                                "n_classes": target.get("n_classes"),
                            }
                            feats_rows.append(row)

        # ---------------- conditional readout ----------------
        if "conditional" in args.tasks:
            ytr_y = y_all[train_idx]
            str_y = s_all[train_idx]
            tr_y_set = set(ytr_y.tolist())
            tr_s_set = set(str_y.tolist())
            oh_y_n = targets["action"]["n_classes"]
            oh_s_n = targets["subject"]["n_classes"]
            OHY_tr = np.eye(oh_y_n, dtype=np.float32)[ytr_y]
            OHS_tr = np.eye(oh_s_n, dtype=np.float32)[str_y]
            for scope_name, idx_s, zs in scopes:
                yte_y = y_all[idx_s]
                ste_y = s_all[idx_s]
                OHY_te = np.eye(oh_y_n, dtype=np.float32)[yte_y]
                OHS_te = np.eye(oh_s_n, dtype=np.float32)[ste_y]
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
                        # S | Y: base one-hot(Y), full concat(Y, Z)
                        p_base_s = CA.fit_classifier_probe(
                            OHY_tr, str_y, oh_s_n, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device)
                        p_full_s = CA.fit_classifier_probe(
                            np.concatenate([OHY_tr, ztr_c], axis=1),
                            str_y, oh_s_n, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device)
                        rb_s = CA.eval_classifier_probe(
                            p_base_s, OHY_te[keep], ste_y[keep], oh_s_n)
                        rf_s = CA.eval_classifier_probe(
                            p_full_s, np.concatenate(
                                [OHY_te[keep], zte_c], axis=1),
                            ste_y[keep], oh_s_n)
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
                            "base_acc": rb_s["acc"],
                            "full_acc": rf_s["acc"],
                            "standardization": "train_mean_std_fixed",
                        })
                        # Y | S
                        p_base_y = CA.fit_classifier_probe(
                            OHS_tr, ytr_y, oh_y_n, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device)
                        p_full_y = CA.fit_classifier_probe(
                            np.concatenate([OHS_tr, ztr_c], axis=1),
                            ytr_y, oh_y_n, family=family,
                            steps=args.probe_steps, lr=args.probe_lr,
                            seed=args.seed, device=args.device)
                        rb_y = CA.eval_classifier_probe(
                            p_base_y, OHS_te[keep], yte_y[keep], oh_y_n)
                        rf_y = CA.eval_classifier_probe(
                            p_full_y, np.concatenate(
                                [OHS_te[keep], zte_c], axis=1),
                            yte_y[keep], oh_y_n)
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
                            "base_acc": rb_y["acc"],
                            "full_acc": rf_y["acc"],
                            "standardization": "train_mean_std_fixed",
                        })

        # ---------------- combination increments ----------------
        if "combination" in args.tasks and len(ids) >= 2:
            # use cross_test (or first scope)
            scope_name, idx_s, zs = scopes[-1]
            for tname, target in targets.items():
                vals = target["values"]
                ytr = vals[train_idx]
                yte = vals[idx_s]
                for family in args.probe_families:
                    # single-component losses
                    single_res = {}
                    single_base = None
                    for cid in ids:
                        res, base = _fit_eval_readout(
                            ztr[cid], zs[cid], ytr, yte, target, family, args)
                        single_res[cid] = res
                        single_base = base
                    for i in range(len(ids)):
                        for j in range(i + 1, len(ids)):
                            ci, cj = ids[i], ids[j]
                            Xtr_ij = np.concatenate(
                                [ztr[ci], ztr[cj]], axis=1)
                            Xte_ij = np.concatenate(
                                [zs[ci], zs[cj]], axis=1)
                            res_ij, _ = _fit_eval_readout(
                                Xtr_ij, Xte_ij, ytr, yte, target, family,
                                args)
                            # both directions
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
                                    "R_A_metric": r_base.get(target["metric"]),
                                    "R_Aj_loss": res_ij["loss"],
                                    "R_Aj_metric": res_ij.get(target["metric"]),
                                    "delta_loss": r_base["loss"] - res_ij["loss"],
                                    "delta_metric": (
                                        res_ij.get(target["metric"]) -
                                        r_base.get(target["metric"]))
                                    if res_ij.get(target["metric"]) is not None
                                    and r_base.get(target["metric"]) is not None
                                    else float("nan"),
                                })

        # ---------------- recovery ----------------
        if "recovery" in args.tasks:
            scope_name, idx_s, zs = scopes[-1]
            combo_defs = []
            for sdef in (args.recovery_combo_sources or []):
                parts = [p for p in sdef.split("+") if p]
                if all(p in encode_ids for p in parts) and len(parts) >= 2:
                    combo_defs.append(parts)
            for tj in recovery_targets:
                if tj not in available:
                    continue
                spec_j = cache.spec(tj)
                kind_j = spec_j["kind"]
                Xtr_j, Vtr_j = cache.get_component(tj, train_idx,
                                                   with_valid=True)
                Xte_j, Vte_j = cache.get_component(tj, idx_s, with_valid=True)
                base_rec = CA.empty_recovery_baseline(
                    Xtr_j, Vtr_j, Xte_j, Vte_j, kind_j)
                # none baseline row
                rec_rows.append({
                    "dataset": dataset, "fold": fold_id,
                    "eval_scope": scope_name, "target": tj,
                    "target_kind": kind_j, "target_shape": spec_j["shape"],
                    "probe_family": "",
                    "source_role": "none", "source_components": "",
                    "source_dim": 0,
                    "n_train": int(len(train_idx)),
                    "n_eval": int(len(idx_s)),
                    "n_valid_eval": base_rec["n_valid"],
                    "loss": base_rec["loss"],
                    "mae": base_rec["mae"], "r2": base_rec["r2"],
                    "acc": base_rec["acc"],
                    "baseline_no_input_loss": base_rec["loss"],
                    "gain_over_none": 0.0,
                    "loss_ratio_to_none": 1.0 if base_rec["loss"] not in
                    (0, None) else float("nan"),
                    "const": "",
                })
                others = [c for c in encode_ids if c != tj]
                source_sets = []
                if tj in encode_ids:
                    source_sets.append(("self", [tj]))
                for k in others:
                    source_sets.append(("other", [k]))
                for parts in combo_defs:
                    source_sets.append(("combo", parts))
                if len(others) >= 2:
                    source_sets.append(("combo_all_others", others))
                for family in args.recovery_families:
                    for role, parts in source_sets:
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
                                 if base_rec["loss"] not in (0.0, None) and
                                 np.isfinite(base_rec["loss"]) and
                                 base_rec["loss"] > 0 else float("nan"))
                        rec_rows.append({
                            "dataset": dataset, "fold": fold_id,
                            "eval_scope": scope_name, "target": tj,
                            "target_kind": kind_j,
                            "target_shape": spec_j["shape"],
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

        # ---------------- CKA / sample relations ----------------
        if "cka" in args.tasks:
            cka_idx = _cap_indices(idx_s, args.max_cka_samples)
            # map capped idx_s positions back to z arrays (scopes use idx_s order)
            pos = np.searchsorted(idx_s, cka_idx) if np.all(
                np.diff(idx_s) > 0) else np.arange(min(len(idx_s),
                                                       args.max_cka_samples))
            y_cka = y_all[cka_idx]
            for a in range(len(ids)):
                for b in range(a, len(ids)):
                    ci, cj = ids[a], ids[b]
                    za = zs[ci][pos]
                    zb = zs[cj][pos]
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
            if rel_n > 0 and args.max_relation_samples > 0:
                key = f"fold{fold_id}_{scope_name}"
                relation_data[key] = {
                    "component_ids": list(ids),
                    "sample_indices": cka_idx[:rel_n].tolist(),
                    "distance": {ci: CA.sample_relation_matrix(
                        zs[ci][pos][:rel_n], metric="euclidean")
                        for ci in ids},
                }

    # ---------------- write outputs ----------------
    _write_csv(os.path.join(out_dir, "readout.csv"), feats_rows, fieldnames=[
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "component", "probe_family", "n_train", "n_eval", "dim_z",
        "loss", "metric_name", "metric", "baseline_loss",
        "baseline_metric", "U_Q", "standardization", "n_classes"])
    _write_csv(os.path.join(out_dir, "conditional_readouts.csv"), cond_rows,
               fieldnames=[
        "dataset", "fold", "eval_scope", "condition", "component",
        "probe_family", "n_train", "n_eval", "n_filtered_out",
        "base_loss", "full_loss", "increment", "base_acc", "full_acc",
        "standardization"])
    _write_csv(os.path.join(out_dir, "combination_increments.csv"), combo_rows,
               fieldnames=[
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "probe_family", "base_component", "added_component", "pair",
        "n_train", "n_eval", "R_A_loss", "R_A_metric", "R_Aj_loss",
        "R_Aj_metric", "delta_loss", "delta_metric"])
    _write_csv(os.path.join(out_dir, "recovery.csv"), rec_rows, fieldnames=[
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "target_shape", "probe_family", "source_role", "source_components",
        "source_dim", "n_train", "n_eval", "n_valid_eval", "loss", "mae",
        "r2", "acc", "baseline_no_input_loss", "gain_over_none",
        "loss_ratio_to_none", "const"])
    _write_csv(os.path.join(out_dir, "cka_matrix.csv"), cka_rows, fieldnames=[
        "dataset", "fold", "eval_scope", "component_i", "component_j",
        "cka_linear", "cka_action_conditioned", "n_action_classes_used",
        "n_samples"])
    if relation_data:
        np.savez_compressed(os.path.join(out_dir, "sample_relations.npz"),
                            **{f"{k}__{cid}": rel["distance"][cid]
                               for k, rel in relation_data.items()
                               for cid in rel["component_ids"]})

    summary = {
        "dataset": dataset,
        "components_dir": os.path.abspath(args.components_dir),
        "encoder_root": os.path.abspath(encoder_root),
        "encoder_dir": (os.path.abspath(encoder_root)
                        if len(encoder_dirs) != 1 else
                        next(iter(encoder_dirs.values()))),
        "encoder_dirs": encoder_dirs,
        "encoder_modes": encoder_modes,
        "allow_diagnostic_encoder": bool(args.allow_diagnostic_encoder),
        "split_file": split_path,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec["protocol"],
        "folds": fold_ids,
        "subjects": subjects,
        "subject_to_id": {s: i for i, s in enumerate(subjects)},
        "num_classes_action": targets["action"]["n_classes"],
        "num_classes_subject": targets["subject"]["n_classes"],
        "physical_targets": [t for t in targets if t.startswith("physical:")],
        "tasks": args.tasks,
        "probe_config": {
            "families": args.probe_families, "steps": args.probe_steps,
            "lr": args.probe_lr, "hidden": args.hidden,
            "input_standardization": "train_mean_std_fixed",
            "recovery_families": args.recovery_families,
            "recovery_steps": args.recovery_steps,
        },
        "encoded_info": encoded_info,
        "encoder_requires_all": True,
        "notes": [
            "Cross_test fold evaluates on unseen subject/session fold; "
            "source_val evaluates held-out grouped windows of seen folds.",
            "R_Q(empty) baseline uses train class priors / train mean.",
            "U_Q = R_Q(empty) - R_Q(A); conditional increment = R_base - R_full.",
            "Delta_Q(j|A) = R_Q(A) - R_Q(A U {j}); reported for both directions.",
            "Recovery loss is masked by target validity V_j; raw error scales "
            "differ across physical targets.",
            "Linear CKA is computed on frozen encodings; high CKA does not "
            "imply information containment.",
        ],
        "counts": {
            "readout": len(feats_rows),
            "conditional": len(cond_rows),
            "combination": len(combo_rows),
            "recovery": len(rec_rows),
            "cka": len(cka_rows),
        },
    }
    _save_json(os.path.join(out_dir, "summary.json"), summary)
    _save_json(os.path.join(out_dir, "config.json"), {
        "args": vars(args),
        "component_specs": {
            cid: {k: cache.spec(cid).get(k) for k in (
                "component_id", "physical_group", "output_config", "kind",
                "unit", "operator_chain", "shape", "params")}
            for cid in encode_ids
        },
        "split_file": split_path,
        "split_hash": split_spec["hash"],
        "encoder_root": os.path.abspath(encoder_root),
        "encoder_dirs": encoder_dirs,
        "encoder_modes": encoder_modes,
        "allow_diagnostic_encoder": bool(args.allow_diagnostic_encoder),
    })
    print(f"Analysis outputs -> {out_dir}: "
          f"readout={len(feats_rows)} cond={len(cond_rows)} "
          f"combo={len(combo_rows)} rec={len(rec_rows)} cka={len(cka_rows)}")


if __name__ == "__main__":
    main()
