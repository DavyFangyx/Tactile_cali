#!/usr/bin/env python3
"""Small-scale fidelity calibration for representation_version=per_timestep_128_v1.

Trains the new per-timestep-128 encoders on one frozen fold/protocol for a
few representative Stage-1 objects and evaluates:

* self-recovery per split with the source-train element-mean baseline S;
* representation variance (sample-between and temporal), distances and
  effective rank;
* directed-recovery positive controls Z_F->L, Z_L->F, Z_F->Fbar, Z_Fbar->F
  using full time-aligned frozen features and the same S formula on the same
  adapted-cache targets/masks, after asserting the native F->L / F->mean
  relations on adapted arrays.

Results are written under a new versioned directory; old 8-dim results are
read only for comparison and never modified.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

import argparse
import copy
import json
import math
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

import sys
_DOMAINBED_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _DOMAINBED_ROOT not in sys.path:
    sys.path.insert(0, _DOMAINBED_ROOT)

from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_stage1_stage2_formal as F
from domainbed import tactile_stage2_evaluation as EV

SIDES = ("train", "val", "test")
DEFAULT_OBJECTS = ("field.load", "spatial.load_total", "time.field_mean",
                   "spatial.cop")
DEFAULT_OUTPUT_CAL = os.path.join(
    "experiments", "full_sequence_har",
    "stage1_axis_formal_per_timestep_128_v1",
    "calibration_selfaction_fold0")
DEFAULT_CACHE_ROOT = os.path.join(
    "experiments", "full_sequence_har", "stage1_axis_formal",
    "adapted_cache")
DEFAULT_OLD_STAGE1_ROOT = os.path.join(
    "experiments", "full_sequence_har", "stage1_axis_formal")
DEFAULT_SPLIT_DIR = os.path.join(
    "experiments", "full_sequence_har", "splits")
ALLOWED_CUDA = {4, 5, 6, 7}


def _safe_name(s):
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_"
                   for ch in str(s))


def _json_safe(obj):
    return F._json_safe(obj)


def _write_json(path, obj):
    F._write_json(path, _json_safe(obj))


def _parse_device(dev, allowed=ALLOWED_CUDA):
    dev = str(dev)
    if not dev.startswith("cuda"):
        return dev
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    idx = int(dev.split(":")[1]) if ":" in dev else 0
    if idx not in allowed:
        raise ValueError(f"CUDA device {idx} not in permitted set {sorted(allowed)}")
    return f"cuda:{idx}"


def _clean_arrays(items_by_id, ids):
    arrays, masks = [], []
    any_mask = False
    for iid in ids:
        it = items_by_id[str(iid)]
        arr = np.asarray(it.get("array", it.get("value")), dtype=np.float64)
        m = it.get("mask", it.get("valid"))
        if m is None:
            m = np.isfinite(arr)
        else:
            m = np.asarray(m, dtype=bool)
        if arr.shape != m.shape:
            raise ValueError(f"array/mask shape mismatch for {iid}")
        clean = np.where(m, arr, 0.0).astype(np.float32)
        if not np.isfinite(clean).all():
            clean = np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0)
        arrays.append(clean)
        masks.append(m)
        if not bool(m.all()):
            any_mask = True
    return arrays, (masks if any_mask else [None] * len(masks)), any_mask


def _make_template_info(cache, oid, input_shape, enc_cfg):
    spec = cache.branch_input_spec(oid)
    return EV._build_template_info(
        oid, input_shape, branch_spec=spec, encoder_config=enc_cfg)


def _save_cal_encoder(encoder, path, provenance):
    summary = encoder.summary()
    payload = {
        "schema": "tactile_per_timestep_128_v1_calibration_encoder/v1",
        "provenance": _json_safe(provenance),
        "template_info": encoder.template_info,
        "config": dict(encoder.config),
        "latent_dim": int(encoder.latent_dim),
        "n_parameters": int(encoder.n_parameters),
        "input_mean": float(encoder.input_mean),
        "input_std": float(encoder.input_std),
        "is_binary": bool(encoder.is_binary),
        "identity_retain": bool(encoder.identity_retain),
        "best_epoch": encoder.best_epoch,
        "best_val_loss": encoder.best_val_loss,
        "state_dict": (None if encoder.model is None else {
            k: v.detach().cpu() for k, v in
            encoder.model.state_dict().items()}),
        "summary": _json_safe(summary),
    }
    for k in ("representation_version", "encoder_template", "input_shape",
              "latent_shape", "feature_width", "time_axis", "analysis_view",
              "target_shape", "model_visible_inputs",
              "numerical_preprocess_reference", "config_hash", "optimizer",
              "learning_rate", "weight_decay", "batch_size", "max_epochs",
              "actual_epochs", "actual_updates", "best_epoch",
              "selection_metric", "self_reconstruction_train",
              "self_reconstruction_val", "self_reconstruction_test",
              "representation_variance", "effective_rank", "fidelity_status",
              "fidelity_reason"):
        payload[k] = summary.get(k)
    payload["split_hash"] = provenance.get("split_hash")
    payload["train_indices_hash"] = (
        (provenance.get("split_hashes") or {}).get("train"))
    payload["val_indices_hash"] = (
        (provenance.get("split_hashes") or {}).get("val"))
    payload["test_indices_hash"] = (
        (provenance.get("split_hashes") or {}).get("test"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return payload


def _load_cal_encoder(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    enc = F.encoder_from_checkpoint_payload(payload, device=device)
    return enc, payload


def train_one_object(args, cache, protocol, oid, enc_cfg, out_dir):
    t0 = time.time()
    splits = {s: [str(x) for x in
                  protocol["splits"][s]["instance_ids"]] for s in SIDES}
    # per-object availability common support
    evaluability = {iid: cache.is_available(oid, iid)
                    for s in SIDES for iid in splits[s]}
    support = EV.build_common_support(
        protocol, {"branch": evaluability}, branches=("branch",))
    if support.get("status") != "sufficient":
        return {"object_id": oid, "status": "insufficient_common_support",
                "reason": support.get("reasons")}
    ids_by_side = {s: [str(x) for x in
                       support["common_instance_ids"][s]] for s in SIDES}
    all_items = cache.get_items(
        oid, [i for s in SIDES for i in ids_by_side[s]])
    side_data = {}
    for s in SIDES:
        arrays, masks, any_mask = _clean_arrays(all_items, ids_by_side[s])
        side_data[s] = {"ids": ids_by_side[s], "arrays": arrays,
                        "masks": masks, "any_mask": any_mask}
    shape = tuple(np.asarray(side_data["train"]["arrays"][0]).shape)
    ti = _make_template_info(cache, oid, shape, enc_cfg)
    encoder = ENC.fit_component_encoder(
        side_data["train"]["arrays"], side_data["train"]["masks"],
        side_data["val"]["arrays"], side_data["val"]["masks"],
        ti, config=enc_cfg, seed=int(enc_cfg.get("seed", 0)),
        device=args.device)
    baseline = encoder.train_baseline
    recon = {}
    for s in SIDES:
        recon[s] = encoder.reconstruction_metrics(
            side_data[s]["arrays"], side_data[s]["masks"], baseline=baseline)
    encoder.self_reconstruction = recon
    diags = {s: encoder.representation_diagnostics(
        side_data[s]["arrays"], split=s) for s in SIDES}
    encoder.diagnostics = diags
    ff = ENC.classify_fidelity(
        recon, diags, identity_retain=bool(encoder.identity_retain))
    encoder.fidelity_status = ff["fidelity_status"]
    encoder.fidelity_reason = ff["fidelity_reason"]
    # old 8-dim comparison (read only; same targets/splits and new baseline)
    old_comp = _old_comparison(args, oid, side_data, baseline)
    prov = {
        "dataset": args.dataset, "fold": int(args.fold),
        "protocol_key": args.protocol_key, "object_id": oid,
        "split_hash": protocol.get("split_hash"),
        "split_hashes": {s: F._sha256_json(ids_by_side[s]) for s in SIDES},
        "seed": int(enc_cfg.get("seed", 0)),
        "representation_version": ENC.representation_version_of(enc_cfg),
        "analysis_view": enc_cfg.get("analysis_view"),
    }
    enc_path = os.path.join(out_dir, f"encoder_{_safe_name(oid)}.pt")
    _save_cal_encoder(encoder, enc_path, prov)
    summary = encoder.summary()
    rec = {
        "object_id": oid,
        "status": "evaluated",
        "template": ti.get("template"),
        "spatial_layout": ti.get("spatial_layout"),
        "input_shape": list(shape),
        "latent_shape": summary.get("latent_shape"),
        "feature_width": summary.get("feature_width"),
        "analysis_view": summary.get("analysis_view"),
        "representation_version": summary.get("representation_version"),
        "n_parameters": summary.get("n_parameters"),
        "n_ids": {s: len(ids_by_side[s]) for s in SIDES},
        "encoder_config": {k: enc_cfg.get(k) for k in (
            "optimizer", "lr", "weight_decay", "batch_size", "max_epochs",
            "early_stop_patience", "seed", "grad_clip", "max_steps_per_epoch",
            "normalization", "numerical_preprocess", "analysis_view",
            "internal_normalization", "internal_normalization_scope",
            "internal_normalization_is_stage2_explicit_scale_removal")},
        "internal_normalization": summary.get("internal_normalization"),
        "actual_epochs": summary.get("actual_epochs"),
        "actual_updates": summary.get("actual_updates"),
        "best_epoch": summary.get("best_epoch"),
        "best_val_loss": summary.get("best_val_loss"),
        "selection_metric": summary.get("selection_metric"),
        "fit_seconds": summary.get("fit_seconds"),
        "train_mean_baseline": {
            "fitted_on": "source_train_only",
            "n_valid_elements": int(np.isfinite(
                baseline["mean"]).sum()),
        },
        "self_recovery": recon,
        "representation_diagnostics": diags,
        "representation_variance": summary.get("representation_variance"),
        "effective_rank": summary.get("effective_rank"),
        "fidelity_status": summary.get("fidelity_status"),
        "fidelity_reason": summary.get("fidelity_reason"),
        "old_8dim_comparison": old_comp,
        "encoder_path": os.path.abspath(enc_path),
        "elapsed_sec": float(time.time() - t0),
        "split_hash": protocol.get("split_hash"),
        "train_indices_hash": prov["split_hashes"]["train"],
        "val_indices_hash": prov["split_hashes"]["val"],
        "test_indices_hash": prov["split_hashes"]["test"],
    }
    for _k in ("representation_version", "encoder_template", "input_shape",
               "latent_shape", "feature_width", "time_axis", "analysis_view",
               "target_shape", "model_visible_inputs",
               "numerical_preprocess_reference", "config_hash", "optimizer",
               "learning_rate", "weight_decay", "batch_size", "max_epochs",
               "actual_epochs", "actual_updates", "best_epoch",
               "selection_metric", "self_reconstruction_train",
               "self_reconstruction_val", "self_reconstruction_test",
               "representation_variance", "effective_rank",
               "fidelity_status", "fidelity_reason",
               "internal_normalization"):
        rec[_k] = summary.get(_k)
    rec["self_reconstruction_train"] = recon["train"]
    rec["self_reconstruction_val"] = recon["val"]
    rec["self_reconstruction_test"] = recon["test"]
    res_path = os.path.join(out_dir, f"object_result_{_safe_name(oid)}.json")
    _write_json(res_path, rec)
    return rec


def _baseline_mse_for_side(baseline, arrays, masks, input_shape):
    target = np.asarray(arrays, dtype=np.float64)
    n = target.shape[0]
    tf = target.reshape(n, -1)
    if masks is None or all(m is None for m in masks):
        valid = np.ones(tf.shape, dtype=bool)
    else:
        valid = np.stack([np.asarray(m, bool).reshape(-1) for m in masks])
    mean = np.asarray(baseline["mean"], dtype=np.float64)
    cnt = np.asarray(baseline["valid_count"], dtype=np.float64)
    usable = valid & ((cnt > 0) & np.isfinite(mean))[None, :]
    if not usable.any():
        return None
    diff = mean[None, :] - tf
    return float(np.mean((diff ** 2)[usable]))


def _old_comparison(args, oid, side_data, baseline):
    old_p = os.path.join(
        args.old_stage1_root, args.dataset, f"fold_{int(args.fold)}",
        "protocols", f"{_safe_name(args.protocol_key)}.json")
    if not os.path.exists(old_p):
        return {"available": False, "reason": "old_result_missing",
                "path": old_p}
    try:
        old = F._read_json(old_p)
        obj = (old.get("objects") or {}).get(oid)
        if not obj or not obj.get("evaluated"):
            return {"available": False, "reason": "old_object_not_evaluated",
                    "path": old_p}
        er = obj.get("encoder_reconstruction") or {}
        out = {
            "available": True,
            "old_representation_version": "legacy_global_latent_8_v0",
            "old_result_path": old_p,
            "old_latent_dim": (obj.get("encoder") or {}).get("latent_dim"),
            "old_best_epoch": (obj.get("encoder") or {}).get("best_epoch"),
            "splits": {},
        }
        for s in SIDES:
            old_mse = (er.get(s) or {}).get("mse")
            shape = np.asarray(side_data[s]["arrays"][0]).shape
            bmse = _baseline_mse_for_side(
                baseline, side_data[s]["arrays"], side_data[s]["masks"],
                shape)
            old_s = (None if old_mse is None or bmse is None or bmse <= 0
                     else float(1.0 - float(old_mse) / bmse))
            out["splits"][s] = {
                "old_mse": old_mse,
                "old_relative_l2_error":
                    (er.get(s) or {}).get("relative_l2_error"),
                "same_train_mean_baseline_mse": bmse,
                "old_self_recovery_S": old_s,
            }
        return out
    except Exception as exc:
        return {"available": False, "reason": f"old_read_error:{exc}"}


# ---------------------------------------------------------------------------
# Native adapted operator assertions + directed recovery
# ---------------------------------------------------------------------------
def native_adapted_relation_checks(args, cache, ids_by_side):
    need = ("field.load", "spatial.load_total", "time.field_mean")
    all_ids = [i for s in SIDES for i in ids_by_side[s]]
    items = {k: cache.get_items(k, all_ids) for k in need}
    out = {}
    # F -> L = masked spatial sum over valid active cells
    f_arrs, f_masks, _ = _clean_arrays(items["field.load"], all_ids)
    l_arrs, l_masks, _ = _clean_arrays(items["spatial.load_total"], all_ids)
    Fs = np.stack(f_arrs, axis=0).astype(np.float64)
    Fm = np.stack([np.ones_like(a, bool) if m is None else m
                   for a, m in zip(f_arrs, f_masks)], axis=0)
    Ls = np.stack(l_arrs, axis=0).astype(np.float64)
    Lm = np.stack([np.ones_like(a, bool) if m is None else m
                   for a, m in zip(l_arrs, l_masks)], axis=0)
    Lp = np.where(Fm, Fs, 0.0).sum(axis=(3, 4))
    val = Lm
    diff = Lp - Ls
    rel = float(np.linalg.norm(diff[val]) /
                max(np.linalg.norm(Ls[val]), 1e-12))
    maxabs = float(np.max(np.abs(diff[val]))) if val.any() else None
    out["F_to_L_adapted_masked_sum"] = {
        "formula": "L_l(t) = sum_{valid active cells} F_l(t,i,j)",
        "relative_l2_error": rel, "max_abs_error": maxabs,
        "n_valid_elements": int(val.sum()),
        "passed": bool(rel <= 1e-2),
    }
    # F -> Fbar = masked time mean per cell
    fb_arrs, _, _ = _clean_arrays(items["time.field_mean"], all_ids)
    Fbar = np.stack(fb_arrs, axis=0).astype(np.float64)
    cnt = Fm.sum(axis=1)  # [N,2,H,W]
    sm = np.where(Fm, Fs, 0.0).sum(axis=1)
    valid_cell = cnt > 0
    Fbp = sm / np.maximum(cnt, 1)
    diff2 = Fbp - Fbar
    rel2 = float(np.linalg.norm(diff2[valid_cell]) /
                 max(np.linalg.norm(Fbar[valid_cell]), 1e-12))
    maxabs2 = float(np.max(np.abs(diff2[valid_cell])))
    out["F_to_Fbar_adapted_masked_time_mean"] = {
        "formula": "Fbar_l(i,j) = mean_t over valid times F_l(t,i,j)",
        "relative_l2_error": rel2, "max_abs_error": maxabs2,
        "n_valid_elements": int(valid_cell.sum()),
        "passed": bool(rel2 <= 1e-2),
        "note": "adapted F uses FFT-resampled T=1024 sequence; small "
                "relative difference from native-time mean is recorded",
    }
    for k, v in out.items():
        if not v["passed"]:
            raise AssertionError(
                f"native adapted relation check failed: {k}: {v}")
    return out


def _build_rows(src_native, tgt_arrays, tgt_mask, src_time, tgt_time):
    N = int(src_native.shape[0])
    tgt = np.stack(tgt_arrays, axis=0).astype(np.float64)
    if tgt_mask is None or all(m is None for m in tgt_mask):
        mask_np = None
    else:
        mask_np = np.stack([np.asarray(m, bool) for m in tgt_mask], axis=0)
    if tgt_time:
        Tt = int(tgt.shape[1])
        tail = tgt.shape[2:]
        P = int(np.prod(tail)) if tail else 1
        if src_time:
            X = src_native.reshape(N * Tt, -1)
        else:
            X = np.repeat(src_native[:, None, :], Tt, axis=1).reshape(
                N * Tt, -1)
        Y = tgt.reshape(N * Tt, P)
        M = None if mask_np is None else mask_np.reshape(N * Tt, P)
        return {"X": X.astype(np.float64), "Y": Y, "M": M,
                "mode": "time", "N": N, "T": Tt, "P": P,
                "tail": tuple(int(x) for x in tail)}
    P = int(np.prod(tgt.shape[1:]))
    Y0 = tgt.reshape(N, P)
    M0 = None if mask_np is None else mask_np.reshape(N, P)
    if src_time:
        Tt = int(src_native.shape[1])
        X = src_native.reshape(N * Tt, -1)
        Y = np.repeat(Y0[:, None, :], Tt, axis=1).reshape(N * Tt, P)
        M = (None if M0 is None else
             np.repeat(M0[:, None, :], Tt, axis=1).reshape(N * Tt, P))
        return {"X": X.astype(np.float64), "Y": Y, "M": M,
                "mode": "time_to_static", "N": N, "T": Tt, "P": P,
                "tail": tuple(int(x) for x in tgt.shape[1:])}
    return {"X": src_native.reshape(N, -1).astype(np.float64), "Y": Y0,
            "M": M0, "mode": "static", "N": N, "T": None, "P": P,
            "tail": tuple(int(x) for x in tgt.shape[1:])}


def _pred_from_rows(pred_rows, info):
    P = info["P"]
    N = info["N"]
    if info["mode"] == "time":
        return pred_rows.reshape((N, info["T"], P)).reshape(
            (N, info["T"]) + info["tail"])
    if info["mode"] == "time_to_static":
        return pred_rows.reshape((N, info["T"], P)).mean(axis=1).reshape(
            (N,) + info["tail"])
    return pred_rows.reshape((N,) + info["tail"])


def _std_fit_predict_linear(train_rows, val_rows, test_rows, alpha=1e-2):
    mu = train_rows["X"].mean(axis=0)
    sd = train_rows["X"].std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    def _aug(X):
        Xs = (X - mu) / sd
        return np.concatenate([Xs, np.ones((Xs.shape[0], 1))],
                              axis=1)
    Xa_tr = _aug(train_rows["X"])
    D = Xa_tr.shape[1]
    reg = float(alpha) * np.eye(D)
    reg[-1, -1] = 0.0
    Ytr = train_rows["Y"]
    P = Ytr.shape[1]
    Mtr = train_rows["M"]
    W = np.zeros((D, P), dtype=np.float64)
    if Mtr is None or bool(Mtr.all()):
        A = Xa_tr.T @ Xa_tr + reg
        W = np.linalg.solve(A, Xa_tr.T @ Ytr)
    else:
        groups = OrderedDict()
        for p in range(P):
            key = Mtr[:, p].tobytes()
            groups.setdefault(key, []).append(p)
        for key, cols in groups.items():
            rows = Mtr[:, cols[0]]
            Xr = Xa_tr[rows]
            A = Xr.T @ Xr + reg
            Yr = Ytr[np.ix_(rows, cols)]
            W[:, cols] = np.linalg.solve(A, Xr.T @ Yr)
    def _predict(rows):
        return _aug(rows["X"]) @ W
    return {
        "preprocess": {"x_mean": mu.tolist(), "x_std": sd.tolist(),
                       "fitted_on": "source_train_rows_only",
                       "alpha": float(alpha)},
        "W": W,
        "n_parameters": int(D * P),
        "predict": _predict,
    }


def _mlp_train_predict(train_rows, val_rows, test_rows, *, hidden=32,
                       steps=150, batch_size=2048, lr=1e-3, wd=1e-4,
                       seed=0, device="cpu", eval_every=25):
    Xtr = train_rows["X"]
    Ytr = train_rows["Y"]
    Mtr = train_rows["M"]
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    # fixed source-train scalar target scale (reversible)
    if Mtr is not None and not bool(Mtr.all()):
        yvals = Ytr[Mtr]
    else:
        yvals = Ytr.reshape(-1)
    ymean = float(np.mean(yvals))
    ystd = float(np.std(yvals))
    if not np.isfinite(ystd) or ystd <= 1e-8:
        ystd = 1.0
    D = int(Xtr.shape[1])
    P = int(Ytr.shape[1])
    def _xn(X):
        return ((X - mu) / sd).astype(np.float32)
    def _yn(Y):
        return ((Y - ymean) / ystd).astype(np.float32)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = nn.Sequential(
        nn.Linear(D, int(hidden)), nn.ReLU(inplace=True),
        nn.Linear(int(hidden), P)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr),
                            weight_decay=float(wd))
    Xtr_s = torch.as_tensor(_xn(Xtr))
    Ytr_s = torch.as_tensor(_yn(Ytr))
    Mtr_t = (None if Mtr is None else
             torch.as_tensor(Mtr.astype(np.float32)))
    Xva_s = torch.as_tensor(_xn(val_rows["X"]))
    Yva_s = torch.as_tensor(_yn(val_rows["Y"]))
    Mva_t = (None if val_rows["M"] is None else
             torch.as_tensor(val_rows["M"].astype(np.float32)))
    n_rows = int(Xtr_s.shape[0])
    rng = np.random.RandomState(int(seed))
    def _eval_loss(Xs, Ys, Ms):
        model.eval()
        tot, den = 0.0, 0.0
        with torch.no_grad():
            for s in range(0, int(Xs.shape[0]), int(batch_size)):
                e = min(int(Xs.shape[0]), s + int(batch_size))
                pred = model(Xs[s:e].to(device))
                err = (pred - Ys[s:e].to(device)) ** 2
                if Ms is not None:
                    m = Ms[s:e].to(device)
                    tot += float((err * m).sum().item())
                    den += float(m.sum().item())
                else:
                    tot += float(err.sum().item())
                    den += float(err.numel())
        model.train()
        return tot / max(den, 1.0)
    best_val = _eval_loss(Xva_s, Yva_s, Mva_t)
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    actual_updates = 0
    for step in range(1, int(steps) + 1):
        model.train()
        idx = rng.randint(0, n_rows, size=int(batch_size))
        xb = Xtr_s[idx].to(device)
        yb = Ytr_s[idx].to(device)
        opt.zero_grad()
        pred = model(xb)
        err = (pred - yb) ** 2
        if Mtr_t is not None:
            mb = Mtr_t[idx].to(device)
            loss = (err * mb).sum() / mb.sum().clamp_min(1.0)
        else:
            loss = err.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        actual_updates += 1
        if step % int(eval_every) == 0 or step == int(steps):
            vl = _eval_loss(Xva_s, Yva_s, Mva_t)
            if np.isfinite(vl) and vl < best_val - 1e-12:
                best_val = vl
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    def _predict(rows):
        Xs = torch.as_tensor(_xn(rows["X"]))
        outs = []
        with torch.no_grad():
            for s in range(0, int(Xs.shape[0]), int(batch_size)):
                e = min(int(Xs.shape[0]), s + int(batch_size))
                outs.append(model(Xs[s:e].to(device)).detach().cpu().numpy())
        out = np.concatenate(outs, axis=0) if outs else np.zeros(
            (0, P), dtype=np.float32)
        return out.astype(np.float64) * ystd + ymean
    return {
        "model": model,
        "preprocess": {"x_mean": mu.tolist(), "x_std": sd.tolist(),
                       "y_mean": ymean, "y_std": ystd,
                       "fitted_on": "source_train_rows_only"},
        "config": {"arch": "small_mlp", "hidden": int(hidden),
                   "steps": int(steps), "batch_size": int(batch_size),
                   "lr": float(lr), "weight_decay": float(wd),
                   "seed": int(seed), "grad_clip": 5.0},
        "actual_updates": int(actual_updates),
        "best_step": int(best_step),
        "best_val_scaled_mse": float(best_val),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "predict": _predict,
    }


def directed_recovery_pair(args, object_results, encoders, cache,
                           src_oid, tgt_oid, protocol):
    ids_by_side = {s: [str(x) for x in
                       protocol["splits"][s]["instance_ids"]] for s in SIDES}
    all_ids = [i for s in SIDES for i in ids_by_side[s]]
    src_items = cache.get_items(src_oid, all_ids)
    tgt_items = cache.get_items(tgt_oid, all_ids)
    tgt_arrays, tgt_masks, _ = _clean_arrays(tgt_items, all_ids)
    # split target arrays/masks
    tgt_split = {}
    pos = {iid: i for i, iid in enumerate(all_ids)}
    for s in SIDES:
        idx = [pos[i] for i in ids_by_side[s]]
        tgt_split[s] = {
            "arrays": [tgt_arrays[i] for i in idx],
            "masks": [tgt_masks[i] for i in idx],
            "ids": ids_by_side[s],
        }
    tgt_shape = tuple(np.asarray(tgt_split["train"]["arrays"][0]).shape)
    tgt_template = object_results[tgt_oid]["template"]
    src_template = object_results[src_oid]["template"]
    tgt_time = tgt_template in ("SpatioTemporalEncoder", "TimeCurveEncoder")
    src_time = src_template in ("SpatioTemporalEncoder", "TimeCurveEncoder")
    baseline = ENC.fit_train_mean_baseline(
        tgt_split["train"]["arrays"], tgt_split["train"]["masks"], tgt_shape)
    enc_src = encoders[src_oid]
    src_split = {}
    for s in SIDES:
        idx = [pos[i] for i in ids_by_side[s]]
        arrs = [src_items[ids_by_side[s][j]]["array"] for j in range(
            len(ids_by_side[s]))]
        # clean source arrays as well
        cleaned, _, _ = _clean_arrays(src_items, ids_by_side[s])
        src_split[s] = cleaned
    src_native = {}
    for s in SIDES:
        z = enc_src.encode_latent_batch(src_split[s])
        if src_time:
            T = enc_src.latent_shape[0]
            z = z.reshape((len(ids_by_side[s]),) + tuple(enc_src.latent_shape))
        else:
            z = z.reshape(len(ids_by_side[s]), -1)
        src_native[s] = z
    rows = {}
    for s in SIDES:
        rows[s] = _build_rows(
            src_native[s], tgt_split[s]["arrays"], tgt_split[s]["masks"],
            src_time, tgt_time)
    lin = _std_fit_predict_linear(
        rows["train"], rows["val"], rows["test"],
        alpha=float(args.linear_alpha))
    mlp = _mlp_train_predict(
        rows["train"], rows["val"], rows["test"],
        hidden=int(args.mlp_hidden), steps=int(args.mlp_steps),
        batch_size=int(args.mlp_batch_size), lr=1e-3, wd=1e-4, seed=0,
        device=args.device, eval_every=25)
    def _score(head):
        out = {}
        for s in SIDES:
            pred_rows = head["predict"](rows[s])
            pred = _pred_from_rows(pred_rows, rows[s])
            target_stack = np.stack(tgt_split[s]["arrays"], axis=0)
            mask_stack = (None if all(m is None for m in tgt_split[s]["masks"])
                          else np.stack(tgt_split[s]["masks"], axis=0))
            m = ENC._self_recovery_stats(
                pred, target_stack, mask_stack, baseline,
                is_binary=False, logits=None)
            out[s] = m
        return out
    lin_metrics = _score(lin)
    mlp_metrics = _score(mlp)
    return {
        "source": src_oid, "target": tgt_oid,
        "source_template": src_template,
        "target_template": tgt_template,
        "source_time_axis": bool(src_time),
        "target_time_axis": bool(tgt_time),
        "source_feature_dim": int(src_native["train"].shape[-1]),
        "target_shape": list(tgt_shape),
        "row_modes": {s: rows[s]["mode"] for s in SIDES},
        "target_n_rows": {s: int(rows[s]["X"].shape[0]) for s in SIDES},
        "target_train_mean_baseline_mse": {
            s: (None if (tgt_split[s]["masks"] is not None and all(
                m is None for m in tgt_split[s]["masks"])) else None)
            for s in SIDES},
        "linear": {
            "head": ("time_aligned_linear_ridge_then_time_mean"
                     if (src_time and not tgt_time) else
                     ("time_aligned_linear_ridge" if tgt_time else
                      "static_linear_ridge")),
            "alpha": float(args.linear_alpha),
            "n_parameters": int(lin["n_parameters"]),
            "preprocess": lin["preprocess"],
            "metrics": lin_metrics,
        },
        "mlp": {
            "head": ("time_aligned_mlp_then_time_mean"
                     if (src_time and not tgt_time) else
                     ("time_aligned_mlp" if tgt_time else "static_mlp")),
            "config": mlp["config"],
            "actual_updates": mlp["actual_updates"],
            "best_step": mlp["best_step"],
            "best_val_scaled_mse": mlp["best_val_scaled_mse"],
            "n_parameters": int(mlp["n_parameters"]),
            "preprocess": mlp["preprocess"],
            "metrics": mlp_metrics,
        },
    }


def assemble(args, out_dir):
    cache = F.AdaptedCache(args.cache_dir)
    binding = F._split_binding_info(
        args.dataset, args.project_root, split_dir=args.split_dir)
    protocols = F.build_formal_protocols_for_fold(
        binding, int(args.fold), args.dataset)
    prec = next(p for p in protocols
                if p["protocol_key"] == args.protocol_key)
    protocol = prec["protocol"]
    objects = list(args.objects)
    object_results = {}
    encoders = {}
    for oid in objects:
        p = os.path.join(out_dir, f"object_result_{_safe_name(oid)}.json")
        if os.path.exists(p):
            object_results[oid] = F._read_json(p)
        ep = os.path.join(out_dir, f"encoder_{_safe_name(oid)}.pt")
        if os.path.exists(ep):
            enc, payload = _load_cal_encoder(ep, args.device)
            encoders[oid] = enc
    if not all(oid in object_results for oid in objects):
        missing = [o for o in objects if o not in object_results]
        print(json.dumps({"assemble_status": "missing_objects",
                          "missing": missing}, ensure_ascii=False))
        return None
    ids_by_side = {s: [str(x) for x in
                       protocol["splits"][s]["instance_ids"]] for s in SIDES}
    native_checks = native_adapted_relation_checks(
        args, cache, ids_by_side)
    pairs = [
        ("field.load", "spatial.load_total"),
        ("spatial.load_total", "field.load"),
        ("field.load", "time.field_mean"),
        ("time.field_mean", "field.load"),
    ]
    directed = OrderedDict()
    need_enc = {a for pair in pairs for a in pair}
    if all(k in encoders for k in need_enc):
        for src, tgt in pairs:
            key = f"Z_{src}->{tgt}"
            directed[key] = directed_recovery_pair(
                args, object_results, encoders, cache, src, tgt, protocol)
    else:
        directed["status"] = "missing_encoders"
    payload = {
        "schema": "tactile_per_timestep_128_v1_calibration/v1",
        "dataset": args.dataset,
        "fold": int(args.fold),
        "protocol_key": args.protocol_key,
        "representation_version": ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1,
        "analysis_view": "ordered_flatten",
        "encoder_config": F.FORMAL_ENCODER_CONFIG_PER_TIMESTEP_128_V1,
        "split_hash": protocol.get("split_hash"),
        "split_hashes": {s: F._sha256_json(ids_by_side[s]) for s in SIDES},
        "objects": ordered_dict_sorted(object_results, objects),
        "native_adapted_relation_checks": native_checks,
        "directed_recovery_positive_controls": directed,
        "old_results_untouched": True,
        "old_results_note": (
            "legacy 8-dim results are read only for comparison; they retain "
            "their actual config and are not mixed into new-version summaries"),
    }
    _write_json(os.path.join(out_dir, "calibration.json"), payload)
    readme = render_readme(payload, objects)
    with open(os.path.join(out_dir, "README_calibration.md"), "w",
              encoding="utf-8") as f:
        f.write(readme)
    print(json.dumps({"assemble_status": "ok",
                      "calibration_json": os.path.join(
                          out_dir, "calibration.json"),
                      "readme": os.path.join(
                          out_dir, "README_calibration.md")},
                     ensure_ascii=False, indent=2))
    return payload


def ordered_dict_sorted(d, keys):
    return OrderedDict((k, d[k]) for k in keys if k in d)


def render_readme(payload, objects):
    lines = []
    lines.append("# per_timestep_128_v1 calibration "
                 f"({payload['dataset']} fold {payload['fold']}, "
                 f"{payload['protocol_key']})\n")
    lines.append("Authoritative docs: 03_信息空间分析与实验评价.md §2; "
                 "implementation fields: 信息空间分析_输出字段与验收.md §2.1.\n")
    lines.append(
        "Internal normalization registration: encoder/decoder layers use "
        "`torch.nn.GroupNorm` (`ENC.INTERNAL_NORMALIZATION_REGISTRATION`; "
        "internal per-sample layer normalization only, not input "
        "preprocessing and not a Stage-2 explicit scale-removal "
        "treatment).\n")
    lines.append("## Self-recovery (source-train element-mean baseline)\n")
    lines.append("| object | split | n | MSE | relative-L2 | baseline MSE | "
                 "S | status |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for oid in objects:
        r = (payload["objects"] or {}).get(oid)
        if not r or r.get("status") != "evaluated":
            lines.append(f"| {oid} | - | - | - | - | - | - | "
                         f"{r.get('status') if r else 'missing'} |")
            continue
        for s in SIDES:
            m = (r.get("self_recovery") or {}).get(s) or {}
            lines.append(
                f"| {oid} | {s} | {r['n_ids'][s]} | "
                f"{_fmt(m.get('mse'))} | "
                f"{_fmt(m.get('relative_l2_error'))} | "
                f"{_fmt(m.get('train_mean_baseline_mse'))} | "
                f"{_fmt(m.get('self_recovery_S'))} | "
                f"{m.get('self_recovery_status')} |")
    lines.append("\n## Representation diagnostics and training\n")
    lines.append("| object | template | latent_shape | sample var | "
                 "temporal var | sample dist | eff rank | epochs/updates | "
                 "best epoch | fidelity |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for oid in objects:
        r = (payload["objects"] or {}).get(oid)
        if not r or r.get("status") != "evaluated":
            continue
        d = (r.get("representation_diagnostics") or {}).get("train") or {}
        lines.append(
            f"| {oid} | {r.get('template')} | {r.get('latent_shape')} | "
            f"{_fmt(d.get('sample_variance_mean'))} | "
            f"{_fmt(d.get('temporal_variance_mean'))} | "
            f"{_fmt(d.get('sample_distance_mean'))} | "
            f"{_fmt(d.get('effective_rank'))} | "
            f"{r.get('actual_epochs')}/{r.get('actual_updates')} | "
            f"{r.get('best_epoch')} | {r.get('fidelity_status')} |")
    lines.append("\n## Old 8-dim comparison (same adapted targets/splits)\n")
    lines.append("| object | split | old MSE | old S (new baseline) | "
                 "new S |")
    lines.append("|---|---|---|---|---|")
    for oid in objects:
        r = (payload["objects"] or {}).get(oid)
        if not r or r.get("status") != "evaluated":
            continue
        old = r.get("old_8dim_comparison") or {}
        for s in SIDES:
            o = (old.get("splits") or {}).get(s) or {}
            m = (r.get("self_recovery") or {}).get(s) or {}
            lines.append(
                f"| {oid} | {s} | {_fmt(o.get('old_mse'))} | "
                f"{_fmt(o.get('old_self_recovery_S'))} | "
                f"{_fmt(m.get('self_recovery_S'))} |")
    lines.append("\n## Native adapted relation checks\n")
    for k, v in (payload.get("native_adapted_relation_checks") or {}).items():
        lines.append(f"- **{k}**: relative_l2={_fmt(v.get('relative_l2_error'))}, "
                     f"max_abs={_fmt(v.get('max_abs_error'))}, "
                     f"passed={v.get('passed')}")
    lines.append("\n## Directed recovery positive controls (same S formula)\n")
    lines.append("| pair | head | split | S | MSE | relative-L2 | "
                 "baseline MSE | status |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for key, pair in (payload.get(
            "directed_recovery_positive_controls") or {}).items():
        if not isinstance(pair, dict):
            continue
        for head in ("linear", "mlp"):
            h = pair.get(head) or {}
            for s in SIDES:
                m = (h.get("metrics") or {}).get(s) or {}
                lines.append(
                    f"| {key} | {head} | {s} | "
                    f"{_fmt(m.get('self_recovery_S'))} | "
                    f"{_fmt(m.get('mse'))} | "
                    f"{_fmt(m.get('relative_l2_error'))} | "
                    f"{_fmt(m.get('train_mean_baseline_mse'))} | "
                    f"{m.get('self_recovery_status')} |")
    lines.append("\n## Notes\n")
    lines.append("- `representation_version=per_timestep_128_v1`; time "
                 "series Z is `[B,T,128]` and analysis view is "
                 "`ordered_flatten` (`[B,T*128]`); static Z is `[B,128]`; "
                 "lowdim is identity `[B,d_k]`.")
    lines.append("- Encoder fitting used the source-train split only, source-"
                 "val reconstruction loss for early stopping (patience 20, "
                 "max epochs 200), AdamW lr=1e-3 weight_decay=1e-4 batch=16, "
                 "seed=0, grad clip 5; no labels used for encoder fitting.")
    lines.append("- S uses the source-train per-element valid mean as the "
                 "shared baseline across splits; negative S is kept; zero "
                 "baseline is marked not estimable.")
    lines.append("- Positive-control heads operate on full time-aligned "
                 "frozen Z (or static Z broadcast/mean across time), not a "
                 "global 128-d summary.")
    return "\n".join(lines) + "\n"


def _fmt(v):
    if v is None:
        return "-"
    try:
        fv = float(v)
    except Exception:
        return str(v)
    if not math.isfinite(fv):
        return str(v)
    if abs(fv) >= 1e4 or (0 < abs(fv) < 1e-3):
        return f"{fv:.3e}"
    return f"{fv:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--dataset", default="TactileSelfAction")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--protocol_key", default="task_loso")
    ap.add_argument("--objects", nargs="+", default=list(DEFAULT_OBJECTS))
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--cache_root", default=None)
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--old_stage1_root", default=None)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--early_stop_patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--linear_alpha", type=float, default=1e-2)
    ap.add_argument("--mlp_hidden", type=int, default=32)
    ap.add_argument("--mlp_steps", type=int, default=150)
    ap.add_argument("--mlp_batch_size", type=int, default=2048)
    ap.add_argument("--no_assemble", action="store_true")
    ap.add_argument("--assemble_only", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.project_root or SD.DEFAULT_PROJECT_ROOT)
    args.project_root = root
    args.device = _parse_device(args.device)
    args.split_dir = (args.split_dir if (args.split_dir and
                                        os.path.isabs(args.split_dir))
                      else os.path.join(root, args.split_dir or
                                        DEFAULT_SPLIT_DIR))
    cache_root = (args.cache_root if (args.cache_root and
                                      os.path.isabs(args.cache_root))
                  else os.path.join(root, args.cache_root or
                                    DEFAULT_CACHE_ROOT))
    args.cache_dir = os.path.join(cache_root, args.dataset)
    args.old_stage1_root = (
        args.old_stage1_root if (args.old_stage1_root and
                                 os.path.isabs(args.old_stage1_root))
        else os.path.join(root, args.old_stage1_root or
                          DEFAULT_OLD_STAGE1_ROOT))
    out_dir = (args.output_dir if (args.output_dir and
                                   os.path.isabs(args.output_dir))
               else os.path.join(root, args.output_dir or
                                 DEFAULT_OUTPUT_CAL))
    args.output_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    if args.assemble_only:
        assemble(args, out_dir)
        return
    enc_cfg = copy.deepcopy(F.FORMAL_ENCODER_CONFIG_PER_TIMESTEP_128_V1)
    enc_cfg.update({
        "max_epochs": int(args.max_epochs),
        "early_stop_patience": int(args.early_stop_patience),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
    })
    cache = F.AdaptedCache(args.cache_dir)
    binding = F._split_binding_info(
        args.dataset, root, split_dir=args.split_dir)
    protocols = F.build_formal_protocols_for_fold(
        binding, int(args.fold), args.dataset)
    prec = next(p for p in protocols
                if p["protocol_key"] == args.protocol_key)
    protocol = prec["protocol"]
    for oid in args.objects:
        print(json.dumps({"calibration_train_start": oid}, ensure_ascii=False),
              flush=True)
        res = train_one_object(args, cache, protocol, oid, enc_cfg, out_dir)
        print(json.dumps({
            "calibration_train_done": oid,
            "status": res.get("status"),
            "actual_epochs": res.get("actual_epochs"),
            "best_epoch": res.get("best_epoch"),
            "S": {s: (res.get("self_recovery") or {}).get(
                s, {}).get("self_recovery_S") for s in SIDES}
            if res.get("status") == "evaluated" else None,
            "fidelity": res.get("fidelity_status"),
            "elapsed_sec": res.get("elapsed_sec"),
        }, ensure_ascii=False), flush=True)
    if not args.no_assemble:
        assemble(args, out_dir)


if __name__ == "__main__":
    main()
