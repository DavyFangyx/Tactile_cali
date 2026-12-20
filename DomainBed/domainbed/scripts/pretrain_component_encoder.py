#!/usr/bin/env python3
"""Mask-weighted self-reconstruction pretraining of component encoders E_k/D_k.

Uses only X_k and validity mask V_k (no action/subject labels):
  continuous  : masked MSE or Huber
  binary      : masked BCE-with-logits
  event_time  : masked L1/Huber on valid events only

Uses the shared split spec (reconstruction train = all env in-splits,
validation = all env out-splits; grouped by session, no leakage).
Saves per-component encoder (and decoder) checkpoints, index.json, config and
JSONL training log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from domainbed import tactile_components as TC
from domainbed import networks
from domainbed.lib import splits


def _save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def resolve_train_val_indices(split_spec, fold=None, all_data_diagnostic=False):
    """Resolve pretraining train/val indices with leak-safe default.

    Formal LOSO mode requires an explicit outer ``fold``: train uses only the
    non-test environments' in-splits and validation their out-splits, so the
    test environment's subjects are excluded entirely.  Pooled all-environment
    training is only available via the explicitly-named non-official
    diagnostic flag ``all_data_diagnostic=True``.
    """
    if all_data_diagnostic:
        if fold is not None:
            raise ValueError(
                "--all_data_diagnostic cannot be combined with --fold")
        train, val = splits.reconstruction_indices(split_spec, fold_idx=None)
        return train, val, {
            "training_mode": "all_data_diagnostic_non_official",
            "formal_loso": False,
            "fold": None,
            "test_env": None,
            "excluded_test_env_name": None,
            "leaks_test_env": True,
        }
    if fold is None:
        raise ValueError(
            "Formal LOSO pretraining requires --fold K so the outer test "
            "environment/subjects are excluded from encoder training and "
            "model selection. Pooled all-environment training is only "
            "available with explicit --all_data_diagnostic (non-official "
            "diagnostic; leaks test subjects).")
    train, val = splits.fold_reconstruction_indices(split_spec, int(fold))
    f = splits.get_fold(split_spec, int(fold))
    test_env = int(f["test_env"])
    return train, val, {
        "training_mode": "loso_fold",
        "formal_loso": True,
        "fold": int(fold),
        "test_env": test_env,
        "excluded_test_env_name": split_spec["envs"][test_env]["env_name"],
        "leaks_test_env": False,
    }


def masked_reconstruction_loss(pred, target, valid, kind,
                               continuous_loss="huber", huber_delta=1.0):
    """Mask-weighted reconstruction loss (mask=V_k; invalid entries ignored)."""
    valid = valid.to(torch.bool)
    n_valid = valid.sum()
    if kind == "binary":
        logits = pred[valid].float()
        tgt = target[valid].float()
        if tgt.numel() == 0:
            return pred.sum() * 0.0, 0
        loss = F.binary_cross_entropy_with_logits(logits, tgt, reduction="mean")
        return loss, int(tgt.numel())
    if kind == "event_time":
        p = pred[valid].float()
        t = target[valid].float()
        if t.numel() == 0:
            return pred.sum() * 0.0, 0
        if continuous_loss == "l1":
            loss = F.l1_loss(p, t, reduction="mean")
        else:
            loss = F.smooth_l1_loss(p, t, reduction="mean", beta=huber_delta)
        return loss, int(t.numel())
    # continuous
    p = pred[valid].float()
    t = target[valid].float()
    if t.numel() == 0:
        return pred.sum() * 0.0, 0
    if continuous_loss == "mse":
        loss = F.mse_loss(p, t, reduction="mean")
    else:
        loss = F.smooth_l1_loss(p, t, reduction="mean", beta=huber_delta)
    return loss, int(t.numel())


def _batch_tensors(cache, cid, idx, device):
    X, V = cache.get_component(cid, idx, with_valid=True)
    xt = torch.from_numpy(np.ascontiguousarray(X)).to(device)
    vt = torch.from_numpy(np.ascontiguousarray(V)).to(device)
    xt = xt.float()
    if cache.spec(cid).get("kind") == "binary":
        xt = xt.float()
    return xt, vt


@torch.no_grad()
def _eval_loss(cache, cid, enc, dec, indices, spec, args, device,
               batch_size=64):
    enc.eval()
    dec.eval()
    kind = spec["kind"]
    total_loss, total_n = 0.0, 0
    for s in range(0, len(indices), batch_size):
        idx = indices[s:s + batch_size]
        xt, vt = _batch_tensors(cache, cid, idx, device)
        pred = dec(enc(xt))
        loss, n = masked_reconstruction_loss(
            pred, xt, vt, kind, args.continuous_loss, args.huber_delta)
        if n > 0:
            total_loss += float(loss.item()) * n
            total_n += n
    enc.train()
    dec.train()
    return (total_loss / total_n if total_n > 0 else float("nan")), total_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", default=None,
                    help="Prepared component cache dir "
                         "(<out_dir>/<Dataset>_components)")
    ap.add_argument("--data_dir", default=None,
                    help="Parent dir containing <Dataset>_components")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--split_file", default=None,
                    help="Shared split spec JSON; otherwise generated & saved")
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--lowdim_encoder", choices=["mlp", "identity"],
                    default="mlp")
    ap.add_argument("--continuous_loss", choices=["huber", "mse", "l1"],
                    default="huber")
    ap.add_argument("--huber_delta", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None,
                    help="Max optimizer steps per component (smoke)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target_scale", choices=["none", "train_std"],
                    default="none",
                    help="Optional fixed train-set scalar scaling; recorded in config")
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None,
                    help="Outer LOSO fold K: train/val use only non-test "
                         "source environments for this fold (test env "
                         "excluded). Required unless --all_data_diagnostic.")
    ap.add_argument("--all_data_diagnostic", action="store_true",
                    help="NON-OFFICIAL diagnostic mode: pool all envs "
                         "(including the evaluated test subject); not valid "
                         "for formal LOSO evaluation. Explicitly recorded in "
                         "outputs.")
    args = ap.parse_args()

    if args.fold is None and not args.all_data_diagnostic:
        raise SystemExit(
            "Formal LOSO pretraining requires --fold K (isolates the outer "
            "test environment/subjects). For non-official pooled diagnostic "
            "training pass --all_data_diagnostic explicitly.")
    if args.fold is not None and args.all_data_diagnostic:
        raise SystemExit("--fold and --all_data_diagnostic are mutually "
                         "exclusive")
    if args.components_dir is None:
        if not (args.data_dir and args.dataset):
            raise SystemExit("Specify --components_dir or --data_dir+--dataset")
        args.components_dir = os.path.join(
            args.data_dir, f"{args.dataset}_components")
    cache = TC.ComponentCache(args.components_dir)
    dataset = cache.dataset
    if args.out_dir:
        out_dir = args.out_dir
    else:
        enc_root = os.path.join(args.components_dir, "pretrained_encoders")
        if args.all_data_diagnostic:
            out_dir = os.path.join(enc_root, "all_data_diagnostic_non_official")
        else:
            out_dir = os.path.join(enc_root, f"fold{int(args.fold)}")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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
    train_idx, val_idx, split_usage = resolve_train_val_indices(
        split_spec, fold=args.fold,
        all_data_diagnostic=args.all_data_diagnostic)
    splits.validate_no_group_leakage(split_spec, cache.meta)
    if len(train_idx) == 0:
        raise ValueError("Empty reconstruction train split")
    if len(val_idx) == 0:
        raise ValueError(
            "Empty reconstruction validation split (out-split closed). "
            "Use a cache with >=2 sessions per env or a custom split file.")
    if args.max_train:
        train_idx = train_idx[:args.max_train]
    if args.max_val:
        val_idx = val_idx[:args.max_val]
    split_usage["n_train"] = len(train_idx)
    split_usage["n_val"] = len(val_idx)
    print(f"pretrain {dataset}: {len(train_idx)} train / {len(val_idx)} val "
          f"windows, mode={split_usage['training_mode']}, "
          f"fold={split_usage['fold']}, split_hash={split_spec['hash'][:12]}")

    ids = list(args.components) if args.components else \
        list(cache.manifest.get("selected_components",
                                cache.component_ids))
    hparams = {
        "tactile_component_latent_dim": args.latent_dim,
        "tactile_lowdim_encoder": args.lowdim_encoder,
    }
    index = {
        "dataset": dataset,
        "split_file": split_path,
        "split_hash": split_spec["hash"],
        "latent_dim": args.latent_dim,
        "lowdim_encoder": args.lowdim_encoder,
        "training_mode": split_usage["training_mode"],
        "formal_loso": split_usage["formal_loso"],
        "fold": split_usage["fold"],
        "test_env": split_usage["test_env"],
        "excluded_test_env_name": split_usage["excluded_test_env_name"],
        "test_env_name": split_usage["excluded_test_env_name"],
        "env_names": list(split_spec.get("env_names", [])),
        "leaks_test_env": split_usage["leaks_test_env"],
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "components": {},
    }
    combined = {"dataset": dataset, "latent_dim": args.latent_dim,
                "components": {}}
    log_path = os.path.join(out_dir, "train_log.jsonl")
    log_f = open(log_path, "w", encoding="utf-8")

    for cid in ids:
        spec = dict(cache.spec(cid))
        spec["component_id"] = cid
        spec["params"] = dict(spec.get("params", {}))
        if spec.get("output_config") == "low_dim":
            spec["params"]["encoder_type"] = args.lowdim_encoder
        kind = spec["kind"]
        enc = networks.build_component_encoder(
            spec, latent_dim=args.latent_dim, hparams=hparams).to(device)
        dec = networks.ComponentDecoder(
            spec, latent_dim=args.latent_dim, hparams=hparams).to(device)
        params = list(enc.parameters()) + list(dec.parameters())
        opt = torch.optim.Adam(params, lr=args.lr,
                               weight_decay=args.weight_decay) \
            if params else None

        # optional fixed train-set scalar scaling (recorded; disabled default)
        target_scale = None
        if args.target_scale == "train_std" and kind == "continuous":
            vals = []
            sub = train_idx[:min(len(train_idx), 512)]
            xs, vs = cache.get_component(cid, sub, with_valid=True)
            vv = np.asarray(vs, dtype=bool)
            if vv.any():
                target_scale = float(np.std(np.asarray(xs, np.float32)[vv]))
                if not np.isfinite(target_scale) or target_scale <= 1e-8:
                    target_scale = 1.0
            else:
                target_scale = 1.0

        t0 = time.time()
        global_step = 0
        step_losses = []
        enc.train()
        dec.train()
        for epoch in range(args.epochs):
            perm = np.random.permutation(train_idx)
            for s in range(0, len(perm), args.batch_size):
                if args.max_steps is not None and global_step >= args.max_steps:
                    break
                batch_idx = perm[s:s + args.batch_size]
                xt, vt = _batch_tensors(cache, cid, batch_idx, device)
                target = xt
                if target_scale is not None:
                    target = xt / target_scale
                    vt_use = vt
                else:
                    vt_use = vt
                if opt is not None:
                    opt.zero_grad()
                pred = dec(enc(xt))
                if target_scale is not None:
                    pred_loss = pred / target_scale
                else:
                    pred_loss = pred
                loss, n_valid = masked_reconstruction_loss(
                    pred_loss, target, vt_use, kind,
                    args.continuous_loss, args.huber_delta)
                if opt is not None and torch.is_tensor(loss) and loss.requires_grad:
                    loss.backward()
                    opt.step()
                global_step += 1
                lv = float(loss.detach().item())
                step_losses.append(lv)
                rec = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "component": cid, "epoch": epoch, "step": global_step,
                    "loss": lv, "n_valid": int(n_valid),
                    "kind": kind, "continuous_loss": args.continuous_loss,
                }
                log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log_f.flush()
                if args.max_steps is not None and global_step >= args.max_steps:
                    break
            if args.max_steps is not None and global_step >= args.max_steps:
                break

        val_loss, val_n = _eval_loss(cache, cid, enc, dec, val_idx, spec,
                                     args, device, batch_size=args.batch_size)
        train_loss = float(np.mean(step_losses)) if step_losses else float("nan")
        safe = cid.replace("/", "_")
        fname = f"encoder_{safe}.pt"
        ckpt = {
            "component_id": cid,
            "spec": spec,
            "latent_dim": args.latent_dim,
            "lowdim_encoder": args.lowdim_encoder,
            "input_shape": spec["shape"],
            "kind": kind,
            "encoder_state_dict": enc.state_dict(),
            "decoder_state_dict": dec.state_dict(),
            "config": {
                "continuous_loss": args.continuous_loss,
                "huber_delta": args.huber_delta,
                "target_scale": target_scale,
                "target_scale_mode": args.target_scale,
                "lr": args.lr, "batch_size": args.batch_size,
                "epochs": args.epochs, "max_steps": args.max_steps,
            },
            "split_hash": split_spec["hash"],
            "split_file": split_path,
            "training_mode": split_usage["training_mode"],
            "formal_loso": split_usage["formal_loso"],
            "fold": split_usage["fold"],
            "test_env": split_usage["test_env"],
            "excluded_test_env_name": split_usage["excluded_test_env_name"],
            "leaks_test_env": split_usage["leaks_test_env"],
            "n_train": len(train_idx), "n_val": len(val_idx),
            "final_train_loss": train_loss,
            "final_val_loss": val_loss,
        }
        torch.save(ckpt, os.path.join(out_dir, fname))
        index["components"][cid] = {
            "file": fname,
            "component_id": cid,
            "latent_dim": args.latent_dim,
            "lowdim_encoder": args.lowdim_encoder,
            "spec": spec,
            "kind": kind,
            "n_train": len(train_idx), "n_val": len(val_idx),
            "final_train_loss": train_loss,
            "final_val_loss": val_loss,
        }
        combined["components"][cid] = {
            "encoder_state_dict": enc.state_dict(),
            "decoder_state_dict": dec.state_dict(),
            "latent_dim": args.latent_dim,
            "lowdim_encoder": args.lowdim_encoder,
            "spec": spec,
        }
        log_f.write(json.dumps({
            "component": cid, "epoch_end": args.epochs,
            "final_train_loss": train_loss, "final_val_loss": val_loss,
            "val_n_valid": int(val_n),
            "elapsed_s": round(time.time() - t0, 3),
        }, ensure_ascii=False) + "\n")
        log_f.flush()
        print(f"  {cid}: train={train_loss:.5g} val={val_loss:.5g} "
              f"({global_step} steps, {time.time() - t0:.1f}s)")

    log_f.close()
    torch.save(combined, os.path.join(out_dir, "encoders.pt"))
    _save_json(os.path.join(out_dir, "index.json"), index)
    _save_json(os.path.join(out_dir, "config.json"), {
        "args": vars(args),
        "dataset": dataset,
        "components_dir": os.path.abspath(args.components_dir),
        "split_file": split_path,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec["protocol"],
        "training_mode": split_usage["training_mode"],
        "formal_loso": split_usage["formal_loso"],
        "fold": split_usage["fold"],
        "test_env": split_usage["test_env"],
        "excluded_test_env_name": split_usage["excluded_test_env_name"],
        "test_env_name": split_usage["excluded_test_env_name"],
        "env_names": list(split_spec.get("env_names", [])),
        "leaks_test_env": split_usage["leaks_test_env"],
        "n_train": len(train_idx), "n_val": len(val_idx),
        "components": {
            cid: {
                "output_config": cache.spec(cid)["output_config"],
                "kind": cache.spec(cid)["kind"],
                "shape": cache.spec(cid)["shape"],
                "unit": cache.spec(cid)["unit"],
                "physical_group": cache.spec(cid)["physical_group"],
                "operator_chain": cache.spec(cid)["operator_chain"],
                "params": cache.spec(cid)["params"],
            } for cid in ids
        },
        "loss": {
            "continuous": args.continuous_loss,
            "huber_delta": args.huber_delta,
            "binary": "masked BCEWithLogits",
            "event_time": "masked L1/Huber on valid events only",
            "mask": "V_k from component cache",
        },
        "uses_labels_for_training": False,
        "encoder_frozen_at_save": True,
    })
    print(f"Saved encoders -> {out_dir}")


if __name__ == "__main__":
    main()
