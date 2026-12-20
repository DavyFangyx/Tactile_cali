#!/usr/bin/env python3
"""EMG Stage-1 mask-weighted self-reconstruction encoder pretraining.

Mirrors the shared component pretraining helper contract (same loss,
encoder/decoder template from ``networks.py``, split validation,
checkpoint/index/config schema and fold-isolation semantics) for the EMG
component cache.  Uses only component X_k and validity mask V_k; no
action/subject labels are used.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from domainbed import component_pretrain_utils as TPT
from domainbed import emg_components as EC
from domainbed import networks
from domainbed.lib import splits


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _architecture_record(args):
    return {
        "time_curve": {
            "class": "domainbed.networks.TimeCurveEncoder",
            "layers": [
                "Conv1d(in_channels=prod(shape[1:]), out=32, kernel=5, padding=2)",
                "GroupNorm(groups=4 if 32%4==0 else 1, channels=32)",
                "ReLU",
                "Conv1d(32,32,kernel=5,padding=2)",
                "GroupNorm(4,32)", "ReLU", "AdaptiveAvgPool1d(1)",
                f"Linear(32, {int(args.latent_dim)})"],
            "spectrum_axis": "explicit frequency axis k=0..500 (2 Hz grid) "
                             "for spec.*; native time axis n=0..999 for "
                             "wave/envelope components; complex spectrum "
                             "uses real/imag as 2 channels on axis1",
        },
        "low_dim": {
            "class": "domainbed.networks.LowDimEncoder",
            "encoder_type": args.lowdim_encoder,
            "hidden": int(args.lowdim_hidden),
            "layers": f"Linear(in_dim,{args.lowdim_hidden})->ReLU->"
                      f"Linear({args.lowdim_hidden},{args.latent_dim})"
            if args.lowdim_encoder == "mlp" else "identity",
        },
        "decoder": {
            "class": "domainbed.networks.ComponentDecoder",
            "layers": f"Linear(latent, max(latent,32))->ReLU->"
                      f"Linear(max(latent,32), flat_dim) reshaping to shape",
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", required=True)
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--lowdim_encoder", choices=["mlp", "identity"],
                    default="mlp")
    ap.add_argument("--lowdim_hidden", type=int, default=64)
    ap.add_argument("--continuous_loss", choices=["huber", "mse", "l1"],
                    default="huber")
    ap.add_argument("--huber_delta", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target_scale", choices=["none", "train_std"],
                    default="none")
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--all_data_diagnostic", action="store_true")
    args = ap.parse_args()

    if args.fold is None and not args.all_data_diagnostic:
        raise SystemExit(
            "Formal EMG pretraining requires --fold K (isolates the outer "
            "test split). For non-official pooled diagnostics pass "
            "--all_data_diagnostic explicitly.")
    if args.fold is not None and args.all_data_diagnostic:
        raise SystemExit("--fold and --all_data_diagnostic are mutually "
                         "exclusive")
    cache = EC.EMGComponentCache(args.components_dir)
    dataset = cache.dataset
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    split_spec = splits.load_split_spec(args.split_file)
    split_path = os.path.abspath(args.split_file)
    train_idx, val_idx, split_usage = TPT.resolve_train_val_indices(
        split_spec, fold=args.fold,
        all_data_diagnostic=args.all_data_diagnostic)
    splits.validate_no_group_leakage(split_spec, cache.meta)
    if len(train_idx) == 0:
        raise ValueError("Empty reconstruction train split")
    if len(val_idx) == 0:
        raise ValueError("Empty reconstruction validation split")
    if args.max_train:
        train_idx = train_idx[:args.max_train]
    if args.max_val:
        val_idx = val_idx[:args.max_val]
    split_usage["n_train"] = len(train_idx)
    split_usage["n_val"] = len(val_idx)
    fold_meta = None
    if args.fold is not None:
        f = splits.get_fold(split_spec, int(args.fold))
        fold_meta = {k: f.get(k) for k in (
            "fold", "test_env", "test_env_name", "validation_env_name",
            "test_subject", "validation_subject", "test_posture",
            "validation_posture", "fit_postures") if k in f}
    print(f"EMG pretrain {dataset}: {len(train_idx)} train / {len(val_idx)} "
          f"val windows, mode={split_usage['training_mode']}, "
          f"fold={split_usage['fold']}, split_hash={split_spec['hash'][:12]}",
          flush=True)

    ids = list(args.components) if args.components else list(
        cache.manifest.get("core_components", cache.component_ids))
    hparams = {
        "tactile_component_latent_dim": args.latent_dim,
        "tactile_lowdim_encoder": args.lowdim_encoder,
        "tactile_lowdim_hidden": args.lowdim_hidden,
        "emg_component_latent_dim": args.latent_dim,
    }
    index = {
        "dataset": dataset,
        "split_file": split_path,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "fold_metadata": fold_meta,
        "latent_dim": args.latent_dim,
        "lowdim_encoder": args.lowdim_encoder,
        "lowdim_hidden": args.lowdim_hidden,
        "training_mode": split_usage["training_mode"],
        "formal_loso": split_usage["formal_loso"],
        "fold": split_usage["fold"],
        "test_env": split_usage["test_env"],
        "excluded_test_env_name": split_usage["excluded_test_env_name"],
        "test_env_name": split_usage["excluded_test_env_name"],
        "env_names": list(split_spec.get("env_names", [])),
        "leaks_test_env": split_usage["leaks_test_env"],
        "n_train": len(train_idx), "n_val": len(val_idx),
        "components": {},
    }
    combined = {"dataset": dataset, "latent_dim": args.latent_dim,
                "components": {}}
    log_path = os.path.join(args.out_dir, "train_log.jsonl")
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
                xt, vt = TPT._batch_tensors(cache, cid, batch_idx, device)
                target = xt / target_scale if target_scale is not None else xt
                if opt is not None:
                    opt.zero_grad()
                pred = dec(enc(xt))
                pred_loss = pred / target_scale if target_scale is not None \
                    else pred
                loss, n_valid = TPT.masked_reconstruction_loss(
                    pred_loss, target, vt, kind, args.continuous_loss,
                    args.huber_delta)
                if opt is not None and torch.is_tensor(loss) and \
                        loss.requires_grad:
                    loss.backward()
                    opt.step()
                global_step += 1
                lv = float(loss.detach().item())
                step_losses.append(lv)
                log_f.write(json.dumps({
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "component": cid, "epoch": epoch, "step": global_step,
                    "loss": lv, "n_valid": int(n_valid), "kind": kind,
                    "continuous_loss": args.continuous_loss,
                }, ensure_ascii=False) + "\n")
                log_f.flush()
                if args.max_steps is not None and global_step >= args.max_steps:
                    break
            if args.max_steps is not None and global_step >= args.max_steps:
                break
        val_loss, val_n = TPT._eval_loss(
            cache, cid, enc, dec, val_idx, spec, args, device,
            batch_size=args.batch_size)
        train_loss = float(np.mean(step_losses)) if step_losses else float("nan")
        safe = cid.replace("/", "_")
        fname = f"encoder_{safe}.pt"
        ckpt = {
            "component_id": cid, "spec": spec,
            "latent_dim": args.latent_dim,
            "lowdim_encoder": args.lowdim_encoder,
            "lowdim_hidden": args.lowdim_hidden,
            "input_shape": spec["shape"], "kind": kind,
            "encoder_state_dict": enc.state_dict(),
            "decoder_state_dict": dec.state_dict(),
            "config": {
                "continuous_loss": args.continuous_loss,
                "huber_delta": args.huber_delta,
                "target_scale": target_scale,
                "target_scale_mode": args.target_scale,
                "lr": args.lr, "batch_size": args.batch_size,
                "epochs": args.epochs, "max_steps": args.max_steps,
                "latent_dim": args.latent_dim,
                "lowdim_encoder": args.lowdim_encoder,
                "lowdim_hidden": args.lowdim_hidden,
                "weight_decay": args.weight_decay, "seed": args.seed,
            },
            "split_hash": split_spec["hash"], "split_file": split_path,
            "training_mode": split_usage["training_mode"],
            "formal_loso": split_usage["formal_loso"],
            "fold": split_usage["fold"], "test_env": split_usage["test_env"],
            "excluded_test_env_name": split_usage["excluded_test_env_name"],
            "leaks_test_env": split_usage["leaks_test_env"],
            "n_train": len(train_idx), "n_val": len(val_idx),
            "final_train_loss": train_loss,
            "final_val_loss": val_loss,
        }
        torch.save(ckpt, os.path.join(args.out_dir, fname))
        index["components"][cid] = {
            "file": fname, "component_id": cid,
            "latent_dim": args.latent_dim,
            "lowdim_encoder": args.lowdim_encoder,
            "lowdim_hidden": args.lowdim_hidden,
            "spec": spec, "kind": kind,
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
              f"({global_step} steps, {time.time()-t0:.1f}s)", flush=True)
    log_f.close()
    torch.save(combined, os.path.join(args.out_dir, "encoders.pt"))
    _save_json(os.path.join(args.out_dir, "index.json"), index)
    _save_json(os.path.join(args.out_dir, "config.json"), {
        "args": vars(args), "dataset": dataset,
        "components_dir": os.path.abspath(args.components_dir),
        "split_file": split_path, "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "fold_metadata": fold_meta,
        "training_mode": split_usage["training_mode"],
        "formal_loso": split_usage["formal_loso"],
        "fold": split_usage["fold"], "test_env": split_usage["test_env"],
        "excluded_test_env_name": split_usage["excluded_test_env_name"],
        "leaks_test_env": split_usage["leaks_test_env"],
        "n_train": len(train_idx), "n_val": len(val_idx),
        "encoder_architecture": _architecture_record(args),
        "components": {
            cid: {k: cache.spec(cid).get(k) for k in (
                "output_config", "kind", "shape", "unit", "physical_group",
                "operator_chain", "params")}
            for cid in ids},
        "loss": {
            "continuous": args.continuous_loss,
            "huber_delta": args.huber_delta,
            "binary": "masked BCEWithLogits",
            "event_time": "masked L1/Huber on valid events only",
            "mask": "V_k from component cache",
        },
        "uses_labels_for_training": False,
        "encoder_frozen_at_save": True,
        "encoder_hyperparameters_explicit": True,
    })
    print(f"Saved EMG encoders -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
