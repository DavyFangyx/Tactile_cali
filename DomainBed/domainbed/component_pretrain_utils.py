"""Shared component self-reconstruction pretraining helpers.

Extracted from the archived old-window ``scripts/pretrain_component_encoder.py``
so that active EMG components/scripts keep using the exact loss, fold-isolation
and batch-evaluation semantics without importing archived tactile modules.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from domainbed.lib import splits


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
