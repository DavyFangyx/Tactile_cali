"""Frozen-encoder readout, conditional/compositional information, recovery and
sample-relationship (CKA) analysis helpers.

Shared by active EMG component analysis (and the archived old-window tactile
analysis); these routines are analysis entry points and intentionally do NOT
use the DomainBed cross-entropy training loop / algorithms.py.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domainbed import networks


# ---------------------------------------------------------------------------
# Encoding frozen component encoders
# ---------------------------------------------------------------------------
def encode_components(cache, component_ids, indices, encoder_dir=None,
                      latent_dim=32, device="cpu", batch_size=256,
                      require_all=True):
    """Encode selected windows with frozen encoders loaded from ``encoder_dir``.

    Returns (z_by_component, info) where z_by_component maps component_id to
    numpy float32 array [len(indices), dim_k].
    """
    device = torch.device(device)
    ckpt_map = networks._resolve_encoder_checkpoint(encoder_dir) \
        if encoder_dir else {}
    z_out = {}
    info = {}
    idx = np.asarray(indices, dtype=np.int64)
    for cid in component_ids:
        spec = dict(cache.spec(cid))
        spec["component_id"] = cid
        entry = ckpt_map.get(cid) if ckpt_map else None
        if entry is None:
            if require_all:
                raise KeyError(
                    f"No frozen encoder checkpoint for component {cid} in "
                    f"{encoder_dir}. Run pretrain_component_encoder.py first "
                    f"or select components that were pretrained.")
            enc = networks.build_component_encoder(
                spec, latent_dim=latent_dim)
            src = {"file": None, "loaded": False, "frozen": False}
        else:
            enc = networks.load_frozen_component_encoder(
                spec, entry, latent_dim, freeze=True)
            src = {"file": entry.get("file"), "loaded": True, "frozen": True}
        enc = enc.to(device)
        enc.eval()
        chunks = []
        with torch.no_grad():
            for s in range(0, len(idx), batch_size):
                X = cache.get_component(cid, idx[s:s + batch_size],
                                        with_valid=False)
                xt = torch.from_numpy(
                    np.ascontiguousarray(X, dtype=np.float32)).to(device)
                if xt.ndim == 1:
                    xt = xt.unsqueeze(0)
                z = enc(xt)
                chunks.append(z.detach().cpu().numpy().astype(np.float32))
        z_out[cid] = np.concatenate(chunks, axis=0) if chunks else \
            np.zeros((0, enc.n_outputs), dtype=np.float32)
        info[cid] = {
            "n_outputs": int(enc.n_outputs),
            "spec_output_config": spec["output_config"],
            "encoder_source": src,
            "latent_dim": latent_dim,
        }
    return z_out, info


# ---------------------------------------------------------------------------
# Probe model families and training
# ---------------------------------------------------------------------------
def _standardize_fit(Xtr, Xte):
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    if Xte.ndim == 1:
        Xte = Xte[:, None]
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return ((Xtr - mean) / std).astype(np.float32), \
        ((Xte - mean) / std).astype(np.float32), mean, std


class _MLPProbe(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


def _make_probe(in_dim, out_dim, family, hidden, seed, device):
    torch.manual_seed(seed)
    if family == "linear":
        model = nn.Linear(in_dim, out_dim)
    elif family == "mlp":
        model = _MLPProbe(in_dim, out_dim, hidden=hidden)
    else:
        raise ValueError(f"Unknown probe family: {family}")
    return model.to(device)


class _RegWrapper(nn.Module):
    def __init__(self, model, y_mean, y_std):
        super().__init__()
        self.model = model
        self.register_buffer("y_mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))

    def forward(self, x):
        return self.model(x) * self.y_std + self.y_mean


def fit_classifier_probe(Xtr, ytr, n_classes, family="linear", steps=100,
                         lr=1e-2, seed=0, device="cpu", hidden=64,
                         Xte_for_scale=None):
    """Fit linear/small-MLP cross-entropy probe on train only.

    Input standardization uses fixed train-set mean/std (recorded).
    Returns dict with model, standardization stats and training config.
    """
    device = torch.device(device)
    Xtr = np.asarray(Xtr, dtype=np.float32)
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    Xte_ref = Xtr if Xte_for_scale is None else np.asarray(Xte_for_scale,
                                                          dtype=np.float32)
    if Xte_ref.ndim == 1:
        Xte_ref = Xte_ref[:, None]
    Xtr_s, _, mean, std = _standardize_fit(
        Xtr, np.zeros((0, Xtr.shape[1]), dtype=np.float32))
    y = torch.as_tensor(np.asarray(ytr, dtype=np.int64), device=device)
    model = _make_probe(Xtr.shape[1], int(n_classes), family, hidden, seed,
                        device)
    if steps > 0 and len(Xtr) > 0:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        xt = torch.from_numpy(Xtr_s).to(device)
        model.train()
        for _ in range(int(steps)):
            opt.zero_grad()
            logits = model(xt)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
    model.eval()
    return {
        "model": model, "mean": mean, "std": std, "family": family,
        "steps": int(steps), "lr": lr, "hidden": hidden,
        "input_standardization": "train_mean_std_fixed",
    }


def eval_classifier_probe(probe, X, y, n_classes):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return {"loss": float("nan"), "acc": float("nan"), "n": 0}
    Xs = ((X - probe["mean"]) / probe["std"]).astype(np.float32)
    model = probe["model"]
    device = next(model.parameters()).device if any(
        True for _ in model.parameters()) else torch.device("cpu")
    with torch.no_grad():
        logits = model(torch.from_numpy(Xs).to(device))
        loss = F.cross_entropy(
            logits, torch.as_tensor(y, device=device)).item()
        pred = logits.argmax(dim=1).cpu().numpy()
    return {"loss": float(loss), "acc": float((pred == y).mean()),
            "n": int(len(y))}


def fit_regression_probe(Xtr, ytr, family="linear", steps=100, lr=1e-2,
                         seed=0, device="cpu", hidden=64):
    """Fit MSE probe for continuous (possibly multi-output) targets."""
    device = torch.device(device)
    Xtr = np.asarray(Xtr, dtype=np.float32)
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    Y = np.asarray(ytr, dtype=np.float32)
    if Y.ndim == 1:
        Y = Y[:, None]
    Xtr_s, _, mean, std = _standardize_fit(
        Xtr, np.zeros((0, Xtr.shape[1]), dtype=np.float32))
    y_mean = Y.mean(axis=0, keepdims=True)
    y_std = Y.std(axis=0, keepdims=True)
    y_std = np.where(y_std > 1e-6, y_std, 1.0).astype(np.float32)
    Ys = ((Y - y_mean) / y_std).astype(np.float32)
    base = _make_probe(Xtr.shape[1], Y.shape[1], family, hidden, seed, device)
    model = _RegWrapper(base, y_mean, y_std).to(device)
    if steps > 0 and len(Xtr) > 0:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        xt = torch.from_numpy(Xtr_s).to(device)
        yt = torch.from_numpy(Ys).to(device)
        model.train()
        for _ in range(int(steps)):
            opt.zero_grad()
            pred = model(xt)
            loss = F.mse_loss(pred, yt)
            loss.backward()
            opt.step()
    model.eval()
    return {
        "model": model, "mean": mean, "std": std, "family": family,
        "steps": int(steps), "lr": lr, "hidden": hidden,
        "y_mean": y_mean, "y_std": y_std,
        "input_standardization": "train_mean_std_fixed",
        "target_standardization": "train_mean_std_fixed",
    }


def eval_regression_probe(probe, X, y):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    Y = np.asarray(y, dtype=np.float32)
    if Y.ndim == 1:
        Y = Y[:, None]
    if len(Y) == 0:
        return {"loss": float("nan"), "mae": float("nan"),
                "r2": float("nan"), "n": 0}
    Xs = ((X - probe["mean"]) / probe["std"]).astype(np.float32)
    model = probe["model"]
    device = next(model.parameters()).device
    with torch.no_grad():
        pred = model(torch.from_numpy(Xs).to(device)).cpu().numpy()
    err = pred - Y
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"loss": mse, "mae": mae, "r2": r2, "n": int(len(Y))}


# ---------------------------------------------------------------------------
# Empty baselines R_Q(empty)
# ---------------------------------------------------------------------------
def empty_classifier_baseline(ytr, yte, n_classes):
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    probs = (counts + 1e-6) / (counts.sum() + 1e-6 * n_classes)
    if len(yte) == 0:
        return {"loss": float("nan"), "acc": float("nan"), "n": 0,
                "probs": probs.tolist()}
    logp = np.log(probs)
    loss = float(-np.mean(logp[yte]))
    acc = float(np.mean(probs.argmax() == yte))
    return {"loss": loss, "acc": acc, "n": int(len(yte)),
            "probs": probs.tolist()}


def empty_regression_baseline(ytr, yte):
    Ytr = np.asarray(ytr, dtype=np.float32)
    Yte = np.asarray(yte, dtype=np.float32)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
    if Yte.ndim == 1:
        Yte = Yte[:, None]
    if len(Yte) == 0:
        return {"loss": float("nan"), "mae": float("nan"),
                "r2": float("nan"), "n": 0}
    mean = Ytr.mean(axis=0, keepdims=True)
    err = Yte - mean
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((Yte - Yte.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return {"loss": mse, "mae": mae, "r2": r2, "n": int(len(Yte))}


# ---------------------------------------------------------------------------
# Masked cross-component recovery H_{j<-A}(Z_A) -> X_j
# ---------------------------------------------------------------------------
def _make_mlp(in_dim, out_dim, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
                         nn.Linear(hidden, out_dim))


def _recovery_predict(model, Xs, mean, std, device):
    if model is None:
        return None
    with torch.no_grad():
        xt = torch.from_numpy(((Xs - mean) / std).astype(np.float32)).to(device)
        return model(xt).cpu().numpy()


def _recovery_features(model, Xs, mean, std, device):
    if model is None:
        return None
    with torch.no_grad():
        xt = torch.from_numpy(((Xs - mean) / std).astype(np.float32)).to(device)
        return model(xt)


def fit_masked_recovery(Ztr, Xtarget_tr, Vtr, kind, family="linear",
                        steps=100, lr=1e-2, seed=0, device="cpu",
                        hidden=64):
    """Train H: Z_A -> flattened X_j with element-wise validity mask V.

    Continuous/event_time use masked MSE (targets standardized with fixed
    train-set per-element mean/std); binary uses masked BCE-with-logits.
    """
    device = torch.device(device)
    Ztr = np.asarray(Ztr, dtype=np.float32)
    if Ztr.ndim == 1:
        Ztr = Ztr[:, None]
    T = np.asarray(Xtarget_tr, dtype=np.float32)
    V = np.asarray(Vtr, dtype=bool)
    n = T.shape[0]
    Tf = T.reshape(n, -1)
    Vf = V.reshape(n, -1)
    out_dim = Tf.shape[1]
    Zs, _, mean, std = _standardize_fit(
        Ztr, np.zeros((0, Ztr.shape[1]), dtype=np.float32))
    if kind == "binary":
        tgt_mean = np.zeros((1, out_dim), dtype=np.float32)
        tgt_std = np.ones((1, out_dim), dtype=np.float32)
        Ts = Tf
    else:
        cnt = Vf.sum(axis=0).astype(np.float64)
        s = np.where(Vf, Tf, 0.0).sum(axis=0, dtype=np.float64)
        tgt_mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)[None, :].astype(np.float32)
        diff = np.where(Vf, Tf - tgt_mean, 0.0)
        ss = (diff.astype(np.float64) ** 2).sum(axis=0)
        tgt_std = np.sqrt(np.where(cnt > 0, ss / np.maximum(cnt, 1), 0.0))
        tgt_std = np.where(tgt_std > 1e-6, tgt_std, 1.0)[None, :].astype(np.float32)
        Ts = (Tf - tgt_mean) / tgt_std
    torch.manual_seed(seed)
    if family == "linear":
        model = nn.Linear(Ztr.shape[1], out_dim)
    elif family == "mlp":
        model = _make_mlp(Ztr.shape[1], out_dim, hidden=hidden)
    else:
        raise ValueError(family)
    model = model.to(device)
    if steps > 0 and len(Ztr) > 0 and Vf.any():
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        zt = torch.from_numpy(Zs).to(device)
        tt = torch.from_numpy(Ts.astype(np.float32)).to(device)
        vt = torch.from_numpy(Vf).to(device)
        model.train()
        for _ in range(int(steps)):
            opt.zero_grad()
            pred = model(zt)
            if kind == "binary":
                loss = F.binary_cross_entropy_with_logits(
                    pred[vt], tt[vt], reduction="mean") if vt.any() \
                    else pred.sum() * 0.0
            else:
                diff = pred[vt] - tt[vt]
                loss = (diff ** 2).mean() if vt.any() else pred.sum() * 0.0
            loss.backward()
            opt.step()
    model.eval()
    return {
        "model": model, "mean": mean, "std": std,
        "tgt_mean": tgt_mean, "tgt_std": tgt_std, "kind": kind,
        "family": family, "out_dim": out_dim, "steps": int(steps),
        "lr": lr, "input_standardization": "train_mean_std_fixed",
        "target_standardization": "none" if kind == "binary"
        else "train_valid_per_element_mean_std_fixed",
    }


def eval_masked_recovery(rec, Zte, Xtarget_te, Vte):
    Zte = np.asarray(Zte, dtype=np.float32)
    if Zte.ndim == 1:
        Zte = Zte[:, None]
    T = np.asarray(Xtarget_te, dtype=np.float32)
    V = np.asarray(Vte, dtype=bool)
    n = T.shape[0]
    Tf = T.reshape(n, -1)
    Vf = V.reshape(n, -1)
    if len(T) == 0 or not Vf.any():
        return {"loss": float("nan"), "mae": float("nan"), "r2": float("nan"),
                "acc": float("nan"), "n_valid": 0}
    model = rec["model"]
    device = next(model.parameters()).device
    with torch.no_grad():
        xt = torch.from_numpy(
            ((Zte - rec["mean"]) / rec["std"]).astype(np.float32)).to(device)
        raw_pred = model(xt).cpu().numpy()
    kind = rec["kind"]
    if kind == "binary":
        # logits -> BCE on valid
        p = raw_pred[Vf]
        t = Tf[Vf]
        p_t = torch.from_numpy(np.clip(p, -50, 50)).float()
        t_t = torch.from_numpy((t > 0.5).astype(np.float32))
        loss = float(F.binary_cross_entropy_with_logits(
            p_t, t_t, reduction="mean").item())
        acc = float(((p > 0).astype(np.float32) == (t > 0.5)).mean())
        return {"loss": loss, "mae": float("nan"), "r2": float("nan"),
                "acc": acc, "n_valid": int(Vf.sum())}
    pred = raw_pred * rec["tgt_std"] + rec["tgt_mean"]
    p = pred[Vf].astype(np.float64)
    t = Tf[Vf].astype(np.float64)
    err = p - t
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return {"loss": mse, "mae": mae, "r2": r2, "acc": float("nan"),
            "n_valid": int(Vf.sum())}


def empty_recovery_baseline(Xtarget_tr, Vtr, Xtarget_te, Vte, kind):
    """No-input baseline for recovery: train mean (continuous/event) or
    train positive rate (binary) evaluated on valid test elements."""
    Ttr = np.asarray(Xtarget_tr, dtype=np.float32)
    Tte = np.asarray(Xtarget_te, dtype=np.float32)
    Vtr = np.asarray(Vtr, dtype=bool)
    Vte = np.asarray(Vte, dtype=bool)
    ntr, nte = Ttr.shape[0], Tte.shape[0]
    Ttr = Ttr.reshape(ntr, -1)
    Vtr = Vtr.reshape(ntr, -1)
    Tte = Tte.reshape(nte, -1)
    Vte = Vte.reshape(nte, -1)
    if nte == 0 or not Vte.any():
        return {"loss": float("nan"), "mae": float("nan"), "r2": float("nan"),
                "acc": float("nan"), "n_valid": 0}
    if kind == "binary":
        cnt = Vtr.sum()
        pos = (Ttr[Vtr] > 0.5).sum() if cnt > 0 else 0
        p = float((pos + 1e-6) / (cnt + 2e-6))
        logit = math.log(p / (1.0 - p))
        logits = np.full(Tte[Vte].shape, logit, dtype=np.float32)
        t = (Tte[Vte] > 0.5).astype(np.float32)
        loss = float(F.binary_cross_entropy_with_logits(
            torch.from_numpy(logits),
            torch.from_numpy(t), reduction="mean").item())
        acc = float(((logits > 0).astype(np.float32) == t).mean())
        return {"loss": loss, "mae": float("nan"), "r2": float("nan"),
                "acc": acc, "n_valid": int(Vte.sum())}
    cnt = Vtr.sum(axis=0).astype(np.float64)
    s = np.where(Vtr, Ttr, 0.0).sum(axis=0, dtype=np.float64)
    mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
    pred = np.broadcast_to(mean[None, :], Tte.shape)
    p = pred[Vte].astype(np.float64)
    t = Tte[Vte].astype(np.float64)
    err = p - t
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return {"loss": mse, "mae": mae, "r2": r2, "acc": float("nan"),
            "n_valid": int(Vte.sum())}


# ---------------------------------------------------------------------------
# Sample relationships / CKA
# ---------------------------------------------------------------------------
def linear_cka(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    n = min(len(X), len(Y))
    if n < 2:
        return float("nan")
    X = X[:n] - X[:n].mean(axis=0, keepdims=True)
    Y = Y[:n] - Y[:n].mean(axis=0, keepdims=True)
    xy = np.sum((X.T @ Y) ** 2)
    xx = np.sum((X.T @ X) ** 2)
    yy = np.sum((Y.T @ Y) ** 2)
    denom = math.sqrt(max(xx, 0.0) * max(yy, 0.0))
    return float(xy / denom) if denom > 0 else float("nan")


def action_conditioned_cka(X, Y, y, min_class_n=4):
    y = np.asarray(y)
    values, ns = [], []
    for c in sorted(set(y.tolist())):
        m = y == c
        if int(m.sum()) >= min_class_n:
            v = linear_cka(X[m], Y[m])
            if np.isfinite(v):
                values.append(v)
                ns.append(int(m.sum()))
    if not values:
        return float("nan"), 0
    return float(np.average(values, weights=ns)), len(values)


def sample_relation_matrix(X, metric="cosine"):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        Xn = X / norms
        return (Xn @ Xn.T).astype(np.float32)
    # euclidean distance
    sq = np.sum(X * X, axis=1, keepdims=True)
    d2 = sq + sq.T - 2.0 * (X @ X.T)
    return np.sqrt(np.maximum(d2, 0.0)).astype(np.float32)
