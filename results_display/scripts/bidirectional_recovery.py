#!/usr/bin/env python3
"""双向恢复试算 (bidirectional recovery prototype).

For a directed pair (A -> B) this script fits readouts from the frozen encoder
embedding Z_A (dim 8) to the adapted array of object B, using a linear
(map) readout and a small MLP, then evaluates the normalized recovery score

    S_{A->B} = 1 - MSE(Yhat_B, Y_B) / MSE(mu_{B,train}, Y_B)

on the protocol test split, over valid elements only.  Both directions are
measured for every tested pair, giving a 2D relation
(x = S_{A->B}, y = S_{B->A}).

Only frozen embeddings and adapted-cache arrays are read; nothing outside the
output folder is modified.
"""
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE1_ROOT = ROOT / "experiments/full_sequence_har/stage1_axis_formal"
STAGE2_ROOT = ROOT / "experiments/full_sequence_har/stage2_decoupling_formal"
OUT_DIR = ROOT / "results_display/阶段一二_结果整理/数据表/关系计算/双向恢复试算"

DATASETS = ["TactileSelfAction", "TactileUnderPressureAction", "TactileMovePortAction"]
DS_NAMES = {
    "TactileSelfAction": "自采",
    "TactileUnderPressureAction": "UnderPressure",
    "TactileMovePortAction": "MovePort",
}
PROTOCOL = "task_loso"
N_FOLDS = {"TactileSelfAction": 9, "TactileUnderPressureAction": 10, "TactileMovePortAction": 24}

# Stage-1 known compression edges: A (mother/source), B (derived/target).
STAGE1_PAIRS = [
    ("F-L", "field.load", "spatial.load_total"),
    ("F-Fbar", "field.load", "time.field_mean"),
    ("F-COP", "field.load", "spatial.cop"),
]
STAGE1_LABEL = {
    "field.load": "F",
    "spatial.load_total": "L",
    "time.field_mean": "Fbar",
    "spatial.cop": "COP",
}
STAGE1_ASCII = {
    "field.load": "F",
    "spatial.load_total": "L",
    "time.field_mean": "Fbar",
    "spatial.cop": "COP",
}
STAGE2_PAIRINGS = ["S1", "T1", "T3"]
STAGE2_DIRECTIONS = [
    # (source_branch, target_role)
    ("joint", "X"),
    ("theta", "X"),
    ("R", "X"),
    ("X", "theta"),
    ("X", "R"),
]

TARGET_KEYS = [
    "field.load",
    "spatial.load_total",
    "time.field_mean",
    "spatial.cop",
    "stage2::S1::R",
    "stage2::T1::R",
    "stage2::T3::R",
    "stage2::T3::theta",
]

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def _seed_for(ds: str, key: str) -> int:
    return zlib.crc32(f"{ds}:{key}".encode("utf-8")) & 0xFFFFFFFF


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Target cache (built once in the parent; inherited by fork workers)
# ---------------------------------------------------------------------------
TARGET_CACHE: dict[str, dict] = {}
ID_INDEX: dict[str, dict[str, int]] = {}
AVAIL: dict[str, dict[str, np.ndarray]] = {}
BRANCH_MAP: dict[str, dict] = {}


def build_target_cache(ds: str, k_target: int) -> None:
    base = STAGE1_ROOT / "adapted_cache" / ds
    meta = json.load(open(base / "cache_meta.json", "r", encoding="utf-8"))
    ids = [str(x) for x in meta["instance_ids"]]
    ID_INDEX[ds] = {iid: i for i, iid in enumerate(ids)}
    AVAIL[ds] = {
        k: np.asarray(v["availability"]["available"], dtype=bool)
        for k, v in meta["keys"].items()
        if "availability" in v
    }
    BRANCH_MAP[ds] = meta["branch_map"]
    cache = {}
    for key in TARGET_KEYS:
        kk = meta["keys"][key]
        arr = np.load(base / kk["array_file"], mmap_mode="r")
        mask_path = kk.get("mask_file")
        if mask_path:
            marr = np.load(base / mask_path, mmap_mode="r")
        else:
            marr = None
        total_dim = int(np.prod(kk["shape"]))
        if total_dim > k_target:
            rng = np.random.default_rng(_seed_for(ds, key))
            used_idx = np.sort(rng.choice(total_dim, size=k_target, replace=False))
        else:
            used_idx = np.arange(total_dim, dtype=np.int64)
        n = len(ids)
        used = len(used_idx)
        Y = np.empty((n, used), dtype=np.float32)
        M = np.empty((n, used), dtype=bool)
        for i in range(n):
            row = np.asarray(arr[i], dtype=np.float32).reshape(-1)
            vals = row[used_idx]
            finite = np.isfinite(vals)
            if marr is not None:
                mrow = np.asarray(marr[i], dtype=bool).reshape(-1)[used_idx]
                m = mrow & finite
            else:
                m = finite
            Y[i] = vals
            M[i] = m
        cache[key] = {
            "Y": Y,
            "M": M,
            "avail": AVAIL[ds].get(key, np.ones(n, dtype=bool)),
            "used_idx": used_idx,
            "total_dim": total_dim,
            "shape": list(kk["shape"]),
        }
        print(
            f"[cache] {ds} {key}: shape={kk['shape']} dim={total_dim} used={used} "
            f"valid_frac={M.mean():.4f}",
            flush=True,
        )
    TARGET_CACHE[ds] = cache


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------
def build_directions(ds: str) -> list[dict]:
    meta_dirs = []
    for pid, a, b in STAGE1_PAIRS:
        for src, tgt in ((a, b), (b, a)):
            meta_dirs.append(
                {
                    "stage": "stage1",
                    "pair_id": pid,
                    "direction": f"{STAGE1_ASCII[src]}->{STAGE1_ASCII[tgt]}",
                    "source_object": src,
                    "target_object": tgt,
                    "source_branch": "",
                    "target_role": tgt,
                    "source_key": src,
                    "target_key": tgt,
                    "embedding_rel": f"stage1_axis_formal/{ds}/fold_{{fold}}/checkpoints/{PROTOCOL}/{src}/embeddings.npz",
                }
            )
    for pairing in STAGE2_PAIRINGS:
        roles = BRANCH_MAP[ds][pairing]["roles"]
        for src_branch, tgt_role in STAGE2_DIRECTIONS:
            src_key = roles[src_branch]["input_key"]
            tgt_key = roles[tgt_role]["input_key"]
            meta_dirs.append(
                {
                    "stage": "stage2",
                    "pair_id": pairing,
                    "direction": f"{src_branch}->{tgt_role}",
                    "source_object": "",
                    "target_object": "",
                    "source_branch": src_branch,
                    "target_role": tgt_role,
                    "source_key": src_key,
                    "target_key": tgt_key,
                    "embedding_rel": (
                        f"stage2_decoupling_formal/{ds}/fold_{{fold}}/checkpoints/"
                        f"{PROTOCOL}/{pairing}/{src_branch}/embeddings.npz"
                    ),
                }
            )
    return meta_dirs


# ---------------------------------------------------------------------------
# Readout fits
# ---------------------------------------------------------------------------
def _masked_mse(Y: np.ndarray, P: np.ndarray, M: np.ndarray) -> float:
    if M.sum() == 0:
        return float("nan")
    d = np.where(M, Y - P, 0.0)
    return float(np.sum(d * d) / M.sum())


def _mse_constant(Y: np.ndarray, mu: np.ndarray, M: np.ndarray) -> float:
    d = np.where(M, Y - mu[None, :], 0.0)
    return float(np.sum(d * d) / M.sum())


def _standardize_fit(Ztr, Zva, Zte):
    mu = Ztr.mean(axis=0)
    sd = Ztr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd, (Ztr - mu) / sd, (Zva - mu) / sd, (Zte - mu) / sd


def fit_linear(Ztr, Zva, Zte, Ytr, Mtr, Yva, Mva, Yte, Mte, lambdas):
    """Per-target-element ridge linear readout with masked valid supports."""
    n, d = Ztr.shape
    Phi_tr = np.concatenate([np.ones((n, 1)), Ztr], axis=1)  # n x (d+1)
    Phi_va = np.concatenate([np.ones((len(Zva), 1)), Zva], axis=1)
    Phi_te = np.concatenate([np.ones((len(Zte), 1)), Zte], axis=1)
    Mf = Mtr.astype(np.float64)
    Yf = np.where(Mtr, Ytr, 0.0).astype(np.float64)
    k = Ytr.shape[1]
    p = d + 1
    # A_k = sum_i M_ik phi_i phi_i^T ; b_k = sum_i M_ik phi_i y_ik
    A = np.empty((k, p, p), dtype=np.float64)
    for a in range(p):
        for b in range(p):
            A[:, a, b] = (Phi_tr[:, a] * Phi_tr[:, b]) @ Mf
    b = Yf.T @ Phi_tr  # k x p
    # Regularize only non-intercept coefficients.
    reg_diag = np.ones(p, dtype=np.float64)
    reg_diag[0] = 0.0
    best = None
    for lam in lambdas:
        A_reg = A + lam * np.diag(reg_diag)[None, :, :]
        try:
            W = np.linalg.solve(A_reg, b[:, :, None])[:, :, 0]  # k x p
        except np.linalg.LinAlgError:
            continue
        Pva = Phi_va @ W.T
        mse_va = _masked_mse(Yva, Pva, Mva)
        if not np.isfinite(mse_va):
            continue
        if best is None or mse_va < best["mse_va"]:
            Pte = Phi_te @ W.T
            best = {
                "Pva": Pva,
                "Pte": Pte,
                "mse_va": mse_va,
                "lam": float(lam),
            }
    if best is None:
        return None
    best["mse_te"] = _masked_mse(Yte, best["Pte"], Mte)
    return best


def fit_mlp(
    Ztr,
    Zva,
    Zte,
    Ytr,
    Mtr,
    Yva,
    Mva,
    Yte,
    Mte,
    max_epochs=150,
    patience=20,
    lr=1e-3,
    weight_decay=1e-4,
    seed=0,
):
    """Fit a small MLP on targets already centered by the train baseline mu.

    Ytr/Yva/Yte are (Y - mu_train) with invalid entries masked; predictions
    live in the same centered space, so masked MSE against them equals the
    raw-target MSE.
    """
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Global target scale = std of train valid centred target entries.
    base_tr = np.where(Mtr, Ytr, 0.0)
    scale = float(np.sqrt(np.sum(base_tr * base_tr) / max(int(Mtr.sum()), 1)))
    if not np.isfinite(scale) or scale <= 1e-12:
        return None

    def to_t(arr, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype)

    Ztr_t, Zva_t, Zte_t = to_t(Ztr), to_t(Zva), to_t(Zte)
    Ystr = np.where(Mtr, Ytr / scale, 0.0)
    Ysva = np.where(Mva, Yva / scale, 0.0)
    Ys_te = np.where(Mte, Yte / scale, 0.0)
    Ytr_t, Yva_t, Yte_t = to_t(Ystr), to_t(Ysva), to_t(Ys_te)
    Mtr_t, Mva_t, Mte_t = to_t(Mtr), to_t(Mva), to_t(Mte)
    denom_tr = float(Mtr_t.sum().item())
    denom_va = float(Mva_t.sum().item())

    d_in = Ztr.shape[1]
    d_out = Ytr.shape[1]
    model = nn.Sequential(
        nn.Linear(d_in, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, d_out),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def masked_loss(pred, target, mask, denom):
        e = (pred - target) * mask
        return (e * e).sum() / denom

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    bad = 0
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(Ztr_t)
        loss = masked_loss(pred, Ytr_t, Mtr_t, denom_tr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pva = model(Zva_t)
            vloss = masked_loss(pva, Yva_t, Mva_t, denom_va).item()
        if np.isfinite(vloss) and vloss < best_val - 1e-10:
            best_val = vloss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        return None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pva = model(Zva_t).numpy().astype(np.float64) * scale
        pte = model(Zte_t).numpy().astype(np.float64) * scale
    mse_va = _masked_mse(Yva, pva, Mva)
    mse_te = _masked_mse(Yte, pte, Mte)
    return {
        "mse_va": mse_va,
        "mse_te": mse_te,
        "best_epoch": int(best_epoch),
        "epochs_run": int(epoch),
        "target_scale": scale,
    }


# ---------------------------------------------------------------------------
# Fold worker
# ---------------------------------------------------------------------------
def evaluate_split(emb: dict, target_entry: dict, ds: str, dir_meta: dict, avail_src, avail_tgt, row_map):
    splits = {}
    used_ids = set()
    for split in ("train", "val", "test"):
        ids = emb[split]["ids"]
        X = emb[split]["X"]
        keep = []
        rows = []
        for j, iid in enumerate(ids):
            cidx = row_map.get(iid)
            if cidx is None or iid in used_ids:
                continue
            if not avail_src[cidx] or not avail_tgt[cidx]:
                continue
            keep.append(j)
            rows.append(cidx)
        kept_ids = [ids[j] for j in keep]
        used_ids.update(kept_ids)
        splits[split] = {
            "ids": kept_ids,
            "Z": X[keep] if keep else np.zeros((0, X.shape[1]), dtype=np.float64),
            "rows": np.asarray(rows, dtype=np.int64),
        }
    return splits


def eval_direction(
    ds: str,
    fold: int,
    dir_meta: dict,
    emb: dict,
    target_entry: dict,
    row_map: dict,
    lambdas,
):
    tkey = dir_meta["target_key"]
    skey = dir_meta["source_key"]
    avail_src = AVAIL[ds].get(skey, np.ones(len(row_map), dtype=bool))
    avail_tgt = AVAIL[ds].get(tkey, np.ones(len(row_map), dtype=bool))
    splits = evaluate_split(emb, target_entry, ds, dir_meta, avail_src, avail_tgt, row_map)
    n_tr = len(splits["train"]["ids"])
    n_va = len(splits["val"]["ids"])
    n_te = len(splits["test"]["ids"])
    base_row = {
        "dataset": ds,
        "protocol": PROTOCOL,
        "fold": int(fold),
        "stage": dir_meta["stage"],
        "pair_id": dir_meta["pair_id"],
        "direction": dir_meta["direction"],
        "source_object": dir_meta["source_object"],
        "target_object": dir_meta["target_object"],
        "source_branch": dir_meta["source_branch"],
        "target_role": dir_meta["target_role"],
        "source_key": skey,
        "target_key": tkey,
        "target_dim_total": int(target_entry["total_dim"]),
        "target_dim_used": int(target_entry["Y"].shape[1]),
    }
    if n_tr < 2 or n_va < 1 or n_te < 1:
        return [
            dict(
                base_row,
                method=method,
                n_embed_dim=int(emb["train"]["X"].shape[1]),
                n_train=n_tr,
                n_val=n_va,
                n_test=n_te,
                status="skipped",
                reason="insufficient_instances",
                best_lam=np.nan,
                best_epoch=np.nan,
            )
            for method in ("linear", "mlp")
        ]

    Y = {s: target_entry["Y"][splits[s]["rows"]] for s in splits}
    M = {s: target_entry["M"][splits[s]["rows"]] for s in splits}
    # Keep target elements that have at least one valid train entry (baseline defined).
    col_ok = M["train"].sum(axis=0) > 0
    for s in splits:
        M[s] = M[s] & col_ok[None, :]
    if col_ok.sum() == 0 or M["test"].sum() == 0:
        return [
            dict(
                base_row,
                method=method,
                n_embed_dim=int(emb["train"]["X"].shape[1]),
                n_train=n_tr,
                n_val=n_va,
                n_test=n_te,
                status="skipped",
                reason="empty_valid_support",
                best_lam=np.nan,
                best_epoch=np.nan,
            )
            for method in ("linear", "mlp")
        ]

    # Train-only per-element mean baseline.
    Ytr_f = np.where(M["train"], Y["train"].astype(np.float64), 0.0)
    cnt_tr = M["train"].sum(axis=0).astype(np.float64)
    mu_tr = Ytr_f.sum(axis=0) / cnt_tr
    base_va = _mse_constant(Y["val"].astype(np.float64), mu_tr, M["val"])
    base_te = _mse_constant(Y["test"].astype(np.float64), mu_tr, M["test"])
    # Center target on mu_tr so readouts predict the deviation (linear still has intercept).
    Ytr_c = np.where(M["train"], Y["train"].astype(np.float64) - mu_tr[None, :], 0.0)
    Yva_c = np.where(M["val"], Y["val"].astype(np.float64) - mu_tr[None, :], 0.0)
    Yte_c = np.where(M["test"], Y["test"].astype(np.float64) - mu_tr[None, :], 0.0)

    # Standardize inputs using train stats.
    _, _, Ztr, Zva, Zte = _standardize_fit(
        splits["train"]["Z"], splits["val"]["Z"], splits["test"]["Z"]
    )

    common = dict(
        base_row,
        n_embed_dim=int(Ztr.shape[1]),
        n_train=n_tr,
        n_val=n_va,
        n_test=n_te,
        n_train_valid=int(M["train"].sum()),
        n_val_valid=int(M["val"].sum()),
        n_test_valid=int(M["test"].sum()),
        baseline_mse_val=base_va,
        baseline_mse_test=base_te,
    )
    rows = []

    # --- Linear ---
    lin = fit_linear(
        Ztr, Zva, Zte,
        Ytr_c, M["train"], Yva_c, M["val"], Yte_c, M["test"],
        lambdas,
    )
    if lin is None or not np.isfinite(lin["mse_te"]):
        rows.append(dict(common, method="linear", status="failed", reason="linear_fit_failed",
                         mse_val=np.nan, mse_test=np.nan, S_val=np.nan, S_test=np.nan,
                         best_lam=np.nan, best_epoch=np.nan))
    else:
        S_te = 1.0 - lin["mse_te"] / base_te if base_te > 0 and np.isfinite(base_te) else np.nan
        S_va = 1.0 - lin["mse_va"] / base_va if base_va > 0 and np.isfinite(base_va) else np.nan
        rows.append(dict(common, method="linear", status="ok", reason="",
                         mse_val=lin["mse_va"], mse_test=lin["mse_te"],
                         S_val=S_va, S_test=S_te, best_lam=lin["lam"], best_epoch=np.nan))

    # --- MLP ---
    mlp = fit_mlp(
        Ztr, Zva, Zte,
        Ytr_c, M["train"], Yva_c, M["val"], Yte_c, M["test"],
    )
    if mlp is None or not np.isfinite(mlp["mse_te"]):
        rows.append(dict(common, method="mlp", status="failed", reason="mlp_fit_failed",
                         mse_val=np.nan, mse_test=np.nan, S_val=np.nan, S_test=np.nan,
                         best_lam=np.nan, best_epoch=np.nan))
    else:
        S_te = 1.0 - mlp["mse_te"] / base_te if base_te > 0 and np.isfinite(base_te) else np.nan
        S_va = 1.0 - mlp["mse_va"] / base_va if base_va > 0 and np.isfinite(base_va) else np.nan
        rows.append(dict(common, method="mlp", status="ok", reason="",
                         mse_val=mlp["mse_va"], mse_test=mlp["mse_te"],
                         S_val=S_va, S_test=S_te, best_lam=np.nan,
                         best_epoch=mlp["best_epoch"]))
    return rows


def load_embeddings(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    out = {}
    for split in ("train", "val", "test"):
        ids = [str(x) for x in z[f"{split}_instance_ids"]]
        emb = np.asarray(z[f"{split}_embeddings"], dtype=np.float64)
        if not np.isfinite(emb).all():
            raise ValueError(f"non-finite embedding: {path}")
        out[split] = {"ids": ids, "X": emb}
    return out


def process_fold(task):
    ds, fold, dirs, lambdas = task
    t0 = time.time()
    row_map = ID_INDEX[ds]
    cache = TARGET_CACHE[ds]
    emb_cache = {}
    rows = []
    for dm in dirs:
        emb_rel = dm["embedding_rel"].format(fold=fold)
        if emb_rel not in emb_cache:
            emb_cache[emb_rel] = load_embeddings(ROOT / "experiments/full_sequence_har" / emb_rel)
        emb = emb_cache[emb_rel]
        te = cache[dm["target_key"]]
        try:
            rs = eval_direction(ds, fold, dm, emb, te, row_map, lambdas)
        except Exception as e:  # keep fold-level failures explicit
            rs = []
            for method in ("linear", "mlp"):
                rs.append(
                    {
                        "dataset": ds,
                        "protocol": PROTOCOL,
                        "fold": int(fold),
                        "stage": dm["stage"],
                        "pair_id": dm["pair_id"],
                        "direction": dm["direction"],
                        "source_object": dm["source_object"],
                        "target_object": dm["target_object"],
                        "source_branch": dm["source_branch"],
                        "target_role": dm["target_role"],
                        "source_key": dm["source_key"],
                        "target_key": dm["target_key"],
                        "target_dim_total": int(te["total_dim"]),
                        "target_dim_used": int(te["Y"].shape[1]),
                        "method": method,
                        "status": "error",
                        "reason": f"{type(e).__name__}: {e}",
                        "best_lam": np.nan,
                        "best_epoch": np.nan,
                    }
                )
        rows.extend(rs)
    print(f"[fold] {ds} fold {fold}: {len(rows)} rows in {time.time()-t0:.1f}s", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Aggregation / context
# ---------------------------------------------------------------------------
def build_recon_maps():
    s1 = pd.read_csv(STAGE1_ROOT / "aggregate/stage1_object_protocol_summary.csv")
    s1 = s1[s1["protocol_type"] == PROTOCOL]
    m1 = {}
    for _, r in s1.iterrows():
        m1[(str(r["dataset"]), str(r["object_id"]))] = float(r["recon_test_relative_l2_error_mean"])
    s2 = pd.read_csv(STAGE2_ROOT / "aggregate/stage2_branch_summary.csv")
    s2 = s2[s2["protocol_type"] == PROTOCOL]
    m2 = {}
    for _, r in s2.iterrows():
        m2[(str(r["dataset"]), str(r["pairing_id"]), str(r["branch_role"]))] = float(
            r["recon_test_relative_l2_error_mean"]
        )
    return m1, m2


def summarize(detail: pd.DataFrame):
    m1, m2 = build_recon_maps()
    ok = detail[detail["status"] == "ok"].copy()
    group_cols = [
        "dataset", "protocol", "stage", "pair_id", "direction",
        "source_object", "target_object", "source_branch", "target_role",
        "source_key", "target_key", "method",
    ]
    out = []
    for keys, g in ok.groupby(group_cols, dropna=False, sort=False):
        rec = dict(zip(group_cols, keys))
        s = g["S_test"].astype(float).dropna()
        rec.update(
            n_folds=int(g["fold"].nunique()),
            mean_S=float(s.mean()) if len(s) else np.nan,
            median_S=float(s.median()) if len(s) else np.nan,
            std_S_ddof0=float(s.std(ddof=0)) if len(s) else np.nan,
            min_S=float(s.min()) if len(s) else np.nan,
            max_S=float(s.max()) if len(s) else np.nan,
            mean_mse_test=float(g["mse_test"].mean()),
            mean_baseline_mse_test=float(g["baseline_mse_test"].mean()),
            mean_target_dim_total=float(g["target_dim_total"].mean()),
            mean_target_dim_used=float(g["target_dim_used"].mean()),
            mean_n_train=float(g["n_train"].mean()),
            mean_n_test=float(g["n_test"].mean()),
        )
        ds = rec["dataset"]
        if rec["stage"] == "stage1":
            src_rel = m1.get((ds, rec["source_object"]), np.nan)
            tgt_rel = m1.get((ds, rec["target_object"]), np.nan)
        else:
            src_rel = m2.get((ds, rec["pair_id"], rec["source_branch"]), np.nan)
            tgt_rel = m2.get((ds, rec["pair_id"], rec["target_role"]), np.nan)
        rec["recon_source_relative_l2"] = src_rel
        rec["recon_target_relative_l2"] = tgt_rel
        out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _setup_font():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    fp = fm.FontProperties(fname=FONT_PATH)
    plt.rcParams["font.family"] = fp.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_stage1(summary: pd.DataFrame, out_path: Path):
    plt = _setup_font()
    df = summary[summary["stage"] == "stage1"]
    pairs = ["F-L", "F-Fbar", "F-COP"]
    pair_disp = {"F-L": "F→L", "F-Fbar": "F→Fbar", "F-COP": "F→COP"}
    colors = {"F-L": "#1f77b4", "F-Fbar": "#d62728", "F-COP": "#2ca02c"}
    text_offsets = {"F-L": (10, -14), "F-Fbar": (10, 9), "F-COP": (-58, 8)}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, ds in zip(axes, DATASETS):
        sub = df[df["dataset"] == ds]
        vals = []
        for pid in pairs:
            a_short, b_short = pid.split("-")
            dir_fwd = f"{a_short}->{b_short}"
            dir_rev = f"{b_short}->{a_short}"
            for method, marker, fill, msize in (
                ("linear", "o", colors[pid], 90),
                ("mlp", "^", "none", 110),
            ):
                r1 = sub[(sub["pair_id"] == pid) & (sub["direction"] == dir_fwd) & (sub["method"] == method)]
                r2 = sub[(sub["pair_id"] == pid) & (sub["direction"] == dir_rev) & (sub["method"] == method)]
                if len(r1) and len(r2):
                    x = float(r1["mean_S"].iloc[0])
                    y = float(r2["mean_S"].iloc[0])
                    vals.extend([x, y])
                    ax.scatter(
                        [x], [y], s=msize, marker=marker,
                        facecolor=fill if marker == "o" else "none",
                        edgecolor=colors[pid], linewidths=1.8,
                        label=f"{pair_disp[pid]} {'线性' if method=='linear' else 'MLP'}",
                    )
                    if method == "linear":
                        ax.annotate(
                            pair_disp[pid],
                            (x, y),
                            textcoords="offset points",
                            xytext=text_offsets[pid],
                            fontsize=8,
                            color=colors[pid],
                        )
        lim_lo = min([-0.02] + vals) - 0.04 if vals else -0.1
        lim_hi = max([0.12] + vals) + 0.04 if vals else 1.05
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
                linestyle="--", color="gray", linewidth=1, label="y = x")
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.axhline(0, color="lightgray", lw=0.8)
        ax.axvline(0, color="lightgray", lw=0.8)
        ax.set_title(f"{DS_NAMES[ds]}（{ds}）")
        ax.set_xlabel("S(来源→目标)（横轴：F→派生量）")
        ax.grid(alpha=0.25)
        if ds == DATASETS[0]:
            handles, labels = ax.get_legend_handles_labels()
            seen = set()
            hh, ll = [], []
            for h, l in zip(handles, labels):
                if l not in seen:
                    hh.append(h); ll.append(l); seen.add(l)
            ax.legend(hh, ll, fontsize=7, loc="lower right", ncol=1)
    axes[0].set_ylabel("S(目标→来源)（纵轴：派生量→F）")
    fig.suptitle("Stage-1 已知派生边：双向恢复 S（线性=实心圆，MLP=空心三角；均值跨折）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stage2(summary: pd.DataFrame, out_path: Path):
    plt = _setup_font()
    df = summary[summary["stage"] == "stage2"]
    pairing_name = {"S1": "S1 空间总量拆分", "T1": "T1 时间均值拆分", "T3": "T3 时间标准化拆分"}
    # Four 2D relations per panel, x from a source branch -> X, y from X -> branch/role.
    series = [
        ("θ↔X", "theta", "theta", "#1f77b4"),
        ("R↔X", "R", "R", "#d62728"),
        ("joint→X / X→θ", "joint", "theta", "#2ca02c"),
        ("joint→X / X→R", "joint", "R", "#9467bd"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(16, 15), sharex=True, sharey=True)
    for i, ds in enumerate(DATASETS):
        for j, pairing in enumerate(STAGE2_PAIRINGS):
            ax = axes[i, j]
            sub = df[(df["dataset"] == ds) & (df["pair_id"] == pairing)]
            all_vals = []
            for label, x_branch, y_branch, color in series:
                xdir = f"{x_branch}->X"
                ydir = f"X->{y_branch}"
                for method, marker in (("linear", "o"), ("mlp", "^")):
                    rx = sub[(sub["direction"] == xdir) & (sub["method"] == method)]
                    ry = sub[(sub["direction"] == ydir) & (sub["method"] == method)]
                    if len(rx) and len(ry):
                        x = float(rx["mean_S"].iloc[0])
                        y = float(ry["mean_S"].iloc[0])
                        all_vals += [x, y]
                        ax.scatter(
                            [x], [y], s=70 if marker == "o" else 95,
                            marker=marker,
                            facecolor=color if marker == "o" else "none",
                            edgecolor=color, linewidths=1.5,
                            label=f"{label} {'线性' if method=='linear' else 'MLP'}",
                        )
            vals = all_vals if all_vals else [0.0, 1.0]
            lo = min([-0.1] + vals)
            hi = max([1.05] + vals)
            pad = 0.08 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="gray", lw=1)
            ax.axhline(0, color="lightgray", lw=0.8)
            ax.axvline(0, color="lightgray", lw=0.8)
            ax.grid(alpha=0.25)
            ax.set_title(f"{DS_NAMES[ds]} · {pairing_name[pairing]}", fontsize=10)
            if i == 2:
                ax.set_xlabel("S(分支编码→X)（横轴）")
            if j == 0:
                ax.set_ylabel("S(X编码→分支)（纵轴）")
            if i == 0 and j == 0:
                hh, ll = ax.get_legend_handles_labels()
                seen = set()
                uhh, ull = [], []
                for h, l in zip(hh, ll):
                    if l not in seen:
                        uhh.append(h); ull.append(l); seen.add(l)
                ax.legend(uhh, ull, fontsize=6, loc="lower right")
    fig.suptitle("Stage-2 分支编码与母场 X：双向恢复 S（实心圆=线性，空心三角=MLP；均值跨折）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-limit", type=int, default=None, help="debug: only first N folds per dataset")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--k-target", type=int, default=4096)
    ap.add_argument("--lambdas", type=str, default="0.01,0.1,1,10,100,1000")
    args = ap.parse_args()
    current = ROOT / "results_display/阶段一二_结果整理/manifest.json"
    if current.exists() and json.loads(current.read_text()).get("representation_version") == "per_timestep_128_v1":
        raise RuntimeError("旧8维恢复试算入口已停用；当前结果请使用 full_bidirectional_recovery.py。")

    t_start = time.time()
    lambdas = [float(x) for x in args.lambdas.split(",")]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Building target cache ...", flush=True)
    t0 = time.time()
    for ds in DATASETS:
        build_target_cache(ds, args.k_target)
    print(f"Target cache built in {time.time()-t0:.1f}s", flush=True)

    tasks = []
    for ds in DATASETS:
        dirs = build_directions(ds)
        folds = N_FOLDS[ds] if args.fold_limit is None else min(args.fold_limit, N_FOLDS[ds])
        for f in range(folds):
            tasks.append((ds, f, dirs, lambdas))

    all_rows = []
    if args.workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(args.workers, len(tasks))) as pool:
            for rows in pool.imap_unordered(process_fold, tasks):
                all_rows.extend(rows)
    else:
        for tk in tasks:
            all_rows.extend(process_fold(tk))

    detail = pd.DataFrame(all_rows)
    # Stable ordering.
    def sort_key(df):
        stage_order = {"stage1": 0, "stage2": 1}
        out = df.copy()
        out["_stage_order"] = out["stage"].map(stage_order)
        method_order = {"linear": 0, "mlp": 1}
        out["_method_order"] = out["method"].map(method_order)
        return out.sort_values(
            ["dataset", "_stage_order", "pair_id", "direction", "method", "fold"]
        ).drop(columns=["_stage_order", "_method_order"])

    detail = sort_key(detail)
    detail_path = OUT_DIR / "bidirectional_recovery_per_fold.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    summary = summarize(detail)
    summary = summary.sort_values(
        ["dataset", "stage", "pair_id", "direction", "method"]
    ).reset_index(drop=True)
    summary_path = OUT_DIR / "bidirectional_recovery_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    stage1_png = ROOT / "results_display/阶段一二_结果整理/01_阶段一/补充/stage1_2d.png"
    stage1_png.parent.mkdir(parents=True, exist_ok=True)
    stage2_png = ROOT / "results_display/阶段一二_结果整理/02_阶段二/补充/stage2_2d.png"
    stage2_png.parent.mkdir(parents=True, exist_ok=True)
    plot_stage1(summary, stage1_png)
    plot_stage2(summary, stage2_png)

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": str(Path(__file__).resolve()),
        "protocol": PROTOCOL,
        "datasets": DATASETS,
        "n_folds_by_dataset": {ds: (N_FOLDS[ds] if args.fold_limit is None else min(args.fold_limit, N_FOLDS[ds])) for ds in DATASETS},
        "config": {
            "k_target_max_elements": args.k_target,
            "target_subsampling": "deterministic rng.choice without replacement per (dataset,key), seed=crc32('dataset:key'); targets with D<=k_target used in full",
            "linear_ridge_lambdas": lambdas,
            "mlp": {"hidden": [64, 64], "activation": "ReLU", "optimizer": "Adam",
                    "lr": 1e-3, "weight_decay": 1e-4, "max_epochs": 150,
                    "early_stopping_patience": 20, "seed": 0, "batch": "full"},
            "baseline_mu": "train-split elementwise mean on valid elements only",
            "S_formula": "1 - MSE_test(pred, target) / MSE_test(train_mean, target), pooled over test instances and valid elements; raw (no clipping)",
            "embedding_dim": 8,
            "validity": "adapted cache mask_file (if present) & finite; elements with no valid train entry excluded per fold",
            "stage1_pairs": [list(x) for x in STAGE1_PAIRS],
            "stage2_pairings": STAGE2_PAIRINGS,
            "stage2_directions": [list(x) for x in STAGE2_DIRECTIONS],
        },
        "inputs": {
            "stage1_adapted_cache_meta": f"experiments/full_sequence_har/stage1_axis_formal/adapted_cache/<dataset>/cache_meta.json",
            "stage1_embeddings": "experiments/full_sequence_har/stage1_axis_formal/<dataset>/fold_<f>/checkpoints/task_loso/<object>/embeddings.npz",
            "stage2_embeddings": "experiments/full_sequence_har/stage2_decoupling_formal/<dataset>/fold_<f>/checkpoints/task_loso/<pairing>/<branch>/embeddings.npz",
            "recon_summaries": [
                "experiments/full_sequence_har/stage1_axis_formal/aggregate/stage1_object_protocol_summary.csv",
                "experiments/full_sequence_har/stage2_decoupling_formal/aggregate/stage2_branch_summary.csv",
            ],
        },
        "outputs": {},
    }
    for p in (detail_path, summary_path, stage1_png, stage2_png):
        manifest["outputs"][p.name] = {
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": _sha256(p),
        }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done in {time.time()-t_start:.1f}s -> {OUT_DIR}", flush=True)
    print(summary[["dataset", "stage", "pair_id", "direction", "method", "mean_S"]].to_string(index=False))


if __name__ == "__main__":
    main()
