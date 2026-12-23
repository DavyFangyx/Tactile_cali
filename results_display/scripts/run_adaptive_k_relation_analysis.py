#!/usr/bin/env python3
"""Adaptive-K sensitivity of the per_timestep_128_v1 relation pipeline.

Read-only with respect to the frozen encoders and the original fixed-k=5
results.  For every encoded object/branch, PCA95 is fit on the common source
train split; k-means is evaluated for K=2..K_max in that PCA95 space and the
K with the largest source-train silhouette score is selected.  The selected
centres and PCA are then frozen and applied to val/test.  Bidirectional F/C
and linear CKA are computed on exactly the same common instance support as
the existing representative-fold relation table.

Output tables contain both the adaptive-K and the reproduced fixed-k=5
relations, plus the per-object K selection record.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
import ctypes
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import argparse
import gc
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "DomainBed"))
sys.path.insert(0, str(ROOT / "results_display/scripts"))

import numpy as np
import pandas as pd

from domainbed import tactile_stage1_stage2_analysis as A
from domainbed import emg_sequence_info_space as IS

VERSION = "per_timestep_128_v1"
DISCRETIZATION_VERSION = "adaptive_k_silhouette_pca95_v1"
S1 = ROOT / "experiments/full_sequence_har/stage1_axis_formal_per_timestep_128_v1"
S2 = ROOT / "experiments/full_sequence_har/stage2_decoupling_formal_per_timestep_128_v1"
CACHE = ROOT / "experiments/full_sequence_har/stage1_axis_formal/adapted_cache"
SIDES = ("train", "val", "test")
CORE = ["field.load", "spatial.load_total", "time.field_mean"]
EXTRA = ["time.field_std", "time.load_total_mean", "time.load_total_std",
         "time.contact_occupancy_ratio", "time.cop_mean"]
DS_FOLDS = {
    "TactileSelfAction": [0, 4, 8],
    "TactileUnderPressureAction": [0, 5, 9],
    "TactileMovePortAction": [0, 12, 23],
}
STAGE2_PAIRINGS = ["T1", "T3", "T4", "D1", "D2"]
STAGE2_ROLES = ["X", "theta", "R"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _guard_cuda(device):
    device = str(device)
    if not device.startswith("cuda"):
        return
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        raise RuntimeError(
            "CUDA device requested but CUDA_VISIBLE_DEVICES is unset; "
            "allowed physical GPUs are [5, 6, 7]")
    try:
        ids = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise RuntimeError(
            f"non-numeric CUDA_VISIBLE_DEVICES={raw!r}; allowed [5,6,7]"
        ) from exc
    if not ids or any(i not in (5, 6, 7) for i in ids):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={raw!r} is outside allowed [5, 6, 7]")


def load_features(folder, cache, key, device):
    """Load saved ordered-flatten embeddings or rebuild them from encoder.pt."""
    import torch
    from domainbed import tactile_stage1_stage2_formal as F
    from domainbed.scripts import run_tactile_per_timestep_128_v1_calibration as C

    result = read(folder / "branch_result.json")
    assert result["representation_version"] == VERSION, folder
    assert result["analysis_view"] == "ordered_flatten", folder
    ids = {s: [str(i) for i in result["instance_ids"][s]] for s in SIDES}
    z = {}
    with np.load(folder / "embeddings.npz", allow_pickle=False) as saved:
        complete = all(s + "_embeddings" in saved for s in SIDES)
        if complete:
            for s in SIDES:
                assert list(saved[s + "_instance_ids"].astype(str)) == ids[s]
                z[s] = saved[s + "_embeddings"].astype(np.float32)
    if not complete:
        payload = torch.load(folder / "encoder.pt", map_location="cpu",
                             weights_only=False)
        enc = F.encoder_from_checkpoint_payload(payload, device=device)
        for s in SIDES:
            items = cache.get_items(key, ids[s])
            arrays, _, _ = C._clean_arrays(items, ids[s])
            z[s] = enc.encode_latent_batch(arrays)
        del enc, payload
    shape = result.get("latent_shape") or result["encoder"]["latent_shape"]
    z = {s: a.reshape((len(ids[s]),) + tuple(shape)) for s, a in z.items()}
    return {"ids": ids, "z": z, "result": result,
            "time": len(shape) == 2, "folder": str(folder)}


def _common_ids(objects):
    common = {s: list(next(iter(objects.values()))["ids"][s]) for s in SIDES}
    for s in SIDES:
        common[s] = [i for i in common[s]
                     if all(i in set(o["ids"][s]) for o in objects.values())]
    return common


def _bysplit(objects, common):
    out = {}
    for oid, obj in objects.items():
        bysplit = {}
        for s in SIDES:
            pos = {i: j for j, i in enumerate(obj["ids"][s])}
            indices = [pos[i] for i in common[s]]
            bysplit[s] = {
                "ids": list(common[s]),
                "emb": obj["z"][s][indices].reshape(len(indices), -1),
            }
        out[oid] = bysplit
    return out


def _fit_adaptive(bysplit, all_ids, k_min=2, k_max=10, seed=0):
    """Select K by source-train silhouette in PCA95 space and label all splits."""
    train_emb = np.asarray(bysplit["train"]["emb"], dtype=np.float64)
    pca = IS.fit_pca_full_svd(train_emb)
    meta = {
        "pca_status": pca.get("status"),
        "pca_reason": pca.get("reason"),
        "d95": pca.get("d95"),
        "n_train": int(len(train_emb)),
        "n_common": int(len(all_ids)),
        "k_selection_metric": "silhouette_euclidean_on_source_train_pca95",
        "k_min": int(k_min),
        "k_max": int(k_max),
        "k_fixed_reference": 5,
        "k_adaptive": None,
        "kmeans_status": None,
        "kmeans_reason": None,
        "candidate_scores": None,
        "selected_silhouette": None,
        "selected_inertia": None,
        "selected_min_cluster_size": None,
        "selected_max_cluster_size": None,
    }
    labels = np.full(len(all_ids), -1, dtype=np.int64)
    if pca.get("status") != "ok":
        meta["kmeans_reason"] = "pca_not_ok"
        return labels, meta, pca, None

    d95 = int(pca["d95"])
    Z = IS.transform_pca(pca, train_emb)[:, :d95]
    n = int(Z.shape[0])
    n_unique = int(len(np.unique(np.round(Z, 10), axis=0)))
    k_hi = min(int(k_max), n_unique, n - 1)
    candidates = list(range(max(2, int(k_min)), k_hi + 1))
    if not candidates:
        meta["kmeans_status"] = "insufficient_data"
        meta["kmeans_reason"] = (
            f"no candidate k in [{k_min},{k_max}] with n={n}, "
            f"n_distinct_pca95={n_unique}")
        return labels, meta, pca, None

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    scored = []
    best_model = None
    best_k = None
    best_sil = -np.inf
    for k in candidates:
        km = KMeans(n_clusters=int(k), init="k-means++", n_init=50,
                    max_iter=300, tol=1e-4, random_state=int(seed),
                    algorithm="lloyd")
        y = km.fit_predict(Z)
        counts = np.bincount(y, minlength=int(k))
        sil = float(silhouette_score(Z, y, metric="euclidean"))
        row = {
            "k": int(k),
            "silhouette": sil,
            "inertia": float(km.inertia_),
            "n_iter": int(getattr(km, "n_iter_", -1)),
            "occupied_clusters": int(np.sum(counts > 0)),
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
        }
        scored.append(row)
        # Deterministic tie-break: larger silhouette, then smaller K.
        if (sil > best_sil + 1e-12 or
                (abs(sil - best_sil) <= 1e-12 and
                 (best_k is None or k < best_k))):
            best_sil = sil
            best_k = int(k)
            best_model = km
    meta.update({
        "kmeans_status": "ok",
        "k_adaptive": int(best_k),
        "selected_silhouette": float(best_sil),
        "selected_inertia": float(best_model.inertia_),
        "selected_min_cluster_size": int(min(
            r["min_cluster_size"] for r in scored if r["k"] == best_k)),
        "selected_max_cluster_size": int(max(
            r["max_cluster_size"] for r in scored if r["k"] == best_k)),
        "candidate_scores": json.dumps(scored, ensure_ascii=False),
    })
    # Freeze the selected source-train model; label every split by its PCA
    # transform only (no refitting / no test participation).
    pred = {}
    for s in SIDES:
        Zs = IS.transform_pca(pca, np.asarray(bysplit[s]["emb"],
                                              dtype=np.float64))[:, :d95]
        pred[s] = best_model.predict(Zs).astype(np.int64)
    pos = {}
    for s in SIDES:
        for j, iid in enumerate(bysplit[s]["ids"]):
            pos[str(iid)] = (s, j)
    for j, iid in enumerate(all_ids):
        p = pos.get(str(iid))
        if p is not None:
            labels[j] = int(pred[p[0]][p[1]])
    meta["occupied_label_classes"] = int(len(np.unique(labels[labels >= 0])))
    return labels, meta, pca, best_model


def _gram(z, device="cpu"):
    import torch
    x = torch.as_tensor(np.asarray(z, dtype=np.float32), dtype=torch.float64,
                        device=device)
    x = x.reshape(x.shape[0], -1)
    x = x - x.mean(0, keepdim=True)
    g = (x @ x.T).detach().cpu().numpy()
    del x
    return g


def _cka_from_grams(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / den) if den > 0 else None


def _classify_f(x, y):
    if x is None or y is None:
        return "not_estimable"
    if x >= .9 and y >= .9:
        return "coincident"
    if x <= .1 and y <= .1:
        return "weak"
    if x >= .9 or y >= .9:
        return "directed_candidate"
    return "partial"


def relation_tables(objects, meta, k_min, k_max, device="cpu"):
    common = _common_ids(objects)
    all_ids = [i for s in SIDES for i in common[s]]
    by = _bysplit(objects, common)
    fixed_labels = {}
    adaptive_labels = {}
    selection_rows = []
    grams = {}
    for oid in objects:
        labels_f, info_f, pca_f, _ = A.discretize_for_ids(
            by[oid], all_ids, k=5, seed=0)
        labels_a, info_a, pca_a, km_a = _fit_adaptive(
            by[oid], all_ids, k_min=k_min, k_max=k_max, seed=0)
        fixed_labels[oid] = labels_f
        adaptive_labels[oid] = labels_a
        grams[oid] = _gram(np.concatenate(
            [by[oid][s]["emb"] for s in SIDES]), device=device)
        selection_rows.append({
            **meta,
            "object_id": oid,
            "discretization_version": DISCRETIZATION_VERSION,
            "n_common": int(len(all_ids)),
            "n_train": info_a.get("n_train"),
            "n_fixed_k": 5,
            "fixed_kmeans_status": info_f.get("kmeans_status"),
            "pca_status": info_a.get("pca_status"),
            "pca_reason": info_a.get("pca_reason"),
            "d95": info_a.get("d95"),
            "k_adaptive": info_a.get("k_adaptive"),
            "kmeans_status": info_a.get("kmeans_status"),
            "kmeans_reason": info_a.get("kmeans_reason"),
            "k_selection_metric": info_a.get("k_selection_metric"),
            "selected_silhouette": info_a.get("selected_silhouette"),
            "selected_min_cluster_size": info_a.get("selected_min_cluster_size"),
            "selected_max_cluster_size": info_a.get("selected_max_cluster_size"),
            "occupied_label_classes": info_a.get("occupied_label_classes"),
            "candidate_scores": info_a.get("candidate_scores"),
        })
    fixed_rows, adaptive_rows, compare_rows = [], [], []
    for a, b in itertools.combinations(objects, 2):
        ff = A.relation_score_row(fixed_labels[a], fixed_labels[b])
        fr = A.relation_score_row(fixed_labels[b], fixed_labels[a])
        af = A.relation_score_row(adaptive_labels[a], adaptive_labels[b])
        ar = A.relation_score_row(adaptive_labels[b], adaptive_labels[a])
        cka = _cka_from_grams(grams[a], grams[b])
        fclass_f = _classify_f(ff["F"], fr["F"])
        fclass_a = _classify_f(af["F"], ar["F"])
        fixed_rows.append({
            **meta, "object_a": a, "object_b": b,
            "support": "common_train_val_test_descriptive",
            "n_common": len(all_ids),
            "F_a_to_b": ff["F"], "F_b_to_a": fr["F"],
            "C_a_to_b": ff["C"], "C_b_to_a": fr["C"],
            "cka": cka, "F_class": fclass_f,
        })
        adaptive_rows.append({
            **meta, "object_a": a, "object_b": b,
            "support": "common_train_val_test_descriptive",
            "n_common": len(all_ids),
            "F_a_to_b": af["F"], "F_b_to_a": ar["F"],
            "C_a_to_b": af["C"], "C_b_to_a": ar["C"],
            "cka": cka, "F_class": fclass_a,
            "discretization_version": DISCRETIZATION_VERSION,
            "k_a_adaptive": next(r["k_adaptive"] for r in selection_rows
                                  if r["object_id"] == a),
            "k_b_adaptive": next(r["k_adaptive"] for r in selection_rows
                                  if r["object_id"] == b),
        })
        def _delta(x, y):
            return None if (x is None or y is None) else float(x - y)
        compare_rows.append({
            **meta, "object_a": a, "object_b": b,
            "n_common": len(all_ids),
            "k_a_fixed": 5, "k_b_fixed": 5,
            "k_a_adaptive": adaptive_rows[-1]["k_a_adaptive"],
            "k_b_adaptive": adaptive_rows[-1]["k_b_adaptive"],
            "F_a_to_b_fixed_k5": ff["F"], "F_b_to_a_fixed_k5": fr["F"],
            "F_a_to_b_adaptive": af["F"], "F_b_to_a_adaptive": ar["F"],
            "C_a_to_b_fixed_k5": ff["C"], "C_b_to_a_fixed_k5": fr["C"],
            "C_a_to_b_adaptive": af["C"], "C_b_to_a_adaptive": ar["C"],
            "cka": cka, "F_class_fixed_k5": fclass_f,
            "F_class_adaptive": fclass_a,
            "delta_F_a_to_b": _delta(af["F"], ff["F"]),
            "delta_F_b_to_a": _delta(ar["F"], fr["F"]),
            "delta_C_a_to_b": _delta(af["C"], ff["C"]),
            "delta_C_b_to_a": _delta(ar["C"], fr["C"]),
            "F_class_changed": bool(fclass_f != fclass_a),
        })
    return fixed_rows, adaptive_rows, compare_rows, selection_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(
        ROOT / "results_display/阶段一二_结果整理/自适应K版本/数据表"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--k_min", type=int, default=2)
    ap.add_argument("--k_max", type=int, default=10)
    ap.add_argument("--torch_threads", type=int, default=32)
    args = ap.parse_args()
    _guard_cuda(args.device)
    import torch
    from domainbed import tactile_stage1_stage2_formal as F
    torch.set_num_threads(int(args.torch_threads))

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_fixed, all_adapt, all_compare, all_sel = [], [], [], []
    started = time.time()
    for ds, folds in DS_FOLDS.items():
        cache = F.AdaptedCache(str(CACHE / ds))
        for fold in folds:
            t0 = time.time()
            meta = {"dataset": ds, "fold": fold, "stage": 1,
                    "representation_version": VERSION, "protocol": "task_loso"}
            objects = {}
            for oid in CORE + EXTRA:
                folder = S1 / ds / f"fold_{fold}/checkpoints/task_loso" / oid
                objects[oid] = load_features(folder, cache, oid, args.device)
            f, a, c, s = relation_tables(objects, meta, args.k_min,
                                         args.k_max, device=args.device)
            all_fixed += f; all_adapt += a; all_compare += c; all_sel += s
            print(json.dumps({**meta, "stage": 1, "rows": len(a),
                              "sec": round(time.time() - t0, 1)}), flush=True)
            del objects
            gc.collect()
            for pairing in STAGE2_PAIRINGS:
                meta2 = {**meta, "stage": 2, "pairing": pairing}
                group = {}
                for role in STAGE2_ROLES:
                    folder = (S2 / ds / f"fold_{fold}/checkpoints/task_loso" /
                              pairing / role)
                    key = cache.branch_map[pairing]["roles"][role]["input_key"]
                    group[role] = load_features(folder, cache, key, args.device)
                f, a, c, s = relation_tables(group, meta2, args.k_min,
                                            args.k_max, device=args.device)
                all_fixed += f; all_adapt += a; all_compare += c; all_sel += s
                print(json.dumps({**meta2, "rows": len(a),
                                  "sec": round(time.time() - t0, 1)}), flush=True)
                del group
                gc.collect()
    df = pd.DataFrame(all_adapt)
    df.to_csv(out / "派生量关系_代表折_自适应K.csv", index=False)
    pd.DataFrame(all_compare).to_csv(
        out / "固定K5与自适应K_关系比较.csv", index=False)
    pd.DataFrame(all_sel).to_csv(
        out / "自适应K_离散化选择.csv", index=False)
    # Summary tables by dataset/stage.
    c = pd.DataFrame(all_compare)
    if len(c):
        rows = []
        for (ds, stage), g in c.groupby(["dataset", "stage"], dropna=False):
            rows.append({
                "dataset": ds, "stage": stage, "n_pairs": len(g),
                "n_F_class_changed": int(g["F_class_changed"].sum()),
                "mean_abs_delta_F_a_to_b": float(
                    g["delta_F_a_to_b"].abs().mean()),
                "mean_abs_delta_F_b_to_a": float(
                    g["delta_F_b_to_a"].abs().mean()),
                "max_abs_delta_F_a_to_b": float(
                    g["delta_F_a_to_b"].abs().max()),
                "max_abs_delta_F_b_to_a": float(
                    g["delta_F_b_to_a"].abs().max()),
                "mean_abs_delta_C_a_to_b": float(
                    g["delta_C_a_to_b"].abs().mean()),
                "mean_abs_delta_C_b_to_a": float(
                    g["delta_C_b_to_a"].abs().mean()),
            })
        pd.DataFrame(rows).to_csv(
            out / "自适应K_关系变化汇总.csv", index=False)
    sel = pd.DataFrame(all_sel)
    if len(sel):
        sel.to_csv(out / "自适应K_离散化选择.csv", index=False)
        rows = []
        for (ds, stage, oid), g in sel.groupby(
                ["dataset", "stage", "object_id"], dropna=False):
            ks = [int(x) for x in g["k_adaptive"].dropna().tolist()]
            rows.append({
                "dataset": ds, "stage": stage, "object_id": oid,
                "n_folds": int(len(g)),
                "k_values": ",".join(map(str, ks)),
                "k_mean": float(np.mean(ks)) if ks else None,
                "k_min": min(ks) if ks else None,
                "k_max": max(ks) if ks else None,
            })
        pd.DataFrame(rows).to_csv(
            out / "自适应K_逐对象选择汇总.csv", index=False)
    summary = {
        "schema": "adaptive_k_relation_analysis/v1",
        "representation_version": VERSION,
        "discretization_version": DISCRETIZATION_VERSION,
        "selection": "source-train silhouette on PCA95; K range %d..%d; "
                     "KMeans n_init=50, max_iter=300, tol=1e-4, seed=0"
                     % (args.k_min, args.k_max),
        "n_relation_rows_fixed": len(all_fixed),
        "n_relation_rows_adaptive": len(all_adapt),
        "n_selection_rows": len(all_sel),
        "elapsed_sec": round(time.time() - started, 1),
        "fixed_rows": all_fixed,
    }
    # Validate the reproduced fixed-k=5 rows against the existing official
    # representative-fold table (read-only check).
    official_path = ROOT / (
        "results_display/阶段一二_结果整理/per_timestep_128_v1/"
        "派生量关系_代表折.csv")
    if official_path.exists() and len(all_fixed):
        off = pd.read_csv(official_path, keep_default_na=False)
        rep = pd.DataFrame(all_fixed).fillna("")
        for x in (off, rep):
            x["pairing"] = (x["pairing"].fillna("")
                            if "pairing" in x.columns else "")
            x["_key"] = (x[["dataset", "fold", "pairing",
                            "object_a", "object_b"]]
                         .astype(str).agg("|".join, axis=1))
        check_cols = ["n_common", "F_a_to_b", "F_b_to_a", "C_a_to_b",
                      "C_b_to_a", "cka"]
        col_tol = {"n_common": 0.0, "F_a_to_b": 1e-8,
                   "F_b_to_a": 1e-8, "C_a_to_b": 1e-8,
                   "C_b_to_a": 1e-8, "cka": 1e-4}
        all_ok = pd.Series(True, index=off.index)
        rep_idx = rep.set_index("_key")
        matched_keys = off["_key"].isin(rep_idx.index)
        diffs = {}
        for col in check_cols:
            left = off.loc[matched_keys, ["_key", col]].copy()
            right = rep.loc[:, ["_key", col]].drop_duplicates("_key")
            mm = left.merge(right, on="_key", how="left",
                            suffixes=("_official", "_repro"))
            x = pd.to_numeric(mm[col + "_official"], errors="coerce")
            y = pd.to_numeric(mm[col + "_repro"], errors="coerce")
            ok = x.notna() & y.notna()
            diff = np.abs(x - y)
            tol = float(col_tol[col])
            diffs[col] = {
                "n_matched": int(len(mm)),
                "n_numeric": int(ok.sum()),
                "tolerance": tol,
                "n_gt_tolerance": int((diff[ok] > tol).sum()),
                "max_abs_diff": (float(np.nanmax(diff[ok]))
                                 if ok.any() else None),
            }
            numeric_bad = pd.Series(False, index=off.index)
            numeric_bad.loc[left.index] = (~ok).to_numpy() | (
                (diff > tol).fillna(True)).to_numpy()
            all_ok &= ~numeric_bad
        summary["fixed_reproduction_expected_n"] = int(len(off))
        summary["fixed_reproduction_match_n"] = int(matched_keys.sum())
        summary["fixed_reproduction_exact_pairs"] = int(
            (matched_keys & all_ok).sum())
        summary["fixed_reproduction_diff_gt_1e-8_pairs"] = int(
            (matched_keys & ~all_ok).sum())
        summary["fixed_reproduction_max_abs_diff"] = diffs
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                  indent=2))
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "fixed_rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
