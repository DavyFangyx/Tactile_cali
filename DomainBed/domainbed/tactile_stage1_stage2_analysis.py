"""Result organization and visualization helpers for the formal Stage-1 /
Stage-2 tactile run.

These helpers only read completed aggregate tables, frozen-encoder
embeddings and protocol metadata.  They never retrain encoders and never
modify formal results.  Relation scores, PCA and k-means reuse the exact
implementations already fixed for the information-space schema
(``emg_sequence_info_space``): centered full-SVD PCA, k-means++ on the
minimal PCA dimension reaching 95% explained variance, and the exact
hypergeometric fixed-marginal opportunity correction.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from domainbed import emg_sequence_info_space as IS


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def sha256_ids(ids):
    blob = json.dumps([str(x) for x in ids], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Embeddings / labels
# ---------------------------------------------------------------------------
def load_split_embeddings(path):
    """Load ``embeddings.npz`` into {split: {ids: [...], emb: ndarray}}."""
    z = np.load(path, allow_pickle=True)
    out = {}
    for split in ("train", "val", "test"):
        ids = [str(x) for x in z[f"{split}_instance_ids"]]
        emb = np.asarray(z[f"{split}_embeddings"], dtype=np.float64)
        out[split] = {"ids": ids, "emb": emb}
    return out


def concatenate_splits(emb_by_split, splits=("train", "val", "test")):
    ids = []
    arrays = []
    for s in splits:
        ids.extend(emb_by_split[s]["ids"])
        arrays.append(emb_by_split[s]["emb"])
    return ids, (np.concatenate(arrays, axis=0) if arrays else
                 np.zeros((0, 0)))


def load_record_meta(cache_meta_path):
    meta = read_json(cache_meta_path)
    recs = meta.get("record_metas") or []
    out = {}
    for r in recs:
        out[str(r["instance_id"])] = r
    return out, meta


def load_protocol_summary(result_path):
    res = read_json(result_path)
    ps = res.get("protocol_summary") or {}
    splits = ps.get("splits") or {}
    out = {
        "result_path": result_path,
        "protocol": ps.get("protocol"),
        "protocol_key": ps.get("protocol_key") or res.get("protocol_key"),
        "protocol_type": res.get("protocol_type"),
        "action": res.get("action"),
        "target": ps.get("target"),
        "classes": list(ps.get("classes") or []),
        "dataset_action_class_names": list(
            ps.get("dataset_action_class_names") or []),
        "held_out_subject": ps.get("held_out_subject"),
        "split_hash": ps.get("split_hash"),
        "n_expected": {},
        "instance_ids": {},
    }
    for side in ("train", "val", "test"):
        ids = [str(x) for x in (splits.get(side) or {}).get(
            "instance_ids", [])]
        out["instance_ids"][side] = ids
        out["n_expected"][side] = len(ids)
    return out


def encode_target_labels(instance_ids, record_meta, classes):
    """Encode action label Y and subject identity S for ``instance_ids``.

    Returns (y_labels, s_labels, y_class_names, s_class_names) with -1 for
    missing labels.  Action classes keep the protocol class order; subjects
    are ordered deterministically (numeric-aware natural sort).
    """
    y = np.full(len(instance_ids), -1, dtype=np.int64)
    class_names = list(classes)
    if not class_names:
        names = sorted({str(record_meta[i].get("class_name"))
                        for i in instance_ids if i in record_meta})
        class_names = names
    cidx = {c: j for j, c in enumerate(class_names)}
    subjects = sorted({str(record_meta[i].get("subject"))
                       for i in instance_ids if i in record_meta},
                      key=_subject_sort_key)
    sidx = {s: j for j, s in enumerate(subjects)}
    s = np.full(len(instance_ids), -1, dtype=np.int64)
    for j, iid in enumerate(instance_ids):
        r = record_meta.get(iid)
        if r is None:
            continue
        cn = r.get("class_name")
        if cn is not None and str(cn) in cidx:
            y[j] = cidx[str(cn)]
        subj = r.get("subject")
        if subj is not None and str(subj) in sidx:
            s[j] = sidx[str(subj)]
    return y, s, class_names, subjects


def _subject_sort_key(s):
    t = str(s)
    digits = "".join(ch for ch in t if ch.isdigit())
    return (0, int(digits), t) if digits else (1, 0, t)


# ---------------------------------------------------------------------------
# PCA / clustering nodes
# ---------------------------------------------------------------------------
def discretize_for_ids(emb_by_split, instance_ids, k=5, seed=0):
    """Discretize with PCA/kmeans fit on train; return labels on
    ``instance_ids`` (order preserved) and summary metadata."""
    train_emb = np.asarray(emb_by_split["train"]["emb"], dtype=np.float64)
    pca = IS.fit_pca_full_svd(train_emb)
    meta = {"pca_status": pca.get("status"), "pca_reason": None,
            "d95": pca.get("d95"), "kmeans_status": None,
            "kmeans_reason": None}
    labels = np.full(len(instance_ids), -1, dtype=np.int64)
    if pca.get("status") != "ok":
        meta["pca_reason"] = pca.get("reason")
        return labels, meta, pca, None
    km = IS.fit_kmeans_pca95(pca, train_emb, k, seed=seed)
    meta["kmeans_status"] = km.get("status")
    meta["kmeans_reason"] = km.get("reason")
    if km.get("status") != "ok":
        return labels, meta, pca, km
    pos = {}
    for s in ("train", "val", "test"):
        for j, iid in enumerate(emb_by_split[s]["ids"]):
            pos[str(iid)] = (s, j)
    # predict per split once (kmeans in PCA95 space)
    pred = {s: IS.predict_kmeans(km, pca, emb_by_split[s]["emb"])
            for s in ("train", "val", "test")}
    for j, iid in enumerate(instance_ids):
        p = pos.get(str(iid))
        if p is not None:
            labels[j] = int(pred[p[0]][p[1]])
    return labels, meta, pca, km


# ---------------------------------------------------------------------------
# Linear CKA and linear recovery
# ---------------------------------------------------------------------------
def linear_cka(X, Y):
    """Linear CKA between two [n, d] matrices on shared rows."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        return None
    if X.shape[0] < 2:
        return None
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = float(np.linalg.norm(Yc.T @ Xc, "fro") ** 2)
    dx = float(np.linalg.norm(Xc.T @ Xc, "fro"))
    dy = float(np.linalg.norm(Yc.T @ Yc, "fro"))
    den = dx * dy
    if den <= 0:
        return None
    return float(num / den)


def ridge_fit_predict(Xtr, Ytr, Xte, alpha=1e-2):
    """Multi-output ridge regression with intercept.

    ``Xtr`` [n_tr, d] -> ``Ytr`` [n_tr, m].  Returns predictions [n_te, m].
    Standardises X columns using train statistics; no target scaling.
    """
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Ytr = np.asarray(Ytr, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Xs = (Xtr - mu) / sd
    Xt = (Xte - mu) / sd
    ymu = Ytr.mean(axis=0, keepdims=True)
    Yc = Ytr - ymu
    d = Xs.shape[1]
    A = Xs.T @ Xs + float(alpha) * np.eye(d)
    try:
        W = np.linalg.solve(A, Xs.T @ Yc)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(A, Xs.T @ Yc, rcond=None)[0]
    return Xt @ W + ymu


def r2_score_multi(Ytrue, Ypred):
    Ytrue = np.asarray(Ytrue, dtype=np.float64)
    Ypred = np.asarray(Ypred, dtype=np.float64)
    ss_res = float(np.sum((Ytrue - Ypred) ** 2))
    ss_tot = float(np.sum((Ytrue - Ytrue.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot <= 0:
        return None
    return float(1.0 - ss_res / ss_tot)


def relative_l2(Ytrue, Ypred):
    Ytrue = np.asarray(Ytrue, dtype=np.float64)
    Ypred = np.asarray(Ypred, dtype=np.float64)
    den = float(np.linalg.norm(Ytrue))
    if den <= 0:
        return None
    return float(np.linalg.norm(Ytrue - Ypred) / den)


# ---------------------------------------------------------------------------
# Version isolation for analysis artifacts (features / PCA / quantizers)
# ---------------------------------------------------------------------------
def versioned_analysis_meta(feature_meta, artifact_type, *, extra=None):
    """Stamp a PCA/quantizer artifact with the feature version record."""
    meta = dict(feature_meta or {})
    out = {
        "artifact_type": artifact_type,
        "representation_version": meta.get("representation_version"),
        "encoder_template": meta.get("encoder_template"),
        "latent_shape": meta.get("latent_shape"),
        "feature_width": meta.get("feature_width"),
        "time_axis": meta.get("time_axis"),
        "analysis_view": meta.get("analysis_view"),
        "input_shape": meta.get("input_shape"),
        "target_shape": meta.get("target_shape"),
        "config_hash": meta.get("config_hash"),
        "split_hash": meta.get("split_hash"),
        "train_indices_hash": meta.get("train_indices_hash"),
        "val_indices_hash": meta.get("val_indices_hash"),
        "test_indices_hash": meta.get("test_indices_hash"),
    }
    if extra:
        out.update(extra)
    return out


def validate_analysis_bundle(feature_meta, *, pca_meta=None,
                             quantizer_meta=None, expected_version=None,
                             expected_latent_shape=None,
                             expected_analysis_view=None,
                             expected_instance_ids_hash=None) -> dict:
    """Verify feature/PCA/quantizer artifacts belong to one version.

    Rejects mixing legacy global 8-dim artifacts with per_timestep_128_v1
    features; checks representation_version, latent_shape, analysis_view and
    the common train-instance index hash.
    """
    from domainbed import tactile_sequence_component_encoders as ENC
    if expected_analysis_view is None and expected_version == \
            ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        expected_analysis_view = "ordered_flatten"
    errors = []
    recs = [("feature", dict(feature_meta or {}))]
    if pca_meta is not None:
        recs.append(("pca", dict(pca_meta)))
    if quantizer_meta is not None:
        recs.append(("quantizer", dict(quantizer_meta)))
    versions = set()
    for name, rec in recs:
        ver = str(rec.get("representation_version") or
                  ENC.REPRESENTATION_VERSION_LEGACY)
        versions.add(ver)
        if expected_version is not None and ver != str(expected_version):
            errors.append(f"{name}: representation_version {ver!r} != "
                          f"{expected_version!r}")
        chk = ENC.validate_representation_record(
            rec, expected_version=expected_version,
            expected_latent_shape=(
                expected_latent_shape if name != "quantizer" else None),
            expected_analysis_view=expected_analysis_view)
        errors.extend(f"{name}: {e}" for e in chk["errors"])
        if expected_instance_ids_hash is not None:
            h = rec.get("train_indices_hash")
            if h is None:
                errors.append(f"{name}: missing train_indices_hash")
            elif str(h) != str(expected_instance_ids_hash):
                errors.append(
                    f"{name}: train_indices_hash mismatch vs common ids")
    if len(versions) > 1:
        errors.append(f"mixed representation versions: {sorted(versions)}")
    return {"valid": len(errors) == 0, "errors": errors,
            "versions": sorted(versions)}


# ---------------------------------------------------------------------------
# Relation scores (wraps the fixed information-space implementation)
# ---------------------------------------------------------------------------
def relation_score_row(q_src, q_tgt):
    return IS.relation_scores(q_src, q_tgt)


def discretized_node_summary(labels, n_classes_occupied=None):
    lab = np.asarray(labels)
    return {
        "n_available": int(np.sum(lab >= 0)),
        "n_occupied_classes": int(len(np.unique(lab[lab >= 0]))),
    }
