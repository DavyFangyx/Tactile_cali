"""Information-space display and bidirectional field-relation analysis layer.

Implements ``z_notes/实验文档/03_信息空间分析与实验评价.md`` section
3-13 as a read-only analysis layer over existing Stage-1/Stage-2 components.
Frozen encoders require valid per-fold checkpoints (no random fallback);
PCA / KMeans / scalar quantizers fit on source-training data only; relations
use bit entropy and exact fixed-marginal permutation expectations on common
supports.  It does not change component operators, reference selection,
normalization, encoder training or DomainBed classification algorithms.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

from domainbed import tactile_components as TC
from domainbed import component_analysis as CA
from domainbed import tactile_static_reference as SR
from domainbed import tactile_treatments as TT
from domainbed import tactile_stage2_pipeline as S2
from domainbed.lib import splits
from domainbed.scripts import analyze_components as AC

try:
    import matplotlib as _mpl
except Exception:
    _mpl = None
try:
    import scipy
    from scipy.stats import hypergeom
    from scipy.special import gammaln as _scipy_gammaln
except Exception:
    scipy = None
    hypergeom = None
    _scipy_gammaln = None
try:
    import sklearn
    from sklearn.cluster import KMeans
except Exception:
    sklearn = None
    KMeans = None
try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = ImageDraw = ImageFont = None


TASK_NODE_ID = "task.action"
USABLE_STATUSES = ("valid", "unseen_value")
PCA_EPS = 1e-12
MI_EPS = 1e-12


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    raise TypeError(type(o))


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _csv_value(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        fv = float(v)
        return "" if not np.isfinite(fv) else fv
    if isinstance(v, (np.ndarray, list, dict, tuple)):
        return json.dumps(v, ensure_ascii=False, default=_json_default)
    return v


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_value(r.get(k, "")) for k in fieldnames})


def format_label(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (np.bool_, bool)):
        return str(bool(v))
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    if isinstance(v, (np.floating, float)):
        return repr(float(v))
    return str(v)


def label_key(v):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bool):
        return ("bool", int(v))
    if isinstance(v, (int, np.integer)):
        return ("int", int(v))
    if isinstance(v, (float, np.floating)):
        return ("float", float(v))
    return ("str", str(v))


def _hash_obj(obj):
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      default=_json_default)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def hash_indices(indices):
    arr = [int(x) for x in np.asarray(indices, dtype=np.int64).ravel()]
    return _hash_obj({"indices": arr})


def software_versions():
    def _ver(mod):
        return None if mod is None else getattr(mod, "__version__", "unknown")
    versions = {
        "python": sys.version.split()[0],
        "numpy": _ver(np),
        "scipy": _ver(scipy),
        "sklearn": _ver(sklearn),
        "pandas": None,
        "torch": None,
        "PIL": _ver(Image) if Image is not None else None,
        "matplotlib": _ver(_mpl),
    }
    try:
        import pandas as pd
        versions["pandas"] = pd.__version__
    except Exception:
        pass
    try:
        import torch
        versions["torch"] = torch.__version__
    except Exception:
        pass
    return versions


# ---------------------------------------------------------------------------
# Entropy / information / exact fixed-marginal expectation
# ---------------------------------------------------------------------------
def canonical_label_array(labels, valid=None):
    vals = list(labels)
    n = len(vals)
    mask = np.ones(n, dtype=bool) if valid is None else \
        np.asarray(valid, dtype=bool)
    if len(mask) != n:
        raise ValueError("valid mask length mismatch")
    out = np.empty(n, dtype=object)
    for i in range(n):
        if not mask[i] or vals[i] is None:
            out[i] = None
            continue
        v = vals[i]
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            out[i] = None
        else:
            out[i] = label_key(v)
    return out


def _key_sort_tuple(k):
    if k is None:
        return ("z", "")
    return (str(k[0]), repr(k[1]))


def contingency_matrix(keys_i, keys_j):
    ui = sorted(set(keys_i), key=_key_sort_tuple)
    uj = sorted(set(keys_j), key=_key_sort_tuple)
    mi = {k: a for a, k in enumerate(ui)}
    mj = {k: b for b, k in enumerate(uj)}
    counts = np.zeros((len(ui), len(uj)), dtype=np.int64)
    for a, b in zip(keys_i, keys_j):
        counts[mi[a], mj[b]] += 1
    return counts, ui, uj


def entropy_bits_from_counts(counts):
    counts = np.asarray(counts, dtype=np.float64).ravel()
    n = counts.sum()
    if n <= 0:
        return 0.0
    p = counts[counts > 0] / n
    return float(-np.sum(p * np.log2(p)))


def entropy_bits(labels):
    counts = {}
    for x in labels:
        counts[x] = counts.get(x, 0) + 1
    return entropy_bits_from_counts(np.asarray(list(counts.values()),
                                               dtype=np.float64))


def mutual_information_from_contingency(counts):
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.sum()
    if n <= 0:
        return 0.0
    rows = counts.sum(axis=1)
    cols = counts.sum(axis=0)
    mi = 0.0
    for u in range(counts.shape[0]):
        au = rows[u]
        if au <= 0:
            continue
        for v in range(counts.shape[1]):
            bv = cols[v]
            c = counts[u, v]
            if c <= 0 or bv <= 0:
                continue
            mi += (c / n) * math.log2((c * n) / (au * bv))
    if -MI_EPS <= mi < 0.0:
        mi = 0.0
    return float(mi)


def expected_mi_fixed_margins_bits(counts):
    """Exact E_perm[I] (bits) under fixed row/column margins via the
    hypergeometric analytic formula (no n! enumeration, numerically stable)."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 2:
        raise ValueError("counts must be 2D")
    n = int(counts.sum())
    if n <= 0:
        return 0.0
    rows = counts.sum(axis=1).astype(np.int64)
    cols = counts.sum(axis=0).astype(np.int64)
    expected = 0.0
    if _scipy_gammaln is not None:
        # Vectorized log-hypergeometric PMF via gammaln.  This is the exact
        # same analytic sum as the scipy.stats.hypergeom.pmf formulation
        # C(au,h) C(n-au,bv-h) / C(n,bv), but avoids scipy's slow
        # generic pmf dispatch over thousands of h values for large n.
        lg_n = float(_scipy_gammaln(n + 1))
        for au in rows:
            au_i = int(au)
            if au_i <= 0:
                continue
            lg_au = float(_scipy_gammaln(au_i + 1))
            lg_n_au = float(_scipy_gammaln(n - au_i + 1))
            for bv in cols:
                bv_i = int(bv)
                if bv_i <= 0:
                    continue
                lo = max(1, au_i + bv_i - n)
                hi = min(au_i, bv_i)
                if lo > hi:
                    continue
                hs = np.arange(lo, hi + 1, dtype=np.float64)
                lp = (lg_au - _scipy_gammaln(hs + 1.0)
                      - _scipy_gammaln(au_i - hs + 1.0)
                      + lg_n_au - _scipy_gammaln(bv_i - hs + 1.0)
                      - _scipy_gammaln(n - au_i - bv_i + hs + 1.0)
                      - (lg_n - float(_scipy_gammaln(bv_i + 1.0))
                         - float(_scipy_gammaln(n - bv_i + 1.0))))
                pmf = np.exp(lp)
                terms = (hs / float(n)) * np.log2(
                    (n * hs) / float(au_i * bv_i))
                expected += float(np.sum(terms * pmf))
    elif hypergeom is not None:  # pragma: no cover
        for au in rows:
            au_i = int(au)
            if au_i <= 0:
                continue
            for bv in cols:
                bv_i = int(bv)
                if bv_i <= 0:
                    continue
                lo = max(1, au_i + bv_i - n)
                hi = min(au_i, bv_i)
                if lo > hi:
                    continue
                hs = np.arange(lo, hi + 1, dtype=np.int64)
                # scipy hypergeom(M=n, n=au, N=bv)
                # = C(au,h) C(n-au,bv-h) / C(n,bv)
                pmf = hypergeom.pmf(hs, n, au_i, bv_i)
                pmf = np.nan_to_num(pmf, nan=0.0, posinf=0.0, neginf=0.0)
                terms = (hs / float(n)) * np.log2(
                    (n * hs.astype(np.float64)) / float(au_i * bv_i))
                expected += float(np.sum(terms * pmf))
    else:  # pragma: no cover
        for au in rows:
            au_i = int(au)
            if au_i <= 0:
                continue
            for bv in cols:
                bv_i = int(bv)
                if bv_i <= 0:
                    continue
                lo = max(1, au_i + bv_i - n)
                hi = min(au_i, bv_i)
                for h in range(lo, hi + 1):
                    lp = _log_comb(au_i, h) + _log_comb(n - au_i, bv_i - h) - \
                        _log_comb(n, bv_i)
                    expected += (h / float(n)) * math.log2(
                        (n * h) / float(au_i * bv_i)) * math.exp(lp)
    if -1e-10 < expected < 0.0:
        expected = 0.0
    return float(expected)


def _log_comb(n, k):
    if k < 0 or k > n:
        return float("-inf")
    return float(math.lgamma(n + 1) - math.lgamma(k + 1) -
                 math.lgamma(n - k + 1))


def _snap_unit_interval(x):
    if x is None or not np.isfinite(x):
        return x
    if -MI_EPS <= x < 0.0:
        return 0.0
    if 1.0 < x <= 1.0 + MI_EPS:
        return 1.0
    return float(x)


def bidirectional_relation(labels_i, labels_j, valid_i=None, valid_j=None):
    li = list(labels_i)
    lj = list(labels_j)
    if len(li) != len(lj):
        raise ValueError("source/target label arrays must have equal length")
    n = len(li)
    vi = np.ones(n, dtype=bool) if valid_i is None else \
        np.asarray(valid_i, dtype=bool)
    vj = np.ones(n, dtype=bool) if valid_j is None else \
        np.asarray(valid_j, dtype=bool)
    if len(vi) != n or len(vj) != n:
        raise ValueError("valid masks must match label length")
    vi = vi & np.asarray([x is not None for x in li], dtype=bool)
    vj = vj & np.asarray([x is not None for x in lj], dtype=bool)
    common = vi & vj
    out = {
        "n_source_available": int(vi.sum()),
        "n_target_available": int(vj.sum()),
        "n_pair": int(common.sum()),
        "H_source_bits": None, "H_target_bits": None,
        "I_bits": None, "expected_I_bits": None,
        "F_source_to_target": None, "expected_F_source_to_target": None,
        "C_source_to_target": None,
        "F_target_to_source": None, "expected_F_target_to_source": None,
        "C_target_to_source": None,
        "expected_F": None, "expected_F_source": None,
        "occupied_source_classes": 0, "occupied_target_classes": 0,
        "source_labels": [], "target_labels": [],
        "status": "not_estimable", "reason": None, "common_mask": common,
    }
    if out["n_pair"] == 0:
        out["reason"] = "empty_support_intersection"
        return out
    if out["n_pair"] < 2:
        out["reason"] = "insufficient_observations_lt_2"
        return out
    ki = [label_key(li[k]) for k in range(n) if common[k]]
    kj = [label_key(lj[k]) for k in range(n) if common[k]]
    counts, ui, uj = contingency_matrix(ki, kj)
    out["occupied_source_classes"] = int(len(ui))
    out["occupied_target_classes"] = int(len(uj))
    out["source_labels"] = [format_label(k[1]) for k in ui]
    out["target_labels"] = [format_label(k[1]) for k in uj]
    h_i = entropy_bits_from_counts(counts.sum(axis=1))
    h_j = entropy_bits_from_counts(counts.sum(axis=0))
    out["H_source_bits"] = h_i
    out["H_target_bits"] = h_j
    constant = []
    if h_i <= 0.0:
        constant.append("source")
    if h_j <= 0.0:
        constant.append("target")
    if constant:
        out["reason"] = "constant_" + "_and_".join(constant) + \
            "_on_common_support"
        return out
    i_bits = mutual_information_from_contingency(counts)
    if i_bits > min(h_i, h_j) + 1e-10:
        i_bits = min(h_i, h_j)
    e_i = expected_mi_fixed_margins_bits(counts)
    f_s2t = _snap_unit_interval(i_bits / h_j)
    f_t2s = _snap_unit_interval(i_bits / h_i)
    ef_s2t = e_i / h_j
    ef_t2s = e_i / h_i
    out.update({
        "I_bits": i_bits, "expected_I_bits": e_i,
        "F_source_to_target": f_s2t,
        "expected_F_source_to_target": ef_s2t,
        "C_source_to_target": f_s2t - ef_s2t,
        "F_target_to_source": f_t2s,
        "expected_F_target_to_source": ef_t2s,
        "C_target_to_source": f_t2s - ef_t2s,
        "expected_F": ef_s2t, "expected_F_source": ef_t2s,
        "status": "estimable", "reason": "",
    })
    return out


# ---------------------------------------------------------------------------
# PCA (centered full SVD; no scaling/whitening) and KMeans quantizer
# ---------------------------------------------------------------------------
def fit_pca_centered(Z, variance_threshold=0.95, constant_tol=1e-12):
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    n, d = Z.shape
    res = {
        "status": "insufficient_data", "reason": "",
        "n_fit": int(n), "input_dim": int(d),
        "variance_threshold": float(variance_threshold),
        "mean": None, "singular_values_full": None,
        "explained_variance_full": None,
        "explained_variance_ratio_full": None,
        "components_full": None, "projection_matrix_d95": None,
        "d95": None, "rank": 0, "display_dim": 0,
        "pc1_ratio": None, "pc2_ratio": None,
        "cumulative_ratio_at_d95": None, "cumulative_ratio_full": None,
        "total_variance": None,
    }
    if n < 2:
        res["reason"] = "n_train_valid_lt_2"
        return res
    if not np.isfinite(Z).all():
        res["reason"] = "non_finite_values_in_fit_input"
        return res
    mean = Z.mean(axis=0)
    Zc = Z - mean
    try:
        _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        res["reason"] = f"svd_failed:{exc}"
        return res
    ev = (s ** 2) / float(max(n - 1, 1))
    total = float(ev.sum())
    scale = max(1.0, float(np.max(np.abs(Z))))
    if not np.isfinite(total) or total <= max(constant_tol,
                                              constant_tol * scale * scale):
        res.update({
            "status": "constant", "reason":
                "zero_or_negligible_total_variance_in_source_train",
            "mean": mean, "singular_values_full": s,
            "explained_variance_full": ev, "components_full": vt,
            "explained_variance_ratio_full": np.zeros_like(ev),
        })
        return res
    ratio = ev / total
    rank = int(np.sum(ev > max(1e-15, total * 1e-12)))
    rank = max(min(rank, len(ev)), 1)
    cum = np.cumsum(ratio)
    target = float(variance_threshold)
    d95 = None
    for k in range(1, len(cum) + 1):
        if cum[k - 1] >= target - 1e-12:
            d95 = k
            break
    if d95 is None:
        d95 = rank
    d95 = max(1, min(int(d95), rank))
    display_dim = 1 if rank < 2 else 2
    status = "one_dimensional" if rank == 1 else "valid"
    res.update({
        "status": status,
        "reason": "single_effective_axis_no_pc2" if rank == 1 else "",
        "mean": mean, "singular_values_full": s,
        "explained_variance_full": ev,
        "explained_variance_ratio_full": ratio,
        "components_full": vt,
        "projection_matrix_d95": vt[:d95],
        "d95": int(d95), "rank": int(rank),
        "display_dim": int(display_dim),
        "pc1_ratio": float(ratio[0]) if len(ratio) else None,
        "pc2_ratio": (float(ratio[1]) if rank >= 2 and len(ratio) > 1
                      else None),
        "cumulative_ratio_at_d95": float(cum[d95 - 1]),
        "cumulative_ratio_full": cum, "total_variance": total,
    })
    return res


def pca_project(Z, pca, use_projection_d95=False):
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    Zc = Z - np.asarray(pca["mean"], dtype=np.float64)
    comp = pca["projection_matrix_d95"] if use_projection_d95 else \
        pca["components_full"]
    return Zc @ np.asarray(comp, dtype=np.float64).T


def pca_coords_2d(scores, pca):
    scores = np.asarray(scores, dtype=np.float64)
    out = np.full((scores.shape[0], 2), np.nan, dtype=np.float64)
    if scores.shape[0] == 0:
        return out
    if scores.shape[1] >= 1:
        out[:, 0] = scores[:, 0]
    if pca.get("display_dim", 2) >= 2 and scores.shape[1] >= 2:
        out[:, 1] = scores[:, 1]
    return out


def assign_nearest_centers(X, centers):
    X = np.asarray(X, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if len(X) == 0:
        return np.zeros(0, dtype=np.int64)
    # chunked distance computation to keep memory bounded
    out = np.empty(len(X), dtype=np.int64)
    step = max(1, int(4_000_000 // max(1, centers.shape[0] *
                                       centers.shape[1])))
    for s in range(0, len(X), step):
        block = X[s:s + step]
        diff = block[:, None, :] - centers[None, :, :]
        dist = np.einsum("nkd,nkd->nk", diff, diff)
        out[s:s + len(block)] = np.argmin(dist, axis=1)
    return out


def fit_kmeans_quantizer(scores_train, k, init="k-means++", n_init=50,
                         max_iter=300, tol=1e-4, random_state=0,
                         algorithm="lloyd"):
    scores_train = np.asarray(scores_train, dtype=np.float64)
    if scores_train.ndim == 1:
        scores_train = scores_train[:, None]
    n = int(scores_train.shape[0])
    k = int(k)
    res = {
        "status": "insufficient_data", "reason": "",
        "k_requested": k, "k_fit": k, "n_fit": n,
        "n_distinct_vectors": 0, "centers": None, "fit_labels": None,
        "occupied_clusters": [], "n_occupied_clusters": 0,
        "cluster_counts": {},
        "params": {"init": init, "n_init": int(n_init),
                   "max_iter": int(max_iter), "tol": float(tol),
                   "random_state": int(random_state),
                   "algorithm": algorithm},
        "sklearn_version": (getattr(sklearn, "__version__", None)
                            if sklearn is not None else None),
        "n_iter": None, "actual_params": {},
    }
    if n < k:
        res["reason"] = f"n_train_valid_{n}_lt_k_{k}"
        return res
    if not np.isfinite(scores_train).all():
        res["reason"] = "non_finite_fit_scores"
        return res
    distinct = int(np.unique(scores_train, axis=0).shape[0])
    res["n_distinct_vectors"] = distinct
    if distinct < k:
        res["reason"] = f"n_distinct_vectors_{distinct}_lt_k_{k}"
        return res
    if KMeans is None:
        res["status"] = "not_estimable"
        res["reason"] = "sklearn_unavailable"
        return res
    km = KMeans(n_clusters=k, init=init, n_init=int(n_init),
                max_iter=int(max_iter), tol=float(tol),
                random_state=int(random_state), algorithm=algorithm)
    km.fit(scores_train)
    centers = np.asarray(km.cluster_centers_, dtype=np.float64)
    fit_labels = assign_nearest_centers(scores_train, centers)
    occupied, counts = np.unique(fit_labels, return_counts=True)
    res.update({
        "status": "valid", "reason": "",
        "centers": centers, "fit_labels": fit_labels,
        "occupied_clusters": [int(x) for x in occupied.tolist()],
        "n_occupied_clusters": int(len(occupied)),
        "cluster_counts": {str(int(c)): int(cnt)
                           for c, cnt in zip(occupied, counts)},
        "n_iter": int(getattr(km, "n_iter_", -1)),
        "actual_params": {
            k_: v for k_, v in km.get_params().items()
            if k_ in ("init", "n_init", "max_iter", "tol", "random_state",
                      "algorithm", "n_clusters")},
        "inertia": float(getattr(km, "inertia_", float("nan"))),
    })
    return res


# ---------------------------------------------------------------------------
# Scalar quantizers
# ---------------------------------------------------------------------------
def fit_scalar_quantizer(fit_values, fit_unit_ids=None, n_bins=5,
                         max_discrete_unique=5):
    vals = np.asarray(fit_values, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    res = {
        "status": "insufficient_data", "reason": "",
        "mode": None, "k_fit": 0, "k_requested": None,
        "n_fit_units": int(len(vals)),
        "n_unique_fit_values": 0, "categories": [], "bin_edges": [],
        "actual_bin_count": 0, "n_bins_requested": int(n_bins),
        "quantile_method": "linear",
        "boundary_rule": ("boundary_value_assigned_to_right_interval; "
                          "outer_bins_extend_to_minus_plus_infinity"),
        "fit_unit_ids": list(fit_unit_ids) if fit_unit_ids is not None
                        else None,
    }
    if len(vals) == 0:
        res["reason"] = "no_valid_fit_unit_values"
        return res
    uniq = np.unique(vals)
    res["n_unique_fit_values"] = int(len(uniq))
    if len(uniq) <= int(max_discrete_unique):
        res.update({
            "status": "valid", "mode": "original_values",
            "categories": [float(x) for x in uniq.tolist()],
            "k_fit": int(len(uniq)), "actual_bin_count": int(len(uniq)),
            "bin_edges": [],
        })
        return res
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]
    raw_edges = np.quantile(vals, qs, method="linear")
    edges = np.unique(np.asarray(raw_edges, dtype=np.float64))
    actual = int(len(edges) + 1)
    res.update({
        "status": "valid", "mode": "quantile_bins",
        "categories": [],
        "bin_edges": [float(x) for x in edges.tolist()],
        "k_fit": actual, "actual_bin_count": actual,
        "raw_quantile_edges": [float(x) for x in raw_edges.tolist()],
    })
    if actual < int(n_bins):
        res["reason"] = (f"duplicate_edges_merged_actual_bins_{actual}_lt_"
                         f"requested_{int(n_bins)}")
    return res


def assign_scalar_quantizer(q, values):
    vals = np.asarray(values, dtype=np.float64).ravel()
    n = len(vals)
    labels = np.empty(n, dtype=object)
    statuses = np.empty(n, dtype=object)
    reasons = np.empty(n, dtype=object)
    if q.get("status") != "valid":
        for i in range(n):
            labels[i] = None
            statuses[i] = q.get("status", "insufficient_data")
            reasons[i] = q.get("reason", "")
        return labels, statuses, reasons
    if q["mode"] == "original_values":
        cats = {float(c) for c in q["categories"]}
        for i in range(n):
            v = vals[i]
            if not np.isfinite(v):
                labels[i] = None
                statuses[i] = "missing_observation"
                reasons[i] = "non_finite_value"
                continue
            fv = float(v)
            labels[i] = fv
            if fv in cats:
                statuses[i] = "valid"
                reasons[i] = ""
            else:
                statuses[i] = "unseen_value"
                reasons[i] = "value_not_in_source_train_original_discrete_set"
        return labels, statuses, reasons
    edges = np.asarray(q["bin_edges"], dtype=np.float64)
    for i in range(n):
        v = vals[i]
        if not np.isfinite(v):
            labels[i] = None
            statuses[i] = "missing_observation"
            reasons[i] = "non_finite_value"
            continue
        b = int(np.searchsorted(edges, float(v), side="right"))
        labels[i] = b
        statuses[i] = "valid"
        reasons[i] = ""
    return labels, statuses, reasons


# ---------------------------------------------------------------------------
# Component status / static references / attribute resolution
# ---------------------------------------------------------------------------
def component_invalid_reason(cache, cid, spec):
    params = spec.get("params", {}) or {}
    if params.get("available") is False:
        text = " ".join(str(params.get(k, "")) for k in
                        ("reason", "invalid_reason")).lower()
        if "weight" in cid or "reference" in text or "reference" in cid:
            return ("missing_reference",
                    params.get("reason") or "component_reference_unavailable")
        return ("not_applicable",
                params.get("reason") or "component_available_false")
    if cid.startswith("norm.weight"):
        return "missing_reference", "reference_weight_not_available"
    validity = str(spec.get("validity", ""))
    kind = str(spec.get("kind", ""))
    invalid_reason = str(params.get("invalid_reason", ""))
    combined = (validity + " " + invalid_reason + " " +
                str(params.get("no_contact_validity", ""))).lower()
    if cid in ("time.first_contact", "time.last_contact") or \
            "single contiguous foot contact run" in combined or \
            "multi-contact" in combined or "no contact" in combined or \
            "single_event" in combined:
        return ("event_undefined",
                params.get("invalid_reason") or
                "no_contact_or_event_undefined_in_window")
    if kind == "event_time" or cid.startswith("time.") or \
            cid in ("norm.phase_field", "bilateral.event_diff",
                    "time.region_load_diff",
                    "time.post_contact_peak_region"):
        return ("event_undefined",
                params.get("invalid_reason") or "event_quantity_undefined")
    if "reference" in combined or "reference" in cid:
        return ("missing_reference",
                params.get("reason") or "reference_unavailable")
    if "not_applicable" in combined or "not applicable" in combined:
        return "not_applicable", params.get("reason") or "not_applicable"
    return "invalid_output", "all_component_elements_invalid"


def component_sample_status(cache, cid, indices):
    idx = np.asarray(indices, dtype=np.int64)
    spec = cache.spec(cid)
    if len(idx) == 0:
        return {
            "status": np.zeros(0, dtype=object),
            "valid_fraction": np.zeros(0, dtype=np.float64),
            "valid_full": np.zeros(0, dtype=bool),
            "reason": np.zeros(0, dtype=object),
            "support_unverifiable": False, "n_partial": 0, "n_zero": 0,
        }
    _, vm = cache._load_mm(cid)
    V = np.asarray(vm[idx]).astype(bool)
    n = len(idx)
    flat = V.reshape(n, -1)
    total = flat.shape[1]
    frac = (flat.sum(axis=1).astype(np.float64) / float(total)
            if total > 0 else np.zeros(n, dtype=np.float64))
    full = frac >= 1.0 - 1e-15
    zero = frac <= 0.0
    partial = (~full) & (~zero)
    inv_reason, inv_detail = component_invalid_reason(cache, cid, spec)
    status = np.empty(n, dtype=object)
    reason = np.empty(n, dtype=object)
    status[full] = "valid"
    reason[full] = ""
    status[partial] = "partial_valid"
    reason[partial] = ("partial_element_invalid_or_selection_support_"
                       "domain_unverifiable")
    status[zero] = inv_reason
    reason[zero] = inv_detail
    return {
        "status": status, "valid_fraction": frac, "valid_full": full,
        "reason": reason, "support_unverifiable": bool(np.any(partial)),
        "n_partial": int(partial.sum()), "n_zero": int(zero.sum()),
    }


def _find_reference_files(cache, reference_file=None, mapping_file=None):
    man = cache.manifest.get("static_references") or {}
    ref_path = reference_file
    if ref_path is None:
        rf = man.get("reference_file")
        if rf:
            cand = rf if os.path.isabs(rf) else os.path.join(cache.cache_dir,
                                                              rf)
            if os.path.exists(cand):
                ref_path = cand
        if ref_path is None:
            for cand in (os.path.join(cache.cache_dir,
                                      "static_references.json"),
                         os.path.join(cache.cache_dir,
                                      "static_references.npz")):
                if os.path.exists(cand):
                    ref_path = cand
                    break
    map_path = mapping_file
    if map_path is None:
        mf = man.get("mapping_file")
        if mf:
            cand = mf if os.path.isabs(mf) else os.path.join(cache.cache_dir,
                                                              mf)
            if os.path.exists(cand):
                map_path = cand
        if map_path is None:
            cand = os.path.join(cache.cache_dir,
                                "static_reference_mapping.json")
            if os.path.exists(cand):
                map_path = cand
    return ref_path, map_path


def load_static_reference_scale(cache, reference_file=None, mapping_file=None,
                                reference_mapping_file=None):
    req_map = reference_mapping_file if reference_mapping_file is not None \
        else mapping_file
    ref_path, map_path = _find_reference_files(cache, reference_file,
                                               req_map)
    n = int(len(cache.meta.get("y", [])))
    res = {
        "available": False, "status": "skipped", "reason": None,
        "reference_file": os.path.abspath(ref_path) if ref_path else None,
        "mapping_file": os.path.abspath(map_path) if map_path else None,
        "values": np.full(n, np.nan, dtype=np.float64),
        "status_by_sample": np.full(n, "missing_reference", dtype=object),
        "reason_by_sample": np.full(n, "", dtype=object),
        "reference_id_by_sample": np.full(n, None, dtype=object),
        "unique_reference_ids": [], "unique_reference_values": [],
        "binding_report": None, "n_references": 0,
        "independent_unit": "reference_id",
        "unit": "reference_amplitude_unit", "per_reference": [],
    }
    if not ref_path or not os.path.exists(ref_path):
        res["reason"] = "static_reference_bundle_not_available"
        return res
    try:
        refs, _ = SR.load_reference_bundle(ref_path)
    except Exception as exc:
        res["reason"] = f"static_reference_bundle_unreadable:{exc}"
        return res
    res["available"] = True
    res["n_references"] = len(refs)
    if refs and isinstance(refs[0], dict):
        units = refs[0].get("units")
        if isinstance(units, dict) and units.get("s"):
            res["unit"] = str(units.get("s"))
    try:
        refs_by_sample, report = SR.prepare_entry_reference_bindings(
            cache, refs, mapping_path=map_path)
    except Exception as exc:
        res["status"] = "missing_reference"
        res["reason"] = f"reference_binding_failed:{exc}"
        res["reason_by_sample"][:] = res["reason"]
        res["binding_report"] = {"mapping_valid": False, "error": str(exc)}
        return res
    res["binding_report"] = report
    statuses = report.get("statuses") or []
    per_ref = []
    for ri, rec in enumerate(refs):
        rid = None
        if isinstance(rec, dict):
            rid = rec.get("reference_id") or rec.get("recording_id") or \
                f"ref{ri}"
        else:
            rid = f"ref{ri}"
        s_val = None
        if isinstance(rec, dict):
            try:
                sv = rec.get("s")
                sv = float(sv) if sv is not None else None
            except Exception:
                sv = None
            if sv is not None and np.isfinite(sv):
                s_val = sv
        per_ref.append((str(rid), s_val, rec))
    uniq_map = {}
    for rid, s_val, _ in per_ref:
        if s_val is not None and rid not in uniq_map:
            uniq_map[rid] = s_val
    res["per_reference"] = [{
        "reference_id": rid, "s": s_val,
        "valid": bool(rec.get("valid", False)) if isinstance(rec, dict)
                 else False,
        "subject": rec.get("subject") if isinstance(rec, dict) else None,
        "wear_condition": rec.get("wear_condition")
        if isinstance(rec, dict) else None,
        "status": rec.get("status") if isinstance(rec, dict) else None,
    } for rid, s_val, rec in per_ref]
    res["unique_reference_ids"] = sorted(uniq_map.keys())
    res["unique_reference_values"] = [float(uniq_map[k])
                                      for k in sorted(uniq_map.keys())]
    status_by = res["status_by_sample"]
    reason_by = res["reason_by_sample"]
    ref_id_by = res["reference_id_by_sample"]
    vals = res["values"]
    for i in range(min(n, len(statuses))):
        st = statuses[i] or {}
        reason = st.get("reason") or ""
        rid = st.get("reference_id")
        status = st.get("status") or "missing_reference"
        if status == "mapped":
            rec = refs_by_sample[i] if i < len(refs_by_sample) else None
            if rec is None:
                status = "missing_reference"
                reason = reason or "mapped_reference_missing"
            elif not bool(rec.get("valid", False)):
                status = "missing_reference"
                reason = rec.get("reason") or "reference_invalid"
            else:
                try:
                    sv = float(rec.get("s"))
                except Exception:
                    sv = float("nan")
                if not np.isfinite(sv) or sv <= 0.0:
                    status = "missing_reference"
                    reason = "reference_s_not_finite_or_nonpositive"
                else:
                    vals[i] = sv
                    if rid is None:
                        rid = rec.get("reference_id") or \
                            rec.get("recording_id")
                    ref_id_by[i] = None if rid is None else str(rid)
                    status_by[i] = "valid"
                    reason_by[i] = ""
                    continue
        status_by[i] = status
        reason_by[i] = reason
        ref_id_by[i] = None
    n_bad = int(np.sum(status_by != "valid"))
    res["status"] = "valid" if n_bad < n else "missing_reference"
    if n_bad < n and n_bad > 0:
        res["reason"] = "partially_bound_some_samples_unavailable"
    elif n_bad == n:
        res["reason"] = "no_valid_static_reference_bindings"
    else:
        res["reason"] = ""
    return res


# ---------------------------------------------------------------------------
# Task / identity / attribute resolution
# ---------------------------------------------------------------------------
def resolve_task_labels(cache, task_target="action"):
    if task_target not in ("task.action", "action"):
        raise ValueError(
            f"Unsupported task_target {task_target!r}; the first version "
            "fixes the task anchor Y to task.action (action labels)")
    meta = cache.meta
    if "y" not in meta:
        raise ValueError("Required task labels missing: meta.npz has no 'y'")
    y = np.asarray(meta["y"])
    n = len(y)
    if n == 0:
        raise ValueError("Required action task labels are empty")
    man = cache.manifest.get("source_cache", {}) or {}
    classes = man.get("classes")
    n_classes = man.get("num_classes")
    if n_classes is None and classes is not None:
        n_classes = len(classes)
    labels = []
    if y.dtype.kind in "iu":
        if n_classes is not None:
            n_classes = int(n_classes)
            bad = int(np.sum((y < 0) | (y >= n_classes)))
            if bad:
                raise ValueError(
                    f"Required action task labels contain {bad} missing/"
                    f"out-of-range values (expected 0..{n_classes - 1}); "
                    "missing task.action labels are a hard failure")
        elif np.any(y < 0):
            raise ValueError("Required action task labels contain negatives")
        declared = [str(c) for c in classes] if classes is not None else None
        for v in y.tolist():
            vi = int(v)
            labels.append(declared[vi] if declared is not None and
                          0 <= vi < len(declared) else str(vi))
        if declared is None:
            declared = sorted(set(labels), key=lambda s: (len(s), s))
    elif y.dtype.kind == "f":
        if not np.isfinite(y).all():
            raise ValueError(
                "Required action task labels contain NaN/inf missing values")
        if np.any(y < 0) or np.any(y != np.floor(y)):
            raise ValueError(
                "Required action task labels must be integer class IDs")
        if n_classes is not None and np.any(y >= int(n_classes)):
            raise ValueError("Required action task labels out of range")
        declared = [str(c) for c in classes] if classes is not None else None
        for vi in y.astype(np.int64).tolist():
            labels.append(declared[vi] if declared is not None and
                          0 <= vi < len(declared) else str(int(vi)))
        if declared is None:
            declared = sorted(set(labels), key=lambda s: (len(s), s))
    else:
        for v in y.tolist():
            sv = "" if v is None else str(v)
            if sv == "" or sv.lower() in ("nan", "none"):
                raise ValueError(
                    "Required action task labels contain missing values")
            labels.append(sv)
        declared = [str(c) for c in classes] if classes is not None else \
            sorted(set(labels), key=lambda s: (len(s), s))
    labels_arr = np.asarray(labels, dtype=object)
    status = np.full(n, "valid", dtype=object)
    reason = np.full(n, "", dtype=object)
    declared_unique = []
    for c in declared:
        if c not in declared_unique:
            declared_unique.append(c)
    return {
        "node_id": TASK_NODE_ID, "labels": labels_arr,
        "valid": np.ones(n, dtype=bool), "status": status, "reason": reason,
        "declared_categories": declared_unique,
        "n_declared_categories": int(len(declared_unique)),
        "n_unique_labels_all": int(len(set(labels_arr.tolist()))),
        "unit": "class_label",
        "native_unit_of_observation": "action_class",
        "value_source": ("meta.npz['y'] mapped through manifest "
                         "source_cache.classes (original class labels)"),
    }


def resolve_identity_labels(cache):
    meta = cache.meta
    key = "subject" if "subject" in meta else (
        "domain" if "domain" in meta else None)
    if key is None:
        raise ValueError(
            "Required identity metadata missing: meta.npz has neither "
            "'subject' nor 'domain'")
    arr = np.asarray(meta[key])
    n = len(arr)
    labels = np.empty(n, dtype=object)
    valid = np.zeros(n, dtype=bool)
    status = np.empty(n, dtype=object)
    reason = np.empty(n, dtype=object)
    for i, v in enumerate(arr.tolist()):
        sv = "" if v is None else str(v)
        if sv == "" or sv.lower() in ("nan", "none"):
            labels[i] = None
            status[i] = "missing_observation"
            reason[i] = "missing_subject_identity"
        else:
            labels[i] = sv
            valid[i] = True
            status[i] = "valid"
            reason[i] = ""
    return {
        "labels": labels, "valid": valid, "status": status, "reason": reason,
        "meta_key": key, "value_source": f"meta.npz['{key}']",
        "unit": "identity_label", "native_unit_of_observation":
        "subject_identity",
    }


def resolve_session_array(cache):
    meta = cache.meta
    yy = meta.get("y")
    n = int(len(yy)) if yy is not None else int(len(meta.get("session", [])))
    if "session" in meta:
        arr = np.asarray(meta["session"])
        if len(arr) == n:
            return np.asarray([str(x) for x in arr.tolist()], dtype=object)
    if "recording_id" in meta:
        arr = np.asarray(meta["recording_id"])
        if len(arr) == n:
            return np.asarray([str(x) for x in arr.tolist()], dtype=object)
    return np.asarray([f"session_{i}" for i in range(n)], dtype=object)


def resolve_sample_keys(cache, sessions):
    meta = cache.meta
    dataset = cache.dataset
    src = meta.get("src_index")
    n = len(sessions)
    keys = []
    for i in range(n):
        if src is not None and i < len(src):
            keys.append(f"{dataset}:{sessions[i]}:src{int(src[i])}:idx{i}")
        else:
            keys.append(f"{dataset}:{sessions[i]}:idx{i}")
    return np.asarray(keys, dtype=object)


def _load_component_scalar_array(cache, cid, axis_index=None):
    spec = cache.spec(cid)
    shape = tuple(spec.get("shape", []))
    if len(shape) > 1 and axis_index is None:
        return None, (f"dynamic_component_{cid}_has_vector_shape_"
                      f"{list(shape)}; refusing to auto-flatten; request an "
                      "explicit scalar/axis component attribute")
    X, V = cache.get_component(cid)
    X = np.asarray(X)
    V = np.asarray(V, dtype=bool)
    n = len(X)
    if len(shape) == 0 or (len(shape) == 1 and shape[0] == 1):
        xv = X.reshape(n)
    elif len(shape) == 1 and axis_index is not None:
        xv = X.reshape(n, shape[0])[:, int(axis_index)]
    else:
        return None, f"dynamic_component_{cid}_requires_explicit_axis_column"
    sample_any = V.reshape(n, -1).any(axis=1)
    sample_full = V.reshape(n, -1).all(axis=1)
    status = np.empty(n, dtype=object)
    reason = np.empty(n, dtype=object)
    vals = np.asarray(xv, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        if sample_full[i]:
            if np.isfinite(vals[i]):
                status[i] = "valid"
                reason[i] = ""
                valid[i] = True
            else:
                status[i] = "missing_observation"
                reason[i] = "non_finite_component_value"
        elif sample_any[i]:
            status[i] = "support_unverifiable"
            reason[i] = ("partial_element_invalid_or_selection_support_"
                         "domain_unverifiable")
        else:
            ir, idetail = component_invalid_reason(cache, cid, spec)
            status[i] = ir
            reason[i] = idetail
    return (vals, valid, status, reason, spec), None


def _ref_unit_for(cache, base):
    if "load" in base:
        for cid in ("load.total", "load.region"):
            if cid in cache.component_ids:
                return cache.spec(cid).get("unit", "component_load_unit")
    if "time" in base and "time.contact_duration_foot" in cache.component_ids:
        return cache.spec("time.contact_duration_foot").get(
            "unit", "component_time_unit")
    return "reference_native_unit"


def _make_ref_scalar_node(cache, base, arr, suffix=None, n=None,
                          requested_name=None, axis_definition=None):
    arr = np.asarray(arr, dtype=np.float64).ravel()
    if n is None:
        n = len(arr)
    vals = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    status = np.empty(n, dtype=object)
    reason = np.empty(n, dtype=object)
    valid_ref = None
    vkey = base + "_valid"
    if vkey in cache.refs:
        vr = np.asarray(cache.refs[vkey], dtype=bool)
        if vr.shape == arr.shape:
            valid_ref = vr
    m = min(n, len(arr))
    for i in range(m):
        if valid_ref is not None and not valid_ref[i]:
            status[i] = "missing_observation"
            reason[i] = f"{vkey}_false"
            continue
        v = arr[i]
        if np.isfinite(v):
            vals[i] = float(v)
            valid[i] = True
            status[i] = "valid"
            reason[i] = ""
        else:
            status[i] = "missing_observation"
            reason[i] = "non_finite_reference_value"
    for i in range(m, n):
        status[i] = "missing_observation"
        reason[i] = "reference_array_shorter_than_samples"
    node_id = f"attribute.{base}" + (f".{suffix}" if suffix else "")
    definitions = {
        "window_mean_total_load":
            "window mean total load summed across feet over valid frames "
            "(existing refs window_mean_total_load; compute_physical_refs)",
        "window_mean_total_load_per_foot":
            "per-foot window mean total load over valid frames "
            "(existing refs window_mean_total_load_per_foot)",
        "window_max_total_load_per_foot":
            "per-foot window maximum total load "
            "(existing refs window_max_total_load_per_foot)",
    }
    defn = axis_definition or definitions.get(
        base, f"existing registered cache refs['{base}']")
    unit = _ref_unit_for(cache, base)
    return {
        "requested_name": requested_name or base, "node_id": node_id,
        "node_kind": "attribute",
        "attribute_kind": "dynamic_window_scalar",
        "source_component": ("load.total" if "load" in base and
                             "load.total" in cache.component_ids else ""),
        "treatment_id": "",
        "value_source": f"cache refs['{base}']" +
                        (f" column {suffix}" if suffix else ""),
        "unit": unit,
        "validity_rule": ("finite reference value (and explicit *_valid mask "
                          "when present); non-finite recorded "
                          "missing_observation; valid zeros preserved; "
                          "vector refs require explicit column naming"),
        "native_unit_of_observation": unit,
        "fit_unit": "window", "fit_unit_type": "window",
        "values": vals, "valid": valid, "status": status, "reason": reason,
        "categories_declared": [], "skipped": False, "definition": defn,
        "axis_definition": axis_definition,
    }


def resolve_named_attribute(cache, name, reference_data=None):
    n = int(len(cache.meta.get("y", [])))
    if name in ("task.action", TASK_NODE_ID):
        raise ValueError("Attribute name task.action is reserved for the "
                         "required fixed task anchor")
    if name == "subject":
        id_info = resolve_identity_labels(cache)
        return [{
            "requested_name": name, "node_id": "attribute.subject",
            "node_kind": "attribute",
            "attribute_kind": "categorical_identity",
            "source_component": "", "treatment_id": "",
            "value_source": id_info["value_source"],
            "unit": id_info["unit"],
            "validity_rule": ("valid non-empty subject/domain identity; "
                              "missing recorded as missing_observation"),
            "native_unit_of_observation":
                id_info["native_unit_of_observation"],
            "fit_unit": "not_quantized_original_categories",
            "fit_unit_type": "categorical_original",
            "values": None, "labels": id_info["labels"],
            "valid": id_info["valid"], "status": id_info["status"],
            "reason": id_info["reason"], "categories_declared": [],
            "skipped": False, "source_meta_key": id_info["meta_key"],
        }]
    if name == "weight_kg":
        arr = None
        src = None
        if "weight_kg" in cache.meta:
            arr = np.asarray(cache.meta["weight_kg"])
            src = "meta.npz['weight_kg']"
        elif "weight_kg" in cache.refs:
            arr = np.asarray(cache.refs["weight_kg"])
            src = "refs.npz['weight_kg']"
        if arr is None:
            return [{"requested_name": name, "node_id":
                     "attribute.weight_kg", "skipped": True,
                     "status": "skipped",
                     "reason": "weight_kg_not_available_in_cache_meta"}]
        arr = np.asarray(arr, dtype=np.float64).ravel()
        if len(arr) != n:
            return [{"requested_name": name, "node_id":
                     "attribute.weight_kg", "skipped": True,
                     "status": "skipped",
                     "reason": f"weight_kg_length_{len(arr)}_mismatch_n_{n}"}]
        vals = np.full(n, np.nan, dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        status = np.empty(n, dtype=object)
        reason = np.empty(n, dtype=object)
        for i, v in enumerate(arr.tolist()):
            if v is not None and np.isfinite(v) and float(v) > 0.0:
                vals[i] = float(v)
                valid[i] = True
                status[i] = "valid"
                reason[i] = ""
            else:
                status[i] = "missing_observation"
                reason[i] = "non_finite_or_nonpositive_weight_kg"
        if not valid.any():
            return [{"requested_name": name, "node_id":
                     "attribute.weight_kg", "skipped": True,
                     "status": "skipped",
                     "reason": "weight_kg_all_samples_missing_or_invalid"}]
        return [{
            "requested_name": name, "node_id": "attribute.weight_kg",
            "node_kind": "attribute", "attribute_kind": "measured_scalar",
            "source_component": "", "treatment_id": "",
            "value_source": src, "unit": "kg",
            "validity_rule": ("finite positive measured recorded weight "
                              "only; missing/non-finite never imputed; "
                              "blank if dataset does not provide weight_kg"),
            "native_unit_of_observation": "kg",
            "fit_unit": "unique_subject_record",
            "fit_unit_type": "unique_subject_records",
            "values": vals, "valid": valid, "status": status,
            "reason": reason, "categories_declared": [], "skipped": False,
        }]
    if name in ("static_scale_s", "static_reference_scale_s"):
        if reference_data is None:
            reference_data = load_static_reference_scale(cache)
        if not reference_data.get("available"):
            return [{
                "requested_name": name, "node_id":
                    "attribute.static_scale_s", "skipped": True,
                "status": "skipped",
                "reason": reference_data.get("reason") or
                          "static_reference_bundle_not_available"}]
        vals = np.asarray(reference_data["values"], dtype=np.float64).copy()
        status = np.asarray(reference_data["status_by_sample"],
                            dtype=object).copy()
        reason = np.asarray(reference_data["reason_by_sample"],
                            dtype=object).copy()
        valid = status == "valid"
        if not valid.any() and \
                not reference_data.get("unique_reference_ids"):
            return [{
                "requested_name": name, "node_id":
                    "attribute.static_scale_s", "skipped": True,
                "status": "skipped",
                "reason": "static_reference_bundle_has_no_valid_reference"}]
        return [{
            "requested_name": name, "node_id": "attribute.static_scale_s",
            "node_kind": "attribute",
            "attribute_kind": "static_reference_scale",
            "source_component": "", "treatment_id": "",
            "value_source": ("checked static-reference mapping -> reference "
                             "bundle scalar s"),
            "unit": reference_data.get("unit", "reference_amplitude_unit"),
            "validity_rule": ("checked non-overlap mapping, valid reference "
                              "and finite positive s; missing_reference/"
                              "overlap_excluded/non_overlap_unverifiable are "
                              "explicit states, never zero-filled or classes"),
            "native_unit_of_observation": "reference_static_scale_s",
            "fit_unit": "unique_reference_id",
            "fit_unit_type": "unique_reference_ids",
            "values": vals, "valid": valid, "status": status,
            "reason": reason, "categories_declared": [], "skipped": False,
            "reference_data": reference_data,
            "reference_id_by_sample": reference_data[
                "reference_id_by_sample"],
        }]
    ref_keys = set(cache.refs.keys())
    base = name
    axis_index = None
    axis_label = None
    if "." in name:
        head, tail = name.rsplit(".", 1)
        if (tail.startswith("foot") or tail.startswith("axis")) and \
                tail[4:].isdigit():
            base = head
            axis_index = int(tail[4:])
            axis_label = tail
    if base in ref_keys:
        arr = np.asarray(cache.refs[base])
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
            if axis_index is not None and axis_index != 0:
                return [{"requested_name": name,
                         "node_id": f"attribute.{name}", "skipped": True,
                         "status": "skipped",
                         "reason": f"attribute_ref_{base}_is_scalar_no_axis"}]
            return [_make_ref_scalar_node(
                cache, base, arr.reshape(n), suffix=None, n=n,
                requested_name=name)]
        if arr.ndim == 2 and arr.shape[1] > 1:
            if axis_index is None and base not in (
                    "window_mean_total_load_per_foot",
                    "window_max_total_load_per_foot"):
                return [{
                    "requested_name": name, "node_id": f"attribute.{name}",
                    "skipped": True, "status": "skipped",
                    "reason": ("vector_attribute_multi_column_refused_"
                               "without_explicit_column_definition")}]
            cols = range(arr.shape[1]) if axis_index is None \
                else [axis_index]
            if axis_index is not None and (axis_index < 0 or
                                           axis_index >= arr.shape[1]):
                return [{"requested_name": name,
                         "node_id": f"attribute.{name}", "skipped": True,
                         "status": "skipped",
                         "reason": "axis_index_out_of_range"}]
            nodes = []
            for ci in cols:
                suf = (f"foot{ci}" if base.endswith("_per_foot") and
                       arr.shape[1] == 2 else f"axis{ci}")
                nodes.append(_make_ref_scalar_node(
                    cache, base, arr[:, ci], suffix=suf, n=n,
                    requested_name=name,
                    axis_definition=(f"column {ci} ({suf}) of registered "
                                     f"reference {base}")))
            return nodes
        return [{"requested_name": name, "node_id": f"attribute.{name}",
                 "skipped": True, "status": "skipped",
                 "reason": f"attribute_ref_{base}_ndim_{arr.ndim}_not_scalar"}]
    cid = None
    comp_axis = axis_index
    axis_label_c = axis_label
    if name.startswith("component:"):
        rest = name[len("component:"):]
        if rest in cache.component_ids:
            cid = rest
        elif "." in rest:
            head2, tail2 = rest.rsplit(".", 1)
            if head2 in cache.component_ids and \
                    (tail2.startswith("foot") or tail2.startswith("axis")) \
                    and tail2[4:].isdigit():
                cid = head2
                comp_axis = int(tail2[4:])
                axis_label_c = tail2
    elif name in cache.component_ids:
        cid = name
    elif base in cache.component_ids and axis_index is not None:
        cid = base
        comp_axis = axis_index
        axis_label_c = axis_label
    if cid is not None:
        spec = cache.spec(cid)
        shape = tuple(spec.get("shape", []))
        if len(shape) == 1 and shape[0] == 1 and comp_axis is None:
            axes = [(None, None)]
        elif len(shape) == 1 and shape[0] in (2, 3) and \
                spec.get("output_config") == "low_dim":
            if comp_axis is None:
                if shape[0] == 2 and cid in (
                        "time.contact_duration_foot", "time.peak_time_foot",
                        "bilateral.left", "bilateral.right",
                        "bilateral.sum", "bilateral.diff",
                        "bilateral.asymmetry", "bilateral.split"):
                    axes = [(0, "foot0"), (1, "foot1")]
                elif shape[0] == 3:
                    rnames = list(cache.sensor.get("region_names", []))
                    axes = ([(i, f"region_{rnames[i]}") for i in range(3)]
                            if len(rnames) == 3
                            else [(i, f"axis{i}") for i in range(shape[0])])
                else:
                    axes = [(i, f"axis{i}") for i in range(shape[0])]
            else:
                if comp_axis < 0 or comp_axis >= shape[0]:
                    return [{"requested_name": name,
                             "node_id": f"attribute.{name}", "skipped": True,
                             "status": "skipped",
                             "reason": "axis_index_out_of_range"}]
                axes = [(comp_axis, axis_label_c)]
        else:
            return [{
                "requested_name": name, "node_id": f"attribute.{name}",
                "skipped": True, "status": "skipped",
                "reason": (f"dynamic_component_{cid}_shape_{list(shape)}_"
                           "requires_explicit_scalar_or_axis_attribute")}]
        nodes = []
        for ai, alabel in axes:
            loaded, err = _load_component_scalar_array(cache, cid,
                                                       axis_index=ai)
            if err:
                return [{"requested_name": name,
                         "node_id": f"attribute.{name}", "skipped": True,
                         "status": "skipped", "reason": err}]
            vals, valid, status, reason, sp = loaded
            node_suffix = "" if ai is None else f".{alabel}"
            node_id = f"attribute.{cid}{node_suffix}"
            nodes.append({
                "requested_name": name, "node_id": node_id,
                "node_kind": "attribute",
                "attribute_kind": "dynamic_component_scalar",
                "source_component": cid, "treatment_id": "",
                "value_source": (f"component cache X_{cid},V_{cid} " +
                                 (f"axis={alabel}" if ai is not None
                                  else "scalar")),
                "unit": sp.get("unit", "component_unit"),
                "validity_rule": ("sample fully valid for component (V=1 "
                                  "for all support elements) and finite; "
                                  "partial validity recorded "
                                  "support_unverifiable; valid zero "
                                  "preserved; explicit component reason "
                                  "preserved otherwise"),
                "native_unit_of_observation": sp.get("unit",
                                                      "component_unit"),
                "fit_unit": "window", "fit_unit_type": "window",
                "values": vals, "valid": valid, "status": status,
                "reason": reason, "categories_declared": [],
                "skipped": False,
                "axis_definition": (f"explicit axis {alabel} (index {ai}) "
                                    f"of low_dim component {cid}")
                if ai is not None else None,
            })
        return nodes
    return [{"requested_name": name, "node_id": f"attribute.{name}",
             "skipped": True, "status": "skipped",
             "reason": "attribute_not_found_in_registered_refs_or_components"}]


# ---------------------------------------------------------------------------
# Output path helpers and per-node quantization
# ---------------------------------------------------------------------------
def _safe_name(node_id):
    return str(node_id).replace("/", "_").replace("::", "__")


def _fold_subdir(base_dir, fold_id, n_folds):
    if int(n_folds) > 1:
        return os.path.join(base_dir, f"fold{int(fold_id)}")
    return base_dir


def quantizer_dir_for(out_dir, node_id, fold_id, n_folds, k_sub=None):
    base = os.path.join(out_dir, "quantizers", _safe_name(node_id))
    base = _fold_subdir(base, fold_id, n_folds)
    if k_sub:
        base = os.path.join(base, k_sub)
    return base


def pca_dir_for(out_dir, cid, fold_id, n_folds):
    base = os.path.join(out_dir, "pca", f"latent.{cid}")
    return _fold_subdir(base, fold_id, n_folds)


def _sorted_unique(arr):
    a = np.asarray(arr, dtype=np.int64).ravel()
    return np.unique(a).astype(np.int64)


def _positions_in_sorted(all_sorted, sub_idx):
    sub = np.asarray(sub_idx, dtype=np.int64)
    if len(sub) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(all_sorted) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.searchsorted(all_sorted, sub)


def _assign_state_for_scope(labels, status, reason):
    labels = np.asarray(labels, dtype=object)
    status = np.asarray(status, dtype=object)
    reason = np.asarray(reason, dtype=object)
    display = np.empty(len(labels), dtype=object)
    for i in range(len(labels)):
        display[i] = "" if labels[i] is None else format_label(labels[i])
    usable = np.array([
        labels[i] is not None and str(status[i]) in USABLE_STATUSES and
        not (isinstance(labels[i], (float, np.floating)) and
             not np.isfinite(labels[i]))
        for i in range(len(labels))
    ], dtype=bool)
    return {
        "labels": labels, "status": status, "reason": reason,
        "display": display, "valid": usable,
    }


def _status_counts(status_array):
    counts = {}
    for s in np.asarray(status_array, dtype=object).tolist():
        k = str(s)
        counts[k] = counts.get(k, 0) + 1
    return counts


def _save_quantizer_params(qdir, params, fit_indices_payload=None,
                           arrays=None):
    os.makedirs(qdir, exist_ok=True)
    save_json(os.path.join(qdir, "params.json"), params)
    if fit_indices_payload is not None:
        save_json(os.path.join(qdir, "fit_indices.json"),
                  fit_indices_payload)
    if arrays:
        for name, arr in arrays.items():
            if arr is None:
                continue
            if isinstance(arr, dict):
                if arr:
                    np.savez_compressed(os.path.join(qdir, name), **arr)
                else:
                    np.savez_compressed(os.path.join(qdir, name),
                                        __empty__=np.zeros(0))
            else:
                np.save(os.path.join(qdir, name),
                        np.asarray(arr))


def fit_assign_categorical_node(node, train_idx, scope_idx_map, out_dir,
                                fold_id, n_folds, split_hash, dataset,
                                task_node=False):
    """Original-category node (task.action or attribute.subject)."""
    node_id = node["node_id"]
    labels_all = np.asarray(node["labels"], dtype=object)
    valid0 = np.asarray(node["valid"], dtype=bool)
    status0 = np.asarray(node["status"], dtype=object)
    reason0 = np.asarray(node["reason"], dtype=object)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    fit_cats = []
    if task_node:
        fit_cats = list(node.get("declared_categories", []))
        if not fit_cats:
            fit_cats = sorted(set(format_label(x) for x in
                                  labels_all[train_idx].tolist()
                                  if x is not None))
        fit_status = "valid" if len(fit_cats) > 0 else "insufficient_data"
        fit_reason = "" if fit_status == "valid" else "no_task_categories"
        k_fit = len(fit_cats)
        fit_unit_type = "task_anchor_original_categories_not_fitted"
        fit_unit_ids = list(fit_cats)
        fit_sample_indices = [int(x) for x in train_idx.tolist()]
        fit_signature = _hash_obj({"categories": fit_cats,
                                   "task": TASK_NODE_ID})
    else:
        fit_cats = sorted(set(
            format_label(labels_all[i]) for i in train_idx.tolist()
            if valid0[i] and labels_all[i] is not None))
        fit_status = "valid" if len(fit_cats) > 0 else "insufficient_data"
        fit_reason = "" if fit_status == "valid" else \
            "no_valid_source_train_categories"
        k_fit = len(fit_cats)
        fit_unit_type = "unique_source_train_categories"
        fit_unit_ids = list(fit_cats)
        fit_sample_indices = [int(x) for x in train_idx.tolist()
                              if valid0[x] and labels_all[x] is not None]
        fit_signature = _hash_obj({"categories": fit_cats})
    q = {
        "node_id": node_id, "mode": "original_categories",
        "status": fit_status, "reason": fit_reason,
        "k_requested": k_fit, "k_fit": k_fit,
        "categories": fit_cats,
        "bin_edges": [], "actual_bin_count": k_fit,
        "fit_unit": fit_unit_type,
        "fit_unit_ids": fit_unit_ids,
        "fit_signature": fit_signature,
        "fit_indices_scope": "source_train",
        "sort_policy": "original_categories_no_quantile_binning",
    }
    fit_payload = {
        "node_id": node_id, "fold": int(fold_id), "dataset": dataset,
        "split_hash": split_hash, "fit_unit": fit_unit_type,
        "fit_unit_ids": fit_unit_ids,
        "fit_sample_indices": fit_sample_indices,
        "fit_signature": fit_signature, "status": fit_status,
        "reason": fit_reason,
    }
    qdir = quantizer_dir_for(out_dir, node_id, fold_id, n_folds)
    arrays = {}
    if task_node:
        arrays["categories.npy"] = np.asarray(fit_cats, dtype=object)
    _save_quantizer_params(qdir, q, fit_payload, arrays)
    cat_set = set(fit_cats)
    states = {}
    for scope, idx in scope_idx_map.items():
        idx = np.asarray(idx, dtype=np.int64)
        n = len(idx)
        labels = np.empty(n, dtype=object)
        status = np.empty(n, dtype=object)
        reason = np.empty(n, dtype=object)
        if fit_status != "valid":
            for j, gi in enumerate(idx.tolist()):
                if valid0[gi]:
                    labels[j] = None
                    status[j] = fit_status
                    reason[j] = fit_reason
                else:
                    labels[j] = None
                    status[j] = status0[gi]
                    reason[j] = reason0[gi]
        else:
            for j, gi in enumerate(idx.tolist()):
                if not valid0[gi] or labels_all[gi] is None:
                    labels[j] = None
                    status[j] = status0[gi]
                    reason[j] = reason0[gi]
                    continue
                lv = format_label(labels_all[gi])
                labels[j] = lv
                if task_node:
                    status[j] = "valid"
                    reason[j] = ""
                elif lv in cat_set:
                    status[j] = "valid"
                    reason[j] = ""
                else:
                    status[j] = "unseen_value"
                    reason[j] = "category_not_in_source_train"
        st = _assign_state_for_scope(labels, status, reason)
        st["scope_total"] = int(n)
        states[scope] = st
    return {
        "node_id": node_id, "quantizer_dir": qdir, "quantizer": q,
        "fit_status": fit_status, "fit_reason": fit_reason,
        "fit_unit": fit_unit_type, "fit_signature": fit_signature,
        "fit_counts": {
            "n_train_total": int(len(train_idx)),
            "n_fit_units": int(len(fit_unit_ids)),
            "n_train_available": int(sum(
                1 for i in train_idx.tolist()
                if valid0[i] and labels_all[i] is not None)),
        },
        "k_fit": k_fit, "k_requested": k_fit,
        "occupied_clusters": [], "support_unverifiable": False,
        "scope_states": states,
        "quantizer_params": q,
    }


def _resolve_fit_scalar_units(node, train_idx, identity_labels,
                              sample_keys):
    """Return (fit_values, fit_unit_ids, fit_sample_indices, extra_meta)."""
    vals_all = np.asarray(node["values"], dtype=np.float64)
    valid0 = np.asarray(node["valid"], dtype=bool)
    unit_type = node.get("fit_unit_type", "window")
    train_idx = np.asarray(train_idx, dtype=np.int64)
    extra = {"fit_unit_type": unit_type, "conflicts": [],
             "fallback_units": 0}
    if unit_type == "unique_reference_ids":
        ref_ids = node.get("reference_id_by_sample")
        per = {}
        sample_idxs = []
        for gi in train_idx.tolist():
            if not valid0[gi] or not np.isfinite(vals_all[gi]):
                continue
            rid = ref_ids[gi] if ref_ids is not None else None
            if rid is None:
                continue
            rid = str(rid)
            v = float(vals_all[gi])
            sample_idxs.append(int(gi))
            if rid in per:
                if abs(per[rid] - v) > 1e-12:
                    extra["conflicts"].append(
                        {"unit_id": rid, "kept": per[rid], "other": v})
            else:
                per[rid] = v
        ids = sorted(per.keys())
        fvals = [per[k] for k in ids]
        extra["unit_definition"] = (
            "one record per unique valid static reference_id in source "
            "training support; window copies are not independent units")
        return fvals, ids, sample_idxs, extra
    if unit_type == "unique_subject_records":
        per = {}
        per_sample = {}
        sample_idxs = []
        for gi in train_idx.tolist():
            if not valid0[gi] or not np.isfinite(vals_all[gi]):
                continue
            subj = identity_labels[gi] if identity_labels is not None \
                else None
            if subj is None:
                key = f"__sample__:{sample_keys[gi]}"
                extra["fallback_units"] += 1
            else:
                key = f"{subj}"
            v = float(vals_all[gi])
            sample_idxs.append(int(gi))
            if key in per:
                if abs(per[key] - v) > 1e-12:
                    extra["conflicts"].append(
                        {"unit_id": key, "kept": per[key], "other": v})
            else:
                per[key] = v
                per_sample[key] = int(gi)
        ids = sorted(per.keys())
        fvals = [per[k] for k in ids]
        extra["unit_definition"] = (
            "one record per unique source-training subject; repeated "
            "windows of one subject do not create extra weight records")
        extra["unit_sample_index"] = per_sample
        return fvals, ids, sample_idxs, extra
    # window / default
    fvals, ids, sample_idxs = [], [], []
    for gi in train_idx.tolist():
        if not valid0[gi] or not np.isfinite(vals_all[gi]):
            continue
        fvals.append(float(vals_all[gi]))
        ids.append(str(sample_keys[gi]))
        sample_idxs.append(int(gi))
    extra["unit_definition"] = (
        "one record per valid source-training window (dynamic window "
        "attribute)")
    return fvals, ids, sample_idxs, extra


def fit_assign_scalar_node(node, identity_labels, sample_keys, train_idx,
                           scope_idx_map, out_dir, fold_id, n_folds,
                           split_hash, dataset, n_bins=5):
    node_id = node["node_id"]
    vals_all = np.asarray(node["values"], dtype=np.float64)
    valid0 = np.asarray(node["valid"], dtype=bool)
    status0 = np.asarray(node["status"], dtype=object)
    reason0 = np.asarray(node["reason"], dtype=object)
    fit_vals, fit_ids, fit_sample_idx, extra = _resolve_fit_scalar_units(
        node, train_idx, identity_labels, sample_keys)
    q = fit_scalar_quantizer(fit_vals, fit_unit_ids=fit_ids, n_bins=n_bins)
    q.update({
        "node_id": node_id,
        "fit_unit": extra["fit_unit_type"],
        "fit_unit_definition": extra.get("unit_definition"),
        "fit_signature": _hash_obj({
            "fit_unit": extra["fit_unit_type"],
            "units": [[str(u), float(v)]
                      for u, v in zip(fit_ids, fit_vals)]}),
        "fit_indices_scope": "source_train",
        "k_requested": None,
        "conflict_count": len(extra.get("conflicts", [])),
        "fallback_units": int(extra.get("fallback_units", 0)),
        "fit_unit_definition_source": "registered attribute fit unit",
    })
    if q["status"] == "valid":
        q["k_requested"] = q["k_fit"]
    else:
        q["k_requested"] = int(q.get("n_bins_requested", n_bins))
    qdir = quantizer_dir_for(out_dir, node_id, fold_id, n_folds)
    fit_payload = {
        "node_id": node_id, "fold": int(fold_id), "dataset": dataset,
        "split_hash": split_hash, "fit_unit": extra["fit_unit_type"],
        "fit_unit_ids": list(fit_ids),
        "fit_unit_values": [float(x) for x in fit_vals],
        "fit_sample_indices": list(fit_sample_idx),
        "fit_signature": q["fit_signature"],
        "status": q["status"], "reason": q.get("reason", ""),
        "conflicts": extra.get("conflicts", []),
        "fallback_units": int(extra.get("fallback_units", 0)),
        "unit_definition": extra.get("unit_definition"),
        "source_train_indices_count": int(len(train_idx)),
    }
    arrays = {
        "bin_edges.npy": np.asarray(q.get("bin_edges", []),
                                    dtype=np.float64),
        "categories.npy": np.asarray(q.get("categories", []),
                                     dtype=np.float64),
        "fit_values.npy": np.asarray(fit_vals, dtype=np.float64),
        "fit_sample_indices.npy": np.asarray(fit_sample_idx,
                                             dtype=np.int64),
    }
    _save_quantizer_params(qdir, q, fit_payload, arrays)
    cats_set = set(float(c) for c in q.get("categories", []))
    states = {}
    for scope, idx in scope_idx_map.items():
        idx = np.asarray(idx, dtype=np.int64)
        n = len(idx)
        labels = np.empty(n, dtype=object)
        status = np.empty(n, dtype=object)
        reason = np.empty(n, dtype=object)
        for j in range(n):
            labels[j] = None
        usable_pos = [j for j, gi in enumerate(idx.tolist())
                      if valid0[gi] and np.isfinite(vals_all[gi])]
        if usable_pos:
            if q["status"] == "valid":
                if q["mode"] == "original_values":
                    for j in usable_pos:
                        gi = int(idx[j])
                        fv = float(vals_all[gi])
                        labels[j] = fv
                        if fv in cats_set:
                            status[j] = "valid"
                            reason[j] = ""
                        else:
                            status[j] = "unseen_value"
                            reason[j] = (
                                "value_not_in_source_train_original_"
                                "discrete_set")
                else:
                    edges = np.asarray(q["bin_edges"], dtype=np.float64)
                    for j in usable_pos:
                        gi = int(idx[j])
                        b = int(np.searchsorted(edges,
                                                float(vals_all[gi]),
                                                side="right"))
                        labels[j] = b
                        status[j] = "valid"
                        reason[j] = ""
            else:
                for j in usable_pos:
                    status[j] = q["status"]
                    reason[j] = q.get("reason", "")
        # preserve original non-valid states (missing_reference,
        # non_overlap_unverifiable, missing_observation, etc.)
        for j, gi in enumerate(idx.tolist()):
            if not valid0[gi] or not np.isfinite(vals_all[gi]):
                labels[j] = None
                status[j] = status0[gi]
                reason[j] = reason0[gi]
        st = _assign_state_for_scope(labels, status, reason)
        st["scope_total"] = int(n)
        states[scope] = st
    return {
        "node_id": node_id, "quantizer_dir": qdir, "quantizer": q,
        "fit_status": q["status"], "fit_reason": q.get("reason", ""),
        "fit_unit": extra["fit_unit_type"],
        "fit_signature": q["fit_signature"],
        "fit_counts": {
            "n_train_total": int(len(train_idx)),
            "n_fit_units": int(len(fit_ids)),
            "n_unique_fit_values": int(q.get("n_unique_fit_values", 0)),
            "n_fit_units_valid_values": int(len(fit_vals)),
        },
        "k_fit": int(q.get("k_fit", 0)),
        "k_requested": int(q.get("k_requested", n_bins)),
        "occupied_clusters": [],
        "support_unverifiable": bool(any(
            np.any(np.asarray(st["status"], dtype=object) ==
                   "support_unverifiable")
            for st in states.values())),
        "scope_states": states,
        "quantizer_params": q,
    }


# ---------------------------------------------------------------------------
# Frozen encoder validation / encoding and latent component quantization
# ---------------------------------------------------------------------------
def validate_fold_encoder(cache, encoder_root, fold_id, fold, split_spec):
    env_name = None
    if "env_names" in split_spec and split_spec["env_names"] is not None:
        te = int(fold["test_env"])
        if 0 <= te < len(split_spec["env_names"]):
            env_name = split_spec["env_names"][te]
    encoder_dir, enc_meta = AC.resolve_fold_encoder_dir(
        encoder_root, int(fold_id), fold,
        allow_diagnostic_encoder=False,
        expected_dataset=cache.dataset,
        expected_split_hash=split_spec["hash"],
        expected_env_name=env_name)
    if not enc_meta.get("formal_loso") or enc_meta.get("fold") != int(fold_id):
        raise ValueError(
            f"Encoder {encoder_dir} is not a verified formal per-fold encoder "
            f"for fold {fold_id}: {enc_meta}")
    return os.path.abspath(encoder_dir), enc_meta


def encode_fold_components(cache, encode_ids, indices, encoder_dir,
                           latent_dim, device):
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) == 0:
        # still verify encoder checkpoints exist for all requested components
        z, info = CA.encode_components(cache, encode_ids, idx, encoder_dir,
                                       latent_dim, device, require_all=True)
    else:
        z, info = CA.encode_components(cache, encode_ids, idx, encoder_dir,
                                       latent_dim, device, require_all=True)
    for cid in encode_ids:
        src = (info.get(cid) or {}).get("encoder_source") or {}
        if not src.get("loaded", False) or not src.get("frozen", False):
            raise ValueError(
                f"Frozen encoder checkpoint for component {cid} was not "
                f"loaded from {encoder_dir}; random fallback is forbidden "
                f"({src})")
    return z, info


def fit_latent_component(cache, cid, z_all, all_indices, comp_status_all,
                         train_idx, scope_idx_map, out_dir, fold_id,
                         n_folds, args, split_hash, dataset,
                         keep_coords=False, treatment_id=""):
    """Fit centered full PCA and KMeans(k main + sensitivity) for one latent
    component, fit on source training data only; evaluate via saved centers."""
    train_idx = np.asarray(train_idx, dtype=np.int64)
    all_indices = np.asarray(all_indices, dtype=np.int64)
    z_all = np.asarray(z_all, dtype=np.float64)
    train_pos = _positions_in_sorted(all_indices, train_idx)
    comp_train_status = comp_status_all["status"][train_pos]
    comp_train_reason = comp_status_all["reason"][train_pos]
    finite_fit_rows = np.isfinite(z_all[train_pos]).all(axis=1)
    full_valid = comp_status_all["valid_full"][train_pos] & finite_fit_rows
    n_train_valid = int(full_valid.sum())
    Z_fit = z_all[train_pos][full_valid]
    pca = fit_pca_centered(Z_fit,
                           variance_threshold=float(args["pca_variance"]))
    pca_dir = pca_dir_for(out_dir, cid, fold_id, n_folds)
    os.makedirs(pca_dir, exist_ok=True)
    fit_indices = train_idx[full_valid]
    pca_fit_hash = hash_indices(fit_indices)
    pca_params = {
        "node_id": f"latent.{cid}",
        "component_id": cid,
        "treatment_id": treatment_id,
        "dataset": dataset,
        "fold": int(fold_id),
        "split_hash": split_hash,
        "status": pca["status"], "reason": pca.get("reason", ""),
        "variance_threshold": float(args["pca_variance"]),
        "d95": pca.get("d95"), "effective_rank": pca.get("rank"),
        "display_dim": pca.get("display_dim"),
        "pc1_variance_ratio": pca.get("pc1_ratio"),
        "pc2_variance_ratio": pca.get("pc2_ratio"),
        "cumulative_variance_ratio_at_d95":
            pca.get("cumulative_ratio_at_d95"),
        "explained_variance_ratio_full":
            (None if pca.get("explained_variance_ratio_full") is None
             else [float(x) for x in
                   pca["explained_variance_ratio_full"].tolist()]),
        "cumulative_variance_ratio_full":
            (None if pca.get("cumulative_ratio_full") is None
             else [float(x) for x in pca["cumulative_ratio_full"].tolist()]),
        "total_variance": pca.get("total_variance"),
        "input_dim": int(z_all.shape[1]) if z_all.ndim == 2 else 0,
        "n_fit": int(n_train_valid),
        "n_train_total": int(len(train_idx)),
        "n_train_nonfinite_encoder_output": int(
            np.sum(comp_status_all["valid_full"][train_pos] &
                   (~finite_fit_rows))),
        "fit_unit": "source_train_windows",
        "fit_indices_scope": "source_train",
        "fit_indices_hash": pca_fit_hash,
        "fit_indices_file": "fit_indices.json",
        "pca_input": "frozen encoder raw output Z_k (no readout scaler)",
        "centering": "per-feature source-train mean",
        "svd_solver": "full",
        "whiten": False,
        "standard_scaler": "none",
        "l2_normalization": "none",
        "pca_software": "numpy.linalg.svd (full_matrices=False)",
        "numpy_version": np.__version__,
        "is_reference_component": False,
        "pc2_status": ("available" if pca.get("display_dim") == 2 else
                       ("one_dimensional_no_pc2" if pca["status"] ==
                        "one_dimensional" else "unavailable")),
    }
    fit_payload = {
        "node_id": f"latent.{cid}", "component_id": cid,
        "fold": int(fold_id), "dataset": dataset, "split_hash": split_hash,
        "fit_unit": "source_train_windows",
        "fit_sample_indices": [int(x) for x in fit_indices.tolist()],
        "n_fit": int(n_train_valid),
        "fit_signature": pca_fit_hash,
        "fit_status": pca["status"],
    }
    pca_state = {}
    if pca.get("mean") is not None:
        pca_state["mean"] = pca["mean"]
        pca_state["singular_values_full"] = pca["singular_values_full"]
        pca_state["explained_variance_full"] = pca[
            "explained_variance_full"]
        pca_state["explained_variance_ratio_full"] = pca[
            "explained_variance_ratio_full"]
        pca_state["components_full"] = pca["components_full"]
        pca_state["projection_matrix_d95"] = pca.get(
            "projection_matrix_d95")
        pca_state["coords_fit_2d"] = None
    if pca.get("status") in ("valid", "one_dimensional"):
        scores_full = pca_project(z_all, pca, use_projection_d95=False)
        scores_d95 = pca_project(z_all, pca, use_projection_d95=True)
        coords2d = pca_coords_2d(scores_full, pca)
        pca_state["coords_fit_2d"] = coords2d[train_pos][full_valid]
        pca_state["fit_sample_indices"] = fit_indices
        # Save per-scope display coords for traceability
        for scope, idx in scope_idx_map.items():
            spos = _positions_in_sorted(all_indices,
                                        np.asarray(idx, dtype=np.int64))
            np.save(os.path.join(pca_dir, f"coords_{scope}_2d.npy"),
                    coords2d[spos])
            save_json(os.path.join(pca_dir,
                                   f"coords_{scope}_meta.json"), {
                "scope": scope, "n_samples": int(len(idx)),
                "sample_indices": [int(x) for x in
                                   np.asarray(idx).tolist()],
                "display_dim": pca["display_dim"],
                "pc2_status": pca_params["pc2_status"]})
        arrays = {
            "pca_state.npz": pca_state,
            "mean.npy": pca["mean"],
            "singular_values_full.npy": pca["singular_values_full"],
            "explained_variance_full.npy": pca["explained_variance_full"],
            "explained_variance_ratio_full.npy":
                pca["explained_variance_ratio_full"],
            "components_full.npy": pca["components_full"],
            "projection_matrix_d95.npy": pca["projection_matrix_d95"],
            "coords_fit_2d.npy": pca_state["coords_fit_2d"],
        }
    else:
        scores_full = None
        scores_d95 = None
        coords2d = None
        arrays = {
            "pca_state.npz": {
                k: v for k, v in pca_state.items() if v is not None},
        }
        if pca.get("mean") is not None:
            arrays["mean.npy"] = pca["mean"]
            arrays["singular_values_full.npy"] = pca[
                "singular_values_full"]
            arrays["components_full.npy"] = pca["components_full"]
            arrays["explained_variance_full.npy"] = pca[
                "explained_variance_full"]
            arrays["explained_variance_ratio_full.npy"] = pca[
                "explained_variance_ratio_full"]
    _save_quantizer_params(pca_dir, pca_params, fit_payload, arrays)
    # ---- fit k quantizers (main + sensitivity) ---------------------------
    k_main = int(args["cluster_k"])
    k_list = [(k_main, True)]
    for ks in (args.get("sensitivity_k") or []):
        ks = int(ks)
        if ks != k_main:
            k_list.append((ks, False))
    node_states = {}
    node_meta = {}
    for k, is_primary in k_list:
        if is_primary:
            node_id = f"latent.{cid}"
            if treatment_id:
                node_id = f"latent.{cid}::{treatment_id}"
            k_sub = None
        else:
            base_id = (f"latent.{cid}::{treatment_id}" if treatment_id
                       else f"latent.{cid}")
            node_id = f"{base_id}::k{k}"
            k_sub = f"k{k}"
        qdir = quantizer_dir_for(out_dir, f"latent.{cid}", fold_id,
                                 n_folds, k_sub=k_sub)
        if pca["status"] not in ("valid", "one_dimensional"):
            q = {
                "status": pca["status"],
                "reason": pca.get("reason", ""),
                "k_requested": k, "k_fit": k,
                "n_fit": int(n_train_valid),
                "n_distinct_vectors": 0, "centers": None,
                "fit_labels": None, "occupied_clusters": [],
                "n_occupied_clusters": 0, "cluster_counts": {},
                "params": {
                    "init": "k-means++",
                    "n_init": int(args["n_init"]),
                    "max_iter": int(args["max_iter"]),
                    "tol": float(args["tol"]),
                    "random_state": int(args["seed"]),
                    "algorithm": "lloyd"},
                "sklearn_version": (getattr(sklearn, "__version__", None)
                                    if sklearn is not None else None),
                "quantizer_fit_status": "not_fit_pca_" + pca["status"],
            }
            centers = None
            fit_labels = None
        else:
            scores_fit_d95 = scores_d95[train_pos][full_valid]
            q = fit_kmeans_quantizer(
                scores_fit_d95, k, init="k-means++",
                n_init=int(args["n_init"]),
                max_iter=int(args["max_iter"]),
                tol=float(args["tol"]), random_state=int(args["seed"]),
                algorithm="lloyd")
            q.update({
                "node_id": node_id,
                "component_id": cid,
                "treatment_id": treatment_id,
                "pca_d95": int(pca["d95"]),
                "pca_dir": os.path.relpath(pca_dir, out_dir),
                "fit_unit": "source_train_windows",
                "fit_indices_scope": "source_train",
                "fit_signature": _hash_obj({
                    "node_id": node_id,
                    "fit_indices": [int(x) for x in fit_indices.tolist()],
                    "k": int(k), "pca_d95": int(pca["d95"]),
                    "pca_fit_hash": pca_fit_hash}),
                "fit_indices_scope": "source_train",
                "n_fit": int(n_train_valid),
                "k_requested": int(k),
                "k_fit": int(q.get("k_fit", k)),
                "cluster_labels_ordered": False,
                "cluster_label_note": (
                    "KMeans cluster IDs are unordered categories; scores are "
                    "invariant to bijective cluster relabeling"),
                "quantizer_fit_status": "valid",
            })
            centers = q.get("centers")
            fit_labels = q.get("fit_labels")
        fit_payload = {
            "node_id": node_id, "component_id": cid,
            "fold": int(fold_id), "dataset": dataset,
            "split_hash": split_hash, "fit_unit": "source_train_windows",
            "fit_sample_indices": [int(x) for x in fit_indices.tolist()],
            "n_fit": int(n_train_valid),
            "fit_signature": q.get("fit_signature"),
            "cluster_label_order": "unordered",
            "status": q["status"], "reason": q.get("reason", ""),
        }
        arrays = {}
        if centers is not None:
            arrays["centers.npy"] = centers
            arrays["fit_labels.npy"] = fit_labels
        q_params_save = {k_: v for k_, v in q.items()
                         if k_ not in ("centers", "fit_labels")}
        _save_quantizer_params(qdir, q_params_save, fit_payload, arrays)
        # ---- assign scope states using saved centers ---------------------
        states = {}
        for scope, idx in scope_idx_map.items():
            idx = np.asarray(idx, dtype=np.int64)
            spos = _positions_in_sorted(all_indices, idx)
            n = len(idx)
            labels = np.empty(n, dtype=object)
            status = np.empty(n, dtype=object)
            reason = np.empty(n, dtype=object)
            cstat = comp_status_all["status"][spos]
            creason = comp_status_all["reason"][spos]
            cfull = comp_status_all["valid_full"][spos]
            finite_eval = (np.isfinite(scores_d95[spos]).all(axis=1)
                           if scores_d95 is not None and len(idx) > 0 and
                           scores_d95.shape[1] > 0
                           else np.zeros(n, dtype=bool))
            for j in range(n):
                labels[j] = None
            if q["status"] == "valid" and centers is not None:
                assign_ok = cfull & finite_eval
                if assign_ok.any():
                    cand_idx = spos[assign_ok]
                    cand_scores = scores_d95[cand_idx]
                    assigned = assign_nearest_centers(cand_scores, centers)
                    assign_positions = np.where(assign_ok)[0]
                    for pos_j, cl in zip(assign_positions.tolist(),
                                         assigned.tolist()):
                        labels[pos_j] = int(cl)
                        status[pos_j] = "valid"
                        reason[pos_j] = ""
                for j in range(n):
                    if assign_ok[j]:
                        continue
                    if cfull[j] and not finite_eval[j]:
                        labels[j] = None
                        status[j] = "support_unverifiable"
                        reason[j] = "encoder_output_nonfinite_on_eval"
                    else:
                        labels[j] = None
                        status[j] = cstat[j]
                        reason[j] = creason[j]
            else:
                for j in range(n):
                    if cfull[j]:
                        status[j] = q["status"]
                        reason[j] = q.get("reason", "")
                    else:
                        status[j] = cstat[j]
                        reason[j] = creason[j]
            st = _assign_state_for_scope(labels, status, reason)
            st["scope_total"] = int(n)
            states[scope] = st
        q_summary = {k_: v for k_, v in q.items()
                     if k_ not in ("centers", "fit_labels")}
        node_states[node_id] = {
            "node_id": node_id, "quantizer_dir": qdir,
            "quantizer": q_summary,
            "fit_status": q["status"],
            "fit_reason": q.get("reason", ""),
            "fit_unit": "source_train_windows",
            "fit_signature": q.get("fit_signature"),
            "fit_counts": {
                "n_train_total": int(len(train_idx)),
                "n_train_valid": int(n_train_valid),
                "n_distinct_vectors": int(q.get(
                    "n_distinct_vectors", 0)),
                "n_occupied_clusters": int(q.get(
                    "n_occupied_clusters", 0)),
                "cluster_counts": q.get("cluster_counts", {}),
            },
            "k_fit": int(q.get("k_fit", k)),
            "k_requested": int(k),
            "occupied_clusters": q.get("occupied_clusters", []),
            "n_occupied_clusters": int(q.get(
                "n_occupied_clusters", 0)),
            "support_unverifiable": bool(
                comp_status_all.get("support_unverifiable", False)),
            "scope_states": states,
            "quantizer_params": q_summary,
            "pca_summary": pca_params,
            "pca_dir": pca_dir,
            "is_primary": bool(is_primary),
            "cluster_counts": q.get("cluster_counts", {}),
            "source_component": cid,
            "treatment_id": treatment_id,
        }
        node_meta[node_id] = {
            "node_id": node_id, "quantizer_dir": qdir,
            "k_fit": int(q.get("k_fit", k)),
            "k_requested": int(k),
            "is_primary": bool(is_primary),
            "pca_dir": pca_dir,
        }
    result = {
        "component_id": cid,
        "pca": pca_params,
        "pca_dir": pca_dir,
        "node_states": node_states,
        "node_meta": node_meta,
        "fit_indices": fit_indices,
        "pca_status": pca["status"],
        "pca_reason": pca.get("reason", ""),
        "support_unverifiable": bool(
            comp_status_all.get("support_unverifiable", False)),
        "n_train_valid": int(n_train_valid),
        "n_train_total": int(len(train_idx)),
        "scope_positions": {
            scope: _positions_in_sorted(all_indices,
                                        np.asarray(idx, dtype=np.int64))
            for scope, idx in scope_idx_map.items()},
        "all_indices": all_indices,
        "comp_status_all": comp_status_all,
        "coords2d": coords2d if keep_coords else None,
        "scores_d95": scores_d95 if keep_coords else None,
        "pca_full": pca,
    }
    return result


# ---------------------------------------------------------------------------
# Node registry / status / relations / coverage
# ---------------------------------------------------------------------------
def base_registry_entry(node_id, node_kind, source_component="",
                        treatment_id="", value_source="", unit="",
                        validity_rule="", native_unit_of_observation="",
                        **extra):
    entry = {
        "node_id": str(node_id),
        "node_kind": str(node_kind),
        "source_component": "" if source_component is None else
        str(source_component),
        "treatment_id": "" if treatment_id is None else str(treatment_id),
        "value_source": str(value_source),
        "unit": str(unit),
        "validity_rule": str(validity_rule),
        "native_unit_of_observation": str(native_unit_of_observation),
    }
    entry.update(extra)
    return entry


def _aggregate_node_status(state, fit_status=None, fit_reason=""):
    status_counts = _status_counts(state["status"])
    n_total = int(len(state["status"]))
    n_usable = int(np.sum(state["valid"]))
    nonusable = {k: v for k, v in status_counts.items()
                 if k not in USABLE_STATUSES}
    if fit_status is not None and fit_status != "valid" and n_usable == 0:
        agg = fit_status
        reason = fit_reason or "quantizer_not_fitted"
    elif n_usable > 0:
        agg = "valid"
        reason = "" if not nonusable else \
            "valid_with_unavailable_or_unusable_subset"
    else:
        if nonusable:
            agg = max(nonusable.items(), key=lambda kv: kv[1])[0]
        else:
            agg = "insufficient_data"
        reason = fit_reason or "no_usable_samples"
    return {
        "status": agg, "reason": reason, "n_total": n_total,
        "n_usable": n_usable, "n_missing_or_unusable": n_total - n_usable,
        "valid_fraction": (float(n_usable) / n_total if n_total else None),
        "sample_status_counts": status_counts,
    }


def _count_distinct(arr, indices, limit_none=True):
    vals = set()
    for i in indices.tolist():
        v = arr[i]
        if v is None:
            continue
        if isinstance(v, float) and not np.isfinite(v):
            continue
        sv = str(v)
        if sv == "" or sv.lower() in ("nan", "none"):
            continue
        vals.add(sv)
    return vals


def build_relations_for_nodes(node_order, node_info, node_states, scope,
                              scope_idx, fold_id, dataset, split_hash,
                              sessions, subjects, reference_ids,
                              supports_out, state_mode=False):
    """Compute ordered directional relation rows for all node pairs on a
    scope's common supports.  ``node_states`` maps node_id -> scope state."""
    scope_idx = np.asarray(scope_idx, dtype=np.int64)
    scope_total = int(len(scope_idx))
    n_nodes = len(node_order)
    # states aligned to scope_idx
    st = {}
    for nid in node_order:
        st[nid] = node_states[nid]
    rel_cache = {}
    if scope_total > 0:
        for i in range(n_nodes):
            ni = node_order[i]
            si = st[ni]
            li = si["labels"]
            vi = si["valid"]
            for j in range(i, n_nodes):
                nj = node_order[j]
                sj = st[nj]
                rel = bidirectional_relation(
                    li, sj["labels"], vi, sj["valid"])
                rel_cache[(i, j)] = rel
    else:
        for i in range(n_nodes):
            for j in range(i, n_nodes):
                rel_cache[(i, j)] = {
                    "n_source_available": 0, "n_target_available": 0,
                    "n_pair": 0, "H_source_bits": None,
                    "H_target_bits": None, "I_bits": None,
                    "expected_I_bits": None,
                    "F_source_to_target": None,
                    "expected_F_source_to_target": None,
                    "C_source_to_target": None,
                    "F_target_to_source": None,
                    "expected_F_target_to_source": None,
                    "C_target_to_source": None,
                    "expected_F": None, "expected_F_source": None,
                    "occupied_source_classes": 0,
                    "occupied_target_classes": 0,
                    "source_labels": [], "target_labels": [],
                    "status": "not_estimable",
                    "reason": "empty_scope_no_samples",
                    "common_mask": np.zeros(0, dtype=bool),
                }
    rows = []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                a_rel = rel_cache[(i, i)]
                src_first = True
                common = a_rel["common_mask"]
            else:
                a, b = (i, j) if i < j else (j, i)
                a_rel = rel_cache[(a, b)]
                src_first = (i == a)
                common = a_rel["common_mask"]
            ni = node_order[i]
            nj = node_order[j]
            info_i = node_info[ni]
            info_j = node_info[nj]
            status = a_rel["status"]
            reason = a_rel.get("reason") or ""
            # directional values
            if src_first:
                H_s = a_rel["H_source_bits"]
                H_t = a_rel["H_target_bits"]
                F = a_rel["F_source_to_target"]
                expected_F = a_rel["expected_F_source_to_target"]
                C = a_rel["C_source_to_target"]
                occ_s = a_rel["occupied_source_classes"]
                occ_t = a_rel["occupied_target_classes"]
                lab_s = a_rel["source_labels"]
                lab_t = a_rel["target_labels"]
                n_av_s = a_rel["n_source_available"]
                n_av_t = a_rel["n_target_available"]
            else:
                H_s = a_rel["H_target_bits"]
                H_t = a_rel["H_source_bits"]
                F = a_rel["F_target_to_source"]
                expected_F = a_rel["expected_F_target_to_source"]
                C = a_rel["C_target_to_source"]
                occ_s = a_rel["occupied_target_classes"]
                occ_t = a_rel["occupied_source_classes"]
                lab_s = a_rel["target_labels"]
                lab_t = a_rel["source_labels"]
                n_av_s = a_rel["n_target_available"]
                n_av_t = a_rel["n_source_available"]
            n_pair = int(a_rel["n_pair"])
            # explicit quantizer-skip reason when labels are absent
            if status != "estimable" and not state_mode:
                reasons = []
                if reason:
                    reasons.append(reason)
                for role, info in (("source", info_i), ("target", info_j)):
                    fs = info.get("fit_status")
                    if fs is not None and fs != "valid":
                        fr = info.get("fit_reason") or ""
                        reasons.append(f"{role}_quantizer_{fs}" +
                                       (f":{fr}" if fr else ""))
                if not reasons:
                    reasons = ["not_estimable"]
                reason = "; ".join(dict.fromkeys(reasons))
            # support id and counts
            common_idx = scope_idx[common] if scope_total > 0 else \
                np.zeros(0, dtype=np.int64)
            support_id = _hash_obj({
                "dataset": dataset, "fold": int(fold_id), "scope": scope,
                "sample_indices": [int(x) for x in common_idx.tolist()],
                "state_mode": bool(state_mode),
            })
            if support_id not in supports_out:
                supports_out[support_id] = {
                    "dataset": dataset, "fold": int(fold_id),
                    "scope": scope,
                    "sample_indices": [int(x) for x in
                                       common_idx.tolist()],
                    "n_pair": int(len(common_idx)),
                    "state_mode": bool(state_mode),
                }
            n_recordings = len(_count_distinct(sessions, common_idx))
            n_subjects = len(_count_distinct(subjects, common_idx))
            n_ref_units = len(_count_distinct(reference_ids, common_idx)) \
                if reference_ids is not None else 0
            k_s = info_i.get("k_fit") if info_i.get("k_fit") else \
                info_i.get("k_requested")
            k_t = info_j.get("k_fit") if info_j.get("k_fit") else \
                info_j.get("k_requested")
            if state_mode:
                # k for state nodes = observed status category count
                if scope_total > 0:
                    k_s = len(set(
                        str(x) for x in st[ni]["labels"][common].tolist()))
                    k_t = len(set(
                        str(x) for x in st[nj]["labels"][common].tolist()))
                else:
                    k_s = k_t = 0
            row = {
                "dataset": dataset, "fold": int(fold_id),
                "scope": scope,
                "source_node": ni, "target_node": nj,
                "k_source": k_s, "k_target": k_t,
                "n_source_available": int(n_av_s),
                "n_target_available": int(n_av_t),
                "n_pair": n_pair,
                "n_scope_total": int(scope_total),
                "n_recordings": int(n_recordings),
                "n_subjects": int(n_subjects),
                "n_reference_units": int(n_ref_units),
                "occupied_source_classes": int(occ_s),
                "occupied_target_classes": int(occ_t),
                "occupied_source_labels": "|".join(
                    [str(x) for x in lab_s]),
                "occupied_target_labels": "|".join(
                    [str(x) for x in lab_t]),
                "H_source_bits": H_s, "H_target_bits": H_t,
                "I_bits": a_rel["I_bits"],
                "expected_I_bits": a_rel["expected_I_bits"],
                "F": F, "expected_F": expected_F, "C": C,
                "status": status, "reason": reason,
                "split_hash": split_hash, "support_id": support_id,
                "coverage_source": (float(n_av_s) / scope_total
                                    if scope_total else None),
                "coverage_target": (float(n_av_t) / scope_total
                                    if scope_total else None),
                "coverage_pair": (float(n_pair) / scope_total
                                  if scope_total else None),
            }
            rows.append(row)
    return rows


def _state_from_raw_labels(node, scope_idx):
    """Identity/subject-style state for a node with raw global labels."""
    labels_all = np.asarray(node["labels"], dtype=object)
    valid0 = np.asarray(node["valid"], dtype=bool)
    status0 = np.asarray(node["status"], dtype=object)
    reason0 = np.asarray(node["reason"], dtype=object)
    idx = np.asarray(scope_idx, dtype=np.int64)
    n = len(idx)
    labels = np.empty(n, dtype=object)
    status = np.empty(n, dtype=object)
    reason = np.empty(n, dtype=object)
    for j, gi in enumerate(idx.tolist()):
        if valid0[gi] and labels_all[gi] is not None:
            labels[j] = labels_all[gi]
            status[j] = status0[gi]
            reason[j] = reason0[gi]
        else:
            labels[j] = None
            status[j] = status0[gi]
            reason[j] = reason0[gi]
    out = _assign_state_for_scope(labels, status, reason)
    out["scope_total"] = int(n)
    return out


def build_node_status_rows(dataset, fold_id, scope, scope_idx,
                           node_entries, node_states, raw_component_states,
                           split_hash, skipped_attributes=None):
    rows = []
    n_scope = int(len(scope_idx))
    for ent in node_entries:
        nid = ent["node_id"]
        if nid in node_states:
            info = node_states[nid]
            st = info["scope_states"][scope]
            agg = _aggregate_node_status(st, info.get("fit_status"),
                                         info.get("fit_reason", ""))
            fit_counts = info.get("fit_counts", {})
            q = info.get("quantizer_params", {})
            occupied = info.get("n_occupied_clusters", 0)
            if ent["node_kind"] == "latent_encoded":
                occupied = len(info.get("occupied_clusters", []) or [])
            rows.append({
                "dataset": dataset, "fold": int(fold_id), "scope": scope,
                "node_id": nid, "node_kind": ent["node_kind"],
                "status": agg["status"], "reason": agg["reason"],
                "fit_status": info.get("fit_status"),
                "fit_reason": info.get("fit_reason", ""),
                "fit_unit": info.get("fit_unit"),
                "k_requested": info.get("k_requested"),
                "k_fit": info.get("k_fit"),
                "occupied_classes": occupied,
                "n_scope_total": n_scope,
                "n_total": agg["n_total"], "n_usable": agg["n_usable"],
                "n_unusable": agg["n_missing_or_unusable"],
                "valid_fraction": agg["valid_fraction"],
                "sample_status_counts": agg["sample_status_counts"],
                "support_unverifiable": bool(
                    info.get("support_unverifiable", False)),
                "fit_signature": info.get("fit_signature"),
                "quantizer_dir": info.get("quantizer_dir"),
                "n_train_total": fit_counts.get("n_train_total"),
                "n_train_valid": fit_counts.get("n_train_valid"),
                "split_hash": split_hash,
            })
        elif nid in raw_component_states:
            cst = raw_component_states[nid]
            st = cst["scope_states"][scope]
            agg = _aggregate_node_status(st, "raw_no_quantizer", "")
            rows.append({
                "dataset": dataset, "fold": int(fold_id), "scope": scope,
                "node_id": nid, "node_kind": ent["node_kind"],
                "status": agg["status"], "reason": agg["reason"],
                "fit_status": "raw_no_quantizer", "fit_reason": "",
                "fit_unit": "raw_component_not_quantized",
                "k_requested": None, "k_fit": None,
                "occupied_classes": None,
                "n_scope_total": n_scope,
                "n_total": agg["n_total"], "n_usable": agg["n_usable"],
                "n_unusable": agg["n_missing_or_unusable"],
                "valid_fraction": agg["valid_fraction"],
                "sample_status_counts": agg["sample_status_counts"],
                "support_unverifiable": bool(cst.get(
                    "support_unverifiable", False)),
                "fit_signature": None, "quantizer_dir": None,
                "n_train_total": None, "n_train_valid": None,
                "split_hash": split_hash,
            })
    for sk in (skipped_attributes or []):
        rows.append({
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "node_id": sk.get("node_id", f"attribute.{sk.get('name')}"),
            "node_kind": "attribute_skipped",
            "status": "skipped", "reason": sk.get("reason", ""),
            "fit_status": "skipped", "fit_reason": sk.get("reason", ""),
            "fit_unit": None, "k_requested": None, "k_fit": None,
            "occupied_classes": None, "n_scope_total": n_scope,
            "n_total": n_scope, "n_usable": 0, "n_unusable": n_scope,
            "valid_fraction": 0.0 if n_scope else None,
            "sample_status_counts": {}, "support_unverifiable": False,
            "fit_signature": None, "quantizer_dir": None,
            "n_train_total": None, "n_train_valid": None,
            "split_hash": split_hash,
        })
    return rows


def build_coverage_rows(dataset, fold_id, scope, scope_idx, node_order,
                        node_states, raw_component_states, sessions,
                        subjects, reference_ids, split_hash):
    scope_idx = np.asarray(scope_idx, dtype=np.int64)
    n_total = int(len(scope_idx))
    rows = []
    # node rows (Q nodes + raw nodes)
    all_nodes = list(node_order)
    for nid in raw_component_states:
        if nid not in all_nodes:
            all_nodes.append(nid)
    for nid in all_nodes:
        if nid in node_states:
            info = node_states[nid]
            st = info["scope_states"][scope]
        else:
            info = raw_component_states[nid]
            st = info["scope_states"][scope]
        usable = np.asarray(st["valid"], dtype=bool)
        idx_avail = scope_idx[usable]
        n_avail = int(len(idx_avail))
        rows.append({
            "dataset": dataset, "fold": int(fold_id), "scope": scope,
            "row_kind": "node", "source_node": nid, "target_node": "",
            "n_total": n_total, "n_source_available": n_avail,
            "n_target_available": None, "n_pair": None,
            "n_recordings": len(_count_distinct(sessions, idx_avail)),
            "n_subjects": len(_count_distinct(subjects, idx_avail)),
            "n_reference_units": (len(_count_distinct(reference_ids,
                                                      idx_avail))
                                  if reference_ids is not None else 0),
            "n_partial_valid": int(np.sum(
                np.asarray(st["status"], dtype=object) == "partial_valid")),
            "n_support_unverifiable": int(np.sum(
                np.asarray(st["status"], dtype=object) ==
                "support_unverifiable")),
            "coverage": (float(n_avail) / n_total if n_total else None),
            "coverage_source": (float(n_avail) / n_total
                                if n_total else None),
            "coverage_target": None, "coverage_pair": None,
            "status": info.get("fit_status", "raw_no_quantizer"),
            "reason": info.get("fit_reason", ""),
            "split_hash": split_hash,
        })
    # pair rows for unordered Q node pairs (i<=j) with common support counts
    for i in range(len(node_order)):
        ni = node_order[i]
        si = node_states[ni]["scope_states"][scope]
        vi = np.asarray(si["valid"], dtype=bool)
        for j in range(i, len(node_order)):
            nj = node_order[j]
            sj = node_states[nj]["scope_states"][scope]
            vj = np.asarray(sj["valid"], dtype=bool)
            common = vi & vj
            cidx = scope_idx[common]
            n_pair = int(len(cidx))
            n_av_s = int(vi.sum())
            n_av_t = int(vj.sum())
            if n_pair == 0:
                st = "not_estimable"
                reason = ("empty_scope_no_samples" if n_total == 0 else
                          "empty_support_intersection")
            else:
                st = "estimable_candidate"
                reason = ""
            rows.append({
                "dataset": dataset, "fold": int(fold_id), "scope": scope,
                "row_kind": "pair", "source_node": ni, "target_node": nj,
                "n_total": n_total, "n_source_available": n_av_s,
                "n_target_available": n_av_t, "n_pair": n_pair,
                "n_recordings": len(_count_distinct(sessions, cidx)),
                "n_subjects": len(_count_distinct(subjects, cidx)),
                "n_reference_units": (len(_count_distinct(reference_ids,
                                                          cidx))
                                      if reference_ids is not None else 0),
                "n_partial_valid": None,
                "n_support_unverifiable": None,
                "coverage": (float(n_pair) / n_total if n_total else None),
                "coverage_source": (float(n_av_s) / n_total
                                    if n_total else None),
                "coverage_target": (float(n_av_t) / n_total
                                    if n_total else None),
                "coverage_pair": (float(n_pair) / n_total
                                  if n_total else None),
                "status": st, "reason": reason, "split_hash": split_hash,
            })
    return rows


def build_cluster_composition_rows(node_order, node_info, node_states,
                                   task_state, scope_idx, dataset, fold_id,
                                   scope, split_hash):
    scope_idx = np.asarray(scope_idx, dtype=np.int64)
    task_labels = np.asarray(task_state["labels"], dtype=object)
    task_valid = np.asarray(task_state["valid"], dtype=bool)
    declared_task = list(task_state.get("declared_categories", []) or [])
    rows = []
    for nid in node_order:
        info = node_info[nid]
        if info.get("node_kind") != "latent_encoded":
            continue
        st = node_states[nid]["scope_states"][scope]
        labels = np.asarray(st["labels"], dtype=object)
        labels_valid = np.asarray(st["valid"], dtype=bool)
        if node_states[nid].get("fit_status") != "valid":
            continue
        k_req = int(node_info[nid].get("k_requested") or
                    info.get("k_fit") or 0)
        if k_req <= 0:
            continue
        common = labels_valid & task_valid & np.asarray(
            [x is not None for x in labels], dtype=bool) & np.asarray(
            [x is not None for x in task_labels], dtype=bool)
        if not common.any():
            continue
        cl_all = [int(x) for x in labels[common].tolist()]
        act_all = [format_label(x) for x in task_labels[common].tolist()]
        occupied_cl = sorted(set(cl_all))
        action_classes = list(declared_task)
        for a in sorted(set(act_all)):
            if a not in action_classes:
                action_classes.append(a)
        cluster_total = {}
        action_total = {}
        for c in occupied_cl:
            cluster_total[c] = sum(1 for x in cl_all if x == c)
        for a in action_classes:
            action_total[a] = sum(1 for x in act_all if x == a)
        total_pair = len(cl_all)
        for c in sorted(set(list(range(k_req)) + occupied_cl)):
            ct = cluster_total.get(c, 0)
            for a in action_classes:
                at = action_total.get(a, 0)
                cnt = sum(1 for x, y in zip(cl_all, act_all)
                          if x == c and y == a)
                rows.append({
                    "dataset": dataset, "fold": int(fold_id),
                    "scope": scope, "node": nid,
                    "source_component": info.get("source_component", ""),
                    "cluster": int(c), "action_class": a,
                    "cluster_count": int(cnt),
                    "cluster_total": int(ct), "action_total": int(at),
                    "total_pair": int(total_pair),
                    "row_proportion_P_action_given_cluster":
                        (float(cnt) / ct if ct else None),
                    "col_proportion_P_cluster_given_action":
                        (float(cnt) / at if at else None),
                    "k_requested": k_req,
                    "k_fit": int(info.get("k_fit") or 0),
                    "occupied_cluster_count": int(len(occupied_cl)),
                    "occupied_action_class_count": int(
                        sum(1 for a2 in action_classes
                            if action_total.get(a2, 0) > 0)),
                    "declared_action_class_count": int(len(declared_task)),
                    "missing_declared_action_classes": "|".join(
                        [a for a in declared_task
                         if action_total.get(a, 0) == 0]),
                    "split_hash": split_hash,
                })
    return rows


# ---------------------------------------------------------------------------
# Read/validate linked artifacts (Stage-1 / Stage-2 outputs) and formula edges
# ---------------------------------------------------------------------------
FORMULA_EDGES = [
    ("field.full", "load.total",
     "load.total(t,foot)=sum_cell field.full(t,foot,cell) over active cells"),
    ("field.full", "load.region",
     "load.region(t,foot,r)=sum_{cell in region r} field.full(t,foot,cell)"),
    ("field.full", "field.mean",
     "field.mean(foot,cell)=mean_t field.full(t,foot,cell)"),
    ("field.full", "field.peak",
     "field.peak(foot,cell)=max_t field.full(t,foot,cell)"),
    ("field.full", "field.integral",
     "field.integral=dt*sum_t field.full(t,foot,cell)"),
    ("field.full", "field.diff",
     "field.diff=forward finite difference of field.full over time"),
    ("field.full", "dist.relative",
     "dist.relative q_cell=field.full/load.total where |load.total|>eps"),
    ("load.total", "dist.region_ratio",
     "dist.region_ratio=load.region/load.total where |load.total|>eps"),
    ("field.full", "time.contact_duration_map",
     "time.contact_duration_map=dt*sum_t mask.contact over window"),
    ("mask.contact", "time.contact_duration_foot",
     "time.contact_duration_foot=dt*sum_t any_cell(mask.contact) per foot"),
    ("field.full", "bilateral.split",
     "bilateral.split selects left/right foot fields from field.full"),
    ("bilateral.split", "bilateral.left",
     "bilateral.left=left foot field from bilateral.split"),
    ("bilateral.split", "bilateral.right",
     "bilateral.right=right foot field from bilateral.split"),
    ("bilateral.left", "bilateral.sum",
     "bilateral.sum=bilateral.left+bilateral.right"),
    ("bilateral.right", "bilateral.sum",
     "bilateral.sum=bilateral.left+bilateral.right"),
    ("bilateral.left", "bilateral.diff",
     "bilateral.diff=bilateral.left-bilateral.right"),
    ("bilateral.right", "bilateral.diff",
     "bilateral.diff=bilateral.left-bilateral.right"),
]


def _read_csv_dicts(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _float_or_none(v):
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else None
    except Exception:
        return None


def collect_formula_edges(dataset, encode_ids, existing_artifacts):
    edges = []
    for a, b, formula in FORMULA_EDGES:
        if a in encode_ids and b in encode_ids:
            edges.append({
                "dataset": dataset, "fold": "definition",
                "scope": "definition",
                "source_node": f"raw.{a}", "target_node": f"raw.{b}",
                "edge_source": "formula", "direction": f"{a}->{b}",
                "score_type": "formula_definition", "score": None,
                "F": None, "expected_F": None, "C": None, "I_bits": None,
                "status": "registered_formula_edge",
                "reason": "",
                "formula": formula,
                "source_artifact": "registered_component_definitions",
                "recovery_source": a, "recovery_target": b,
                "recovery_role": "formula",
                "restore_formula": None, "max_abs_error": None,
                "n_valid": None, "support_id": None, "split_hash": None,
            })
    # linked Stage-1 physical recovery artifacts
    for art in existing_artifacts or []:
        p = os.path.join(art["path"], "physical_recovery.csv")
        for r in _read_csv_dicts(p):
            edges.append({
                "dataset": dataset, "fold": "artifact", "scope": "artifact",
                "source_node": str(r.get("relation", "")),
                "target_node": "",
                "edge_source": "formula_physical_recovery",
                "direction": str(r.get("relation", "")),
                "score_type": "max_abs_error",
                "score": _float_or_none(r.get("max_abs_error")),
                "F": None, "expected_F": None, "C": None, "I_bits": None,
                "status": r.get("status", ""),
                "reason": "" if str(r.get("available", "")).lower() in
                          ("true", "1") else "artifact_unavailable",
                "formula": r.get("formula", ""),
                "source_artifact": os.path.abspath(p),
                "recovery_source": "", "recovery_target": "",
                "recovery_role": "formula_recovery",
                "restore_formula": r.get("formula", ""),
                "max_abs_error": _float_or_none(r.get("max_abs_error")),
                "n_valid": _float_or_none(r.get("n_valid")),
                "support_id": None, "split_hash": None,
            })
    return edges


def collect_recovery_edges_from_artifacts(dataset, existing_artifacts):
    edges = []
    for art in existing_artifacts or []:
        p = os.path.join(art["path"], "recovery.csv")
        for r in _read_csv_dicts(p):
            src = str(r.get("source_components", ""))
            tgt = str(r.get("target", ""))
            edges.append({
                "dataset": dataset, "fold": r.get("fold", ""),
                "scope": r.get("eval_scope", ""),
                "source_node": (f"latent.{src}" if src else ""),
                "target_node": f"raw.{tgt}" if tgt else "",
                "edge_source": "encoded_recovery",
                "direction": f"{src}->{tgt}",
                "score_type": "gain_over_none",
                "score": _float_or_none(r.get("gain_over_none")),
                "F": None, "expected_F": None, "C": None, "I_bits": None,
                "status": "available",
                "reason": "",
                "formula": None,
                "source_artifact": os.path.abspath(p),
                "recovery_source": src, "recovery_target": tgt,
                "recovery_role": r.get("source_role", ""),
                "restore_formula": None, "max_abs_error": None,
                "n_valid": _float_or_none(r.get("n_valid_eval")),
                "support_id": None, "split_hash": None,
                "recovery_loss": _float_or_none(r.get("loss")),
                "recovery_gain": _float_or_none(r.get("gain_over_none")),
                "recovery_source_components": src,
                "recovery_target_component": tgt,
                "recovery_source_role": r.get("source_role", ""),
                "probe_family": r.get("probe_family", ""),
            })
        # Stage-2 before/after recovery and restoration artifacts
        p = os.path.join(art["path"], "recovery_before_after.csv")
        for r in _read_csv_dicts(p):
            src = str(r.get("source_components", r.get("component", "")))
            tgt = str(r.get("target", r.get("component", "")))
            edges.append({
                "dataset": dataset, "fold": r.get("fold", ""),
                "scope": r.get("eval_scope", ""),
                "source_node": f"latent.{src}" if src else "",
                "target_node": f"raw.{tgt}" if tgt else "",
                "edge_source": "encoded_recovery_before_after",
                "direction": f"{src}->{tgt}",
                "score_type": "gain_over_none",
                "score": _float_or_none(r.get("gain_over_none")),
                "F": None, "expected_F": None, "C": None, "I_bits": None,
                "status": "available", "reason": "",
                "formula": None,
                "source_artifact": os.path.abspath(p),
                "recovery_source": src, "recovery_target": tgt,
                "recovery_role": r.get("source_role", ""),
                "restore_formula": None, "max_abs_error": None,
                "n_valid": _float_or_none(r.get("n_valid_eval")),
                "support_id": None, "split_hash": None,
                "recovery_loss": _float_or_none(r.get("loss")),
                "recovery_gain": _float_or_none(r.get("gain_over_none")),
                "recovery_source_components": src,
                "recovery_target_component": tgt,
                "recovery_source_role": r.get("source_role", ""),
                "probe_family": r.get("probe_family", ""),
            })
        p = os.path.join(art["path"], "restoration.csv")
        for r in _read_csv_dicts(p):
            cid = str(r.get("component", ""))
            tid = str(r.get("treatment", ""))
            edges.append({
                "dataset": dataset, "fold": r.get("fold", ""),
                "scope": r.get("restore_formula", ""),
                "source_node": f"treated.{cid}::{tid}" if cid else "",
                "target_node": f"raw.{cid}" if cid else "",
                "edge_source": "treatment_restoration",
                "direction": f"treated.{cid}::{tid}->raw.{cid}",
                "score_type": "restoration_max_abs_error",
                "score": _float_or_none(r.get("max_abs_error")),
                "F": None, "expected_F": None, "C": None, "I_bits": None,
                "status": r.get("status", ""), "reason": "",
                "formula": r.get("restore_formula", ""),
                "source_artifact": os.path.abspath(p),
                "recovery_source": f"treated.{cid}::{tid}",
                "recovery_target": f"raw.{cid}",
                "recovery_role": "restoration",
                "restore_formula": r.get("restore_formula", ""),
                "max_abs_error": _float_or_none(r.get("max_abs_error")),
                "n_valid": _float_or_none(r.get("n_valid")),
                "support_id": None, "split_hash": None,
            })
    return edges


def collect_readout_lookup(existing_artifacts):
    """Map (fold, eval_scope) -> action readout metrics if available."""
    lookup = {}
    for art in existing_artifacts or []:
        p = os.path.join(art["path"], "readout.csv")
        for r in _read_csv_dicts(p):
            if str(r.get("target", "")) not in ("action", "task.action"):
                continue
            f = str(r.get("fold", ""))
            sc = str(r.get("eval_scope", r.get("scope", "")))
            key = (f, sc)
            rec = lookup.setdefault(key, {
                "readout_status": "available",
                "readout_artifact": os.path.abspath(p),
                "readout_probe_family": r.get("probe_family", ""),
                "readout_action_loss": _float_or_none(r.get("loss")),
                "readout_action_acc": _float_or_none(r.get("metric")),
                "readout_action_baseline_loss":
                    _float_or_none(r.get("baseline_loss")),
                "readout_U_Y": _float_or_none(r.get("U_Q")),
                "readout_B_cross": None,
            })
            # prefer linear probe if present
            if str(r.get("probe_family", "")) == "linear":
                lookup[key] = rec
        # Stage-2 results provide action CE/acc/delta_U and B_cross
        p2 = os.path.join(art["path"], "results.csv")
        for r in _read_csv_dicts(p2):
            tgt = str(r.get("target", ""))
            if tgt not in ("action", "task.action", "subject"):
                continue
            f = str(r.get("fold", ""))
            sc = str(r.get("eval_scope", r.get("scope", "")))
            key = (f, sc)
            rec = lookup.setdefault(key, {
                "readout_status": "available",
                "readout_artifact": os.path.abspath(p2)})
            if tgt in ("action", "task.action"):
                rec.update({
                    "readout_status": "available",
                    "readout_artifact": os.path.abspath(p2),
                    "readout_action_loss": _float_or_none(
                        r.get("R_before_loss", r.get("R_after_loss"))),
                    "readout_action_loss_before": _float_or_none(
                        r.get("R_before_loss")),
                    "readout_action_loss_after": _float_or_none(
                        r.get("R_after_loss")),
                    "readout_action_acc": _float_or_none(
                        r.get("metric_before", r.get("metric_after"))),
                    "readout_action_acc_before": _float_or_none(
                        r.get("metric_before")),
                    "readout_action_acc_after": _float_or_none(
                        r.get("metric_after")),
                    "readout_U_Y_before": _float_or_none(
                        r.get("U_Q_before")),
                    "readout_U_Y_after": _float_or_none(
                        r.get("U_Q_after")),
                    "readout_delta_U_Y": _float_or_none(
                        r.get("delta_U_Q")),
                    "readout_U_Y": _float_or_none(r.get("delta_U_Q")),
                    "readout_B_cross": _float_or_none(r.get("B_cross")),
                    "readout_probe_family": r.get("probe_family", ""),
                })
            else:
                rec["readout_delta_U_subject"] = _float_or_none(
                    r.get("delta_U_Q"))
    return lookup


# ---------------------------------------------------------------------------
# Stage-2 before/after paired analysis (common evaluable subset, own encoders)
# ---------------------------------------------------------------------------
BEFORE_AFTER_FIELDS = [
    "dataset", "fold", "scope", "component_id", "treatment_id",
    "treatment_status", "source_concept", "target_concept",
    "before_source_node", "before_target_node",
    "after_source_node", "after_target_node",
    "F_before", "C_before", "expected_F_before", "I_before",
    "H_source_before", "H_target_before",
    "F_after", "C_after", "expected_F_after", "I_after",
    "H_source_after", "H_target_after",
    "delta_F", "delta_C",
    "n_source_available_before", "n_target_available_before",
    "n_source_available_after", "n_target_available_after",
    "n_pair_before", "n_pair_after", "n_pair",
    "common_support_id", "support_id_before", "support_id_after",
    "support_identical_before_after",
    "n_fit_common", "fit_signature_before", "fit_signature_after",
    "fit_indices_identical_fit_source_shared",
    "pca_d95_before", "pca_d95_after", "k_before", "k_after",
    "quantizer_dir_before", "quantizer_dir_after",
    "pca_dir_before", "pca_dir_after",
    "status", "reason", "split_hash", "scope_common_evaluable_total",
    "readout_status", "readout_artifact",
    "delta_U_action", "action_loss_before", "action_loss_after",
    "action_acc_before", "action_acc_after", "B_cross_action",
    "delta_U_subject", "restoration_status", "restoration_max_abs_error",
    "recovery_before_gain", "recovery_after_gain",
    "combination_increment_change",
]


def _ba_blank_row(dataset, status, reason, readout_status="readout_not_supplied",
                  component_id="", treatment_id="", treatment_status=""):
    row = {k: None for k in BEFORE_AFTER_FIELDS}
    row.update({
        "dataset": dataset, "status": status, "reason": reason,
        "component_id": component_id, "treatment_id": treatment_id,
        "treatment_status": treatment_status,
        "readout_status": readout_status,
    })
    return row


def _linked_stage2_fields(stage2_dir):
    lookup = {}
    notes = {"dir": os.path.abspath(stage2_dir), "files": {}}
    if not stage2_dir or not os.path.isdir(stage2_dir):
        return lookup, notes
    results = _read_csv_dicts(os.path.join(stage2_dir, "results.csv"))
    notes["files"]["results.csv"] = len(results)
    for r in results:
        key = (str(r.get("fold", "")), str(r.get("eval_scope",
                                                 r.get("scope", ""))))
        rec = lookup.setdefault(key, {})
        tgt = str(r.get("target", ""))
        if tgt in ("action", "task.action"):
            rec.update({
                "readout_status": "available",
                "readout_artifact": os.path.abspath(
                    os.path.join(stage2_dir, "results.csv")),
                "delta_U_action": _float_or_none(r.get("delta_U_Q")),
                "action_loss_before": _float_or_none(r.get("R_before_loss")),
                "action_loss_after": _float_or_none(r.get("R_after_loss")),
                "action_acc_before": _float_or_none(r.get("metric_before")),
                "action_acc_after": _float_or_none(r.get("metric_after")),
                "B_cross_action": _float_or_none(r.get("B_cross")),
            })
        elif tgt == "subject":
            rec["delta_U_subject"] = _float_or_none(r.get("delta_U_Q"))
    restoration = _read_csv_dicts(os.path.join(stage2_dir, "restoration.csv"))
    notes["files"]["restoration.csv"] = len(restoration)
    rest_by_fold = {}
    for r in restoration:
        f = str(r.get("fold", ""))
        cur = rest_by_fold.get(f)
        err = _float_or_none(r.get("max_abs_error"))
        if cur is None or (err is not None and
                           (cur[1] is None or err > cur[1])):
            rest_by_fold[f] = (r.get("status"), err,
                               r.get("restore_formula"))
    recov = _read_csv_dicts(os.path.join(stage2_dir,
                                         "recovery_before_after.csv"))
    notes["files"]["recovery_before_after.csv"] = len(recov)
    for r in recov:
        key = (str(r.get("fold", "")), str(r.get("eval_scope",
                                                 r.get("scope", ""))))
        rec = lookup.setdefault(key, {})
        role = str(r.get("source_role", ""))
        gain = _float_or_none(r.get("gain_over_none"))
        if "before" in role:
            rec["recovery_before_gain"] = gain
        if "after" in role:
            rec["recovery_after_gain"] = gain
    combo = _read_csv_dicts(os.path.join(stage2_dir,
                                         "combination_changes.csv"))
    notes["files"]["combination_changes.csv"] = len(combo)
    combo_by_key = {}
    for r in combo:
        key = (str(r.get("fold", "")), str(r.get("eval_scope",
                                                 r.get("scope", ""))))
        vals = []
        for col in ("delta_change_combo_given_i",
                    "delta_change_combo_given_j"):
            v = _float_or_none(r.get(col))
            if v is not None:
                vals.append(v)
        if vals:
            combo_by_key.setdefault(key, []).extend(vals)
    for key, vals in combo_by_key.items():
        rec = lookup.setdefault(key, {})
        rec["combination_increment_change"] = (
            float(np.max(np.abs(vals))) if vals else None)
    # attach restoration per fold to all lookup keys of that fold
    for key, rec in lookup.items():
        f = key[0]
        if f in rest_by_fold:
            st, err, formula = rest_by_fold[f]
            rec["restoration_status"] = st
            rec["restoration_max_abs_error"] = err
    return lookup, notes


def _fit_ba_encoder_quantizer(z_all, all_indices, fit_idx, scope_idx_map,
                              node_id, component_id, treatment_id,
                              pca_dir, qdir, args, split_hash, dataset,
                              fold_id, out_dir):
    all_indices = np.asarray(all_indices, dtype=np.int64)
    z_all = np.asarray(z_all, dtype=np.float64)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    train_pos = _positions_in_sorted(all_indices, fit_idx)
    finite_rows = np.isfinite(z_all[train_pos]).all(axis=1)
    fit_indices = fit_idx[finite_rows]
    pca = fit_pca_centered(z_all[train_pos][finite_rows],
                           variance_threshold=float(args["pca_variance"]))
    os.makedirs(pca_dir, exist_ok=True)
    fit_hash = hash_indices(fit_indices)
    pca_params = {
        "node_id": node_id, "component_id": component_id,
        "treatment_id": treatment_id, "dataset": dataset,
        "fold": int(fold_id), "split_hash": split_hash,
        "status": pca["status"], "reason": pca.get("reason", ""),
        "variance_threshold": float(args["pca_variance"]),
        "d95": pca.get("d95"), "effective_rank": pca.get("rank"),
        "display_dim": pca.get("display_dim"),
        "pc1_variance_ratio": pca.get("pc1_ratio"),
        "pc2_variance_ratio": pca.get("pc2_ratio"),
        "cumulative_variance_ratio_at_d95":
            pca.get("cumulative_ratio_at_d95"),
        "n_fit": int(len(fit_indices)),
        "fit_unit": "source_train_windows_common_before_after_evaluable",
        "fit_indices_hash": fit_hash,
        "fit_indices_file": "fit_indices.json",
        "centering": "per-feature source-train common-fit mean",
        "svd_solver": "full", "whiten": False,
        "standard_scaler": "none", "l2_normalization": "none",
        "pca_input": "frozen encoder raw output (each branch retrained)",
    }
    fit_payload = {
        "node_id": node_id, "component_id": component_id,
        "treatment_id": treatment_id, "fold": int(fold_id),
        "dataset": dataset, "split_hash": split_hash,
        "fit_unit": "source_train_windows_common_before_after_evaluable",
        "fit_sample_indices": [int(x) for x in fit_indices.tolist()],
        "n_fit": int(len(fit_indices)), "fit_signature": fit_hash,
        "fit_status": pca["status"],
    }
    arrays = {}
    if pca.get("mean") is not None:
        arrays.update({
            "mean.npy": pca["mean"],
            "singular_values_full.npy": pca["singular_values_full"],
            "explained_variance_full.npy": pca["explained_variance_full"],
            "explained_variance_ratio_full.npy":
                pca["explained_variance_ratio_full"],
            "components_full.npy": pca["components_full"],
        })
    if pca.get("projection_matrix_d95") is not None:
        arrays["projection_matrix_d95.npy"] = pca[
            "projection_matrix_d95"]
    _save_quantizer_params(pca_dir, pca_params, fit_payload, arrays)
    k = int(args["cluster_k"])
    if pca["status"] in ("valid", "one_dimensional"):
        scores_d95 = pca_project(z_all, pca, use_projection_d95=True)
        scores_full = pca_project(z_all, pca, use_projection_d95=False)
        coords2d = pca_coords_2d(scores_full, pca)
        q = fit_kmeans_quantizer(
            scores_d95[train_pos][finite_rows], k, init="k-means++",
            n_init=int(args["n_init"]), max_iter=int(args["max_iter"]),
            tol=float(args["tol"]), random_state=int(args["seed"]),
            algorithm="lloyd")
    else:
        scores_d95 = None
        coords2d = None
        q = {
            "status": pca["status"], "reason": pca.get("reason", ""),
            "k_requested": k, "k_fit": k, "centers": None,
            "fit_labels": None, "occupied_clusters": [],
            "n_occupied_clusters": 0, "cluster_counts": {},
            "params": {"init": "k-means++", "n_init": int(args["n_init"]),
                       "max_iter": int(args["max_iter"]),
                       "tol": float(args["tol"]),
                       "random_state": int(args["seed"]),
                       "algorithm": "lloyd"},
            "sklearn_version": (getattr(sklearn, "__version__", None)
                                if sklearn is not None else None),
        }
    q.update({
        "node_id": node_id, "component_id": component_id,
        "treatment_id": treatment_id, "pca_d95": pca.get("d95"),
        "pca_dir": os.path.relpath(pca_dir, out_dir),
        "fit_unit": "source_train_windows_common_before_after_evaluable",
        "fit_signature": _hash_obj({
            "node_id": node_id, "fit_indices_hash": fit_hash,
            "k": k, "pca_d95": pca.get("d95")}),
        "fit_indices_scope": "source_train_common_evaluable",
        "k_requested": k, "k_fit": int(q.get("k_fit", k)),
        "cluster_labels_ordered": False,
        "quantizer_fit_status": q["status"],
    })
    centers = q.get("centers")
    fit_labels = q.get("fit_labels")
    os.makedirs(qdir, exist_ok=True)
    q_payload = {
        "node_id": node_id, "component_id": component_id,
        "treatment_id": treatment_id, "fold": int(fold_id),
        "dataset": dataset, "split_hash": split_hash,
        "fit_unit": "source_train_windows_common_before_after_evaluable",
        "fit_sample_indices": [int(x) for x in fit_indices.tolist()],
        "n_fit": int(len(fit_indices)), "fit_signature": q["fit_signature"],
        "fit_indices_hash": fit_hash, "status": q["status"],
        "reason": q.get("reason", ""),
    }
    arrays_q = {}
    if centers is not None:
        arrays_q["centers.npy"] = centers
        arrays_q["fit_labels.npy"] = fit_labels
    _save_quantizer_params(qdir, {
        k_: v for k_, v in q.items() if k_ not in ("centers", "fit_labels")},
        q_payload, arrays_q)
    states = {}
    for scope, idx in scope_idx_map.items():
        idx = np.asarray(idx, dtype=np.int64)
        spos = _positions_in_sorted(all_indices, idx)
        n = len(idx)
        labels = np.empty(n, dtype=object)
        status = np.empty(n, dtype=object)
        reason = np.empty(n, dtype=object)
        for j in range(n):
            labels[j] = None
        if q["status"] == "valid" and centers is not None and n > 0:
            assigned = assign_nearest_centers(scores_d95[spos], centers)
            for j in range(n):
                labels[j] = int(assigned[j])
                status[j] = "valid"
                reason[j] = ""
        else:
            for j in range(n):
                status[j] = q["status"]
                reason[j] = q.get("reason", "")
        st_obj = _assign_state_for_scope(labels, status, reason)
        st_obj["scope_total"] = int(n)
        states[scope] = st_obj
    return {
        "node_id": node_id, "pca_dir": pca_dir, "quantizer_dir": qdir,
        "pca_params": pca_params, "quantizer_params": q,
        "fit_indices_hash": fit_hash,
        "fit_signature": q["fit_signature"],
        "fit_status": q["status"], "fit_reason": q.get("reason", ""),
        "k_fit": q.get("k_fit", k), "pca_status": pca["status"],
        "states": states, "coords2d": coords2d,
        "all_indices": all_indices,
    }


def _extract_named_direction(rel):
    return {
        "F": rel["F_source_to_target"],
        "C": rel["C_source_to_target"],
        "expected_F": rel["expected_F_source_to_target"],
        "I": rel["I_bits"],
        "H_source": rel["H_source_bits"],
        "H_target": rel["H_target_bits"],
        "n_source_available": rel["n_source_available"],
        "n_target_available": rel["n_target_available"],
        "n_pair": rel["n_pair"],
        "status": rel["status"], "reason": rel.get("reason") or "",
        "common_mask": rel["common_mask"],
    }




def _generate_before_after_figure(rows, lookup, fold_ids, scope_names,
                                  dataset, out_dir, figure_index):
    from domainbed import information_structure_figures as FIG
    panels = []
    # 1) readout deltas and B_cross per fold/scope
    labels, values = [], []
    for fold_id in fold_ids:
        for sc in scope_names:
            rec = (lookup or {}).get((str(fold_id), sc), {})
            for key, short in (("delta_U_action", "dU_action"),
                               ("delta_U_subject", "dU_subject"),
                               ("B_cross_action", "B_cross")):
                v = rec.get(key)
                if v is not None:
                    labels.append(f"f{fold_id}:{sc}:{short}")
                    values.append(v)
    panels.append({"title": "Readout links: delta_U and B_cross",
                   "labels": labels, "values": values,
                   "ylabel": "delta_U / B_cross (higher better)",
                   "colors": [(31, 119, 180), (44, 160, 44),
                              (214, 39, 40)]})
    # 2) action cross-entropy / accuracy before vs after
    labels, values = [], []
    seen = set()
    for fold_id in fold_ids:
        for sc in scope_names:
            rec = (lookup or {}).get((str(fold_id), sc), {})
            for key, short in (("action_loss_before", "CE_before"),
                               ("action_loss_after", "CE_after"),
                               ("action_acc_before", "acc_before"),
                               ("action_acc_after", "acc_after")):
                v = rec.get(key)
                if v is not None and (fold_id, sc, key) not in seen:
                    seen.add((fold_id, sc, key))
                    labels.append(f"f{fold_id}:{sc}:{short}")
                    values.append(v)
    panels.append({"title": "Action cross-entropy / accuracy before vs after",
                   "labels": labels, "values": values,
                   "ylabel": "loss / accuracy",
                   "colors": [(255, 127, 14), (44, 160, 44)]})
    # 3) discrete relation C changes (component <-> task and attrs)
    labels, values = [], []
    for r in rows:
        if r.get("status") != "estimable":
            continue
        dc = r.get("delta_C")
        if dc is None:
            continue
        sc_t = r.get("source_concept", "")
        tg_t = r.get("target_concept", "")
        if sc_t in ("component",) or tg_t in ("component",):
            labels.append(f"f{r.get('fold')}:{r.get('scope')}:"
                          f"{sc_t}->{tg_t}:dC")
            values.append(dc)
        if len(labels) >= 14:
            break
    panels.append({"title": "Discrete relation change delta_C (component pairs)",
                   "labels": labels, "values": values,
                   "ylabel": "C(after) - C(before) (negative C retained)",
                   "colors": [(148, 103, 189)]})
    # 4) restoration / encoded recovery / combination increments
    labels, values = [], []
    for fold_id in fold_ids:
        for sc in scope_names:
            rec = (lookup or {}).get((str(fold_id), sc), {})
            for key, short in (
                    ("restoration_max_abs_error", "restore_err"),
                    ("recovery_before_gain", "recov_before"),
                    ("recovery_after_gain", "recov_after"),
                    ("combination_increment_change",
                     "combo_change")):
                v = rec.get(key)
                if v is not None:
                    labels.append(f"f{fold_id}:{sc}:{short}")
                    values.append(v)
    panels.append({"title": "Physical restoration / encoded recovery / combo",
                   "labels": labels, "values": values,
                   "ylabel": "artifact metric",
                   "colors": [(23, 190, 207)]})
    caption = (
        f"Dataset={dataset} paired before/after summary folds={list(fold_ids)} "
        f"scopes={list(scope_names)}. Readout panels link existing delta_U_Y/"
        f"delta_U_S, action cross-entropy & accuracy, and B_cross only when "
        f"supplied; otherwise marked readout_not_supplied (no clustering "
        f"purity/MI substitution). Relation panel shows comparable delta_C "
        f"for component-to-task/attribute pairs on the common before/after "
        f"evaluable support with separate PCA/cluster fits per branch; "
        f"identity/attribute relation changes are in "
        f"before_after_relations.csv. Restoration/recovery/combination "
        f"panels link existing artifacts and are blank when absent.")
    canvas = FIG.multi_bar_figure(
        panels, "Paired treatment before/after evidence summary", caption)
    base = os.path.join(out_dir, "figures", "before_after_summary")
    return FIG.save_figure(canvas, base, figure_index,
                           "before_after_summary",
                           "Paired treatment before/after summary "
                           "(readout, relation change, restoration/recovery)",
                           {"fold_ids": [int(x) for x in fold_ids],
                            "scopes": list(scope_names),
                            "readout_status": ("available" if any(
                                v.get("readout_status") == "available"
                                for v in (lookup or {}).values()) else
                                "readout_not_supplied")})


def analyze_before_after(stage2_dir, cache, split_spec, out_dir, dataset,
                         args, task_info, identity_info, attr_nodes,
                         session_arr, sample_keys, requested_folds,
                         supports_out, figure_index):
    """Paired Stage-2 before/after relation comparison or explicit
    not_supplied / skipped record.  Never invents treated data without
    existing paired artifacts."""
    if not stage2_dir:
        row = _ba_blank_row(
            dataset, "not_supplied",
            "no paired before/after processing artifacts supplied")
        return [row], {
            "status": "not_supplied",
            "reason": row["reason"],
            "stage2_dir": None,
            "readout_status": "readout_not_supplied",
            "linked_artifacts": None,
            "registry_entries": [],
            "figures": [],
        }
    s2dir = os.path.abspath(stage2_dir)
    man_path = os.path.join(s2dir, "manifest.json")
    if not os.path.exists(man_path):
        row = _ba_blank_row(
            dataset, "not_estimable",
            f"stage2 manifest.json missing in {s2dir}", component_id="",
            treatment_id="", treatment_status="")
        return [row], {
            "status": "not_estimable", "reason": row["reason"],
            "stage2_dir": s2dir, "readout_status": "readout_not_supplied",
            "linked_artifacts": {"dir": s2dir, "files": {}},
            "registry_entries": [], "figures": [],
        }
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)
    comp_id = str(man.get("component_id", ""))
    tid = str(man.get("treatment_id", ""))
    tstatus = str(man.get("status", "unknown"))
    if man.get("dataset") not in (None, dataset):
        raise ValueError(
            f"Stage-2 before/after artifact dataset={man.get('dataset')!r} "
            f"does not match analysis dataset={dataset!r}")
    if man.get("split_hash") is not None and \
            str(man.get("split_hash")) != str(split_spec["hash"]):
        raise ValueError(
            f"Stage-2 before/after artifact split_hash={man.get('split_hash')} "
            f"does not match analysis split_hash={split_spec['hash']}")
    ba_lookup, ba_notes = _linked_stage2_fields(s2dir)
    readout_available = any(
        v.get("readout_status") == "available" for v in ba_lookup.values())
    readout_status_global = "available" if readout_available else \
        "readout_not_supplied"
    registry_entries = []
    if comp_id:
        t_cur = tid or "treated"
        registry_entries.extend([
            base_registry_entry(
                f"treated.{comp_id}::{t_cur}", "treated_component",
                source_component=comp_id, treatment_id=t_cur,
                value_source=(f"Stage-2 treated component cache "
                              f"{os.path.join(s2dir, 'treated_cache')}"),
                unit=(cache.spec(comp_id).get("unit", "")
                      if comp_id in cache.component_ids else ""),
                validity_rule=("treated component X_tilde,V_tilde from "
                               "existing stage-2 treatment cache; treatment "
                               "status and applicability preserved"),
                native_unit_of_observation=(
                    cache.spec(comp_id).get("unit", "")
                    if comp_id in cache.component_ids else ""),
                q_node=False, primary=False, artifact_dir=s2dir),
            base_registry_entry(
                f"latent.{comp_id}::before", "latent_encoded",
                source_component=comp_id,
                treatment_id="before_stage2_crossfit_encoder",
                value_source=("source-train common-evaluable retrained "
                              "before encoder -> full PCA -> KMeans"),
                unit="cluster_label",
                validity_rule=("common before/after evaluable subset; "
                               "before encoder retrained per fold"),
                native_unit_of_observation="encoded_latent_cluster",
                q_node=True, primary=False,
                fit_unit="source_train_common_evaluable",
                artifact_dir=s2dir),
            base_registry_entry(
                f"latent.{comp_id}::{t_cur}", "latent_encoded",
                source_component=comp_id, treatment_id=t_cur,
                value_source=("source-train common-evaluable retrained "
                              "after encoder -> full PCA -> KMeans"),
                unit="cluster_label",
                validity_rule=("common before/after evaluable subset; "
                               "after encoder retrained per fold"),
                native_unit_of_observation="encoded_latent_cluster",
                q_node=True, primary=False,
                fit_unit="source_train_common_evaluable",
                artifact_dir=s2dir),
        ])
    ft_pre_summary = {
        str(k): {
            "skipped": bool(v.get("skipped")),
            "status": v.get("status"),
            "reason": v.get("reason"),
            "encoder_retrained_before": v.get("encoder_retrained_before"),
            "encoder_retrained_after": v.get("encoder_retrained_after"),
            "n_train_evaluable": v.get("n_train_evaluable"),
            "n_val_evaluable": v.get("n_val_evaluable"),
            "n_test_evaluable": v.get("n_test_evaluable"),
        } for k, v in (man.get("fold_tracking") or {}).items()}
    base_info = {
        "stage2_dir": s2dir, "component_id": comp_id,
        "treatment_id": tid, "treatment_status": tstatus,
        "manifest": man, "readout_status": readout_status_global,
        "linked_artifacts": ba_notes, "registry_entries": registry_entries,
        "figures": [],
        "stage2_reference_protocol": (
            (man.get("reference") or {}).get("reference_protocol") or
            (man.get("treatment") or {}).get("reference_protocol")),
        "stage2_treatment_reference": (
            (man.get("reference") or {}).get("treatment_reference")),
        "stage2_evaluability_rule": man.get("evaluability_rule"),
        "stage2_folds": man.get("folds"),
        "stage2_fold_tracking_summary": ft_pre_summary,
        "stage2_split_protocol": man.get("split_protocol"),
    }
    if bool(man.get("skipped")) or tstatus not in (
            "applied", "identity", "degenerate"):
        rows = [_ba_blank_row(
            dataset, tstatus if tstatus not in ("", None) else "not_estimable",
            man.get("skip_reason") or f"stage2 status={tstatus}; treated "
            "comparison skipped; no fabricated treated output",
            readout_status=readout_status_global,
            component_id=comp_id, treatment_id=tid,
            treatment_status=tstatus)]
        if ba_lookup:
            for row in rows:
                row.update({k: None for k in BEFORE_AFTER_FIELDS
                            if k not in row})
                row["status"] = rows[0]["status"]
                row["reason"] = rows[0]["reason"]
                row["readout_status"] = readout_status_global
        base_info["status"] = rows[0]["status"]
        base_info["reason"] = rows[0]["reason"]
        base_info["skipped"] = True
        return rows, base_info
    treated_dir = os.path.join(s2dir, "treated_cache")
    if not os.path.isdir(treated_dir):
        cand = ((man.get("source") or {}).get("treated_component_cache"))
        if cand and os.path.isdir(cand):
            treated_dir = cand
    if not os.path.isdir(treated_dir):
        row = _ba_blank_row(
            dataset, "not_estimable",
            "treated_cache not found in stage2 artifact dir",
            readout_status=readout_status_global,
            component_id=comp_id, treatment_id=tid,
            treatment_status=tstatus)
        base_info["status"] = row["status"]
        base_info["reason"] = row["reason"]
        return [row], base_info
    treated_cache = TC.ComponentCache(treated_dir)
    if treated_cache.dataset != dataset:
        raise ValueError(
            f"Treated cache dataset {treated_cache.dataset!r} != analysis "
            f"dataset {dataset!r}")
    if comp_id not in cache.component_ids or \
            comp_id not in treated_cache.component_ids:
        raise ValueError(
            f"Stage-2 component_id {comp_id!r} not present in source/treated "
            "component caches")
    enc_before_root = os.path.join(s2dir, "encoders_before")
    enc_after_root = os.path.join(s2dir, "encoders_after")
    latent_dim = int(args.get("latent_dim", 32))
    device = args.get("device", "cpu")
    scope_names = list(args.get("scopes") or [])
    if not scope_names:
        scope_names = ["source_val", "cross_test"]
    # shared attribute state fits are on common train; avoid overwriting main
    # quantizers by using a dedicated sub-root
    ba_quant_root = os.path.join(out_dir, "before_after_quantizers")
    os.makedirs(ba_quant_root, exist_ok=True)
    # before/after sample validity masks for common evaluable set
    before_any = S2.component_sample_validity_mask(cache, comp_id)
    after_any = S2.component_sample_validity_mask(treated_cache, comp_id)
    evaluability = TT.treatment_component_evaluability(
        np.asarray(before_any).reshape(-1, 1),
        np.asarray(after_any).reshape(-1, 1),
        treatment_status=man.get("treatment", {}).get("status", tstatus))
    common_all = np.asarray(evaluability["common_evaluable"], dtype=bool)
    rows = []
    fit_records = {}
    for fold_id in requested_folds:
        fold = splits.get_fold(split_spec, fold_id)
        fold_env_name = split_spec["env_names"][int(fold["test_env"])] \
            if split_spec.get("env_names") is not None and \
            0 <= int(fold["test_env"]) < len(split_spec["env_names"]) else None
        # validate per-fold before/after encoders (wrong fold/env/split rejected)
        # stage2 artifact may not have processed/skipped this fold
        if man.get("folds") is not None and fold_id not in [
                int(x) for x in man.get("folds", [])]:
            rows.append(_ba_blank_row(
                dataset, "not_estimable",
                "fold_not_present_in_stage2_artifacts",
                readout_status=readout_status_global,
                component_id=comp_id, treatment_id=tid,
                treatment_status=tstatus))
            fit_records[str(fold_id)] = {
                "skipped": True, "status": "not_estimable",
                "reason": "fold_not_present_in_stage2_artifacts"}
            continue
        ft_pre = (man.get("fold_tracking") or {}).get(str(fold_id)) or {}
        if ft_pre.get("skipped"):
            rows.append(_ba_blank_row(
                dataset, ft_pre.get("status") or "insufficient_data",
                ft_pre.get("reason") or "stage2_fold_skipped",
                readout_status=readout_status_global,
                component_id=comp_id, treatment_id=tid,
                treatment_status=tstatus))
            fit_records[str(fold_id)] = {
                "skipped": True,
                "status": ft_pre.get("status") or "insufficient_data",
                "reason": ft_pre.get("reason"),
                "n_train_evaluable": ft_pre.get("n_train_evaluable"),
                "n_val_evaluable": ft_pre.get("n_val_evaluable"),
                "n_test_evaluable": ft_pre.get("n_test_evaluable")}
            continue
        eb_dir, eb_meta = validate_fold_encoder(
            cache, enc_before_root, fold_id, fold, split_spec)
        ea_dir, ea_meta = validate_fold_encoder(
            treated_cache, enc_after_root, fold_id, fold, split_spec)
        idx_b_path = os.path.join(eb_dir, "indices.json")
        idx_a_path = os.path.join(ea_dir, "indices.json")
        train_common = val_common_enc = None
        if os.path.exists(idx_b_path) and os.path.exists(idx_a_path):
            with open(idx_b_path, encoding="utf-8") as f:
                ib = json.load(f)
            with open(idx_a_path, encoding="utf-8") as f:
                ia = json.load(f)
            if [int(x) for x in ib.get("train_indices", [])] != \
                    [int(x) for x in ia.get("train_indices", [])] or \
                    [int(x) for x in ib.get("val_indices", [])] != \
                    [int(x) for x in ia.get("val_indices", [])]:
                raise ValueError(
                    "Before/after encoders do not use identical common "
                    "train/val indices (indices.json mismatch)")
            train_common = np.asarray(ib.get("train_indices", []),
                                      dtype=np.int64)
            val_common_enc = np.asarray(ib.get("val_indices", []),
                                        dtype=np.int64)
        else:
            train_common = np.asarray(
                splits.get_fold(split_spec, fold_id)["train"],
                dtype=np.int64)
            train_common = train_common[common_all[train_common]]
            val_common_enc = np.asarray(
                fold["val"], dtype=np.int64)
            val_common_enc = val_common_enc[common_all[val_common_enc]]
        # validate no leakage / subset of source fold
        test_env = int(fold["test_env"])
        test_env_all = set(split_spec["envs"][test_env].get(
            "in_indices", [])) | set(split_spec["envs"][test_env].get(
            "out_indices", []))
        if (set(train_common.tolist()) | set(val_common_enc.tolist())) & \
                test_env_all:
            raise ValueError(
                f"Before/after common fit indices leak test env {test_env}")
        if not set(train_common.tolist()).issubset(
                set(int(x) for x in fold["train"])):
            raise ValueError(
                "Before/after common train indices are not a subset of the "
                "source fold train split")
        if val_common_enc.size and not set(val_common_enc.tolist()).issubset(
                set(int(x) for x in fold["val"])):
            raise ValueError(
                "Before/after common val indices are not a subset of the "
                "source fold val split")
        if not np.all(common_all[train_common]):
            raise ValueError(
                "Before/after encoder train indices include non-common-"
                "evaluable samples")
        # manifest fold tracking hashes check if present
        ft = (man.get("fold_tracking") or {}).get(str(fold_id)) or {}
        if ft.get("encoder_train_indices_hash") and \
                ft.get("encoder_train_indices_hash") not in (
                    hash_indices(train_common),
                    S2._hash_indices(train_common)):
            raise ValueError(
                "Before/after fold encoder train indices hash does not match "
                "stage2 manifest fold_tracking")
        scope_idx_common = {}
        for sc in scope_names:
            raw_scope = sorted(int(x) for x in (
                fold["val"] if sc == "source_val" else fold["test"]))
            arr = np.asarray(raw_scope, dtype=np.int64)
            scope_idx_common[sc] = arr[common_all[arr]] if len(arr) else \
                np.zeros(0, dtype=np.int64)
        all_idx = sorted(set(train_common.tolist()) |
                         set(int(x) for sc in scope_idx_common.values()
                             for x in sc.tolist()))
        all_idx = np.asarray(all_idx, dtype=np.int64)
        z_b, info_b = encode_fold_components(
            cache, [comp_id], all_idx, eb_dir, latent_dim, device)
        z_a, info_a = encode_fold_components(
            treated_cache, [comp_id], all_idx, ea_dir, latent_dim, device)
        n_folds = int(len(requested_folds))
        ba_fold_suffix = (f"fold{int(fold_id)}" if n_folds > 1 else "")
        pca_dir_b = os.path.join(out_dir, "pca",
                                 f"latent.{comp_id}::before")
        pca_dir_a = os.path.join(out_dir, "pca",
                                 f"latent.{comp_id}::{tid or 'treated'}")
        q_dir_b = os.path.join(out_dir, "quantizers",
                               f"latent.{comp_id}::before")
        q_dir_a = os.path.join(out_dir, "quantizers",
                               f"latent.{comp_id}::{tid or 'treated'}")
        if ba_fold_suffix:
            pca_dir_b = os.path.join(pca_dir_b, ba_fold_suffix)
            pca_dir_a = os.path.join(pca_dir_a, ba_fold_suffix)
            q_dir_b = os.path.join(q_dir_b, ba_fold_suffix)
            q_dir_a = os.path.join(q_dir_a, ba_fold_suffix)
        ba_quant_fold_root = (os.path.join(ba_quant_root, ba_fold_suffix)
                              if ba_fold_suffix else ba_quant_root)
        os.makedirs(ba_quant_fold_root, exist_ok=True)
        ba_before = _fit_ba_encoder_quantizer(
            z_b[comp_id], all_idx, train_common, scope_idx_common,
            f"latent.{comp_id}::before", comp_id, "before", pca_dir_b,
            q_dir_b, args, split_spec["hash"], dataset, fold_id, out_dir)
        ba_after = _fit_ba_encoder_quantizer(
            z_a[comp_id], all_idx, train_common, scope_idx_common,
            f"latent.{comp_id}::{tid or 'treated'}", comp_id, tid or "treated",
            pca_dir_a, q_dir_a, args, split_spec["hash"], dataset, fold_id,
            out_dir)
        if ba_before["fit_indices_hash"] != ba_after["fit_indices_hash"]:
            raise ValueError(
                "Before/after PCA fit indices are not identical on the "
                "shared common-evaluable source-train support")
        # shared task / identity / attributes on common evaluable scopes
        task_states_ba = {}
        for sc, idx in scope_idx_common.items():
            labels = np.asarray([task_info["labels"][int(i)] for i in
                                 idx.tolist()], dtype=object)
            status = np.full(len(idx), "valid", dtype=object)
            reason = np.full(len(idx), "", dtype=object)
            st = _assign_state_for_scope(labels, status, reason)
            st["scope_total"] = int(len(idx))
            st["declared_categories"] = list(
                task_info.get("declared_categories", []))
            task_states_ba[sc] = st
        shared_states = {}
        for node in attr_nodes:
            nid = node["node_id"]
            if node.get("attribute_kind") == "categorical_identity":
                res = fit_assign_categorical_node(
                    node, train_common, scope_idx_common, ba_quant_fold_root,
                    fold_id, n_folds, split_spec["hash"], dataset,
                    task_node=False)
            else:
                res = fit_assign_scalar_node(
                    node, identity_info["labels"], sample_keys,
                    train_common, scope_idx_common, ba_quant_fold_root,
                    fold_id, n_folds, split_spec["hash"], dataset, n_bins=5)
            shared_states[nid] = res["scope_states"]
        # separate per-branch PCA displays on the shared common-evaluable
        # scope (own axes; never overlaid and no cross-branch movement arrow)
        try:
            from domainbed import information_structure_figures as FIG
            for branch_name, ba_obj in (("before", ba_before),
                                        ("after", ba_after)):
                coords = ba_obj.get("coords2d")
                if coords is None:
                    continue
                for sc in scope_names:
                    idx_c = scope_idx_common.get(sc)
                    if idx_c is None or len(idx_c) == 0:
                        continue
                    spos_c = _positions_in_sorted(
                        np.asarray(ba_obj["all_indices"], dtype=np.int64),
                        np.asarray(idx_c, dtype=np.int64))
                    fin = np.isfinite(coords[spos_c, 0]) & np.isfinite(
                        coords[spos_c, 1])
                    elig = np.where(fin)[0]
                    chosen = _deterministic_subset(
                        len(elig),
                        int(args.get("max_display_points", 5000)),
                        int(args.get("seed", 0)))
                    sel = elig[chosen]
                    csel = coords[spos_c[sel]]
                    xsel = csel[:, 0]
                    ysel = csel[:, 1]
                    if len(sel) > 0:
                        padx = 0.08 * max(1e-9, float(
                            xsel.max() - xsel.min()))
                        pady = 0.08 * max(1e-9, float(
                            ysel.max() - ysel.min()))
                        xlim_b = (float(xsel.min() - padx),
                                  float(xsel.max() + padx))
                        ylim_b = (float(ysel.min() - pady),
                                  float(ysel.max() + pady))
                    else:
                        xlim_b = ylim_b = (-1.0, 1.0)
                    labels_task = [format_label(task_info["labels"][int(g)])
                                   for g in idx_c[sel].tolist()]
                    cats = list(task_info.get("declared_categories", []))
                    for v in labels_task:
                        if v not in cats:
                            cats.append(v)
                    caption_b = (
                        f"Dataset={dataset} fold={fold_id} scope={sc} "
                        f"branch={branch_name} treatment={tid or 'before'} "
                        f"composition: separate PCA fit on shared common "
                        f"before/after evaluable source-train support "
                        f"(d95={ba_obj['pca_params'].get('d95')}); axes of "
                        f"before and after branches are not aligned and no "
                        f"movement arrows or PC1 differences are drawn; "
                        f"n_common_scope={len(idx_c)} n_display={len(sel)} "
                        f"cap={args.get('max_display_points', 5000)} "
                        f"random_state={args.get('seed', 0)}; points colored "
                        f"by task.action")
                    canvas_b = FIG.scatter_panel_figure(
                        xsel, ysel, color_values=labels_task,
                        color_mode="categorical", categories=cats,
                        missing_mask=np.zeros(len(sel), dtype=bool),
                        title=f"Before/after separate branch PCA: {branch_name}"
                              f" ({sc}, fold {fold_id})",
                        caption=caption_b, xlabel="PC1", ylabel="PC2",
                        xlim=xlim_b, ylim=ylim_b)
                    base_b = os.path.join(
                        out_dir, "figures",
                        f"before_after_pca_{branch_name}_"
                        f"{ba_fold_suffix + '_' if ba_fold_suffix else ''}"
                        f"{sc}_action")
                    FIG.save_figure(
                        canvas_b, base_b, figure_index,
                        "before_after_branch_pca",
                        f"Separate {branch_name} branch PCA colored by "
                        f"task.action ({sc}, fold {fold_id}; axes not "
                        f"aligned across branches)",
                        {"fold": int(fold_id), "scope": sc,
                         "branch": branch_name,
                         "treatment_id": tid or "before",
                         "axes_not_aligned_across_branches": True,
                         "n_display": int(len(sel))})
        except Exception:
            pass
        # concept pairs
        attr_ids = [n["node_id"] for n in attr_nodes]
        pairs = [("component", "task"), ("task", "component")]
        for aid in attr_ids:
            pairs.append(("component", aid))
            pairs.append((aid, "component"))
        # also identity/attribute vs task for before/after change context
        for aid in attr_ids:
            pairs.append((aid, "task"))
            pairs.append(("task", aid))
        ba_scope_meta = {}
        for sc, idx in scope_idx_common.items():
            ba_scope_meta[sc] = idx
        for sc in scope_names:
            idx = scope_idx_common[sc]
            link = ba_lookup.get((str(fold_id), sc), {})
            for src_con, tgt_con in pairs:
                def _state_pair(who):
                    if who == "component":
                        return (ba_before if who == "component" else
                                ba_after)["states"][sc]
                    if who == "task":
                        return task_states_ba[sc]
                    return shared_states[who][sc]
                # before
                if src_con == "component":
                    st_src_b = ba_before["states"][sc]
                elif src_con == "task":
                    st_src_b = task_states_ba[sc]
                else:
                    st_src_b = shared_states[src_con][sc]
                if tgt_con == "component":
                    st_tgt_b = ba_before["states"][sc]
                elif tgt_con == "task":
                    st_tgt_b = task_states_ba[sc]
                else:
                    st_tgt_b = shared_states[tgt_con][sc]
                rel_b = bidirectional_relation(
                    st_src_b["labels"], st_tgt_b["labels"],
                    st_src_b["valid"], st_tgt_b["valid"])
                if src_con == "component":
                    st_src_a = ba_after["states"][sc]
                elif src_con == "task":
                    st_src_a = task_states_ba[sc]
                else:
                    st_src_a = shared_states[src_con][sc]
                if tgt_con == "component":
                    st_tgt_a = ba_after["states"][sc]
                elif tgt_con == "task":
                    st_tgt_a = task_states_ba[sc]
                else:
                    st_tgt_a = shared_states[tgt_con][sc]
                rel_a = bidirectional_relation(
                    st_src_a["labels"], st_tgt_a["labels"],
                    st_src_a["valid"], st_tgt_a["valid"])
                db = _extract_named_direction(rel_b)
                da = _extract_named_direction(rel_a)
                common_b_idx = idx[db["common_mask"]] if len(idx) else \
                    np.zeros(0, dtype=np.int64)
                common_a_idx = idx[da["common_mask"]] if len(idx) else \
                    np.zeros(0, dtype=np.int64)
                support_b = _hash_obj({
                    "dataset": dataset, "fold": int(fold_id), "scope": sc,
                    "sample_indices": [int(x) for x in common_b_idx.tolist()],
                    "mode": "before_after"})
                support_a = _hash_obj({
                    "dataset": dataset, "fold": int(fold_id), "scope": sc,
                    "sample_indices": [int(x) for x in common_a_idx.tolist()],
                    "mode": "before_after_after"})
                identical = bool(
                    np.array_equal(common_b_idx, common_a_idx))
                if identical:
                    support_a = support_b
                # canonical support record uses identical support if equal
                if identical:
                    if support_b not in supports_out:
                        supports_out[support_b] = {
                            "dataset": dataset, "fold": int(fold_id),
                            "scope": sc,
                            "sample_indices": [int(x) for x in
                                               common_b_idx.tolist()],
                            "n_pair": int(len(common_b_idx)),
                            "state_mode": False}
                else:
                    supports_out[support_b] = {
                        "dataset": dataset, "fold": int(fold_id),
                        "scope": sc,
                        "sample_indices": [int(x) for x in
                                           common_b_idx.tolist()],
                        "n_pair": int(len(common_b_idx)),
                        "state_mode": False}
                    supports_out[support_a] = {
                        "dataset": dataset, "fold": int(fold_id),
                        "scope": sc,
                        "sample_indices": [int(x) for x in
                                           common_a_idx.tolist()],
                        "n_pair": int(len(common_a_idx)),
                        "state_mode": False}
                def _node_id_for(con, side):
                    if con == "component":
                        return (f"latent.{comp_id}::before"
                                if side == "before" else
                                f"latent.{comp_id}::{tid or 'treated'}")
                    if con == "task":
                        return TASK_NODE_ID
                    return con
                row = _ba_blank_row(
                    dataset, "estimable", "",
                    readout_status=link.get("readout_status",
                                            "readout_not_supplied"),
                    component_id=comp_id, treatment_id=tid,
                    treatment_status=tstatus)
                row.update({
                    "fold": int(fold_id), "scope": sc,
                    "source_concept": src_con, "target_concept": tgt_con,
                    "before_source_node": _node_id_for(src_con, "before"),
                    "before_target_node": _node_id_for(tgt_con, "before"),
                    "after_source_node": _node_id_for(src_con, "after"),
                    "after_target_node": _node_id_for(tgt_con, "after"),
                    "F_before": db["F"], "C_before": db["C"],
                    "expected_F_before": db["expected_F"],
                    "I_before": db["I"],
                    "H_source_before": db["H_source"],
                    "H_target_before": db["H_target"],
                    "F_after": da["F"], "C_after": da["C"],
                    "expected_F_after": da["expected_F"],
                    "I_after": da["I"],
                    "H_source_after": da["H_source"],
                    "H_target_after": da["H_target"],
                    "delta_F": (da["F"] - db["F"]
                                if da["F"] is not None and
                                db["F"] is not None else None),
                    "delta_C": (da["C"] - db["C"]
                                if da["C"] is not None and
                                db["C"] is not None else None),
                    "n_source_available_before": db["n_source_available"],
                    "n_target_available_before": db["n_target_available"],
                    "n_source_available_after": da["n_source_available"],
                    "n_target_available_after": da["n_target_available"],
                    "n_pair_before": db["n_pair"], "n_pair_after": da["n_pair"],
                    "n_pair": db["n_pair"] if identical else None,
                    "common_support_id": support_b if identical else None,
                    "support_id_before": support_b,
                    "support_id_after": support_a,
                    "support_identical_before_after": identical,
                    "n_fit_common": int(len(train_common)),
                    "fit_signature_before": ba_before["fit_signature"],
                    "fit_signature_after": ba_after["fit_signature"],
                    "fit_indices_identical_fit_source_shared": True,
                    "pca_d95_before": ba_before["pca_params"].get("d95"),
                    "pca_d95_after": ba_after["pca_params"].get("d95"),
                    "k_before": ba_before["k_fit"],
                    "k_after": ba_after["k_fit"],
                    "quantizer_dir_before": os.path.relpath(
                        ba_before["quantizer_dir"], out_dir),
                    "quantizer_dir_after": os.path.relpath(
                        ba_after["quantizer_dir"], out_dir),
                    "pca_dir_before": os.path.relpath(
                        ba_before["pca_dir"], out_dir),
                    "pca_dir_after": os.path.relpath(
                        ba_after["pca_dir"], out_dir),
                    "split_hash": split_spec["hash"],
                    "scope_common_evaluable_total": int(len(idx)),
                    "readout_status": link.get(
                        "readout_status", "readout_not_supplied"),
                    "readout_artifact": link.get("readout_artifact"),
                    "delta_U_action": link.get("delta_U_action"),
                    "action_loss_before": link.get("action_loss_before"),
                    "action_loss_after": link.get("action_loss_after"),
                    "action_acc_before": link.get("action_acc_before"),
                    "action_acc_after": link.get("action_acc_after"),
                    "B_cross_action": link.get("B_cross_action"),
                    "delta_U_subject": link.get("delta_U_subject"),
                    "restoration_status": link.get("restoration_status"),
                    "restoration_max_abs_error": link.get(
                        "restoration_max_abs_error"),
                    "recovery_before_gain": link.get("recovery_before_gain"),
                    "recovery_after_gain": link.get("recovery_after_gain"),
                    "combination_increment_change": link.get(
                        "combination_increment_change"),
                })
                if db["status"] != "estimable" or da["status"] != "estimable":
                    row["status"] = "not_estimable"
                    reasons = []
                    if db["reason"]:
                        reasons.append(f"before:{db['reason']}")
                    if da["reason"]:
                        reasons.append(f"after:{da['reason']}")
                    if not reasons:
                        reasons = ["before_or_after_not_estimable"]
                    row["reason"] = "; ".join(reasons)
                elif not identical:
                    row["status"] = "not_comparable"
                    row["reason"] = ("common_support_differs_before_after_"
                                     "despite_common_evaluable_subset")
                rows.append(row)
        # No overlapping fit embeddings across folds; store fold info only
        fit_records[str(fold_id)] = {
            "train_common_hash": hash_indices(train_common),
            "n_train_common": int(len(train_common)),
            "before_fit_signature": ba_before["fit_signature"],
            "after_fit_signature": ba_after["fit_signature"],
            "before_pca_status": ba_before["pca_status"],
            "after_pca_status": ba_after["pca_status"],
            "before_pca_d95": ba_before["pca_params"].get("d95"),
            "after_pca_d95": ba_after["pca_params"].get("d95"),
            "before_k_fit": ba_before["k_fit"],
            "after_k_fit": ba_after["k_fit"],
            "before_quantizer_dir": ba_before["quantizer_dir"],
            "after_quantizer_dir": ba_after["quantizer_dir"],
            "before_pca_dir": ba_before["pca_dir"],
            "after_pca_dir": ba_after["pca_dir"],
            "encoder_before_dir": eb_dir,
            "encoder_after_dir": ea_dir,
            "encoder_before_meta": eb_meta,
            "encoder_after_meta": ea_meta,
        }
    if not rows:
        rows = [_ba_blank_row(
            dataset, "not_estimable",
            "no requested folds available in paired stage2 artifacts",
            readout_status=readout_status_global,
            component_id=comp_id, treatment_id=tid,
            treatment_status=tstatus)]
    try:
        ba_fig = _generate_before_after_figure(
            rows, ba_lookup, requested_folds, scope_names, dataset, out_dir,
            figure_index)
        base_info.setdefault("figures", []).append(ba_fig)
    except Exception:
        base_info.setdefault("figures", [])
    base_info["status"] = rows[0]["status"]
    base_info["reason"] = rows[0]["reason"]
    base_info["fit_records"] = fit_records
    base_info["rows"] = rows
    base_info["scope_names"] = scope_names
    base_info["common_evaluable_total"] = int(common_all.sum())
    base_info["common_evaluable_rule"] = evaluability.get("rule")
    base_info["evaluability_counts"] = evaluability.get(
        "counts_by_label")
    return rows, base_info


# ---------------------------------------------------------------------------
# Figures for one fold (overall PCA, cluster composition, relations, states)
# ---------------------------------------------------------------------------
def _safe_key(s):
    return str(s).replace(".", "_").replace(":", "_").replace("/", "_")


def _deterministic_subset(n_eligible, cap, seed):
    if n_eligible <= 0:
        return np.zeros(0, dtype=np.int64)
    if cap is None or cap <= 0 or n_eligible <= cap:
        return np.arange(n_eligible, dtype=np.int64)
    rng = np.random.RandomState(int(seed))
    chosen = rng.choice(n_eligible, size=int(cap), replace=False)
    return np.sort(chosen.astype(np.int64))


def _display_attr_specs(task_info, identity_info, attr_nodes, skipped_attributes):
    specs = []
    specs.append({
        "key": "action", "title": "task.action (original class labels)",
        "kind": "categorical_global", "source": "task",
        "required": True, "categories": list(task_info.get(
            "declared_categories", [])),
    })
    specs.append({
        "key": "subject", "title": "identity.subject (subject/domain)",
        "kind": "categorical_global_identity", "source": "identity",
        "required": True, "categories": [],
    })
    for node in attr_nodes:
        nid = node["node_id"]
        if nid == "attribute.subject":
            continue
        key = nid[len("attribute."):] if nid.startswith("attribute.") else nid
        is_cont = node.get("attribute_kind") in (
            "measured_scalar", "static_reference_scale",
            "dynamic_window_scalar", "dynamic_component_scalar")
        specs.append({
            "key": _safe_key(key), "node_id": nid,
            "title": nid, "kind": "attribute_cont" if is_cont else
            "attribute_cat", "node": node, "required": False,
            "categories": [],
        })
    return specs


def _selected_point_states(node_states_all, node_id, scope, local_positions,
                           point_scope=None, joint_spec=None):
    """Return labels, status, display for selected positions.  For joint
    display, local_positions/point_scope describe each point's origin."""
    if point_scope is None:
        st = node_states_all[node_id]["scope_states"][scope]
        pos = np.asarray(local_positions, dtype=np.int64)
        return (np.asarray(st["labels"], dtype=object)[pos],
                np.asarray(st["status"], dtype=object)[pos],
                np.asarray(st["display"], dtype=object)[pos])
    # joint: points carry (scope, local_pos) lists
    n = len(point_scope)
    labels = np.empty(n, dtype=object)
    status = np.empty(n, dtype=object)
    display = np.empty(n, dtype=object)
    for j in range(n):
        sc = point_scope[j]
        p = int(local_positions[j])
        st = node_states_all[node_id]["scope_states"][sc]
        labels[j] = st["labels"][p]
        status[j] = st["status"][p]
        display[j] = st["display"][p]
    return labels, status, display


def generate_fold_figures(fold_id, dataset, fold, n_folds, split_hash,
                          scope_idx_map, requested_scopes, task_info,
                          identity_info, attr_nodes, skipped_attributes,
                          node_states_all, node_info, qnode_order,
                          state_node_order, pair_rows, state_rows,
                          composition_rows, comp_results,
                          reference_component, sessions, sample_keys,
                          reference_data, out_dir, args, figure_index,
                          figures_skipped, nonstat_edges):
    from domainbed import information_structure_figures as FIG
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    display_dir = os.path.join(out_dir, "display_indices")
    os.makedirs(display_dir, exist_ok=True)
    max_points = int(args.get("max_display_points", 5000))
    seed = int(args.get("seed", 0))
    prefix = f"fold{int(fold_id)}_" if int(n_folds) > 1 else ""
    ref_res = comp_results.get(reference_component)
    attr_specs = _display_attr_specs(task_info, identity_info, attr_nodes,
                                     skipped_attributes)
    for sk in skipped_attributes or []:
        for sc in requested_scopes:
            figures_skipped.append({
                "fold": int(fold_id), "scope": sc,
                "kind": "overall_pca",
                "attribute": sk.get("name"),
                "reason": f"attribute_skipped:{sk.get('reason', '')}",
            })
    # ---------------- overall PCA panels (common Z_full coordinates) -------
    if ref_res is None:
        figures_skipped.append({
            "fold": int(fold_id), "kind": "overall_pca",
            "reason": "reference_component_result_missing"})
    else:
        pca = ref_res.get("pca_full") or {}
        pca_status = pca.get("status")
        coords2d = ref_res.get("coords2d")
        all_indices = np.asarray(ref_res.get("all_indices", []),
                                 dtype=np.int64)
        comp_status_all = ref_res.get("comp_status_all") or {}
        scope_positions = ref_res.get("scope_positions") or {}
        display_dim = int(pca.get("display_dim", 2) or 0)
        if pca_status not in ("valid", "one_dimensional") or coords2d is None:
            for sc in requested_scopes:
                figures_skipped.append({
                    "fold": int(fold_id), "scope": sc,
                    "kind": "overall_pca_action",
                    "reason": f"reference_pca_{pca_status}:"
                              f"{pca.get('reason', '')}"})
        else:
            for sc in requested_scopes:
                scope_idx = np.asarray(scope_idx_map.get(sc, []),
                                       dtype=np.int64)
                if len(scope_idx) == 0:
                    figures_skipped.append({
                        "fold": int(fold_id), "scope": sc,
                        "kind": "overall_pca_action",
                        "reason": "empty_scope_no_samples"})
                    continue
                spos_all = np.asarray(scope_positions[sc], dtype=np.int64)
                cstat = np.asarray(comp_status_all.get("status",
                                                       np.array([])),
                                   dtype=object)
                elig_local = np.where(
                    np.asarray(comp_status_all.get("valid_full",
                                                   np.zeros(len(all_indices),
                                                        dtype=bool)))[
                        spos_all] &
                    np.isfinite(coords2d[spos_all, 0]) &
                    (np.isfinite(coords2d[spos_all, 1]) if display_dim >= 2
                     else True))[0]
                chosen = _deterministic_subset(len(elig_local), max_points,
                                               seed)
                sel_local = elig_local[chosen]
                sel_global = scope_idx[sel_local]
                sel_coords = coords2d[spos_all[sel_local]]
                x = sel_coords[:, 0]
                y = sel_coords[:, 1] if display_dim >= 2 else np.zeros(
                    len(sel_coords))
                disp_payload = {
                    "fold": int(fold_id), "scope": sc, "joint": False,
                    "n_scope_total": int(len(scope_idx)),
                    "n_eligible_reference_valid": int(len(elig_local)),
                    "n_display": int(len(sel_local)),
                    "max_display_points": max_points,
                    "random_state": seed,
                    "display_dim": display_dim,
                    "sample_indices": [int(v) for v in sel_global.tolist()],
                    "sample_keys": [str(sample_keys[int(v)]) for v in
                                    sel_global.tolist()],
                    "eligibility_rule": (
                        "reference component fully valid input (V=1 all "
                        "elements) on scope; display-layer subsample only; "
                        "statistics/relations use full valid support"),
                }
                save_json(os.path.join(
                    display_dir,
                    f"{prefix}display_{sc}.json"), disp_payload)
                if len(sel_local) == 0:
                    figures_skipped.append({
                        "fold": int(fold_id), "scope": sc,
                        "kind": "overall_pca_action",
                        "reason": "no_eligible_reference_valid_samples"})
                    continue
                if display_dim >= 2:
                    xr = float(x.max() - x.min())
                    yr = float(y.max() - y.min())
                    padx = 0.08 * max(1e-9, xr)
                    pady = 0.08 * max(1e-9, yr)
                    xlim = (float(x.min() - padx), float(x.max() + padx))
                    ylim = (float(y.min() - pady), float(y.max() + pady))
                else:
                    xr = float(x.max() - x.min())
                    padx = 0.08 * max(1e-9, xr)
                    xlim = (float(x.min() - padx), float(x.max() + padx))
                    ylim = (-0.5, 0.5)
                caption_common = (
                    f"Dataset={dataset} fold={fold_id} scope={sc} "
                    f"PCA(ref={reference_component}, centered full SVD, no "
                    f"scaling/whitening) PC1={pca.get('pc1_ratio')} PC2="
                    f"{pca.get('pc2_ratio')} d95={pca.get('d95')} "
                    f"(var_threshold={pca.get('variance_threshold')}, "
                    f"n_train_fit={ref_res.get('n_train_valid')}); "
                    f"n_scope={len(scope_idx)} n_eligible={len(elig_local)} "
                    f"n_display={len(sel_local)} (cap={max_points}, "
                    f"random_state={seed}); same points and view used for "
                    f"action/identity/available attributes; unavailable "
                    f"attribute points are gray and counted; statistics and "
                    f"relations use full valid support, not subsample.")
                if display_dim < 2:
                    caption_common += (" Single effective PCA axis: displayed "
                                       "as 1D band; PC2 not fabricated.")
                for spec in attr_specs:
                    kind = spec["kind"]
                    if kind == "categorical_global":
                        vals = np.asarray([format_label(x) for x in
                                           task_info["labels"][sel_global]],
                                          dtype=object)
                        missing = np.zeros(len(sel_global), dtype=bool)
                        cats = list(spec.get("categories", []))
                        for v in vals:
                            if str(v) not in cats:
                                cats.append(str(v))
                        canvas = FIG.scatter_panel_figure(
                            x, y, color_values=vals.tolist(),
                            color_mode="categorical", categories=cats,
                            missing_mask=missing,
                            title=f"Overall PCA space: {sc} colored by "
                                  f"task.action (fold {fold_id})",
                            caption=caption_common + " | attribute=task.action",
                            xlabel="PC1", ylabel="PC2",
                            xlim=xlim, ylim=ylim,
                            display_1d=(display_dim < 2))
                        base = os.path.join(
                            fig_dir, f"{prefix}overall_pca_{sc}_action")
                        FIG.save_figure(
                            canvas, base, figure_index,
                            "overall_pca_action",
                            f"Overall PCA colored by task.action ({sc}, "
                            f"fold {fold_id}); same sample points as "
                            f"identity/attributes",
                            {"fold": int(fold_id), "scope": sc,
                             "attribute": "task.action",
                             "n_display": int(len(sel_local))})
                    elif kind == "categorical_global_identity":
                        raw = np.asarray(identity_info["labels"], dtype=object)
                        miss = np.asarray(~identity_info["valid"], dtype=bool)
                        vals = []
                        ms = []
                        for gi in sel_global.tolist():
                            if raw[gi] is None or miss[gi]:
                                vals.append("")
                                ms.append(True)
                            else:
                                vals.append(format_label(raw[gi]))
                                ms.append(False)
                        cats = sorted(set(v for v, m in zip(vals, ms)
                                          if not m))
                        canvas = FIG.scatter_panel_figure(
                            x, y, color_values=vals, color_mode="categorical",
                            categories=cats, missing_mask=np.asarray(ms),
                            title=f"Overall PCA space: {sc} colored by "
                                  f"identity.subject (fold {fold_id})",
                            caption=caption_common +
                            f" | attribute=identity.subject "
                            f"(gray missing={int(np.sum(ms))})",
                            xlabel="PC1", ylabel="PC2",
                            xlim=xlim, ylim=ylim,
                            display_1d=(display_dim < 2))
                        base = os.path.join(
                            fig_dir, f"{prefix}overall_pca_{sc}_subject")
                        FIG.save_figure(
                            canvas, base, figure_index,
                            "overall_pca_identity",
                            f"Overall PCA colored by identity.subject "
                            f"({sc}, fold {fold_id})",
                            {"fold": int(fold_id), "scope": sc,
                             "attribute": "identity.subject",
                             "n_display": int(len(sel_local))})
                    elif kind == "attribute_cont":
                        node = spec["node"]
                        nid = node["node_id"]
                        vals_all = np.asarray(node["values"],
                                              dtype=np.float64)
                        vals = vals_all[sel_global]
                        valid_all = np.asarray(node["valid"], dtype=bool)
                        valid = valid_all[sel_global] & np.isfinite(vals)
                        miss = ~valid
                        # continuous panel
                        canvas = FIG.scatter_panel_figure(
                            x, y, color_values=vals,
                            color_mode="continuous", missing_mask=miss,
                            title=f"Overall PCA space: {sc} colored by "
                                  f"{nid} (continuous, fold {fold_id})",
                            caption=caption_common +
                            f" | attribute={nid} continuous "
                            f"unit={node.get('unit', '')}; "
                            f"gray unavailable={int(miss.sum())}",
                            xlabel="PC1", ylabel="PC2",
                            xlim=xlim, ylim=ylim,
                            display_1d=(display_dim < 2))
                        base_c = os.path.join(
                            fig_dir,
                            f"{prefix}overall_pca_{sc}_{spec['key']}_"
                            "continuous")
                        FIG.save_figure(
                            canvas, base_c, figure_index,
                            "overall_pca_attribute_continuous",
                            f"Overall PCA colored by {nid} continuous "
                            f"({sc}, fold {fold_id})",
                            {"fold": int(fold_id), "scope": sc,
                             "attribute": nid, "variant": "continuous",
                             "n_display": int(len(sel_local)),
                             "n_missing_display": int(miss.sum())})
                        # discrete binned panel
                        lab_l, stat_l, disp_l = _selected_point_states(
                            node_states_all, nid, sc, sel_local)
                        miss_d = np.asarray([
                            lab_l[j] is None or str(stat_l[j]) not in
                            USABLE_STATUSES for j in range(len(lab_l))],
                            dtype=bool)
                        cats_d = []
                        qp = node_states_all[nid].get("quantizer_params", {})
                        if qp.get("mode") == "quantile_bins":
                            cats_d = [str(i) for i in
                                      range(int(qp.get("actual_bin_count", 0)))]
                        else:
                            cats_d = [format_label(c) for c in
                                      qp.get("categories", [])]
                        for j in range(len(disp_l)):
                            if not miss_d[j]:
                                sd = format_label(lab_l[j])
                                if sd not in cats_d:
                                    cats_d.append(sd)
                        disp_vals = [format_label(lab_l[j]) if not miss_d[j]
                                     else "" for j in range(len(lab_l))]
                        canvas = FIG.scatter_panel_figure(
                            x, y, color_values=disp_vals,
                            color_mode="categorical", categories=cats_d,
                            missing_mask=miss_d,
                            title=f"Overall PCA space: {sc} colored by "
                                  f"{nid} (discrete bins, fold {fold_id})",
                            caption=caption_common +
                            f" | attribute={nid} discrete "
                            f"mode={qp.get('mode')} actual_bins="
                            f"{qp.get('actual_bin_count')} "
                            f"estimated_bins={qp.get('k_fit')}; "
                            f"gray unavailable={int(miss_d.sum())}",
                            xlabel="PC1", ylabel="PC2",
                            xlim=xlim, ylim=ylim,
                            display_1d=(display_dim < 2))
                        base_d = os.path.join(
                            fig_dir,
                            f"{prefix}overall_pca_{sc}_{spec['key']}_"
                            "discrete")
                        FIG.save_figure(
                            canvas, base_d, figure_index,
                            "overall_pca_attribute_discrete",
                            f"Overall PCA colored by {nid} discrete bins "
                            f"({sc}, fold {fold_id})",
                            {"fold": int(fold_id), "scope": sc,
                             "attribute": nid, "variant": "discrete",
                             "n_display": int(len(sel_local)),
                             "n_missing_display": int(miss_d.sum())})
                    elif kind == "attribute_cat":
                        node = spec["node"]
                        nid = node["node_id"]
                        lab_l, stat_l, disp_l = _selected_point_states(
                            node_states_all, nid, sc, sel_local)
                        miss_c = np.asarray([
                            lab_l[j] is None or str(stat_l[j]) not in
                            USABLE_STATUSES for j in range(len(lab_l))],
                            dtype=bool)
                        vals_d = [format_label(lab_l[j]) if not miss_c[j]
                                  else "" for j in range(len(lab_l))]
                        cats_c = sorted(set(v for v, m in zip(vals_d, miss_c)
                                            if not m))
                        canvas = FIG.scatter_panel_figure(
                            x, y, color_values=vals_d,
                            color_mode="categorical", categories=cats_c,
                            missing_mask=miss_c,
                            title=f"Overall PCA space: {sc} colored by "
                                  f"{nid} (fold {fold_id})",
                            caption=caption_common +
                            f" | attribute={nid} gray unavailable="
                            f"{int(miss_c.sum())}",
                            xlabel="PC1", ylabel="PC2",
                            xlim=xlim, ylim=ylim,
                            display_1d=(display_dim < 2))
                        base = os.path.join(
                            fig_dir,
                            f"{prefix}overall_pca_{sc}_{spec['key']}")
                        FIG.save_figure(
                            canvas, base, figure_index,
                            "overall_pca_attribute_categorical",
                            f"Overall PCA colored by {nid} ({sc}, "
                            f"fold {fold_id})",
                            {"fold": int(fold_id), "scope": sc,
                             "attribute": nid,
                             "n_display": int(len(sel_local))})
            # ---------------- joint display (display only) -----------------
            if "source_val" in requested_scopes and \
                    "cross_test" in requested_scopes:
                scopes_j = ["source_val", "cross_test"]
                idx_j = {sc: np.asarray(scope_idx_map.get(sc, []),
                                        dtype=np.int64) for sc in scopes_j}
                if all(len(idx_j[sc]) > 0 for sc in scopes_j):
                    sp_j = {sc: np.asarray(scope_positions[sc],
                                           dtype=np.int64)
                            for sc in scopes_j}
                    elig_entries = []
                    for gi_sc, sc in enumerate(scopes_j):
                        spos = sp_j[sc]
                        emask = (
                            np.asarray(comp_status_all.get(
                                "valid_full",
                                np.zeros(len(all_indices), dtype=bool)))[
                                spos] &
                            np.isfinite(coords2d[spos, 0]) &
                            (np.isfinite(coords2d[spos, 1])
                             if display_dim >= 2 else True))
                        loc = np.where(emask)[0]
                        for lp in loc.tolist():
                            elig_entries.append((gi_sc, int(lp)))
                    chosen_j = _deterministic_subset(
                        len(elig_entries), max_points, seed)
                    sel_entries = [elig_entries[int(c)]
                                   for c in chosen_j.tolist()]
                    sel_loc_list = []
                    sel_scope_list = []
                    sel_global_list = []
                    sel_coords = []
                    for gi_sc, lp in sel_entries:
                        sc = scopes_j[gi_sc]
                        sel_scope_list.append(sc)
                        sel_loc_list.append(lp)
                        gi = int(idx_j[sc][lp])
                        sel_global_list.append(gi)
                        sel_coords.append(coords2d[sp_j[sc][lp]])
                    marker_groups = np.asarray(
                        [0 if s == "source_val" else 1
                         for s in sel_scope_list], dtype=np.int64)
                    if sel_coords:
                        arr_c = np.asarray(sel_coords, dtype=np.float64)
                        xj = arr_c[:, 0]
                        yj = arr_c[:, 1] if display_dim >= 2 else np.zeros(
                            len(arr_c))
                    else:
                        xj = np.zeros(0)
                        yj = np.zeros(0)
                    save_json(os.path.join(
                        display_dir, f"{prefix}display_joint_display.json"), {
                        "fold": int(fold_id), "scope": "joint_display",
                        "joint": True, "scopes": scopes_j,
                        "n_display": int(len(sel_global_list)),
                        "n_eligible_reference_valid": int(
                            len(elig_entries)),
                        "max_display_points": max_points,
                        "random_state": seed,
                        "display_dim": display_dim,
                        "sample_indices": sel_global_list,
                        "sample_keys": [str(sample_keys[int(v)]) for v in
                                        sel_global_list],
                        "point_scope": sel_scope_list,
                        "point_local_position": sel_loc_list,
                        "eligibility_rule": (
                            "reference component fully valid per scope; "
                            "joint_display is display-only and never mixed "
                            "into formal relation estimates or training"),
                    })
                    if len(sel_global_list) > 0:
                        xr = float(xj.max() - xj.min())
                        yr = float(yj.max() - yj.min()) if display_dim >= 2 \
                            else 1.0
                        padx = 0.08 * max(1e-9, xr)
                        pady = 0.08 * max(1e-9, yr)
                        xlim_j = (float(xj.min() - padx),
                                  float(xj.max() + padx))
                        ylim_j = ((float(yj.min() - pady),
                                   float(yj.max() + pady))
                                  if display_dim >= 2 else (-0.5, 0.5))
                        caption_j = (
                            f"Dataset={dataset} fold={fold_id} scope="
                            f"joint_display (source_val+cross_test, display "
                            f"only; not formal relation support) ref="
                            f"{reference_component} PC1={pca.get('pc1_ratio')}"
                            f" PC2={pca.get('pc2_ratio')} d95="
                            f"{pca.get('d95')}; n_display="
                            f"{len(sel_global_list)} cap={max_points} "
                            f"random_state={seed}; circle=source_val, "
                            f"triangle=cross_test; same points/view across "
                            f"attributes; unavailable attribute points gray.")
                        sel_global_arr = np.asarray(sel_global_list,
                                                    dtype=np.int64)
                        sel_loc_arr = np.asarray(sel_loc_list, dtype=np.int64)
                        for spec in attr_specs:
                            kind = spec["kind"]
                            if kind == "categorical_global":
                                vals = [format_label(x) for x in
                                        task_info["labels"][sel_global_arr]]
                                cats = list(spec.get("categories", []))
                                for v in vals:
                                    if str(v) not in cats:
                                        cats.append(str(v))
                                canvas = FIG.scatter_panel_figure(
                                    xj, yj, color_values=vals,
                                    color_mode="categorical",
                                    categories=cats,
                                    missing_mask=np.zeros(len(vals), bool),
                                    marker_groups=marker_groups,
                                    marker_labels=["source_val",
                                                   "cross_test"],
                                    title="Overall PCA joint_display "
                                          "(display only): colored by "
                                          "task.action",
                                    caption=caption_j +
                                    " | attribute=task.action",
                                    xlabel="PC1", ylabel="PC2",
                                    xlim=xlim_j, ylim=ylim_j,
                                    display_1d=(display_dim < 2))
                                base = os.path.join(
                                    fig_dir,
                                    f"{prefix}overall_pca_joint_display_"
                                    "action")
                                FIG.save_figure(
                                    canvas, base, figure_index,
                                    "overall_pca_joint_display_action",
                                    "Joint display PCA colored by task.action "
                                    "(display only, source_val circles / "
                                    "cross_test triangles)",
                                    {"fold": int(fold_id),
                                     "scope": "joint_display",
                                     "attribute": "task.action",
                                     "display_only": True,
                                     "n_display": len(sel_global_list)})
                            elif kind == "categorical_global_identity":
                                raw = np.asarray(identity_info["labels"],
                                                 dtype=object)
                                miss_id = np.asarray(identity_info["valid"],
                                                     dtype=bool)
                                vals, ms = [], []
                                for gi in sel_global_arr.tolist():
                                    if raw[gi] is None or not miss_id[gi]:
                                        vals.append(format_label(raw[gi])
                                                    if raw[gi] is not None
                                                    and miss_id[gi] else "")
                                        ms.append(not (raw[gi] is not None and
                                                       miss_id[gi]))
                                    else:
                                        vals.append(format_label(raw[gi]))
                                        ms.append(False)
                                cats = sorted(set(v for v, m in
                                                  zip(vals, ms) if not m))
                                canvas = FIG.scatter_panel_figure(
                                    xj, yj, color_values=vals,
                                    color_mode="categorical",
                                    categories=cats,
                                    missing_mask=np.asarray(ms),
                                    marker_groups=marker_groups,
                                    marker_labels=["source_val",
                                                   "cross_test"],
                                    title="Overall PCA joint_display "
                                          "(display only): colored by "
                                          "identity.subject",
                                    caption=caption_j +
                                    f" | attribute=identity.subject "
                                    f"gray={int(np.sum(ms))}",
                                    xlabel="PC1", ylabel="PC2",
                                    xlim=xlim_j, ylim=ylim_j,
                                    display_1d=(display_dim < 2))
                                base = os.path.join(
                                    fig_dir,
                                    f"{prefix}overall_pca_joint_display_"
                                    "subject")
                                FIG.save_figure(
                                    canvas, base, figure_index,
                                    "overall_pca_joint_display_identity",
                                    "Joint display PCA colored by "
                                    "identity.subject (display only)",
                                    {"fold": int(fold_id),
                                     "scope": "joint_display",
                                     "attribute": "identity.subject",
                                     "display_only": True,
                                     "n_display": len(sel_global_list)})
                            elif kind == "attribute_cont":
                                node = spec["node"]
                                nid = node["node_id"]
                                vals_all = np.asarray(node["values"],
                                                      dtype=np.float64)
                                vals = vals_all[sel_global_arr]
                                valid_all = np.asarray(node["valid"],
                                                       dtype=bool)
                                miss_a = ~(valid_all[sel_global_arr] &
                                           np.isfinite(vals))
                                canvas = FIG.scatter_panel_figure(
                                    xj, yj, color_values=vals,
                                    color_mode="continuous",
                                    missing_mask=miss_a,
                                    marker_groups=marker_groups,
                                    marker_labels=["source_val",
                                                   "cross_test"],
                                    title=f"Overall PCA joint_display "
                                          f"(display only): {nid} "
                                          f"continuous",
                                    caption=caption_j +
                                    f" | attribute={nid} continuous "
                                    f"gray={int(miss_a.sum())}",
                                    xlabel="PC1", ylabel="PC2",
                                    xlim=xlim_j, ylim=ylim_j,
                                    display_1d=(display_dim < 2))
                                base = os.path.join(
                                    fig_dir,
                                    f"{prefix}overall_pca_joint_display_"
                                    f"{spec['key']}_continuous")
                                FIG.save_figure(
                                    canvas, base, figure_index,
                                    "overall_pca_joint_display_attribute_"
                                    "continuous",
                                    f"Joint display PCA {nid} continuous",
                                    {"fold": int(fold_id),
                                     "scope": "joint_display",
                                     "attribute": nid,
                                     "variant": "continuous",
                                     "display_only": True,
                                     "n_display": len(sel_global_list)})
                                lab_l, stat_l, _ = _selected_point_states(
                                    node_states_all, nid, None, sel_loc_arr,
                                    point_scope=sel_scope_list)
                                miss_d = np.asarray([
                                    lab_l[j] is None or str(stat_l[j]) not in
                                    USABLE_STATUSES
                                    for j in range(len(lab_l))], dtype=bool)
                                disp_vals = [format_label(lab_l[j])
                                             if not miss_d[j] else ""
                                             for j in range(len(lab_l))]
                                cats_d = sorted(set(v for v, m in
                                                    zip(disp_vals, miss_d)
                                                    if not m))
                                canvas = FIG.scatter_panel_figure(
                                    xj, yj, color_values=disp_vals,
                                    color_mode="categorical",
                                    categories=cats_d,
                                    missing_mask=miss_d,
                                    marker_groups=marker_groups,
                                    marker_labels=["source_val",
                                                   "cross_test"],
                                    title=f"Overall PCA joint_display "
                                          f"(display only): {nid} discrete",
                                    caption=caption_j +
                                    f" | attribute={nid} discrete "
                                    f"gray={int(miss_d.sum())}",
                                    xlabel="PC1", ylabel="PC2",
                                    xlim=xlim_j, ylim=ylim_j,
                                    display_1d=(display_dim < 2))
                                base = os.path.join(
                                    fig_dir,
                                    f"{prefix}overall_pca_joint_display_"
                                    f"{spec['key']}_discrete")
                                FIG.save_figure(
                                    canvas, base, figure_index,
                                    "overall_pca_joint_display_attribute_"
                                    "discrete",
                                    f"Joint display PCA {nid} discrete",
                                    {"fold": int(fold_id),
                                     "scope": "joint_display",
                                     "attribute": nid,
                                     "variant": "discrete",
                                     "display_only": True,
                                     "n_display": len(sel_global_list)})
                            elif kind == "attribute_cat":
                                node = spec["node"]
                                nid = node["node_id"]
                                lab_l, stat_l, _ = _selected_point_states(
                                    node_states_all, nid, None, sel_loc_arr,
                                    point_scope=sel_scope_list)
                                miss_c = np.asarray([
                                    lab_l[j] is None or str(stat_l[j]) not in
                                    USABLE_STATUSES
                                    for j in range(len(lab_l))], dtype=bool)
                                vals_d = [format_label(lab_l[j])
                                          if not miss_c[j] else ""
                                          for j in range(len(lab_l))]
                                cats_c = sorted(set(v for v, m in
                                                    zip(vals_d, miss_c)
                                                    if not m))
                                canvas = FIG.scatter_panel_figure(
                                    xj, yj, color_values=vals_d,
                                    color_mode="categorical",
                                    categories=cats_c,
                                    missing_mask=miss_c,
                                    marker_groups=marker_groups,
                                    marker_labels=["source_val",
                                                   "cross_test"],
                                    title=f"Overall PCA joint_display "
                                          f"(display only): {nid}",
                                    caption=caption_j +
                                    f" | attribute={nid} "
                                    f"gray={int(miss_c.sum())}",
                                    xlabel="PC1", ylabel="PC2",
                                    xlim=xlim_j, ylim=ylim_j,
                                    display_1d=(display_dim < 2))
                                base = os.path.join(
                                    fig_dir,
                                    f"{prefix}overall_pca_joint_display_"
                                    f"{spec['key']}")
                                FIG.save_figure(
                                    canvas, base, figure_index,
                                    "overall_pca_joint_display_attribute_"
                                    "categorical",
                                    f"Joint display PCA {nid}",
                                    {"fold": int(fold_id),
                                     "scope": "joint_display",
                                     "attribute": nid,
                                     "display_only": True,
                                     "n_display": len(sel_global_list)})
    # ---------------- cluster x action composition figures ---------------
    for sc in requested_scopes:
        rows_sc = [r for r in composition_rows if r["scope"] == sc]
        if not rows_sc:
            figures_skipped.append({
                "fold": int(fold_id), "scope": sc,
                "kind": "cluster_composition",
                "reason": "no_fitted_cluster_composition_rows"})
            continue
        nodes_sc = []
        for r in rows_sc:
            if r["node"] not in nodes_sc:
                nodes_sc.append(r["node"])
        for nid in nodes_sc:
            info = node_info.get(nid, {})
            if not info.get("is_primary", True):
                continue
            sub = [r for r in rows_sc if r["node"] == nid]
            clusters = sorted(set(int(r["cluster"]) for r in sub))
            actions = []
            for r in sub:
                if r["action_class"] not in actions:
                    actions.append(r["action_class"])
            cmat = []
            rmat = []
            kmat = []
            for c in clusters:
                crow, rrow, krow = [], [], []
                for a in actions:
                    rr = next(r for r in sub if int(r["cluster"]) == c and
                              r["action_class"] == a)
                    crow.append(float(rr["cluster_count"]))
                    rp = rr.get("row_proportion_P_action_given_cluster")
                    rrow.append(None if rp is None else float(rp))
                    kp = rr.get("col_proportion_P_cluster_given_action")
                    krow.append(None if kp is None else float(kp))
                cmat.append(crow)
                rmat.append(rrow)
                kmat.append(krow)
            row_labels = [f"c{c}" for c in clusters]
            meta0 = sub[0]
            cap_common = (
                f"Dataset={dataset} fold={fold_id} scope={sc} node={nid} "
                f"source_component={meta0['source_component']} "
                f"k_requested={meta0['k_requested']} k_fit={meta0['k_fit']} "
                f"occupied_clusters={meta0['occupied_cluster_count']} "
                f"occupied_actions={meta0['occupied_action_class_count']}"
                f"/{meta0['declared_action_class_count']} "
                f"missing_declared_actions="
                f"{meta0['missing_declared_action_classes'] or 'none'} "
                f"n_pair={meta0['total_pair']}; raw counts, row "
                f"proportion=P(action|cluster), col proportion="
                f"P(cluster|action) reported separately (cluster IDs are "
                f"unordered).")
            comp_key = _safe_key(meta0["source_component"])
            for tag, mat, title_txt, diverging in (
                    ("counts", cmat, "cluster x action raw counts", False),
                    ("row_proportion", rmat,
                     "cluster x action row proportion P(action|cluster)",
                     False),
                    ("col_proportion", kmat,
                     "cluster x action col proportion P(cluster|action)",
                     False)):
                canvas = FIG.heatmap_figure(
                    mat, row_labels, actions,
                    f"{title_txt}: {meta0['source_component']} "
                    f"(fold {fold_id}, {sc})",
                    caption=cap_common, diverging=diverging,
                    value_range=None, annotate=True,
                    fmt="{:.3f}" if tag != "counts" else "{:.0f}",
                    row_title="cluster", col_title="action class")
                base = os.path.join(
                    fig_dir,
                    f"{prefix}cluster_action_{tag}_{sc}_{comp_key}")
                FIG.save_figure(
                    canvas, base, figure_index,
                    f"cluster_action_{tag}",
                    f"{title_txt} ({sc}, fold {fold_id}, "
                    f"{meta0['source_component']})",
                    {"fold": int(fold_id), "scope": sc, "node": nid,
                     "source_component": meta0["source_component"],
                     "variant": tag})
    # ---------------- relation heatmaps / plane / graph --------------------
    primary_ids = [nid for nid in qnode_order
                   if node_info.get(nid, {}).get("is_primary", False)]
    # task first, then rest in registry/qnode order
    if TASK_NODE_ID in primary_ids:
        primary_ids = [TASK_NODE_ID] + [x for x in primary_ids
                                        if x != TASK_NODE_ID]
    for sc in requested_scopes:
        rows_sc = [r for r in pair_rows if r["scope"] == sc and
                   r["source_node"] in primary_ids and
                   r["target_node"] in primary_ids]
        if not rows_sc:
            figures_skipped.append({
                "fold": int(fold_id), "scope": sc,
                "kind": "relation_heatmap",
                "reason": "no_relation_rows_in_scope"})
            continue
        row_by = {(r["source_node"], r["target_node"]): r for r in rows_sc}
        Fmat, Cmat = [], []
        n_not_est = 0
        for si in primary_ids:
            frow, crow = [], []
            for tj in primary_ids:
                rr = row_by.get((si, tj))
                if rr is None or rr.get("status") != "estimable":
                    frow.append(None)
                    crow.append(None)
                    if rr is None or rr.get("status") != "estimable":
                        n_not_est += 1
                else:
                    frow.append(rr.get("F"))
                    crow.append(rr.get("C"))
            Fmat.append(frow)
            Cmat.append(crow)
        cap_rel = (
            f"Dataset={dataset} fold={fold_id} scope={sc}; rows=sources, "
            f"cols=targets; task.action fixed first; not estimable cells are "
            f"gray (count={n_not_est}), estimated true zero remains numeric "
            f"zero (not gray); C uses diverging color centered at 0 and "
            f"negative C values are kept; F=E[I]/H(target), E[F]=E_perm[I]/"
            f"H(target); support per cell from re-counted common support "
            f"(see pair_relations.csv, supports/).")
        for tag, mat, title_txt, diverging in (
                ("F", Fmat, "Bidirectional information proportion F",
                 False),
                ("C", Cmat, "Opportunity-corrected bidirectional C",
                 True)):
            canvas = FIG.heatmap_figure(
                mat, primary_ids, primary_ids,
                f"{title_txt} (fold {fold_id}, {sc})",
                caption=cap_rel, diverging=diverging,
                value_range=(0.0, 1.0) if tag == "F" else None,
                annotate=True, fmt="{:.3f}", row_title="source",
                col_title="target")
            base = os.path.join(
                fig_dir, f"{prefix}relation_heatmap_{tag}_{sc}")
            FIG.save_figure(canvas, base, figure_index,
                            f"relation_heatmap_{tag}",
                            f"{title_txt} heatmap ({sc}, fold {fold_id})",
                            {"fold": int(fold_id), "scope": sc,
                             "variant": tag,
                             "n_nodes": len(primary_ids),
                             "n_not_estimable_cells": n_not_est})
        # relation plane
        pts = []
        n_pairs_total = 0
        n_not_est_pairs = 0
        for a in range(len(primary_ids)):
            for b in range(a + 1, len(primary_ids)):
                n_pairs_total += 1
                ni, nj = primary_ids[a], primary_ids[b]
                rij = row_by.get((ni, nj))
                rji = row_by.get((nj, ni))
                if rij is None or rji is None or \
                        rij.get("status") != "estimable" or \
                        rji.get("status") != "estimable":
                    n_not_est_pairs += 1
                    continue
                pts.append({
                    "name": f"{ni}<->{nj}",
                    "x": rij.get("C"), "y": rji.get("C"),
                    "n_pair": rij.get("n_pair"),
                    "involves_task": (ni == TASK_NODE_ID or
                                      nj == TASK_NODE_ID),
                })
        cap_plane = (
            f"Dataset={dataset} fold={fold_id} scope={sc}; x=C(i->j), "
            f"y=C(j->i); unordered node pairs={n_pairs_total}, plotted="
            f"{len(pts)}, not_estimable_pairs={n_not_est_pairs}; pairs "
            f"involving task.action={sum(1 for p in pts if p['involves_task'])}; "
            f"no equivalence region imposed; support n shown per point.")
        canvas = FIG.relation_plane_figure(
            pts, f"Bidirectional relation plane (fold {fold_id}, {sc})",
            caption=cap_plane)
        base = os.path.join(fig_dir, f"{prefix}relation_plane_{sc}")
        FIG.save_figure(canvas, base, figure_index, "relation_plane",
                        f"Bidirectional relation plane ({sc}, fold {fold_id})",
                        {"fold": int(fold_id), "scope": sc,
                         "n_pairs": len(pts),
                         "n_not_estimable_pairs": n_not_est_pairs})
        # minimal relation graph: all valid primary nodes + task anchor
        valid_nodes = []
        for nid in primary_ids:
            st = node_states_all[nid]["scope_states"][sc]
            if nid == TASK_NODE_ID or int(np.sum(st["valid"])) > 0:
                valid_nodes.append(nid)
            else:
                figures_skipped.append({
                    "fold": int(fold_id), "scope": sc,
                    "kind": "minimal_relation_graph_node",
                    "node": nid,
                    "reason": f"node_has_no_usable_samples:"
                              f"{node_states_all[nid].get('fit_status')}"})
        if TASK_NODE_ID not in valid_nodes:
            valid_nodes = [TASK_NODE_ID] + valid_nodes
        graph_nodes = []
        for nid in valid_nodes:
            nk = node_info.get(nid, {}).get("node_kind")
            grp = "task" if nid == TASK_NODE_ID else (
                "attribute" if nk == "attribute" else "latent")
            graph_nodes.append({"id": nid, "label": nid, "group": grp})
        # statistical top-k positive C per target
        stat_edges = []
        by_target = {}
        for ni in valid_nodes:
            for nj in valid_nodes:
                if ni == nj:
                    continue
                rr = row_by.get((ni, nj))
                if rr is None or rr.get("status") != "estimable":
                    continue
                cval = rr.get("C")
                if cval is None or not np.isfinite(cval) or cval <= 0:
                    continue
                by_target.setdefault(nj, []).append((float(cval), ni, rr))
        max_et = int(args.get("max_edges_per_target", 3))
        for tgt, lst in by_target.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            for rank, (cval, src, rr) in enumerate(lst):
                if rank >= max_et:
                    break
                stat_edges.append({
                    "source": src, "target": tgt,
                    "kind": "statistical", "weight": cval,
                    "label": f"C={cval:.3f}",
                    "F": rr.get("F"), "C": cval,
                    "edge_source": "statistical_relation",
                    "cropped_for_drawing": False,
                    "formula": None, "status": rr.get("status"),
                })
        # formula/recovery edges mapped to displayed latent nodes
        nonstat_graph_edges = []
        def _map_comp_to_latent(node_name):
            if node_name in valid_nodes:
                return node_name
            if node_name.startswith("raw."):
                cand = "latent." + node_name[len("raw."):]
                return cand if cand in valid_nodes else None
            if node_name.startswith("latent."):
                return node_name if node_name in valid_nodes else None
            if node_name.startswith("treated."):
                return None
            cand = "latent." + node_name
            return cand if cand in valid_nodes else None
        for e in (nonstat_edges or []):
            es = str(e.get("edge_source", ""))
            if es.startswith("statistical") or es.startswith("treated"):
                continue
            kind = ("formula" if es.startswith("formula") else
                    ("recovery" if "recovery" in es else es))
            s_raw = str(e.get("source_node", ""))
            t_raw = str(e.get("target_node", ""))
            s_candidates = []
            if es.startswith("encoded_recovery") or "recovery" in es:
                src_comp = str(e.get("recovery_source_components") or
                               e.get("recovery_source") or "")
                for part in [p for p in src_comp.split("+") if p]:
                    mp = _map_comp_to_latent("latent." + part) or \
                        _map_comp_to_latent(part)
                    if mp:
                        s_candidates.append(mp)
                if not s_candidates:
                    mp = _map_comp_to_latent(s_raw)
                    if mp:
                        s_candidates.append(mp)
            else:
                mp = _map_comp_to_latent(s_raw)
                if mp:
                    s_candidates.append(mp)
            tgt_map = _map_comp_to_latent(t_raw)
            if tgt_map is None and e.get("recovery_target_component"):
                tgt_map = _map_comp_to_latent(
                    "raw." + str(e["recovery_target_component"]))
            if tgt_map is None:
                continue
            for s_map in s_candidates:
                if s_map == tgt_map:
                    continue
                nonstat_graph_edges.append({
                    "source": s_map, "target": tgt_map, "kind": kind,
                    "weight": e.get("score") or 0.0,
                    "label": e.get("formula") or kind,
                    "F": None, "C": None,
                    "edge_source": es,
                    "cropped_for_drawing": False,
                    "formula": e.get("formula"),
                    "status": e.get("status"),
                    "source_artifact": e.get("source_artifact"),
                    "recovery_source_components":
                        e.get("recovery_source_components"),
                    "recovery_role": e.get("recovery_role"),
                })
        all_graph_edges = nonstat_graph_edges + stat_edges
        cap_graph = (
            f"Dataset={dataset} fold={fold_id} scope={sc}; minimal relation "
            f"graph retains all valid primary nodes ({len(valid_nodes)}) and "
            f"task.action anchor (even if no threshold task edge exists). "
            f"Statistical edges: top {max_et} positive C sources per target "
            f"(cropped for drawing only; full pair_relations.csv keeps all "
            f"values including negative C); formula/recovery/treatment "
            f"edges come from registered definitions/existing artifacts and "
            f"are distinguished by color/dash. Shown edges="
            f"{len(all_graph_edges)}; skipped/unavailable nodes recorded in "
            f"manifest.")
        canvas, drawn = FIG.graph_figure(
            graph_nodes, all_graph_edges,
            f"Minimal relation graph (fold {fold_id}, {sc})",
            caption=cap_graph)
        base = os.path.join(fig_dir,
                            f"{prefix}minimal_relation_graph_{sc}")
        FIG.save_figure(canvas, base, figure_index,
                        "minimal_relation_graph",
                        f"Minimal relation graph with task anchor and "
                        f"cropped source edges ({sc}, fold {fold_id})",
                        {"fold": int(fold_id), "scope": sc,
                         "n_nodes": len(graph_nodes),
                         "n_edges_shown": len(drawn),
                         "task_node_retained": True,
                         "max_edges_per_target": max_et,
                         "cropped_for_drawing_only": True})
        shown_rows = []
        for e in drawn:
            shown_rows.append({
                "dataset": dataset, "fold": int(fold_id), "scope": sc,
                "edge_source": e.get("edge_source"),
                "source_node": e.get("source"), "target_node": e.get("target"),
                "score": e.get("weight"), "F": e.get("F"), "C": e.get("C"),
                "formula": e.get("formula"), "status": e.get("status"),
                "cropped_for_drawing": bool(e.get("cropped_for_drawing", False)),
                "note": ("drawing crop: at most max_edges_per_target positive "
                         "C statistical sources per target; full CSV retained"),
            })
        write_csv(os.path.join(
            fig_dir,
            f"{prefix}minimal_relation_graph_edges_shown_{sc}.csv"),
            shown_rows, fieldnames=[
                "dataset", "fold", "scope", "edge_source", "source_node",
                "target_node", "score", "F", "C", "formula", "status",
                "cropped_for_drawing", "note"])
    # ---------------- state relation figure (separate from real values) ---
    for sc in requested_scopes:
        rows_st = [r for r in state_rows if r["scope"] == sc]
        if not rows_st or not state_node_order:
            figures_skipped.append({
                "fold": int(fold_id), "scope": sc,
                "kind": "state_relation_figure",
                "reason": "no_state_relation_rows"})
            continue
        row_by_st = {(r["source_node"], r["target_node"]): r
                     for r in rows_st}
        Cmat = []
        n_not_est = 0
        for si in state_node_order:
            crow = []
            for tj in state_node_order:
                rr = row_by_st.get((si, tj))
                if rr is None or rr.get("status") != "estimable":
                    crow.append(None)
                    n_not_est += 1
                else:
                    crow.append(rr.get("C"))
            Cmat.append(crow)
        cap_st = (
            f"Dataset={dataset} fold={fold_id} scope={sc}; record-state "
            f"relations are computed separately from real-valued relations "
            f"and preserve statuses such as valid/partial_valid/"
            f"missing_reference/event_undefined/non_overlap_unverifiable/"
            f"missing_observation/not_applicable; states defined for all "
            f"samples with sample identity; not estimable cells gray="
            f"{n_not_est}.")
        canvas = FIG.heatmap_figure(
            Cmat, state_node_order, state_node_order,
            f"Record-state opportunity-corrected C (fold {fold_id}, {sc})",
            caption=cap_st, diverging=True, annotate=True,
            fmt="{:.3f}", row_title="source state node",
            col_title="target state node")
        base = os.path.join(fig_dir,
                            f"{prefix}state_relation_heatmap_C_{sc}")
        FIG.save_figure(canvas, base, figure_index,
                        "state_relation_heatmap",
                        f"Record-state relation heatmap C ({sc}, "
                        f"fold {fold_id}) - separate from real-valued",
                        {"fold": int(fold_id), "scope": sc,
                         "n_state_nodes": len(state_node_order),
                         "separate_from_real_values": True})
        # state graph with positive C edges top 3 per target
        edges_st = []
        by_t = {}
        for si in state_node_order:
            for tj in state_node_order:
                if si == tj:
                    continue
                rr = row_by_st.get((si, tj))
                if rr is None or rr.get("status") != "estimable":
                    continue
                cv = rr.get("C")
                if cv is None or not np.isfinite(cv) or cv <= 0:
                    continue
                by_t.setdefault(tj, []).append((float(cv), si))
        for tgt, lst in by_t.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            for rank, (cv, src) in enumerate(lst[:max_et]):
                edges_st.append({
                    "source": src, "target": tgt, "kind": "state",
                    "weight": cv, "label": f"C={cv:.3f}", "F": None,
                    "C": cv, "edge_source": "state_relation"})
        nodes_st = [{"id": nid, "label": nid, "group": "node"}
                    for nid in state_node_order]
        canvas, _ = FIG.graph_figure(
            nodes_st, edges_st,
            f"Record-state relation graph (fold {fold_id}, {sc})",
            caption=cap_st + f" Top positive C sources per target cropped "
                             f"to {max_et} for drawing; state_relations.csv "
                             f"retains all values.")
        base = os.path.join(fig_dir,
                            f"{prefix}state_relation_graph_{sc}")
        FIG.save_figure(canvas, base, figure_index,
                        "state_relation_graph",
                        f"Record-state relation graph ({sc}, fold {fold_id})"
                        f" - separate from real-valued relations",
                        {"fold": int(fold_id), "scope": sc,
                         "separate_from_real_values": True})
    return figure_index


# ---------------------------------------------------------------------------
# Main analysis entry point
# ---------------------------------------------------------------------------
PAIR_FIELDS = [
    "dataset", "fold", "scope", "source_node", "target_node",
    "k_source", "k_target", "n_source_available", "n_target_available",
    "n_pair", "n_recordings", "n_subjects", "n_reference_units",
    "occupied_source_classes", "occupied_target_classes",
    "occupied_source_labels", "occupied_target_labels",
    "H_source_bits", "H_target_bits", "I_bits", "expected_I_bits",
    "F", "expected_F", "C", "status", "reason", "split_hash",
    "support_id", "n_scope_total", "coverage_source", "coverage_target",
    "coverage_pair",
]

COVERAGE_FIELDS = [
    "dataset", "fold", "scope", "row_kind", "source_node", "target_node",
    "n_total", "n_source_available", "n_target_available", "n_pair",
    "n_recordings", "n_subjects", "n_reference_units",
    "n_partial_valid", "n_support_unverifiable",
    "coverage", "coverage_source", "coverage_target", "coverage_pair",
    "status", "reason", "split_hash",
]

NODE_STATUS_FIELDS = [
    "dataset", "fold", "scope", "node_id", "node_kind", "status", "reason",
    "fit_status", "fit_reason", "fit_unit", "k_requested", "k_fit",
    "occupied_classes", "n_scope_total", "n_total", "n_usable", "n_unusable",
    "valid_fraction", "sample_status_counts", "support_unverifiable",
    "fit_signature", "quantizer_dir", "n_train_total", "n_train_valid",
    "split_hash",
]

DISCRETE_LABEL_FIELDS = [
    "dataset", "fold", "scope", "node_id", "node_kind", "sample_index",
    "sample_key", "Q", "status", "reason", "k", "k_fit", "split_hash",
]

SAMPLE_INDEX_FIELDS = [
    "dataset", "fold", "scope", "sample_index", "sample_key", "subject",
    "session", "reference_id", "reference_binding_status", "split_hash",
]

COMPOSITION_FIELDS = [
    "dataset", "fold", "scope", "node", "source_component", "cluster",
    "action_class", "cluster_count", "cluster_total", "action_total",
    "total_pair", "row_proportion_P_action_given_cluster",
    "col_proportion_P_cluster_given_action", "k_requested", "k_fit",
    "occupied_cluster_count", "occupied_action_class_count",
    "declared_action_class_count", "missing_declared_action_classes",
    "split_hash",
]

RELATION_EDGE_FIELDS = [
    "dataset", "fold", "scope", "source_node", "target_node", "edge_source",
    "direction", "score_type", "score", "F", "expected_F", "C", "I_bits",
    "status", "reason", "formula", "source_artifact", "recovery_source",
    "recovery_target", "recovery_role", "restore_formula", "max_abs_error",
    "n_valid", "recovery_loss", "recovery_gain",
    "recovery_source_components", "recovery_target_component",
    "recovery_source_role", "probe_family", "support_id", "split_hash",
]

TASK_ANCHOR_EXTRA_FIELDS = [
    "task_anchor_direction", "task_classes_observed", "task_classes_total",
    "task_classes_missing", "task_H_bits", "node_H_bits",
    "node_occupied_classes", "action_class_coverage",
    "readout_status", "readout_artifact", "readout_probe_family",
    "readout_action_loss", "readout_action_acc",
    "readout_action_baseline_loss", "readout_delta_U_action",
    "readout_U_Y", "readout_B_cross", "readout_delta_U_subject",
]


def _raw_scope_state(comp_status, positions):
    idx = np.asarray(positions, dtype=np.int64)
    n = len(idx)
    status = np.asarray(comp_status["status"], dtype=object)[idx]
    reason = np.asarray(comp_status["reason"], dtype=object)[idx]
    valid_full = np.asarray(comp_status["valid_full"], dtype=bool)[idx]
    labels = np.full(n, None, dtype=object)
    display = np.full(n, "", dtype=object)
    return {
        "labels": labels, "status": status, "reason": reason,
        "display": display, "valid": valid_full, "scope_total": int(n),
    }


def _state_node_scope_state(base_state):
    status_arr = np.asarray(base_state["status"], dtype=object)
    n = len(status_arr)
    labels = np.empty(n, dtype=object)
    for i in range(n):
        s = status_arr[i]
        labels[i] = "missing_observation" if s is None or str(s) == "" \
            else str(s)
    display = np.asarray([str(x) for x in labels.tolist()], dtype=object)
    return {
        "labels": labels,
        "status": np.full(n, "valid", dtype=object),
        "reason": np.full(n, "", dtype=object),
        "display": display,
        "valid": np.ones(n, dtype=bool),
        "scope_total": int(n),
    }


def _enrich_task_anchor_rows(pair_rows, scope_states, scope_idx_cur,
                             task_declared, readout, fold_id, scope):
    out_rows = []
    lookup = readout or {}
    for r in pair_rows:
        if r["source_node"] != TASK_NODE_ID and \
                r["target_node"] != TASK_NODE_ID:
            continue
        row = dict(r)
        row["readout_status"] = lookup.get("readout_status",
                                           "readout_not_supplied")
        for k in ("readout_artifact", "readout_probe_family",
                  "readout_action_loss", "readout_action_acc",
                  "readout_action_baseline_loss", "readout_delta_U_action",
                  "readout_U_Y", "readout_B_cross",
                  "readout_delta_U_subject"):
            row[k] = lookup.get(k)
        if row["source_node"] == TASK_NODE_ID and \
                row["target_node"] == TASK_NODE_ID:
            row["task_anchor_direction"] = "task_to_task_self"
        elif row["target_node"] == TASK_NODE_ID:
            row["task_anchor_direction"] = "node_to_task"
        else:
            row["task_anchor_direction"] = "task_to_node"
        if row["source_node"] == TASK_NODE_ID:
            other = row["target_node"]
            task_dir = True
        else:
            other = row["source_node"]
            task_dir = False
        task_st = scope_states[TASK_NODE_ID]
        oth_st = scope_states.get(other, task_st)
        # aligned scope labels
        common = np.asarray(task_st["valid"], dtype=bool) & np.asarray(
            oth_st["valid"], dtype=bool)
        task_labels = task_st["labels"]
        t_obs = []
        for j in range(len(common)):
            if common[j] and task_labels[j] is not None:
                t_obs.append(format_label(task_labels[j]))
        t_obs_set = sorted(set(t_obs))
        declared = list(task_declared or [])
        missing = [c for c in declared if c not in set(t_obs_set)]
        row["task_classes_observed"] = int(len(t_obs_set))
        row["task_classes_total"] = int(len(declared)) if declared else None
        row["task_classes_missing"] = "|".join(missing)
        # entropy on common support trivially equals H(task)-like marginal;
        # recompute exact task entropy on pair support from labels
        common_keys = [label_key(task_labels[j]) for j in range(len(common))
                       if common[j] and task_labels[j] is not None]
        h_task = (entropy_bits_from_counts(np.asarray(
            [common_keys.count(k) for k in set(common_keys)],
            dtype=np.float64)) if common_keys else None)
        row["task_H_bits"] = h_task
        row["node_H_bits"] = (row["H_target_bits"] if task_dir
                              else row["H_source_bits"])
        row["node_occupied_classes"] = (
            row["occupied_target_classes"] if task_dir
            else row["occupied_source_classes"])
        row["action_class_coverage"] = (
            float(len(t_obs_set)) / float(len(declared)) if declared
            else None)
        out_rows.append(row)
    return out_rows


def analyze_information_structure(
        components_dir, encoder_dir=None, split_file=None, folds=("0",),
        components=None, reference_component="field.full",
        task_target="action", attributes=None,
        scopes=("source_val", "cross_test"), cluster_k=5,
        sensitivity_k=(3, 10), pca_variance=0.95, n_init=50, max_iter=300,
        tol=1e-4, seed=0, out_dir=None, latent_dim=32, device="cpu",
        max_display_points=5000, reference_file=None,
        reference_mapping_file=None, existing_analysis_dir=None,
        stage2_dir=None, max_edges_per_target=3,
        pca_label_regions=True, pca_region_base_labels=None,
        pca_region_overlays=None, **extra_args):
    """Run the complete information-structure analysis for one output dir.

    All folds write independent PCA/KMeans/quantizer parameters and labels;
    no cluster labels or latent coordinates are concatenated across folds.
    Scalar relations are additionally summarized across folds.
    """
    if out_dir is None:
        raise ValueError("out_dir is required")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cache = TC.ComponentCache(components_dir)
    dataset = cache.dataset
    n_samples = int(len(cache.meta.get("y", [])))
    if split_file:
        split_spec = splits.load_split_spec(split_file)
        split_path = os.path.abspath(split_file)
    else:
        env_candidates = cache.manifest.get("source_cache", {}).get(
            "environments")
        env_names = splits.infer_env_names(dataset, cache.meta,
                                           env_candidates)
        split_spec = splits.build_shared_split_spec(
            dataset, cache.meta, env_names=env_names,
            holdout_fraction=cache.manifest.get("config", {}).get(
                "holdout_fraction", 0.2), trial_seed=seed)
        split_path = os.path.join(out_dir, "split_spec.json")
        splits.save_split_spec(split_path, split_spec)
    if split_spec.get("dataset") not in (None, dataset):
        raise ValueError(
            f"Split dataset {split_spec.get('dataset')!r} does not match "
            f"component cache dataset {dataset!r}")
    if split_spec.get("n_samples") not in (None, n_samples) and \
            int(split_spec.get("n_samples")) != n_samples:
        raise ValueError(
            f"Split n_samples={split_spec.get('n_samples')} does not match "
            f"component cache n_samples={n_samples}")
    splits.validate_no_group_leakage(split_spec, cache.meta)
    split_copy = os.path.join(out_dir, "split_spec.json")
    if os.path.abspath(split_copy) != os.path.abspath(split_path):
        splits.save_split_spec(split_copy, split_spec)
    folds_in = (["all"] if (isinstance(folds, str) and folds == "all") or
                (isinstance(folds, (list, tuple)) and list(folds) == ["all"])
                else list(folds))
    if folds_in == ["all"]:
        fold_ids = [int(f["fold"]) for f in split_spec["folds"]]
    else:
        fold_ids = [int(x) for x in folds_in]
    for fid in fold_ids:
        splits.get_fold(split_spec, fid)
    if attributes is None:
        attributes = ["subject", "weight_kg", "static_scale_s",
                      "window_mean_total_load"]
    attributes = [str(a) for a in attributes]
    if "subject" not in attributes:
        attributes = ["subject"] + attributes
    # de-duplicate preserving order
    seen_attr = set()
    attributes_dedup = []
    for a in attributes:
        if a not in seen_attr:
            seen_attr.add(a)
            attributes_dedup.append(a)
    attributes = attributes_dedup
    scopes = [str(s) for s in scopes]
    for sc in scopes:
        if sc not in ("source_val", "cross_test"):
            raise ValueError(
                f"Unsupported scope {sc!r}; supported scopes are source_val "
                "and cross_test (joint_display is generated automatically as "
                "display-only when both are present)")
    if not scopes:
        scopes = ["source_val"]
    # components & required reference component / encoders
    if components is None:
        components = list(cache.manifest.get(
            "selected_components", cache.component_ids))
    components = [str(c) for c in components]
    if not components:
        raise KeyError("No components requested/selected")
    for cid in components:
        if cid not in cache.component_ids:
            raise KeyError(
                f"Component {cid!r} not in component cache "
                f"({cache.component_ids})")
    encode_ids = []
    for cid in list(components) + [str(reference_component)]:
        if cid not in encode_ids:
            encode_ids.append(cid)
    if reference_component not in cache.component_ids:
        raise KeyError(
            f"Reference component {reference_component!r} not in component "
            f"cache; cannot construct overall PCA coordinate basis")
    encoder_root = os.path.abspath(
        encoder_dir if encoder_dir else os.path.join(components_dir,
                                                     "pretrained_encoders"))
    args = {
        "components_dir": os.path.abspath(components_dir),
        "encoder_dir": encoder_root,
        "split_file": split_path,
        "folds": fold_ids,
        "components": list(components),
        "encode_ids": encode_ids,
        "reference_component": str(reference_component),
        "task_target": str(task_target),
        "attributes": list(attributes),
        "scopes": list(scopes),
        "cluster_k": int(cluster_k),
        "sensitivity_k": [int(x) for x in (sensitivity_k or [])],
        "pca_variance": float(pca_variance),
        "n_init": int(n_init),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "seed": int(seed),
        "out_dir": out_dir,
        "latent_dim": int(latent_dim),
        "device": device,
        "max_display_points": int(max_display_points),
        "reference_file": reference_file,
        "reference_mapping_file": reference_mapping_file,
        "existing_analysis_dir": existing_analysis_dir,
        "stage2_dir": stage2_dir,
        "max_edges_per_target": int(max_edges_per_target),
        "pca_label_regions": bool(pca_label_regions),
        "pca_region_base_labels": (
            None if pca_region_base_labels is None else
            [str(x) for x in pca_region_base_labels]),
        "pca_region_overlays": (
            None if pca_region_overlays is None else
            [str(x) for x in pca_region_overlays]),
    }
    task_info = resolve_task_labels(cache, task_target)
    identity_info = resolve_identity_labels(cache)
    sessions = resolve_session_array(cache)
    sample_keys = resolve_sample_keys(cache, sessions)
    reference_data = load_static_reference_scale(
        cache, reference_file=reference_file,
        reference_mapping_file=reference_mapping_file)
    ref_ids = reference_data.get("reference_id_by_sample") \
        if reference_data.get("available") else None
    # resolve attributes (static missing skips only that attribute)
    attr_nodes = []
    skipped_attributes = []
    seen_node_ids = set()
    for name in attributes:
        res_list = resolve_named_attribute(cache, name, reference_data)
        for r in res_list:
            if r.get("skipped"):
                skipped_attributes.append({
                    "name": name, "node_id": r.get("node_id"),
                    "reason": r.get("reason", "")})
                continue
            nid = r["node_id"]
            if nid == TASK_NODE_ID:
                raise ValueError(
                    "Attribute node_id collision with reserved task.action")
            if nid in seen_node_ids:
                skipped_attributes.append({
                    "name": name, "node_id": nid,
                    "reason": "duplicate_attribute_node_id_ignored"})
                continue
            seen_node_ids.add(nid)
            attr_nodes.append(r)
    if not any(n["node_id"] == "attribute.subject" for n in attr_nodes):
        res_s = resolve_named_attribute(cache, "subject", reference_data)
        for r in res_s:
            if not r.get("skipped") and r["node_id"] not in seen_node_ids:
                seen_node_ids.add(r["node_id"])
                attr_nodes.insert(0, r)
    # ---------------- node registry (static semantic entries) ------------
    registry_entries = []
    registry_by_id = {}

    def _add_reg_entry(ent):
        nid = ent["node_id"]
        if nid in registry_by_id:
            return registry_by_id[nid]
        for req in ("node_id", "node_kind", "source_component",
                    "treatment_id", "value_source", "unit", "validity_rule",
                    "native_unit_of_observation"):
            if req not in ent:
                raise ValueError(f"registry entry {nid} missing {req}")
        registry_entries.append(ent)
        registry_by_id[nid] = ent
        return ent

    _add_reg_entry(base_registry_entry(
        TASK_NODE_ID, "task", "", "",
        "meta.npz['y'] mapped through manifest source_cache.classes "
        "(original dataset class labels)",
        "class_label",
        "required fixed task anchor; missing/non-integer/negative/"
        "out-of-range labels fail explicitly; original classes preserved; "
        "numeric action IDs never quantile-binned",
        "action_class",
        q_node=True, primary=True, is_task_anchor=True,
        fit_unit="original_dataset_classes_not_fitted_not_quantile_binned",
        declared_categories=list(task_info["declared_categories"]),
        k_declared=int(task_info["n_declared_categories"])))
    for cid in encode_ids:
        spec = cache.spec(cid)
        unit = spec.get("unit", "")
        _add_reg_entry(base_registry_entry(
            f"raw.{cid}", "raw_component", cid, "",
            f"component cache components/{cid}/X.npy,V.npy",
            unit,
            "V_k elementwise validity; fully valid sample input used for "
            "formal encoded relation; partial validity recorded "
            "support_unverifiable (selection/missing not inferred from "
            "zeros); valid zero / degenerate zero not missing; explicit "
            "component reason preserved",
            unit,
            q_node=False, primary=False,
            physical_group=spec.get("physical_group"),
            output_config=spec.get("output_config"),
            kind=spec.get("kind"), shape=spec.get("shape"),
            validity_text=spec.get("validity"),
            operator_chain=spec.get("operator_chain"),
            fit_unit="raw_source_data_not_quantized"))
    sens_unique = []
    for ks in args["sensitivity_k"]:
        if int(ks) != int(args["cluster_k"]) and int(ks) not in sens_unique:
            sens_unique.append(int(ks))
    for cid in encode_ids:
        _add_reg_entry(base_registry_entry(
            f"latent.{cid}", "latent_encoded", cid, "",
            f"frozen self-reconstruction encoder E_{cid} raw output Z_k -> "
            f"source-train centered full-SVD PCA -> d95 -> KMeans"
            f"(k={args['cluster_k']})",
            "cluster_label",
            "source-train component full-valid support for PCA/KMeans fit; "
            "evaluation via saved mean/projection/centers; cluster IDs "
            "unordered; scores invariant to bijective cluster renaming",
            "encoded_latent_cluster",
            q_node=True, primary=True,
            fit_unit="source_train_windows",
            is_reference_component=(cid == reference_component),
            k_requested=int(args["cluster_k"]),
            pca_variance_threshold=float(args["pca_variance"]),
            kmeans_init="k-means++", kmeans_n_init=int(args["n_init"]),
            kmeans_max_iter=int(args["max_iter"]),
            kmeans_tol=float(args["tol"]),
            kmeans_random_state=int(args["seed"]),
            kmeans_algorithm="lloyd"))
        for ks in sens_unique:
            _add_reg_entry(base_registry_entry(
                f"latent.{cid}::k{ks}", "latent_encoded", cid, "",
                f"frozen self-reconstruction encoder E_{cid} raw output Z_k "
                f"-> same source-train PCA d95 -> sensitivity KMeans(k={ks})",
                "cluster_label",
                "sensitivity cluster resolution; fitted on same source-train "
                "support and d95 projection, fully saved; never selected as "
                "main by attribute association",
                "encoded_latent_cluster",
                q_node=True, primary=False, sensitivity=True,
                fit_unit="source_train_windows",
                k_requested=int(ks),
                pca_variance_threshold=float(args["pca_variance"]),
                kmeans_init="k-means++", kmeans_n_init=int(args["n_init"]),
                kmeans_max_iter=int(args["max_iter"]),
                kmeans_tol=float(args["tol"]),
                kmeans_random_state=int(args["seed"]),
                kmeans_algorithm="lloyd"))
    for node in attr_nodes:
        nid = node["node_id"]
        _add_reg_entry(base_registry_entry(
            nid, "attribute", node.get("source_component", ""),
            node.get("treatment_id", ""), node.get("value_source", ""),
            node.get("unit", ""), node.get("validity_rule", ""),
            node.get("native_unit_of_observation", ""),
            q_node=True, primary=True,
            attribute_kind=node.get("attribute_kind"),
            fit_unit=node.get("fit_unit"),
            fit_unit_type=node.get("fit_unit_type"),
            definition=node.get("definition"),
            axis_definition=node.get("axis_definition"),
            requested_name=node.get("requested_name"),
            source_meta_key=node.get("source_meta_key")))
    primary_node_ids = [TASK_NODE_ID] + \
        [f"latent.{cid}" for cid in encode_ids] + \
        [n["node_id"] for n in attr_nodes]
    state_node_order = [f"state.{nid}" for nid in primary_node_ids]
    for nid in primary_node_ids:
        base_ent = registry_by_id.get(nid, {})
        _add_reg_entry(base_registry_entry(
            f"state.{nid}", "state", base_ent.get("source_component", ""),
            base_ent.get("treatment_id", ""),
            f"record validity/status state of {nid}",
            "record_state_label",
            "defined for all samples with sample identity; preserves raw "
            "states valid/partial_valid/missing_reference/event_undefined/"
            "non_overlap_unverifiable/missing_observation/overlap_excluded/"
            "not_applicable/invalid_output/constant/insufficient_data; "
            "original states not overwritten by a binary summary",
            "record_state", q_node=True, primary=True, is_state=True,
            state_for_node=nid))
    qnode_order = [TASK_NODE_ID] + \
        [f"latent.{cid}" for cid in encode_ids] + \
        [n["node_id"] for n in attr_nodes] + \
        [f"latent.{cid}::k{ks}" for cid in encode_ids for ks in sens_unique]
    # existing artifact links
    def _norm_artifacts(x):
        if x is None:
            return []
        if isinstance(x, (list, tuple)):
            return [{"path": os.path.abspath(str(p))} for p in x if p]
        return [{"path": os.path.abspath(str(x))}]
    existing_artifacts = _norm_artifacts(existing_analysis_dir)
    if stage2_dir:
        existing_artifacts.append({"path": os.path.abspath(stage2_dir)})
    readout_lookup = collect_readout_lookup(existing_artifacts)
    nonstat_edges = collect_formula_edges(dataset, encode_ids,
                                          existing_artifacts)
    nonstat_edges.extend(collect_recovery_edges_from_artifacts(
        dataset, existing_artifacts))
    # accumulators
    all_pair_rows = []
    all_state_rows = []
    all_task_anchor_rows = []
    all_comp_rows = []
    all_discrete_rows = []
    all_node_status_rows = []
    all_coverage_rows = []
    all_sample_index_rows = []
    all_component_valid_fraction_rows = []
    pca_region_models = []
    pca_region_stats_rows = []
    pca_region_stats_summaries = []
    pca_region_fit_indices = {}
    supports_out = {}
    figure_index = []
    figures_skipped = []
    registry_fit_records = {}
    fold_summaries = {}
    encoder_dirs = {}
    encoder_modes = {}
    encoder_info_all = {}
    n_folds = len(fold_ids)
    for fold_id in fold_ids:
        fold = splits.get_fold(split_spec, fold_id)
        encoder_dir, enc_meta = validate_fold_encoder(
            cache, encoder_root, fold_id, fold, split_spec)
        encoder_dirs[str(fold_id)] = encoder_dir
        encoder_modes[str(fold_id)] = enc_meta
        env_names = split_spec.get("env_names") or []
        te = int(fold["test_env"])
        test_env_name = env_names[te] if 0 <= te < len(env_names) else None
        scope_idx_map = {}
        for sc in scopes:
            raw = fold["val"] if sc == "source_val" else fold["test"]
            scope_idx_map[sc] = np.asarray(
                sorted(int(x) for x in raw), dtype=np.int64)
        train_idx = np.asarray(
            sorted(int(x) for x in fold.get("train", [])), dtype=np.int64)
        union_set = set(train_idx.tolist())
        for arr in scope_idx_map.values():
            union_set.update(int(x) for x in arr.tolist())
        all_indices = np.asarray(sorted(union_set), dtype=np.int64)
        z_by, enc_info = encode_fold_components(
            cache, encode_ids, all_indices, encoder_dir,
            int(latent_dim), device)
        encoder_info_all[str(fold_id)] = enc_info
        comp_status_all = {
            cid: component_sample_status(cache, cid, all_indices)
            for cid in encode_ids}
        raw_component_states = {}
        for cid in encode_ids:
            cst = comp_status_all[cid]
            sc_states = {}
            for sc, idx in scope_idx_map.items():
                positions = _positions_in_sorted(all_indices, idx)
                sc_states[sc] = _raw_scope_state(cst, positions)
            raw_component_states[f"raw.{cid}"] = {
                "scope_states": sc_states,
                "support_unverifiable": bool(cst.get(
                    "support_unverifiable", False)),
                "fit_status": "raw_no_quantizer",
                "fit_reason": "",
            }
        node_states_all = {}
        comp_results = {}
        for cid in encode_ids:
            res = fit_latent_component(
                cache, cid, z_by[cid], all_indices, comp_status_all[cid],
                train_idx, scope_idx_map, out_dir, fold_id, n_folds, args,
                split_spec["hash"], dataset, keep_coords=True)
            node_states_all.update(res["node_states"])
            # retain 2D display coordinates for per-component label regions;
            # drop only the heavier d95 score matrix after quantization
            res["scores_d95"] = None
            comp_results[cid] = res
        # task node (saved quantizer metadata + states)
        task_node_spec = {
            "node_id": TASK_NODE_ID, "labels": task_info["labels"],
            "valid": task_info["valid"], "status": task_info["status"],
            "reason": task_info["reason"],
            "declared_categories": list(task_info["declared_categories"]),
        }
        task_fit = fit_assign_categorical_node(
            task_node_spec, train_idx, scope_idx_map, out_dir, fold_id,
            n_folds, split_spec["hash"], dataset, task_node=True)
        for sc in scopes:
            task_fit["scope_states"][sc]["declared_categories"] = list(
                task_info["declared_categories"])
        node_states_all[TASK_NODE_ID] = {
            **task_fit,
            "node_kind": "task", "is_primary": True,
            "is_task_anchor": True, "source_component": "",
            "treatment_id": "",
            "support_unverifiable": False,
            "occupied_clusters": [],
        }
        registry_fit_records.setdefault(TASK_NODE_ID, []).append({
            "fold": int(fold_id), "fit_status": task_fit["fit_status"],
            "fit_reason": task_fit["fit_reason"],
            "fit_unit": task_fit["fit_unit"], "k_fit": task_fit["k_fit"],
            "k_requested": task_fit["k_requested"],
            "fit_counts": task_fit["fit_counts"],
            "fit_signature": task_fit["fit_signature"],
            "quantizer_dir": task_fit["quantizer_dir"],
            "note": "task anchor categories are dataset original labels; "
                    "never quantile-binned or used for unsupervised fitting",
        })
        for cid in encode_ids:
            for nid, st_obj in node_states_all.items():
                if not (isinstance(nid, str) and (
                        nid == f"latent.{cid}" or
                        nid.startswith(f"latent.{cid}::"))):
                    continue
                registry_fit_records.setdefault(nid, []).append({
                    "fold": int(fold_id),
                    "fit_status": st_obj.get("fit_status"),
                    "fit_reason": st_obj.get("fit_reason", ""),
                    "fit_unit": st_obj.get("fit_unit"),
                    "k_fit": st_obj.get("k_fit"),
                    "k_requested": st_obj.get("k_requested"),
                    "fit_counts": st_obj.get("fit_counts"),
                    "fit_signature": st_obj.get("fit_signature"),
                    "quantizer_dir": st_obj.get("quantizer_dir"),
                    "pca_dir": st_obj.get("pca_dir"),
                    "pca_summary": st_obj.get("pca_summary"),
                    "is_primary": st_obj.get("is_primary"),
                    "support_unverifiable": st_obj.get(
                        "support_unverifiable"),
                })
        # attributes
        for node in attr_nodes:
            nid = node["node_id"]
            if node.get("attribute_kind") == "categorical_identity":
                res = fit_assign_categorical_node(
                    node, train_idx, scope_idx_map, out_dir, fold_id,
                    n_folds, split_spec["hash"], dataset, task_node=False)
            else:
                res = fit_assign_scalar_node(
                    node, identity_info["labels"], sample_keys, train_idx,
                    scope_idx_map, out_dir, fold_id, n_folds,
                    split_spec["hash"], dataset, n_bins=5)
            res["support_unverifiable"] = bool(any(
                np.any(np.asarray(st["status"], dtype=object) ==
                       "support_unverifiable")
                for st in res["scope_states"].values()))
            node_states_all[nid] = {
                **res, "node_kind": "attribute", "is_primary": True,
                "is_task_anchor": False,
                "source_component": node.get("source_component", ""),
                "treatment_id": node.get("treatment_id", ""),
                "occupied_clusters": [],
            }
            registry_fit_records.setdefault(nid, []).append({
                "fold": int(fold_id), "fit_status": res.get("fit_status"),
                "fit_reason": res.get("fit_reason", ""),
                "fit_unit": res.get("fit_unit"), "k_fit": res.get("k_fit"),
                "k_requested": res.get("k_requested"),
                "fit_counts": res.get("fit_counts"),
                "fit_signature": res.get("fit_signature"),
                "quantizer_dir": res.get("quantizer_dir"),
                "quantizer_params": res.get("quantizer_params"),
                "support_unverifiable": res.get("support_unverifiable"),
            })
        # node_info for relations
        node_info = {}
        for nid in qnode_order:
            st_obj = node_states_all[nid]
            base_ent = registry_by_id.get(nid, {})
            node_info[nid] = {
                "node_id": nid,
                "node_kind": base_ent.get("node_kind"),
                "source_component": base_ent.get("source_component", ""),
                "treatment_id": base_ent.get("treatment_id", ""),
                "fit_status": st_obj.get("fit_status"),
                "fit_reason": st_obj.get("fit_reason", ""),
                "k_fit": st_obj.get("k_fit"),
                "k_requested": st_obj.get("k_requested"),
                "is_primary": bool(registry_by_id.get(nid, {}).get(
                    "primary", st_obj.get("is_primary", False))),
                "is_task_anchor": bool(
                    registry_by_id.get(nid, {}).get("is_task_anchor")),
                "is_state": False,
            }
        # state node states/info
        state_states_all = {}
        state_node_info = {}
        for sid in state_node_order:
            base_nid = sid[len("state."):]
            base_states = node_states_all[base_nid]["scope_states"]
            s_states = {sc: _state_node_scope_state(base_states[sc])
                        for sc in scopes}
            state_states_all[sid] = {
                "node_id": sid, "node_kind": "state",
                "fit_status": "valid", "fit_reason": "",
                "k_fit": None, "k_requested": None,
                "is_primary": True, "is_state": True,
                "scope_states": s_states,
            }
            base_ent = registry_by_id.get(sid, {})
            state_node_info[sid] = {
                "node_id": sid, "node_kind": "state",
                "source_component": base_ent.get("source_component", ""),
                "treatment_id": base_ent.get("treatment_id", ""),
                "fit_status": "valid", "fit_reason": "",
                "k_fit": None, "k_requested": None,
                "is_primary": True, "is_state": True,
            }
        fold_pair_rows = []
        fold_state_rows = []
        fold_comp_rows = []
        # per scope outputs
        for sc in scopes:
            idx = scope_idx_map[sc]
            s_states = {nid: node_states_all[nid]["scope_states"][sc]
                        for nid in qnode_order}
            pair_rows = build_relations_for_nodes(
                qnode_order, node_info, s_states, sc, idx, fold_id, dataset,
                split_spec["hash"], sessions, identity_info["labels"], ref_ids,
                supports_out, state_mode=False)
            all_pair_rows.extend(pair_rows)
            fold_pair_rows.extend(pair_rows)
            task_anchor = _enrich_task_anchor_rows(
                pair_rows, s_states, idx, task_info["declared_categories"],
                readout_lookup.get((str(fold_id), sc), {}), fold_id, sc)
            all_task_anchor_rows.extend(task_anchor)
            st_states = {sid: state_states_all[sid]["scope_states"][sc]
                         for sid in state_node_order}
            state_rows = build_relations_for_nodes(
                state_node_order, state_node_info, st_states, sc, idx,
                fold_id, dataset, split_spec["hash"], sessions,
                identity_info["labels"], ref_ids, supports_out,
                state_mode=True)
            all_state_rows.extend(state_rows)
            fold_state_rows.extend(state_rows)
            comp_rows = build_cluster_composition_rows(
                qnode_order, node_info, node_states_all,
                node_states_all[TASK_NODE_ID]["scope_states"][sc], idx,
                dataset, fold_id, sc, split_spec["hash"])
            all_comp_rows.extend(comp_rows)
            fold_comp_rows.extend(comp_rows)
            all_node_status_rows.extend(build_node_status_rows(
                dataset, fold_id, sc, idx, registry_entries, node_states_all,
                raw_component_states, split_spec["hash"],
                skipped_attributes))
            all_coverage_rows.extend(build_coverage_rows(
                dataset, fold_id, sc, idx, qnode_order, node_states_all,
                raw_component_states, sessions, identity_info["labels"],
                ref_ids, split_spec["hash"]))
            # discrete labels (missing Q left blank, never a class)
            for nid in qnode_order:
                st_obj = s_states[nid]
                info_n = node_info[nid]
                ent = registry_by_id.get(nid, {})
                disp = st_obj["display"]
                status_arr = st_obj["status"]
                reason_arr = st_obj["reason"]
                for j, gi in enumerate(idx.tolist()):
                    all_discrete_rows.append({
                        "dataset": dataset, "fold": int(fold_id),
                        "scope": sc, "node_id": nid,
                        "node_kind": ent.get("node_kind", ""),
                        "sample_index": int(gi),
                        "sample_key": str(sample_keys[gi]),
                        "Q": disp[j] if disp[j] is not None else "",
                        "status": str(status_arr[j]),
                        "reason": str(reason_arr[j]),
                        "k": info_n.get("k_requested"),
                        "k_fit": info_n.get("k_fit"),
                        "split_hash": split_spec["hash"],
                    })
        # per-sample elementwise validity fraction (partial-valid support)
        for sc in scopes:
            idx_s = scope_idx_map[sc]
            for cid in encode_ids:
                cst = comp_status_all[cid]
                pos_s = _positions_in_sorted(all_indices, idx_s)
                for j, gi in enumerate(idx_s.tolist()):
                    all_component_valid_fraction_rows.append({
                        "dataset": dataset, "fold": int(fold_id),
                        "scope": sc, "component_id": cid,
                        "node_id": f"raw.{cid}",
                        "sample_index": int(gi),
                        "sample_key": str(sample_keys[gi]),
                        "valid_fraction": float(
                            cst["valid_fraction"][pos_s[j]]),
                        "status": str(cst["status"][pos_s[j]]),
                        "reason": str(cst["reason"][pos_s[j]]),
                        "support_unverifiable": bool(
                            cst.get("support_unverifiable", False)),
                        "split_hash": split_spec["hash"],
                    })
        # sample_index rows (source_train + requested scopes)
        scope_rows_list = [("source_train", train_idx)] + \
            [(sc, scope_idx_map[sc]) for sc in scopes]
        for sc_name, idx_s in scope_rows_list:
            for gi in idx_s.tolist():
                subj_val = identity_info["labels"][gi]
                rid_val = None
                rb_status = None
                if reference_data.get("available"):
                    rid_val = reference_data["reference_id_by_sample"][gi]
                    rb_status = reference_data["status_by_sample"][gi]
                all_sample_index_rows.append({
                    "dataset": dataset, "fold": int(fold_id),
                    "scope": sc_name, "sample_index": int(gi),
                    "sample_key": str(sample_keys[gi]),
                    "subject": ("" if subj_val is None else
                                format_label(subj_val)),
                    "session": str(sessions[gi]),
                    "reference_id": ("" if rid_val is None else str(rid_val)),
                    "reference_binding_status": (
                        "" if rb_status is None else str(rb_status)),
                    "split_hash": split_spec["hash"],
                })
        # figures for this fold
        generate_fold_figures(
            fold_id, dataset, fold, n_folds, split_spec["hash"],
            scope_idx_map, scopes, task_info, identity_info, attr_nodes,
            skipped_attributes, node_states_all, node_info, qnode_order,
            state_node_order, fold_pair_rows, fold_state_rows,
            fold_comp_rows, comp_results, str(reference_component),
            sessions, sample_keys, reference_data, out_dir, args,
            figure_index, figures_skipped, nonstat_edges)
        if args.get("pca_label_regions", True):
            from domainbed import information_structure_regions as REG
            REG.generate_fold_pca_label_regions(
                fold_id, dataset, n_folds, split_spec["hash"], out_dir,
                args, figure_index, figures_skipped, scope_idx_map, scopes,
                train_idx, comp_results, node_states_all, task_info,
                identity_info, attr_nodes, encode_ids,
                str(reference_component), pca_region_models,
                pca_region_stats_rows, pca_region_stats_summaries,
                pca_region_fit_indices)
        fold_summaries[str(fold_id)] = {
            "fold": int(fold_id),
            "test_env": int(fold["test_env"]),
            "test_env_name": test_env_name,
            "held_out_environment_identity": test_env_name,
            "n_train": int(len(train_idx)),
            "n_source_val": int(len(scope_idx_map.get("source_val", []))),
            "n_cross_test": int(len(scope_idx_map.get("cross_test", []))),
            "encoder_dir": encoder_dir, "encoder_mode": enc_meta,
            "pca_dirs": {cid: comp_results[cid]["pca_dir"]
                         for cid in encode_ids},
            "n_pair_rows": len(fold_pair_rows),
            "n_state_relation_rows": len(fold_state_rows),
            "n_cluster_composition_rows": len(fold_comp_rows),
            "scopes": list(scopes),
        }
    # ---------------- stage-2 before/after paired analysis ----------------
    ba_rows, ba_info = analyze_before_after(
        stage2_dir, cache, split_spec, out_dir, dataset, args, task_info,
        identity_info, attr_nodes, sessions, sample_keys, fold_ids,
        supports_out, figure_index)
    for ent in ba_info.get("registry_entries", []):
        try:
            _add_reg_entry(ent)
        except Exception:
            pass
    if not ba_info.get("figures"):
        figures_skipped.append({
            "kind": "before_after_summary",
            "reason": (f"before_after_{ba_info.get('status')}:"
                       f" {ba_info.get('reason') or ''}").strip(),
        })
    # ---------------- statistical relation edges -------------------------
    stat_edges = []
    for r in all_pair_rows:
        if r["source_node"] == r["target_node"]:
            continue
        stat_edges.append({
            "dataset": r["dataset"], "fold": r["fold"],
            "scope": r["scope"], "source_node": r["source_node"],
            "target_node": r["target_node"],
            "edge_source": "statistical_relation",
            "direction": f"{r['source_node']}->{r['target_node']}",
            "score_type": "C_opportunity_corrected",
            "score": r.get("C"), "F": r.get("F"),
            "expected_F": r.get("expected_F"), "C": r.get("C"),
            "I_bits": r.get("I_bits"), "status": r.get("status"),
            "reason": r.get("reason", ""), "formula": None,
            "source_artifact": "pair_relations.csv",
            "recovery_source": "", "recovery_target": "",
            "recovery_role": "", "restore_formula": None,
            "max_abs_error": None, "n_valid": r.get("n_pair"),
            "recovery_loss": None, "recovery_gain": None,
            "recovery_source_components": "",
            "recovery_target_component": "",
            "recovery_source_role": "", "probe_family": "",
            "support_id": r.get("support_id"),
            "split_hash": r.get("split_hash"),
        })
    all_relation_edges = nonstat_edges + stat_edges
    # ---------------- multi-fold scalar summary --------------------------
    group_cols = {}
    for r in all_pair_rows:
        key = (r["scope"], r["source_node"], r["target_node"])
        group_cols.setdefault(key, []).append(r)
    multifold_rows = []
    for (scope, src, tgt), rows in sorted(
            group_cols.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                kv[0][2])):
        est = [r for r in rows if r.get("status") == "estimable"]
        def _mean(col):
            vals = [float(r[col]) for r in est
                    if r.get(col) is not None and
                    np.isfinite(float(r.get(col)))]
            return (float(np.mean(vals)) if vals else None)
        def _std(col):
            vals = [float(r[col]) for r in est
                    if r.get(col) is not None and
                    np.isfinite(float(r.get(col)))]
            return (float(np.std(vals)) if len(vals) > 1 else
                    (0.0 if len(vals) == 1 else None))
        covs = [float(r["coverage_pair"]) for r in rows
                if r.get("coverage_pair") is not None]
        multifold_rows.append({
            "dataset": dataset, "scope": scope, "source_node": src,
            "target_node": tgt, "n_folds": int(len(rows)),
            "n_folds_estimable": int(len(est)),
            "mean_F": _mean("F"), "std_F": _std("F"),
            "mean_C": _mean("C"), "std_C": _std("C"),
            "mean_I_bits": _mean("I_bits"),
            "mean_H_source_bits": _mean("H_source_bits"),
            "mean_H_target_bits": _mean("H_target_bits"),
            "mean_expected_F": _mean("expected_F"),
            "mean_coverage_pair": (float(np.mean(covs)) if covs else None),
            "n_pair_total": int(sum(int(r.get("n_pair") or 0)
                                    for r in rows)),
            "status": "estimable_in_at_least_one_fold" if est else
                      "not_estimable_all_folds",
            "note": ("scalar scores summarized across independent outer "
                     "folds; no latent axes or cluster IDs concatenated; "
                     "cluster labels are fold-local and unordered"),
        })
    # ---------------- outputs --------------------------------------------
    fig_index_path = os.path.join(out_dir, "figures", "figure_index.json")
    os.makedirs(os.path.dirname(fig_index_path), exist_ok=True)
    save_json(fig_index_path, {
        "figures": figure_index, "skipped": figures_skipped,
        "plot_backend": "builtin_pil_svg_pdf",
        "matplotlib_available": _mpl is not None,
        "software_versions": software_versions(),
    })
    write_csv(os.path.join(out_dir, "sample_index.csv"),
              all_sample_index_rows, SAMPLE_INDEX_FIELDS)
    write_csv(os.path.join(out_dir, "node_status.csv"),
              all_node_status_rows, NODE_STATUS_FIELDS)
    write_csv(os.path.join(out_dir, "coverage.csv"),
              all_coverage_rows, COVERAGE_FIELDS)
    write_csv(os.path.join(out_dir, "discrete_labels.csv"),
              all_discrete_rows, DISCRETE_LABEL_FIELDS)
    write_csv(os.path.join(out_dir, "component_valid_fraction.csv"),
              all_component_valid_fraction_rows,
              ["dataset", "fold", "scope", "component_id", "node_id",
               "sample_index", "sample_key", "valid_fraction", "status",
               "reason", "support_unverifiable", "split_hash"])
    write_csv(os.path.join(out_dir, "pair_relations.csv"),
              all_pair_rows, PAIR_FIELDS)
    write_csv(os.path.join(out_dir, "state_relations.csv"),
              all_state_rows, PAIR_FIELDS)
    write_csv(os.path.join(out_dir, "task_anchor_relations.csv"),
              all_task_anchor_rows, PAIR_FIELDS + TASK_ANCHOR_EXTRA_FIELDS)
    write_csv(os.path.join(out_dir, "cluster_task_composition.csv"),
              all_comp_rows, COMPOSITION_FIELDS)
    write_csv(os.path.join(out_dir, "relation_edges.csv"),
              all_relation_edges, RELATION_EDGE_FIELDS)
    write_csv(os.path.join(out_dir, "before_after_relations.csv"),
              ba_rows, BEFORE_AFTER_FIELDS)
    write_csv(os.path.join(out_dir, "multifold_summary.csv"),
              multifold_rows, fieldnames=[
                  "dataset", "scope", "source_node", "target_node",
                  "n_folds", "n_folds_estimable", "mean_F", "std_F",
                  "mean_C", "std_C", "mean_I_bits", "mean_H_source_bits",
                  "mean_H_target_bits", "mean_expected_F",
                  "mean_coverage_pair", "n_pair_total", "status", "note"])
    # supports file (shared bidirectional support traceability)
    sup_dir = os.path.join(out_dir, "supports")
    os.makedirs(sup_dir, exist_ok=True)
    sup_meta = {}
    total_idx_count = sum(len(v["sample_indices"])
                          for v in supports_out.values())
    include_indices_json = total_idx_count <= 500000
    npz_payload = {}
    for sid, val in supports_out.items():
        sup_meta[sid] = {
            "dataset": val["dataset"], "fold": val["fold"],
            "scope": val["scope"], "n_pair": val["n_pair"],
            "state_mode": val.get("state_mode", False),
            "sample_indices_key": sid,
        }
        if include_indices_json:
            sup_meta[sid]["sample_indices"] = val["sample_indices"]
        npz_payload[sid] = np.asarray(val["sample_indices"],
                                      dtype=np.int64)
    save_json(os.path.join(sup_dir, "support_index.json"), {
        "n_supports": len(sup_meta),
        "support_schema": (
            "support_id = sha256(dataset, fold, scope, sorted common "
            "sample_indices, state_mode); both directions of a pair share "
            "the same support_id; sample_indices also stored as int64 arrays "
            "in support_indices.npz keyed by support_id"),
        "sample_indices_included_in_json": include_indices_json,
        "supports": sup_meta,
    })
    if npz_payload:
        np.savez_compressed(os.path.join(sup_dir, "support_indices.npz"),
                            **npz_payload)
    else:
        np.savez_compressed(os.path.join(sup_dir, "support_indices.npz"),
                            __empty__=np.zeros(0, dtype=np.int64))
    # node registry final
    # ---------------- PCA label-region outputs (display-plane only) -------
    from domainbed import information_structure_regions as REG
    region_total_fit = sum(len(v) for v in pca_region_fit_indices.values())
    region_models_for_json = []
    for m in pca_region_models:
        mm = dict(m)
        if region_total_fit > 200000 and "fit_indices" in mm:
            mm["fit_indices_file"] = "pca_label_regions_fit_indices.npz"
            mm.pop("fit_indices", None)
        else:
            mm["fit_indices_file"] = "pca_label_regions_fit_indices.npz"
        region_models_for_json.append(mm)
    region_enabled = bool(args.get("pca_label_regions", True))
    region_top_overlay_nodes = sorted(set(
        str(s.get("derived_node")) for s in pca_region_stats_summaries
        if s.get("derived_node")))
    region_models_summary = [{
        k: m.get(k) for k in (
            "dataset", "fold", "coordinate_component", "coordinate_node",
            "coordinate_space", "coordinate_pca_dir", "coordinate_pca_d95",
            "base_node", "method", "params", "fit_support", "fit_indices_hash",
            "fit_signature", "n_fit", "fit_class_counts", "classes",
            "centers", "label_colors", "status", "reason", "pca_status",
            "declared_categories_absent_from_fit")
        if k in m} for m in region_models_for_json]
    region_json = {
        "schema": "information_structure_pca_label_regions_v1",
        "enabled": region_enabled,
        "status": "ok" if region_enabled else "disabled",
        "reason": "" if region_enabled else "pca_label_regions_switched_off",
        "method": REGION_METHOD_NAME,
        "params": {
            "distance": "euclidean_in_display_PC1_PC2",
            "centroid": "arithmetic_mean_of_source_train_display_coords_"
                        "per_original_class",
            "tie_break": "first_class_in_canonical_class_order",
            "boundary_style": REGION_BOUNDARY_STYLE,
            "region_background_style": "light_tint_fill",
            "grid_nx": 36, "grid_ny": 28,
            "display_plane_only": True,
            "source_train_only": True,
        },
        "fit_support": "source_train",
        "display_support": list(scopes),
        "display_plane_only": True,
        "does_not_alter_formal_metrics": True,
        "base_labels_requested": (
            list(args.get("pca_region_base_labels"))
            if args.get("pca_region_base_labels") is not None else
            [TASK_NODE_ID, "attribute.subject"]),
        "overlay_nodes_requested": args.get("pca_region_overlays"),
        "overlay_nodes_observed": region_top_overlay_nodes,
        "coordinate_rule": (
            "region partitioners are fitted per coordinate component in its "
            "own display-plane PC1/PC2 coordinates (encoder-specific axes; "
            "never aligned or compared across encoders); derived-quantity "
            "overlay panels are drawn only on the common full-field "
            "reference component PCA using the same display points and "
            "view as its base panel; per-sample derived labels/values are "
            "corresponding quantities, not cross-encoder axis overlays"),
        "models": region_models_for_json,
        "fit_indices_file": "pca_label_regions_fit_indices.npz",
        "consistency_csv": "pca_label_region_consistency.csv",
        "consistency_json": "pca_label_region_consistency.json",
        "notes": [
            "Label regions are fitted only on source-training display-plane "
            "PC1/PC2 coordinates; validation/test labels never fit regions "
            "and test-label changes do not change fitted region centers or "
            "fit signatures.",
            "Region partitioners are descriptive display backgrounds only "
            "and never modify formal readout, relation or clustering "
            "metrics; they are not causal explanations.",
            "Consistency statistics are descriptive display-region "
            "consistency on full eligible display support (not the plot "
            "subsample); they do not replace formal readout / prediction "
            "performance.",
            "Before/after comparisons use each branch's own fitted axes; no "
            "cross-axis distance or coordinate comparison is performed.",
        ],
        "counts": {
            "region_models": len(region_models_for_json),
            "region_models_valid": int(sum(
                1 for m in region_models_for_json
                if m.get("status") == "valid")),
            "consistency_rows": len(pca_region_stats_rows),
            "consistency_summaries": len(pca_region_stats_summaries),
            "fit_indices_keys": len(pca_region_fit_indices),
        },
    }
    save_json(os.path.join(out_dir, "pca_label_regions.json"),
              region_json)
    if pca_region_fit_indices:
        np.savez_compressed(
            os.path.join(out_dir, "pca_label_regions_fit_indices.npz"),
            **{str(k): np.asarray(v, dtype=np.int64)
               for k, v in pca_region_fit_indices.items()})
    else:
        np.savez_compressed(
            os.path.join(out_dir, "pca_label_regions_fit_indices.npz"),
            __empty__=np.zeros(0, dtype=np.int64))
    write_csv(os.path.join(out_dir, "pca_label_region_consistency.csv"),
              pca_region_stats_rows, REG.CONSISTENCY_FIELDS)
    save_json(os.path.join(out_dir, "pca_label_region_consistency.json"), {
        "schema": "information_structure_pca_label_region_consistency_v1",
        "enabled": region_enabled,
        "status": "ok" if region_enabled else "disabled",
        "fit_support": "source_train",
        "display_support": list(scopes),
        "is_descriptive_display_region_consistency": True,
        "not_formal_readout_or_prediction_performance": True,
        "not_causal_interpretation": True,
        "not_for_cross_encoder_axis_comparison": True,
        "notes": [
            "Agreement/purity/confusion distributions describe how derived "
            "quantities occupy source-train-fitted display-plane label "
            "regions on full eligible display supports (source_val / "
            "cross_test); they are descriptive display-region consistency "
            "only, not formal readout / prediction performance and not "
            "causal evidence.",
            "Before/after branches use their own fitted coordinates and "
            "quantizers; cross-axis distances are never compared.",
        ],
        "summaries": pca_region_stats_summaries,
        "counts": {"rows": len(pca_region_stats_rows),
                   "summaries": len(pca_region_stats_summaries)},
    })
    nodes_final = []
    for ent in registry_entries:
        e = dict(ent)
        recs = registry_fit_records.get(e["node_id"])
        if recs:
            e["fit_records"] = recs
        nodes_final.append(e)
    node_registry = {
        "schema": "information_structure_node_registry_v1",
        "dataset": dataset,
        "required_task_anchor": TASK_NODE_ID,
        "task_action_reserved": True,
        "nodes": nodes_final,
        "by_id": {e["node_id"]: e for e in nodes_final},
        "fits": registry_fit_records,
        "skipped_attributes": skipped_attributes,
        "static_reference_objects": [
            dict(r, independent_static_unit="reference_id",
                 mapped_window_copies_not_independent=True)
            for r in (reference_data.get("per_reference", [])
                      if reference_data and reference_data.get(
                          "available") else [])],
        "static_reference_summary": {
            "available": bool(reference_data.get("available")),
            "reference_file": reference_data.get("reference_file"),
            "mapping_file": reference_data.get("mapping_file"),
            "n_references": reference_data.get("n_references"),
            "n_unique_reference_ids": len(
                reference_data.get("unique_reference_ids", [])),
            "independent_unit": "reference_id",
            "binding_status_counts": _status_counts(
                reference_data["status_by_sample"])
            if reference_data.get("available") else {},
            "binding_report_summary": {
                k: (reference_data.get("binding_report") or {}).get(k)
                for k in ("mapping_version", "mapping_status",
                          "checked_non_overlap", "mapping_valid", "error",
                          "n_samples", "n_mapped", "n_missing_reference",
                          "n_overlap_excluded", "n_unverifiable")},
        } if reference_data else None,
        "pca_label_regions": {
            "enabled": region_enabled,
            "method": REGION_METHOD_NAME,
            "params": region_json["params"],
            "fit_support": "source_train",
            "display_plane_only": True,
            "does_not_alter_formal_metrics": True,
            "coordinate_rule": region_json["coordinate_rule"],
            "base_labels_requested": region_json["base_labels_requested"],
            "overlay_nodes_observed": region_top_overlay_nodes,
            "models": region_models_summary,
            "consistency_files": {
                "csv": "pca_label_region_consistency.csv",
                "json": "pca_label_region_consistency.json"},
            "fit_indices_file": "pca_label_regions_fit_indices.npz",
            "model_file": "pca_label_regions.json",
            "note": "display-plane label-region backgrounds for PCA panels; "
                    "descriptive consistency only, not formal readout / "
                    "prediction performance, not causal, no cross-encoder "
                    "axis comparison",
        },
        "notes": [
            "Raw/treated components, attributes, encoded latent clusters "
            "and record-state nodes use distinct node_id namespaces.",
            "Task anchor task.action is reserved and cannot be occupied by "
            "other nodes; original dataset action classes are preserved "
            "without quintile binning.",
            "Vector attributes are not auto-flattened; only explicit "
            "registered scalar refs or explicitly named per-foot/region "
            "columns are accepted.",
        ],
    }
    save_json(os.path.join(out_dir, "node_registry.json"), node_registry)
    linked_artifacts = {
        "existing_analysis_dir": existing_analysis_dir,
        "stage2_dir": stage2_dir,
        "readout_status": ("available" if readout_lookup else
                           "readout_not_supplied"),
        "readout_action_rows_by_fold_scope": {
            f"{k[0]}|{k[1]}": v for k, v in readout_lookup.items()},
        "before_after_linked": ba_info.get("linked_artifacts"),
        "nonstat_relation_edge_counts": {
            "formula": sum(1 for e in nonstat_edges
                           if str(e.get("edge_source", "")).startswith(
                               "formula")),
            "recovery": sum(1 for e in nonstat_edges
                            if "recovery" in str(e.get("edge_source", ""))),
            "treatment_restoration": sum(
                1 for e in nonstat_edges
                if e.get("edge_source") == "treatment_restoration"),
        },
        "notes": [
            "Clustering purity / information proportions are never used as "
            "a substitute for prediction performance.",
            "If no readout artifacts exist, readout_status is "
            "readout_not_supplied and readout cells are left blank.",
        ],
    }
    save_json(os.path.join(out_dir, "linked_artifacts.json"),
              linked_artifacts)
    versions = software_versions()
    config = {
        "requested_args": {k: v for k, v in dict(
            components_dir=components_dir, encoder_dir=encoder_dir,
            split_file=split_file, folds=list(folds_in),
            components=components, reference_component=reference_component,
            task_target=task_target, attributes=attributes_dedup,
            scopes=list(scopes), cluster_k=cluster_k,
            sensitivity_k=list(sensitivity_k or []),
            pca_variance=pca_variance, n_init=n_init, max_iter=max_iter,
            tol=tol, seed=seed, out_dir=out_dir, latent_dim=latent_dim,
            device=device, max_display_points=max_display_points,
            reference_file=reference_file,
            reference_mapping_file=reference_mapping_file,
            existing_analysis_dir=existing_analysis_dir,
            stage2_dir=stage2_dir,
            max_edges_per_target=max_edges_per_target,
            pca_label_regions=pca_label_regions,
            pca_region_base_labels=pca_region_base_labels,
            pca_region_overlays=pca_region_overlays,
            **extra_args).items()},
        "actual_args": args,
        "software_versions": versions,
        "plot_backend": "builtin_pil_svg_pdf",
        "matplotlib_version": versions.get("matplotlib"),
        "random_seed": int(seed),
        "pca_settings": {
            "input": "frozen encoder raw output (no readout scaler)",
            "centering": "source-train mean", "svd_solver": "full",
            "variation_threshold": float(pca_variance),
            "d95_rule": "minimum number of components with cumulative "
                        "explained variance ratio >= threshold (inclusive)",
            "whiten": False, "standard_scaler": "none",
            "l2_normalization": "none",
            "two_dim_display": "PC1/PC2 from same full PCA; PC2 omitted / "
                               "not fabricated when only one effective axis",
            "constant_boundary": "zero total variance -> status=constant",
            "insufficient_boundary": "n_train_valid<2 -> "
                                     "status=insufficient_data",
        },
        "pca_label_region_settings": {
            "enabled": region_enabled,
            "default_enabled": True,
            "explicit_switch": (
                "CLI --pca_label_regions on/off or "
                "--disable_pca_label_regions; function argument "
                "pca_label_regions=True/False"),
            "method": REGION_METHOD_NAME,
            "params": region_json["params"],
            "base_labels_requested": region_json[
                "base_labels_requested"],
            "required_task_anchor_included": True,
            "task_action_never_quantile_binned": True,
            "overlay_nodes_requested": args.get("pca_region_overlays"),
            "fit_support": "source_train",
            "fit_plane": "display PC1/PC2 coordinates of each coordinate "
                         "component own PCA (source-train points only)",
            "coordinate_rule": region_json["coordinate_rule"],
            "display_support": list(scopes),
            "display_support_note": (
                "consistency statistics use full eligible display scope "
                "support (source_val / cross_test), not the plot subsample; "
                "joint_display is display-only and not used for consistency "
                "estimation"),
            "boundary_style": REGION_BOUNDARY_STYLE,
            "background_style": "light_tint_fill",
            "does_not_alter_formal_metrics": True,
            "skip_boundaries": [
                "pca constant/insufficient_data -> region model skipped",
                "pca one_dimensional / no PC2 -> region model skipped "
                "(PC2 never fabricated)",
                "fewer than 2 classes / constant labels on source_train "
                "-> region model skipped",
                "unavailable/missing base label node -> skipped with reason",
                "overlay with no usable/display values -> figure skipped "
                "with reason",
            ],
            "consistency_flags": {
                "is_descriptive_display_region_consistency": True,
                "not_formal_readout_or_prediction_performance": True,
                "not_causal_interpretation": True,
                "not_for_cross_encoder_axis_comparison": True,
            },
        },
        "kmeans_settings": {
            "main_k": int(cluster_k),
            "sensitivity_k": [int(x) for x in (sensitivity_k or [])],
            "init": "k-means++", "n_init": int(n_init),
            "max_iter": int(max_iter), "tol": float(tol),
            "random_state": int(seed), "algorithm": "lloyd",
            "fit_space": "PCA d95 projected latent dimension, never 2D "
                         "display coordinates",
            "insufficient_data_rule": "n_train_valid<k or distinct "
                                      "vectors<k -> status=insufficient_data; "
                                      "never implicitly lowers k",
            "sklearn_version": (getattr(sklearn, "__version__", None)
                                if sklearn is not None else None),
        },
        "scalar_quantizer_settings": {
            "discrete_if_unique_values_le": 5,
            "otherwise": "linear quantile quintiles (n_bins=5)",
            "boundary_rule": "boundary value assigned to right interval; "
                             "outer bins extend to -inf/+inf",
            "duplicate_edges": "merged; actual bin count recorded",
            "weight_fit_unit": "unique source-training subject records",
            "static_scale_fit_unit": "unique valid reference_id",
            "dynamic_window_fit_unit": "source-training windows",
            "new_values_in_original_discrete_mode": "kept as their actual "
                                                    "category with "
                                                    "status=unseen_value",
        },
        "display_settings": {
            "max_display_points": int(max_display_points),
            "random_state": int(seed),
            "subsampling_scope": "display only; statistics and relations "
                                 "use full valid support",
        },
    }
    save_json(os.path.join(out_dir, "config.json"), config)
    manifest = {
        "analysis_layer": "information_structure",
        "new_analysis_layer": True,
        "does_not_modify": [
            "component operators / 45 components / historical norm.*",
            "reference selection / normalization / encoder training",
            "DomainBed classification algorithms / data splits",
        ],
        "dataset": dataset,
        "components_dir": os.path.abspath(components_dir),
        "encoder_root": encoder_root,
        "encoder_dirs": encoder_dirs,
        "encoder_modes": encoder_modes,
        "encoder_requires_all": True,
        "random_encoder_fallback_forbidden": True,
        "encoder_info": encoder_info_all,
        "split_file": split_path,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "fold_summaries": fold_summaries,
        "folds": fold_ids,
        "n_folds": int(n_folds),
        "scopes": scopes,
        "scope_notes": {
            "source_val": "primary multi-attribute structure and relation "
                          "tables",
            "cross_test": "held-out cross-subject/session scope listed "
                          "separately",
            "joint_display": "display-only projection of source_val + "
                             "cross_test onto same fold coordinates; never "
                             "mixed into formal relation estimates/training",
        },
        "reference_component": str(reference_component),
        "task_target": str(task_target),
        "task_anchor_node": TASK_NODE_ID,
        "task_class_policy": (
            "task.action fixed required anchor; original dataset classes "
            "preserved (self-collected 11 / MovePort 4 / UnderPressure 4); "
            "numeric action IDs are not quintile-binned; missing task labels "
            "fail explicitly"),
        "task_declared_categories": list(task_info["declared_categories"]),
        "attributes_requested": attributes_dedup,
        "attributes_resolved": [n["node_id"] for n in attr_nodes],
        "skipped_attributes": skipped_attributes,
        "static_references": node_registry["static_reference_summary"],
        "reference_protocol": {
            "checked_mapping_required": True,
            "independent_static_unit": "reference_id",
            "window_copies_not_independent": True,
            "binding_report": (reference_data.get("binding_report") or {}) \
                if reference_data.get("available") else None,
        },
        "settings": {
            "pca_variance": float(pca_variance),
            "cluster_k": int(cluster_k),
            "sensitivity_k": [int(x) for x in args["sensitivity_k"]],
            "n_init": int(n_init), "max_iter": int(max_iter),
            "tol": float(tol), "seed": int(seed),
            "latent_dim": int(latent_dim), "device": device,
            "max_display_points": int(max_display_points),
            "max_edges_per_target": int(max_edges_per_target),
        },
        "before_after": {
            "status": ba_info.get("status"),
            "reason": ba_info.get("reason"),
            "stage2_dir": ba_info.get("stage2_dir"),
            "readout_status": ba_info.get("readout_status"),
            "fit_records": ba_info.get("fit_records"),
            "common_evaluable_total": ba_info.get(
                "common_evaluable_total"),
            "common_evaluable_rule": ba_info.get("common_evaluable_rule"),
            "evaluability_counts": ba_info.get("evaluability_counts"),
            "linked_artifacts": ba_info.get("linked_artifacts"),
            "stage2_reference_protocol": ba_info.get(
                "stage2_reference_protocol"),
            "stage2_treatment_reference": ba_info.get(
                "stage2_treatment_reference"),
            "stage2_evaluability_rule": ba_info.get(
                "stage2_evaluability_rule"),
            "stage2_folds": ba_info.get("stage2_folds"),
            "stage2_split_protocol": ba_info.get(
                "stage2_split_protocol"),
            "stage2_fold_tracking_summary": ba_info.get(
                "stage2_fold_tracking_summary"),
            "quantizer_root": os.path.join(out_dir,
                                           "before_after_quantizers"),
            "note": ("paired before/after outputs use existing common "
                     "before/after evaluable set and per-fold encoders; "
                     "before/after PCA/KMeans/PCA are separate fits on the "
                     "same common source-train support; no axis alignment "
                     "arrow / PC1 difference is claimed"),
        },
        "linked_artifacts": linked_artifacts,
        "pca_label_regions": {
            "enabled": region_enabled,
            "method": REGION_METHOD_NAME,
            "params": region_json["params"],
            "fit_support": "source_train",
            "display_support": list(scopes),
            "display_plane_only": True,
            "does_not_alter_formal_metrics": True,
            "coordinate_rule": region_json["coordinate_rule"],
            "base_labels_requested": region_json[
                "base_labels_requested"],
            "overlay_nodes_observed": region_top_overlay_nodes,
            "models": region_models_summary,
            "consistency_files": {
                "csv": "pca_label_region_consistency.csv",
                "json": "pca_label_region_consistency.json"},
            "consistency_flags": {
                "is_descriptive_display_region_consistency": True,
                "not_formal_readout_or_prediction_performance": True,
                "not_causal_interpretation": True,
                "not_for_cross_encoder_axis_comparison": True,
            },
            "figure_kinds": ["pca_label_region_base",
                            "pca_label_region_overlay"],
            "notes": region_json["notes"],
        },
        "software_versions": versions,
        "files": {
            "config": "config.json",
            "manifest": "manifest.json",
            "node_registry": "node_registry.json",
            "sample_index": "sample_index.csv",
            "node_status": "node_status.csv",
            "coverage": "coverage.csv",
            "discrete_labels": "discrete_labels.csv",
            "component_valid_fraction": "component_valid_fraction.csv",
            "pair_relations": "pair_relations.csv",
            "state_relations": "state_relations.csv",
            "task_anchor_relations": "task_anchor_relations.csv",
            "cluster_task_composition":
                "cluster_task_composition.csv",
            "relation_edges": "relation_edges.csv",
            "before_after_relations": "before_after_relations.csv",
            "multifold_summary": "multifold_summary.csv",
            "linked_artifacts": "linked_artifacts.json",
            "pca_label_regions": "pca_label_regions.json",
            "pca_label_regions_fit_indices":
                "pca_label_regions_fit_indices.npz",
            "pca_label_region_consistency_csv":
                "pca_label_region_consistency.csv",
            "pca_label_region_consistency_json":
                "pca_label_region_consistency.json",
            "supports": "supports/support_index.json",
            "support_indices": "supports/support_indices.npz",
            "figures_index": "figures/figure_index.json",
            "pca_root": "pca/",
            "quantizers_root": "quantizers/",
            "figures_root": "figures/",
            "display_indices_root": "display_indices/",
        },
        "counts": {
            "nodes": len(nodes_final),
            "pair_relations": len(all_pair_rows),
            "state_relations": len(all_state_rows),
            "task_anchor_relations": len(all_task_anchor_rows),
            "cluster_task_composition": len(all_comp_rows),
            "discrete_labels": len(all_discrete_rows),
            "component_valid_fraction": len(
                all_component_valid_fraction_rows),
            "node_status": len(all_node_status_rows),
            "coverage": len(all_coverage_rows),
            "relation_edges": len(all_relation_edges),
            "before_after_relations": len(ba_rows),
            "figures": len(figure_index),
            "figures_skipped": len(figures_skipped),
            "pca_label_region_models": len(region_models_for_json),
            "pca_label_region_consistency_rows": len(
                pca_region_stats_rows),
            "supports": len(supports_out),
        },
        "figures": figure_index,
        "figures_skipped": figures_skipped,
        "notes": [
            "This is a new analysis layer; original 45 components and 6 "
            "historical norm.* definitions are unchanged.",
            "PCA / KMeans / scalar bin boundaries are fitted on source-"
            "training support only; validation/test are projected / assigned "
            "/ scored with saved parameters.",
            "F(i->j)=I(Q_i;Q_j)/H(Q_j) in bits; expected_F uses exact fixed-"
            "marginal hypergeometric expectation; C=F-E[F] preserves "
            "negative values; AMI/NMI are not substituted.",
            "Not estimable relation cells leave numeric fields blank "
            "(empty CSV), never zero-filled; true estimated zero remains 0.",
            "Cluster labels are unordered; relabeling by a bijection leaves "
            "F/C unchanged.",
            "Plots use a deterministic display-layer subsample only when the "
            "scope exceeds max_display_points; statistics and relation "
            "counts always use the full valid support.",
            "PCA label-region backgrounds are fitted on source-train "
            "display-plane PC1/PC2 points only, drawn with light region "
            "tints and dashed boundaries, and used for descriptive region "
            "consistency only; they do not alter formal readout, relation "
            "or clustering metrics.",
        ],
    }
    save_json(os.path.join(out_dir, "manifest.json"), manifest)
    return {
        "out_dir": out_dir, "dataset": dataset,
        "counts": manifest["counts"],
        "manifest": manifest,
        "node_registry": node_registry,
        "pair_rows": all_pair_rows,
        "task_anchor_rows": all_task_anchor_rows,
        "state_rows": all_state_rows,
        "composition_rows": all_comp_rows,
        "before_after_rows": ba_rows,
        "figure_index": figure_index,
        "figures_skipped": figures_skipped,
        "pca_region_models": region_models_for_json,
        "pca_region_stats_rows": pca_region_stats_rows,
    }


# ---------------------------------------------------------------------------
# PCA label-region partitioner (display-plane only; source-train fit)
# ---------------------------------------------------------------------------
REGION_METHOD_NAME = "nearest_class_centroid_voronoi_in_PC1_PC2_display_plane"
REGION_BOUNDARY_STYLE = "dashed"


def fit_label_region_partition(
        coords, labels, valid=None, base_node=TASK_NODE_ID,
        coordinate_component="field.full", coordinate_node=None,
        fold_id=0, dataset="", fit_sample_indices=None,
        pca_status="valid", pca_display_dim=2, pca_reason="",
        declared_categories=None, split_hash=None):
    """Fit deterministic nearest-class-centroid (Voronoi) label regions on
    display-plane PC1/PC2 coordinates using source-training samples only.

    This partitioner is for PCA display backgrounds and descriptive region
    consistency summaries only; it never modifies formal readout, relation
    or clustering metrics.  Constant / insufficient / one-dimensional /
    insufficient-class cases return explicit non-estimable records and do
    not fabricate a PC2 or region.
    """
    from domainbed.information_structure_figures import _PALETTE as PAL
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim == 1:
        coords = coords[:, None]
    labels = list(labels)
    n = len(labels)
    valid = np.ones(n, dtype=bool) if valid is None else np.asarray(
        valid, dtype=bool)
    if len(coords) != n or len(valid) != n:
        raise ValueError("coords/labels/valid length mismatch in "
                         "fit_label_region_partition")
    if fit_sample_indices is None:
        fit_sample_indices = np.arange(n, dtype=np.int64)
    fit_sample_indices = np.asarray(fit_sample_indices, dtype=np.int64)
    if len(fit_sample_indices) != n:
        raise ValueError("fit_sample_indices must align with coords")
    res = {
        "dataset": dataset, "fold": int(fold_id),
        "base_node": str(base_node),
        "coordinate_component": str(coordinate_component),
        "coordinate_node": coordinate_node or
                            f"latent.{coordinate_component}",
        "method": REGION_METHOD_NAME,
        "params": {
            "distance": "euclidean_in_display_PC1_PC2",
            "centroid": "arithmetic_mean_of_source_train_display_coords_"
                        "per_original_class",
            "tie_break": "first_class_in_canonical_class_order",
            "boundary_style": "dashed",
            "region_background_style": "light_tint_fill",
            "grid_nx": 36, "grid_ny": 28,
            "display_plane_only": True,
            "source_train_only": True,
            "does_not_alter_formal_readout_relation_clustering": True,
        },
        "coordinate_space": {
            "coordinate_component": str(coordinate_component),
            "coordinate_node": coordinate_node or
                               f"latent.{coordinate_component}",
            "axes": "PC1/PC2 from same full centered PCA of frozen encoder",
            "display_plane_only": True,
            "cross_encoder_axes_aligned": False,
            "note": "region partitioner is fitted in the display PC1/PC2 "
                    "plane only; it is descriptive and never used to alter "
                    "formal readout / relations / clustering metrics",
        },
        "fit_support": "source_train",
        "fit_indices": [int(x) for x in fit_sample_indices.tolist()],
        "fit_indices_hash": hash_indices(fit_sample_indices),
        "fit_signature": None,
        "n_fit": 0,
        "classes": [],
        "centers": [],
        "label_colors": {},
        "declared_categories": list(declared_categories or []),
        "declared_categories_absent_from_fit": [],
        "status": "insufficient_data",
        "reason": "",
        "pca_status": pca_status,
        "split_hash": split_hash,
    }
    if str(pca_status) not in ("valid",) or int(pca_display_dim) < 2:
        reason = ("pca_one_dimensional_no_pc2_region_not_fabricated"
                  if str(pca_status) == "one_dimensional" or
                  int(pca_display_dim) == 1 else
                  f"pca_{pca_status}_region_not_fabricated")
        res.update({
            "status": "not_estimable", "reason": reason,
            "pca_reason": pca_reason,
            "n_fit": int(valid.sum()),
        })
        res["fit_signature"] = _hash_obj({
            "status": res["status"], "reason": reason,
            "base_node": str(base_node),
            "coordinate_component": str(coordinate_component),
            "fold": int(fold_id), "pca_status": pca_status,
            "pca_display_dim": int(pca_display_dim)})
        return res
    if coords.shape[1] < 2:
        res.update({"status": "not_estimable",
                    "reason": "no_second_display_axis_available"})
        res["fit_signature"] = _hash_obj({
            "status": res["status"], "reason": res["reason"],
            "base_node": str(base_node),
            "coordinate_component": str(coordinate_component),
            "fold": int(fold_id)})
        return res
    usable = (valid & np.isfinite(coords[:, 0]) &
              np.isfinite(coords[:, 1]) &
              np.asarray([x is not None for x in labels], dtype=bool))
    sel = np.where(usable)[0]
    if len(sel) == 0:
        res.update({"status": "insufficient_data",
                    "reason": "no_valid_source_train_display_points"})
        res["fit_signature"] = _hash_obj({
            "status": res["status"], "reason": res["reason"],
            "base_node": str(base_node),
            "coordinate_component": str(coordinate_component),
            "fold": int(fold_id)})
        return res
    if len(sel) < 2:
        res.update({"status": "insufficient_data",
                    "reason": f"source_train_valid_points_{len(sel)}_lt_2"})
        res["fit_signature"] = _hash_obj({
            "status": res["status"], "reason": res["reason"],
            "base_node": str(base_node),
            "coordinate_component": str(coordinate_component),
            "fold": int(fold_id)})
        return res
    observed = sorted(set(format_label(labels[i]) for i in sel.tolist()))
    declared = [format_label(c) for c in (declared_categories or [])]
    classes = [c for c in declared if c in set(observed)]
    for c in observed:
        if c not in classes:
            classes.append(c)
    absent = [c for c in declared if c not in set(observed)]
    res["declared_categories_absent_from_fit"] = absent
    if len(classes) < 2:
        res.update({
            "classes": classes,
            "centers": [],
            "label_colors": {},
            "n_fit": int(len(sel)),
            "fit_indices": [int(fit_sample_indices[i]) for i in sel.tolist()],
            "fit_indices_hash": hash_indices(fit_sample_indices[sel]),
            "status": "constant",
            "reason": "fewer_than_2_classes_on_source_train",
        })
        res["fit_signature"] = _hash_obj({
            "status": res["status"], "reason": res["reason"],
            "base_node": str(base_node),
            "coordinate_component": str(coordinate_component),
            "fold": int(fold_id), "classes": classes,
            "fit_indices_hash": res["fit_indices_hash"],
            "pca_status": pca_status})
        return res
    centers = []
    for cls in classes:
        mask = np.asarray([format_label(labels[i]) == cls for i in
                           sel.tolist()], dtype=bool)
        pts = coords[sel[mask]]
        centers.append([float(pts[:, 0].mean()), float(pts[:, 1].mean())])
    label_colors = {}
    for k, cls in enumerate(classes):
        c = PAL[k % len(PAL)]
        label_colors[cls] = [int(c[0]), int(c[1]), int(c[2])]
    fit_indices_sel = [int(fit_sample_indices[i]) for i in sel.tolist()]
    fit_hash = hash_indices(fit_indices_sel)
    res.update({
        "status": "valid", "reason": "",
        "classes": classes,
        "centers": centers,
        "label_colors": label_colors,
        "n_fit": int(len(sel)),
        "fit_indices": fit_indices_sel,
        "fit_indices_hash": fit_hash,
        "fit_class_counts": {
            cls: int(sum(1 for i in sel.tolist()
                         if format_label(labels[i]) == cls))
            for cls in classes},
    })
    res["fit_signature"] = _hash_obj({
        "dataset": dataset, "fold": int(fold_id),
        "base_node": str(base_node),
        "coordinate_component": str(coordinate_component),
        "method": REGION_METHOD_NAME,
        "classes": classes,
        "centers": [[round(v, 12) for v in c] for c in centers],
        "fit_indices_hash": fit_hash,
        "pca_status": pca_status,
    })
    return res


def assign_label_regions(coords, region_model):
    """Assign display-plane PC1/PC2 coordinates to fitted label regions
    (nearest class centroid; deterministic tie-break by class order)."""
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0] if coords.ndim == 2 else 0
    empty_lab = np.full(n, None, dtype=object)
    empty_idx = np.full(n, -1, dtype=np.int64)
    if region_model.get("status") != "valid":
        return empty_lab, empty_idx
    centers = np.asarray(region_model.get("centers", []), dtype=np.float64)
    classes = list(region_model.get("classes", []))
    if centers.ndim != 2 or centers.shape[0] == 0 or len(classes) != len(
            centers):
        return empty_lab, empty_idx
    if coords.ndim != 2 or coords.shape[1] < 2:
        return empty_lab, empty_idx
    labels = np.empty(n, dtype=object)
    idxs = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        if not (np.isfinite(coords[i, 0]) and np.isfinite(coords[i, 1])):
            labels[i] = None
            continue
        d = (centers[:, 0] - coords[i, 0]) ** 2 + \
            (centers[:, 1] - coords[i, 1]) ** 2
        j = int(np.argmin(d))
        idxs[i] = j
        labels[i] = classes[j]
    return labels, idxs
