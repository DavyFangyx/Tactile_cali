"""Information-space analysis for EMG complete-sequence components.

Implements the schema/status outputs required by z_notes/实验文档/03_信息空间
分析与实验评价.md and 实现细则/信息空间分析_输出字段与验收.md, with:
  * centered full-SVD PCA (no scaling, whitening or L2 normalisation);
  * k-means++ (n_init=50, max_iter=300, tol=1e-4, random_state=0, lloyd)
    on the minimal PCA dimension reaching >=95% explained variance;
  * main k=5 with k=3/10 sensitivity; no implicit k reduction when samples
    or distinct vectors are insufficient;
  * five-quantile discretisation for numeric scalars fitted on source train
    only (preserve raw values when <=5 unique; merge duplicate boundaries);
  * categories preserved as classes (action IDs never numerically binned);
  * exact hypergeometric fixed-marginal opportunity expectation for F/C with
    negative C preserved; not-estimable/constant/empty/missing states explicit;
  * bidirectional least-one task-anchor relations, coverage, node status,
    cluster x action composition, relation edges and figures.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, OrderedDict

import numpy as np

from domainbed import emg_sequence_data as SD
from domainbed import emg_sequence_specs as SPECS


# ---------------------------------------------------------------------------
# Exact hypergeometric expectation and information scores
# ---------------------------------------------------------------------------
def _log2(x):
    return np.log(np.asarray(x, dtype=np.float64)) / math.log(2.0)


def entropy_bits(labels) -> float:
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts.astype(np.float64) / float(labels.size)
    return float(-np.sum(p * _log2(p)))


def _log_comb(n, k):
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def expected_mutual_information_bits(table: np.ndarray) -> float:
    """Exact fixed-marginal permutation E[I] in bits (hypergeometric)."""
    table = np.asarray(table, dtype=np.int64)
    n = int(table.sum())
    if n <= 0:
        return 0.0
    rows = table.sum(axis=1)
    cols = table.sum(axis=0)
    denom_c = [math.lgamma(int(c) + 1) for c in cols if c > 0]
    log_nfact = math.lgamma(n + 1)
    e_bits = 0.0
    for a in rows:
        a = int(a)
        if a <= 0:
            continue
        for b in cols:
            b = int(b)
            if b <= 0:
                continue
            lo = max(1, a + b - n)
            hi = min(a, b)
            if lo > hi:
                continue
            log_den = _log_comb(n, b)  # log C(n,b)
            log_ca_a = 0.0
            # log C(a,h) and C(n-a,b-h) per h
            for h in range(lo, hi + 1):
                # probability = C(a,h) C(n-a,b-h) / C(n,b)
                logp = (_log_comb(a, h) + _log_comb(n - a, b - h) -
                        log_den)
                p = math.exp(logp) if logp > -745 else 0.0
                if p == 0.0:
                    continue
                ratio = (float(n) * float(h)) / (float(a) * float(b))
                if ratio <= 0:
                    continue
                e_bits += p * (float(h) / float(n)) * (
                    math.log2(ratio))
    return float(e_bits)


def relation_scores(q_src, q_tgt) -> dict:
    """Compute F, expected_F, C with common-support and status handling.

    ``q_src``/``q_tgt`` are integer arrays; negative entries are missing.
    """
    a = np.asarray(q_src)
    b = np.asarray(q_tgt)
    if a.shape != b.shape:
        raise ValueError(f"label shape mismatch {a.shape} vs {b.shape}")
    n_total = int(a.size)
    n_src_avail = int(np.sum(a >= 0))
    n_tgt_avail = int(np.sum(b >= 0))
    mask = (a >= 0) & (b >= 0)
    n = int(mask.sum())
    base = {
        "n_source_available": n_src_avail,
        "n_target_available": n_tgt_avail,
        "n_pair": n,
        "n_total": n_total,
        "occupied_source_classes": 0,
        "occupied_target_classes": 0,
        "H_source_bits": None,
        "H_target_bits": None,
        "I_bits": None,
        "expected_I_bits": None,
        "F": None,
        "expected_F": None,
        "C": None,
    }
    if n == 0:
        base.update({"status": "not_estimable", "reason": "empty_common_support"})
        return base
    av = a[mask]
    bv = b[mask]
    us, ui = np.unique(av, return_inverse=True)
    ut, uj = np.unique(bv, return_inverse=True)
    base["occupied_source_classes"] = int(len(us))
    base["occupied_target_classes"] = int(len(ut))
    if len(us) < 2 or len(ut) < 2:
        reason = []
        if len(us) < 2:
            reason.append("constant_or_single_class_source")
        if len(ut) < 2:
            reason.append("constant_or_single_class_target")
        base.update({"status": "not_estimable",
                     "reason": ";".join(reason)})
        return base
    table = np.zeros((len(us), len(ut)), dtype=np.int64)
    for iu, ju in zip(ui, uj):
        table[iu, ju] += 1
    pa = table.sum(axis=1).astype(np.float64) / n
    pb = table.sum(axis=0).astype(np.float64) / n
    pab = table.astype(np.float64) / n
    H_a = float(-np.sum(pa * np.log2(pa)))
    H_b = float(-np.sum(pb * np.log2(pb)))
    nz = pab > 0
    I_bits = float(np.sum(pab[nz] * np.log2(
        pab[nz] / (pa[:, None] * pb[None, :])[nz])))
    I_bits = max(0.0, I_bits)
    E_I = expected_mutual_information_bits(table)
    F = float(I_bits / H_b) if H_b > 0 else None
    E_F = float(E_I / H_b) if H_b > 0 else None
    C = float(F - E_F) if F is not None and E_F is not None else None
    base.update({
        "H_source_bits": H_a,
        "H_target_bits": H_b,
        "I_bits": I_bits,
        "expected_I_bits": float(E_I),
        "F": F,
        "expected_F": E_F,
        "C": C,
        "status": "ok",
        "reason": None,
    })
    return base


# ---------------------------------------------------------------------------
# PCA / quantisers
# ---------------------------------------------------------------------------
def fit_pca_full_svd(X: np.ndarray) -> dict:
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape if X.ndim == 2 else (0, 0)
    if n < 2 or p < 1:
        return {"status": "insufficient_data", "reason": "n_samples<2_or_empty",
                "d95": None, "mean": None, "components": None}
    mean = X.mean(axis=0)
    Xc = X - mean
    if not np.isfinite(Xc).all():
        return {"status": "invalid", "reason": "nonfinite_embedding",
                "d95": None}
    if float(np.max(np.abs(Xc))) <= 1e-15:
        return {"status": "constant", "reason": "zero_variance_embedding",
                "d95": None, "mean": mean, "components": None,
                "explained_variance": []}
    # High-dimensional ordered_flatten features: use the sample-Gram
    # eigendecomposition, mathematically equivalent to full SVD for the
    # nonzero spectrum, avoiding caching a huge [p,p] covariance / [n,p]
    # temporary beyond the stored top components.
    pca_mode = "full_svd"
    if p > max(4096, 2 * n):
        pca_mode = "sample_gram"
        Xc32 = Xc.astype(np.float32)
        G = (Xc32 @ Xc32.T).astype(np.float64)
        G = 0.5 * (G + G.T)
        evals, U = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        U = U[:, order]
        S = np.sqrt(evals)
        ev = (S ** 2) / max(1, n - 1)
        total = float(np.sum(ev))
        ratio = ev / total if total > 0 else np.zeros_like(ev)
        cum = np.cumsum(ratio)
        d95 = None
        for i, c in enumerate(cum):
            if c >= 0.95 - 1e-12:
                d95 = int(i + 1)
                break
        if d95 is None:
            d95 = int(len(ratio))
        k_store = int(min(n, max(int(d95), 2)))
        Sk = S[:k_store]
        Uk = U[:, :k_store]
        Vt = np.zeros((k_store, p), dtype=np.float32)
        nz = Sk > 1e-12
        if bool(nz.any()):
            Vt[nz] = ((Uk[:, nz].T @ Xc32) /
                      Sk[nz].astype(np.float32)[:, None]).astype(np.float32)
        return {
            "status": "ok",
            "mean": mean,
            "components": Vt,  # top-d rows of principal axes [k, p]
            "singular_values": S,
            "explained_variance": ev,
            "explained_variance_ratio": ratio,
            "cumulative_explained_variance_ratio": cum,
            "d95": int(d95),
            "n_samples_fit": int(n),
            "n_components_stored": int(k_store),
            "pca_mode": pca_mode,
            "method": "centered sample-Gram eigendecomposition equivalent to "
                      "full SVD (source-train fit only); no scaling, "
                      "whitening or L2 normalisation",
        }
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = (S ** 2) / max(1, n - 1)
    total = float(np.sum(ev))
    ratio = ev / total if total > 0 else np.zeros_like(ev)
    cum = np.cumsum(ratio)
    # minimal dimension reaching >= 0.95
    d95 = None
    for i, c in enumerate(cum):
        if c >= 0.95 - 1e-12:
            d95 = int(i + 1)
            break
    if d95 is None:
        d95 = int(len(ratio))
    return {
        "status": "ok",
        "mean": mean,
        "components": Vt,  # rows are principal axes [full SVD]
        "singular_values": S,
        "explained_variance": ev,
        "explained_variance_ratio": ratio,
        "cumulative_explained_variance_ratio": cum,
        "d95": int(d95),
        "n_samples_fit": int(n),
        "n_components_stored": int(Vt.shape[0]),
        "pca_mode": pca_mode,
        "method": "numpy.linalg.svd on centered source-train embedding; "
                  "full SVD; no scaling, whitening or L2 normalisation",
    }


def transform_pca(pca: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mean = np.asarray(pca["mean"], dtype=np.float64)
    comp = np.asarray(pca["components"], dtype=np.float64)
    return (X - mean) @ comp.T


def fit_kmeans_pca95(pca: dict, X_train: np.ndarray, k: int,
                     seed: int = 0) -> dict:
    if pca.get("status") != "ok":
        return {"status": pca.get("status", "invalid"),
                "reason": f"pca_{pca.get('status')}",
                "k": int(k), "accepted_k": None}
    d95 = int(pca["d95"])
    Z = transform_pca(pca, X_train)[:, :d95]
    n = int(Z.shape[0])
    n_unique = int(len(np.unique(np.round(Z, 10), axis=0)))
    if n < int(k) or n_unique < int(k):
        return {
            "status": "insufficient_data",
            "reason": f"n_samples={n}, n_distinct_vectors={n_unique} < k={k}; "
                      f"k not implicitly reduced",
            "k": int(k), "accepted_k": None, "n_samples": n,
            "n_distinct_vectors": n_unique,
        }
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=int(k), init="k-means++", n_init=50,
                    max_iter=300, tol=1e-4, random_state=int(seed),
                    algorithm="lloyd")
        km.fit(Z)
    except Exception as exc:
        return {"status": "fit_error", "reason": str(exc), "k": int(k),
                "accepted_k": None}
    return {
        "status": "ok",
        "k": int(k),
        "accepted_k": int(k),
        "cluster_centers_pca95": km.cluster_centers_.tolist(),
        "inertia": float(km.inertia_),
        "n_iter": int(getattr(km, "n_iter_", -1)),
        "pca_dim_used": int(d95),
        "n_samples_fit": n,
        "n_distinct_vectors": n_unique,
        "params": {
            "init": "k-means++", "n_init": 50, "max_iter": 300,
            "tol": 1e-4, "random_state": int(seed), "algorithm": "lloyd",
        },
        "_model": km,
    }


def predict_kmeans(kmeans: dict, pca: dict, X: np.ndarray) -> np.ndarray:
    if kmeans.get("status") != "ok":
        return np.full(len(X), -1, dtype=np.int64)
    Z = transform_pca(pca, X)[:, :int(kmeans["pca_dim_used"])]
    return kmeans["_model"].predict(Z).astype(np.int64)


def fit_numeric_quantizer(values_train: np.ndarray):
    """Five-quantile discretiser fitted on source-train valid scalar values."""
    v = np.asarray(values_train, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"status": "missing", "reason": "no_source_train_values",
                "edges": None, "mode": None}
    uniq = np.unique(v)
    if uniq.size <= 1:
        return {"status": "constant", "reason": "single_unique_value",
                "unique_values": uniq.tolist(), "edges": None,
                "mode": "constant"}
    if uniq.size <= 5:
        return {"status": "ok", "mode": "preserve_raw_categories",
                "raw_values": [float(x) for x in uniq.tolist()],
                "edges": None,
                "note": "unique values <=5 retained as original categories"}
    qs = np.quantile(v, [0.2, 0.4, 0.6, 0.8])
    edges = []
    for e in qs:
        if not edges or e > edges[-1] + 1e-15:
            edges.append(float(e))
    # Ensure at least two bins; duplicate quantiles merged.
    return {
        "status": "ok", "mode": "five_quantile_bins",
        "edges": edges,
        "quantile_fit": "source_train_five_quantiles_duplicate_edges_merged",
        "n_bins": int(len(edges) + 1),
        "source_train_n_valid": int(v.size),
        "source_train_n_unique": int(uniq.size),
    }


def transform_numeric_quantizer(q: dict, values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    out = np.full(vals.shape, -1, dtype=np.int64)
    finite = np.isfinite(vals)
    if q.get("status") != "ok" or not np.any(finite):
        return out
    if q.get("mode") == "preserve_raw_categories":
        raw = np.asarray(q["raw_values"], dtype=np.float64)
        for i, rv in enumerate(raw):
            out[finite & (vals == rv)] = i
        return out
    edges = np.asarray(q["edges"], dtype=np.float64)
    bins = np.searchsorted(edges, vals[finite], side="right")
    out[finite] = bins.astype(np.int64)
    return out


# ---------------------------------------------------------------------------
# Output / plotting helpers
# ---------------------------------------------------------------------------
def _write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        if fieldnames:
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=list(fieldnames)).writeheader()
        return
    fields = list(fieldnames or rows[0].keys())
    seen = set(fields)
    if fieldnames is None:
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    fields.append(k)
                    seen.add(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def _write_scatter_figures(out_dir, coords, labels, class_names, title,
                           prefix="pca_scatter"):
    """Write simple SVG + PNG scatter with PIL if available (no matplotlib)."""
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    svg_path = os.path.join(fig_dir, f"{prefix}.svg")
    png_path = os.path.join(fig_dir, f"{prefix}.png")
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels[:len(coords)] if len(labels) >= len(coords)
                        else np.full(len(coords), -1))
    W, H = 640, 480
    if coords.ndim != 2 or coords.shape[0] == 0:
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" ' \
              f'height="{H}"><text x="20" y="40">{title} ' \
              f'(insufficient data)</text></svg>'
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg)
        return {"svg": svg_path, "png": None,
                "status": "insufficient_data"}
    if coords.shape[1] == 1:
        coords = np.concatenate([coords, np.zeros_like(coords)], axis=1)
    minv = coords.min(axis=0)
    maxv = coords.max(axis=0)
    rng = np.where(maxv - minv > 1e-12, maxv - minv, 1.0)
    xs = 50 + (coords[:, 0] - minv[0]) / rng[0] * (W - 100)
    ys = H - 50 - (coords[:, 1] - minv[1]) / rng[1] * (H - 100)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
               "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" '
        f'height="{H}">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="20" y="24" font-size="14">{title}</text>',
    ]
    for i in range(len(xs)):
        lab = int(labels[i])
        col = palette[lab % len(palette)] if lab >= 0 else "#cccccc"
        svg_parts.append(
            f'<circle cx="{xs[i]:.1f}" cy="{ys[i]:.1f}" r="4" '
            f'fill="{col}" opacity="0.85"/>')
    for k, cname in enumerate(class_names):
        svg_parts.append(
            f'<rect x="{20 + k * 110}" y="{H - 22}" width="10" height="10" '
            f'fill="{palette[k % len(palette)]}"/>')
        svg_parts.append(
            f'<text x="{34 + k * 110}" y="{H - 12}" font-size="11">'
            f'{cname}</text>')
    svg_parts.append("</svg>")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_parts))
    png_ok = False
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        d.text((20, 10), title, fill="black")
        for i in range(len(xs)):
            lab = int(labels[i])
            if lab >= 0:
                c = palette[lab % len(palette)].lstrip("#")
                rgb = tuple(int(c[j:j + 2], 16) for j in (0, 2, 4))
            else:
                rgb = (200, 200, 200)
            d.ellipse([xs[i] - 4, ys[i] - 4, xs[i] + 4, ys[i] + 4],
                      fill=rgb)
        img.save(png_path)
        png_ok = True
    except Exception:
        png_ok = False
    return {"svg": svg_path, "png": png_path if png_ok else None,
            "status": "ok"}


def _write_composition_bar_figure(out_dir, counts, class_names, title,
                                  prefix="cluster_task_composition"):
    """Simple stacked bar SVG/PNG for cluster x action composition."""
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    svg_path = os.path.join(fig_dir, f"{prefix}.svg")
    png_path = os.path.join(fig_dir, f"{prefix}.png")
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[0] == 0:
        return {"svg": None, "png": None, "status": "insufficient_data"}
    K = counts.shape[0]
    W, H = 640, 420
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
               "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    row_sums = counts.sum(axis=1, keepdims=True)
    props = np.divide(counts, np.where(row_sums > 0, row_sums, 1.0))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" '
           f'height="{H}">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="20" y="24" font-size="14">{title}</text>']
    bar_w = (W - 150) / max(1, K)
    for k in range(K):
        y = 50
        h_total = H - 110
        for c in range(counts.shape[1]):
            h = props[k, c] * h_total
            col = palette[c % len(palette)]
            x0 = 80 + k * bar_w
            svg.append(
                f'<rect x="{x0:.1f}" y="{y:.1f}" width="{bar_w*0.8:.1f}" '
                f'height="{h:.1f}" fill="{col}"/>')
            y += h
        svg.append(
            f'<text x="{80 + k * bar_w:.1f}" y="{H - 50}" font-size="11">'
            f'C{k}</text>')
    for c, cname in enumerate(class_names):
        svg.append(
            f'<rect x="{20 + c * 110}" y="{H - 24}" width="10" '
            f'height="10" fill="{palette[c % len(palette)]}"/>')
        svg.append(
            f'<text x="{34 + c * 110}" y="{H - 14}" font-size="10">'
            f'{cname}</text>')
    svg.append("</svg>")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))
    png_ok = False
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        for k in range(K):
            y = 20
            for c in range(counts.shape[1]):
                h = props[k, c] * (H - 70)
                col = palette[c % len(palette)].lstrip("#")
                rgb = tuple(int(col[j:j + 2], 16) for j in (0, 2, 4))
                x0 = 80 + k * bar_w
                d.rectangle([x0, y, x0 + bar_w * 0.8, y + h], fill=rgb)
                y += h
        img.save(png_path)
        png_ok = True
    except Exception:
        png_ok = False
    return {"svg": svg_path, "png": png_path if png_ok else None,
            "status": "ok"}


# ---------------------------------------------------------------------------
# Main fold information-space analysis
# ---------------------------------------------------------------------------
def _hash_ids(ids):
    blob = json.dumps([str(x) for x in ids], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_info_space_fold(out_dir: str, *, fold_id: int, split_spec: dict,
                        cache, feature_entries: list[dict],
                        treatment_scope: str = "stage1_N0",
                        seed: int = 0, k_main: int = 5,
                        k_sensitivity=(3, 10)):
    """Run info-space analysis for one fold on Stage-1 frozen embeddings.

    ``feature_entries`` is a list of dicts with keys:
      component_id, treatment_id, embedding_by_side (dict side -> array),
      ids_by_side (dict side -> list instance_id), global_index_by_side.
    For Stage1 each entry is N0; for before/after feature files the caller can
    supply separate entries with ``branch`` ('before'/'after').
    """
    os.makedirs(out_dir, exist_ok=True)
    fold = next(f for f in split_spec["folds"]
                if int(f["fold"]) == int(fold_id))
    classes = list(split_spec["classes"])
    # Global metadata indexed by global_index for all cache rows.
    meta = cache.meta
    n_all = len(cache.instances)
    gid_to_idx = {i: i for i in range(n_all)}
    inst_ids = [str(x) for x in meta["instance_id"].tolist()]
    subj = [str(x) for x in meta["subject"].tolist()]
    class_name = [str(x) for x in meta["class_name"].tolist()]
    y_all = [int(v) for v in meta["y"].tolist()]
    # Source train global indices (from split)
    train_g = [int(i) for i in fold["train_indices"]]
    val_g = [int(i) for i in fold["val_indices"]]
    test_g = [int(i) for i in fold["test_indices"]]
    scope_samples = {
        "source_val": val_g,
        "cross_test": test_g,
    }
    split_hash = split_spec.get("split_hash")
    task_version = split_spec.get("task_version")
    # Node registry / status / labels: per node, arrays over all global idx
    # with -1 missing.  Categories preserve original class names/IDs.
    node_registry = OrderedDict()
    node_status_rows = []
    discrete_rows = []
    node_labels = {}  # node_id -> {'kind':..., 'labels': np.int64 n_all,
                      # 'class_names':..., 'status':...}
    pca_outputs = {}
    quantizer_outputs = {}

    def register_node(node_id, node_type, semantics, unit, fit_unit,
                      observed_unit, status="ok", reason=None):
        node_registry[node_id] = {
            "node_id": node_id,
            "node_type": node_type,
            "semantics": semantics,
            "unit": unit,
            "fit_unit": fit_unit,
            "observed_unit": observed_unit,
            "status": status,
            "reason": reason,
            "task_version": task_version,
        }

    # Task node
    action_labels = np.full(n_all, -1, dtype=np.int64)
    for i in range(n_all):
        action_labels[i] = classes.index(class_name[i]) \
            if class_name[i] in classes else -1
    node_labels["target:action_Y"] = {
        "kind": "category", "labels": action_labels,
        "class_names": classes, "status": "ok",
        "semantics": "MovePort 4-class posture condition label",
        "unit": "class", "fit_unit": "instance",
        "observed_unit": "complete trial instance",
    }
    register_node("target:action_Y", "target_task",
                  "final action label Y", "class", "class", "class")
    # Subject node (source_val meaningful; cross_test single identity)
    subjects_sorted = sorted(set(subj),
                             key=lambda s: int(str(s).lstrip("S"))
                             if str(s).lstrip("S").isdigit() else 999)
    subj_labels = np.array([subjects_sorted.index(s) for s in subj],
                           dtype=np.int64)
    node_labels["target:subject_S"] = {
        "kind": "category", "labels": subj_labels,
        "class_names": subjects_sorted, "status": "ok",
        "semantics": "subject identity S among source-domain subjects; "
                     "outer test identity constant",
        "unit": "class", "fit_unit": "subject",
        "observed_unit": "subject",
    }
    register_node("target:subject_S", "target_identity",
                  "subject identity S (source_val analysis)",
                  "class", "subject", "subject")
    # Physical scalar nodes from refs
    phys_targets = ["total_power_A_tot", "rms_mean_active_channel",
                    "peak_to_rms_mean_active",
                    "left_right_asym_mean_muscle"]
    for tname in phys_targets:
        if tname not in cache.refs:
            continue
        vals = np.asarray(cache.refs[tname], dtype=np.float64)
        if vals.ndim > 1:
            vals = vals.reshape(len(vals), -1)[:, 0]
        fit_finite = [float(vals[i]) for i in train_g
                      if np.isfinite(vals[i])]
        q = fit_numeric_quantizer(np.asarray(fit_finite))
        node_id = f"physical:{tname}"
        if q["status"] == "ok":
            lab = transform_numeric_quantizer(q, vals)
            n_missing = int(np.sum(~np.isfinite(vals)))
            status = "ok"
            reason = None
            if n_missing:
                reason = f"missing_values_excluded_count={n_missing}"
            if q["mode"] == "preserve_raw_categories":
                cnames = [str(x) for x in q["raw_values"]]
            else:
                cnames = [f"bin_{j}" for j in range(
                    int(q.get("n_bins", len(q["edges"]) + 1)))]
            node_labels[node_id] = {
                "kind": "numeric_discretized", "labels": lab,
                "class_names": cnames, "status": "ok",
                "quantizer": q,
            }
            quantizer_outputs[node_id] = q
            register_node(node_id, "physical_attribute",
                          f"complete-trial physical attribute {tname}",
                          "source unit", "instance", "instance")
            node_status_rows.append({
                "node": node_id, "kind": "numeric_discretized",
                "status": status, "reason": reason,
                "n_available": int(np.sum(lab >= 0)),
                "n_total": int(n_all),
                "fit_n": len(fit_finite), "scope": "all_fold_rows",
                "n_bins": len(cnames),
            })
        else:
            node_labels[node_id] = {
                "kind": "numeric_discretized",
                "labels": np.full(n_all, -1, dtype=np.int64),
                "class_names": [], "status": q["status"],
                "quantizer": q,
            }
            quantizer_outputs[node_id] = q
            register_node(node_id, "physical_attribute",
                          f"complete-trial physical attribute {tname}",
                          "source unit", "instance", "instance",
                          status=q["status"], reason=q.get("reason"))
            node_status_rows.append({
                "node": node_id, "kind": "numeric_discretized",
                "status": q["status"], "reason": q.get("reason"),
                "n_available": 0, "n_total": int(n_all),
                "fit_n": len(fit_finite), "scope": "all_fold_rows",
                "n_bins": 0,
            })

    # Component cluster nodes from feature entries
    for fe in feature_entries:
        cid = fe.get("component_id")
        tid = fe.get("treatment_id", "N0")
        branch = fe.get("branch", "before")
        prefix = "enc" if (tid == "N0" and branch in ("before", "after")) \
            else f"postproc:{tid}:{branch}"
        # Build global_index -> embedding map from sides
        emb_map = {}
        for side in ("train", "val", "test"):
            ids = fe.get("ids_by_side", {}).get(side, [])
            gis = fe.get("global_index_by_side", {}).get(side, [])
            arr = fe.get("embedding_by_side", {}).get(side)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=np.float64)
            for j, (iid, gi) in enumerate(zip(ids, gis)):
                emb_map[int(gi)] = arr[j]
        # Fit PCA on source-train available rows
        tr_g = sorted([g for g in train_g if g in emb_map])
        node_enc = f"enc:{cid}:{tid}:{branch}"
        if len(tr_g) < 2:
            pca = {"status": "insufficient_data",
                   "reason": f"n_source_train={len(tr_g)}<2", "d95": None}
        else:
            Xtr = np.stack([emb_map[g] for g in tr_g], axis=0)
            pca = fit_pca_full_svd(Xtr)
        pca_outputs[node_enc] = pca
        register_node(
            node_enc, "encoding_object",
            f"frozen {branch} embedding of component {cid} treatment {tid}",
            "latent_dim", "instance", "instance",
            status=pca.get("status", "invalid"),
            reason=pca.get("reason"))
        node_status_rows.append({
            "node": node_enc, "kind": "pca_encoding",
            "status": pca.get("status"), "reason": pca.get("reason"),
            "n_available": len(emb_map), "n_total": int(n_all),
            "fit_n": len(tr_g), "scope": "all_fold_rows",
            "n_bins": None,
        })
        # PCA coordinates / quantizers outputs saved later
        if pca.get("status") == "ok":
            all_g = sorted(emb_map.keys())
            Xall = np.stack([emb_map[g] for g in all_g], axis=0)
            coords = transform_pca(pca, Xall)
            proj_dir = os.path.join(out_dir, "pca", node_enc.replace(":", "_"))
            os.makedirs(proj_dir, exist_ok=True)
            np.savez(os.path.join(proj_dir, "projections.npz"),
                     global_index=np.asarray(all_g, dtype=np.int64),
                     coords=coords.astype(np.float32),
                     explained_variance_ratio=np.asarray(
                         pca["explained_variance_ratio"], dtype=np.float64))
            SD.write_json(os.path.join(proj_dir, "pca.json"), {
                "node": node_enc,
                "status": "ok",
                "fit_global_indices": tr_g,
                "mean": pca["mean"].tolist(),
                "components": pca["components"].tolist(),
                "singular_values": pca["singular_values"].tolist(),
                "explained_variance": pca["explained_variance"].tolist(),
                "explained_variance_ratio":
                    pca["explained_variance_ratio"].tolist(),
                "cumulative_explained_variance_ratio":
                    pca["cumulative_explained_variance_ratio"].tolist(),
                "d95": int(pca["d95"]),
                "method": pca["method"],
            })
        # K-means clusters k main + sensitivity
        ks = [int(k_main)] + [int(k) for k in k_sensitivity if
                              int(k) != int(k_main)]
        for k in ks:
            km = fit_kmeans_pca95(
                pca, np.stack([emb_map[g] for g in tr_g], axis=0), k,
                seed=seed) if pca.get("status") == "ok" else {
                    "status": pca.get("status"), "reason": "pca_unavailable",
                    "k": k, "accepted_k": None}
            node_id = f"cluster:{cid}:{tid}:{branch}:k{k}"
            qrec = {kk: vv for kk, vv in km.items() if kk != "_model"}
            qrec["pca_fit_global_indices"] = tr_g
            qrec["node"] = node_id
            quantizer_outputs[node_id] = qrec
            if km.get("status") == "ok":
                all_g = sorted(emb_map.keys())
                Xall = np.stack([emb_map[g] for g in all_g], axis=0)
                cl = predict_kmeans(km, pca, Xall)
                labels = np.full(n_all, -1, dtype=np.int64)
                for g, c in zip(all_g, cl):
                    labels[g] = int(c)
                node_labels[node_id] = {
                    "kind": "component_cluster", "labels": labels,
                    "class_names": [f"k{k}_c{c}" for c in range(k)],
                    "status": "ok", "k": k,
                    "component_id": cid, "treatment_id": tid,
                    "branch": branch,
                }
                n_occ = len(set(int(x) for x in cl.tolist()))
                node_status_rows.append({
                    "node": node_id, "kind": "component_cluster",
                    "status": "ok",
                    "reason": None if n_occ == k else
                              f"occupied_clusters={n_occ}<k={k}",
                    "n_available": len(all_g), "n_total": int(n_all),
                    "fit_n": len(tr_g), "scope": "all_fold_rows",
                    "n_bins": k,
                })
                register_node(
                    node_id, "encoding_cluster",
                    f"k-means (k={k}, PCA95) cluster of frozen encoder "
                    f"embedding of {cid}/{tid}/{branch}; cluster IDs are "
                    f"unordered category labels", "cluster", "instance",
                    "instance", status="ok")
            else:
                node_labels[node_id] = {
                    "kind": "component_cluster",
                    "labels": np.full(n_all, -1, dtype=np.int64),
                    "class_names": [], "status": km.get("status"),
                    "k": k, "component_id": cid,
                    "treatment_id": tid, "branch": branch,
                }
                node_status_rows.append({
                    "node": node_id, "kind": "component_cluster",
                    "status": km.get("status"), "reason": km.get("reason"),
                    "n_available": 0, "n_total": int(n_all),
                    "fit_n": len(tr_g), "scope": "all_fold_rows",
                    "n_bins": k,
                })
                register_node(
                    node_id, "encoding_cluster",
                    f"k-means (k={k}, PCA95) cluster of {cid}/{tid}/{branch}",
                    "cluster", "instance", "instance",
                    status=km.get("status"), reason=km.get("reason"))
            qdir = os.path.join(out_dir, "quantizers",
                                node_id.replace(":", "_").replace("/", "_"))
            os.makedirs(qdir, exist_ok=True)
            SD.write_json(os.path.join(qdir, "quantizer.json"), qrec)
    # Also save PCA projections for physical? physical are scalar bins saved.
    for node_id, q in quantizer_outputs.items():
        if node_id.startswith("physical:"):
            qdir = os.path.join(out_dir, "quantizers",
                                node_id.replace(":", "_"))
            os.makedirs(qdir, exist_ok=True)
            SD.write_json(os.path.join(qdir, "quantizer.json"), q)

    # ---- sample_index.csv (fold rows) ----
    sample_rows = []
    for i in range(n_all):
        sample_rows.append({
            "dataset": SPECS.DATASET,
            "fold": int(fold_id),
            "task_version": task_version,
            "split_hash": split_hash,
            "global_index": int(i),
            "instance_id": inst_ids[i],
            "subject": subj[i],
            "class_name": class_name[i],
            "label_id": int(y_all[i]),
            "split_side": ("train" if i in set(train_g) else
                           "val" if i in set(val_g) else
                           "test" if i in set(test_g) else "out_of_fold_scope"),
            "scope_train": int(i in set(train_g)),
            "scope_source_val": int(i in set(val_g)),
            "scope_cross_test": int(i in set(test_g)),
        })
    _write_csv(os.path.join(out_dir, "sample_index.csv"), sample_rows)

    # ---- discrete_labels.csv (all fold rows, all nodes, main scopes) ----
    for node_id, rec in node_labels.items():
        labels = rec["labels"]
        for i in range(n_all):
            if i not in set(train_g) and i not in set(val_g) and \
                    i not in set(test_g):
                continue
            scope = ("train" if i in set(train_g) else
                     "val" if i in set(val_g) else "test")
            # scope naming for evaluation: source_val / cross_test
            eval_scope = {"train": "source_train", "val": "source_val",
                          "test": "cross_test"}[scope]
            qval = int(labels[i])
            cname = (rec["class_names"][qval]
                     if 0 <= qval < len(rec["class_names"]) else None)
            discrete_rows.append({
                "dataset": SPECS.DATASET,
                "fold": int(fold_id),
                "split_hash": split_hash,
                "scope": eval_scope,
                "node": node_id,
                "node_kind": rec["kind"],
                "global_index": int(i),
                "sample_key": inst_ids[i],
                "k": rec.get("k"),
                "Q": qval if qval >= 0 else None,
                "class_name": cname,
                "status": "ok" if qval >= 0 else
                          rec.get("status", "missing"),
            })
    _write_csv(os.path.join(out_dir, "discrete_labels.csv"), discrete_rows)

    # ---- relations per scope ----
    pair_rows, anchor_rows, state_rows, coverage_rows = [], [], [], []
    for scope_name, eval_g in scope_samples.items():
        eval_g = sorted(int(x) for x in eval_g)
        # Subset labels to eval indices in canonical order
        node_ids = list(node_labels.keys())
        labels_in_scope = {}
        for nid in node_ids:
            rec = node_labels[nid]
            labels_in_scope[nid] = np.asarray(
                [rec["labels"][g] if 0 <= g < n_all else -1
                 for g in eval_g], dtype=np.int64)
        # node status / coverage per scope
        for nid in node_ids:
            rec = node_labels[nid]
            lab = labels_in_scope[nid]
            n_avail = int(np.sum(lab >= 0))
            n_occ = int(len(set(int(x) for x in lab[lab >= 0].tolist())))
            st = rec.get("status", "ok")
            reason = None
            if st == "ok" and n_avail == 0:
                st = "unavailable_in_scope"
                reason = "no_available_samples_in_scope"
            elif st == "ok" and n_occ < 2:
                reason = f"constant_in_scope_occupied={n_occ}"
            coverage_rows.append({
                "dataset": SPECS.DATASET, "fold": int(fold_id),
                "split_hash": split_hash, "scope": scope_name,
                "node": nid, "node_kind": rec["kind"],
                "n_scope_samples": int(len(eval_g)),
                "n_available": int(n_avail),
                "occupied_classes": int(n_occ),
                "status": st, "reason": reason,
            })
        support_id = f"fold{int(fold_id)}:{scope_name}:{_hash_ids(eval_g)[:16]}"
        # all ordered pairs including self for estimator/self-relation; keep
        # full set (node count modest) so task anchor/task composition have
        # complete support.
        for src in node_ids:
            for tgt in node_ids:
                r = relation_scores(labels_in_scope[src],
                                    labels_in_scope[tgt])
                row = {
                    "dataset": SPECS.DATASET,
                    "fold": int(fold_id),
                    "task_version": task_version,
                    "scope": scope_name,
                    "source_node": src,
                    "target_node": tgt,
                    "k_source": node_labels[src].get("k"),
                    "k_target": node_labels[tgt].get("k"),
                    "n_source_available": r["n_source_available"],
                    "n_target_available": r["n_target_available"],
                    "n_pair": r["n_pair"],
                    "n_recordings": r["n_pair"],
                    "n_subjects": int(len(set(
                        subj[eval_g[j]] for j, g in enumerate(eval_g)
                        if (labels_in_scope[src][j] >= 0 and
                            labels_in_scope[tgt][j] >= 0)))),
                    "n_reference_units": 0,
                    "occupied_source_classes":
                        r["occupied_source_classes"],
                    "occupied_target_classes":
                        r["occupied_target_classes"],
                    "H_source_bits": r["H_source_bits"],
                    "H_target_bits": r["H_target_bits"],
                    "I_bits": r["I_bits"],
                    "expected_I_bits": r["expected_I_bits"],
                    "expected_F": r["expected_F"],
                    "F": r["F"],
                    "C": r["C"],
                    "status": r["status"],
                    "reason": r["reason"],
                    "split_hash": split_hash,
                    "support_id": support_id,
                    "is_self_pair": bool(src == tgt),
                }
                pair_rows.append(row)
                if tgt == "target:action_Y" or src == "target:action_Y":
                    anchor_rows.append(dict(row))
                if r["status"] != "ok":
                    state_rows.append({
                        "dataset": SPECS.DATASET, "fold": int(fold_id),
                        "split_hash": split_hash, "scope": scope_name,
                        "source_node": src, "target_node": tgt,
                        "status": r["status"], "reason": r["reason"],
                        "n_pair": r["n_pair"],
                        "source_node_status": node_labels[src].get(
                            "status"),
                        "target_node_status": node_labels[tgt].get(
                            "status"),
                    })
        # ---- cluster x action composition for main clusters ----
        comp_rows = []
        ylab = classes
        for nid in node_ids:
            if not nid.startswith("cluster:") or not nid.endswith(
                    f":k{k_main}"):
                continue
            lab = labels_in_scope[nid]
            a_lab = labels_in_scope["target:action_Y"]
            mask = (lab >= 0) & (a_lab >= 0)
            if not np.any(mask):
                continue
            cl = lab[mask]
            ac = a_lab[mask]
            occ_cl = sorted(set(int(x) for x in cl.tolist()))
            occ_ac = sorted(set(int(x) for x in ac.tolist()))
            for c in occ_cl:
                row_sum = int(np.sum(cl == c))
                for a in occ_ac:
                    cnt = int(np.sum((cl == c) & (ac == a)))
                    col_sum = int(np.sum(ac == a))
                    comp_rows.append({
                        "dataset": SPECS.DATASET, "fold": int(fold_id),
                        "split_hash": split_hash, "scope": scope_name,
                        "node": nid, "cluster": int(c),
                        "cluster_label": f"k{k_main}_c{c}",
                        "action_id": int(a),
                        "action_name": classes[a] if a < len(classes)
                        else str(a),
                        "count": cnt,
                        "cluster_total": row_sum,
                        "row_fraction": cnt / row_sum if row_sum > 0
                        else None,
                        "action_total": col_sum,
                        "col_fraction": cnt / col_sum if col_sum > 0
                        else None,
                        "n_total": int(np.sum(mask)),
                    })
        # store composition counts for figure (first main component)
        if comp_rows and scope_name == "source_val":
            first_node = comp_rows[0]["node"]
            sub = [r for r in comp_rows if r["node"] == first_node]
            mat = np.zeros((k_main, len(classes)), dtype=np.float64)
            for r in sub:
                mat[int(r["cluster"]), int(r["action_id"])] = r["count"]
            comp_fig = _write_composition_bar_figure(
                out_dir, mat, classes,
                f"fold {fold_id} {scope_name}: {first_node} cluster x action")
            pca_fig = None
            # common field reference PCA figure using first encoding node
            ref_nodes = [n for n in pca_outputs if n.startswith("enc:")]
            if ref_nodes:
                ref = ref_nodes[0]
                proj = pca_outputs.get(ref)
                fig_pca = {"status": "not_generated"}
                # generate from saved projections if available
                pth = os.path.join(
                    out_dir, "pca", ref.replace(":", "_"),
                    "projections.npz")
                if os.path.exists(pth) and proj.get("status") == "ok":
                    z = np.load(pth)
                    gis = z["global_index"]
                    coords2 = z["coords"][:, :2]
                    labs = np.asarray([action_labels[g] for g in gis])
                    fig_pca = _write_scatter_figures(
                        out_dir, coords2, labs, classes,
                        f"fold {fold_id} {scope_name}: {ref} PCA (PC1/PC2)",
                        prefix="pca_scatter_common_field")
                pca_fig = fig_pca
    _write_csv(os.path.join(out_dir, "pair_relations.csv"), pair_rows)
    _write_csv(os.path.join(out_dir, "task_anchor_relations.csv"),
               anchor_rows)
    _write_csv(os.path.join(out_dir, "state_relations.csv"), state_rows)
    _write_csv(os.path.join(out_dir, "coverage.csv"), coverage_rows)
    _write_csv(os.path.join(out_dir, "cluster_task_composition.csv"),
               comp_rows if 'comp_rows' in locals() else [])
    # node_status.csv
    _write_csv(os.path.join(out_dir, "node_status.csv"), node_status_rows)
    # node_registry.json
    SD.write_json(os.path.join(out_dir, "node_registry.json"), {
        "schema": "emg_sequence_info_space_node_registry/v1",
        "dataset": SPECS.DATASET,
        "fold": int(fold_id),
        "task_version": task_version,
        "nodes": list(node_registry.values()),
        "node_semantics_note": (
            "physical objects, adapted components, frozen encoding nodes, "
            "post-treatment nodes, target Y, identity S and physical "
            "attributes have distinct node IDs and semantics"),
    })
    # relation_edges.csv combining formula, label and statistical edges
    edges = []
    for r in anchor_rows:
        edges.append({
            "dataset": SPECS.DATASET, "fold": int(fold_id),
            "scope": r["scope"], "edge_source": "statistical_relation",
            "source_node": r["source_node"], "target_node": r["target_node"],
            "direction": "source_to_target",
            "score_name": "C", "score_value": r["C"],
            "F": r["F"], "expected_F": r["expected_F"],
            "support_id": r["support_id"], "status": r["status"],
            "reason": r["reason"],
            "note": "discrete fixed-marginal relation; not a physical "
                    "derivation edge",
        })
    # formula edges (native operator relations) recorded separately
    formula_edges = [
        ("r_mu_x", "wave.raw", "mean.mu+wave.centered",
         "r_c=mu_c+x_c"),
        ("x_a_u", "wave.centered", "amp.a*wave.u", "x_c=a_c*u_c"),
        ("p_A_q", "spec.p", "amp.A*spec.q", "p_c=A_c*q_c"),
        ("p_Atot_pi_q", "spec.p", "coord.A_tot*coord.pi*spec.q",
         "p_c=A_tot*pi_c*q_c"),
        ("e_xi_to_x", "wave.centered", "env.e+env.xi",
         "x=e_eps*xi"),
        ("A_from_LR_UD", "amp.A", "coord.LR_sum+coord.LR_diff",
         "A_L=(U+D)/2, A_R=(U-D)/2"),
        ("x_group_left_split", "wave.centered",
         "wave.group_left+wave.complement_left", "x=x_Omega+x_notOmega"),
    ]
    for eid, tgt, srcs, formula in formula_edges:
        edges.append({
            "dataset": SPECS.DATASET, "fold": int(fold_id),
            "scope": "native_operator_definition", "edge_source":
                "physical_formula_operator", "source_node": srcs,
            "target_node": tgt, "direction": "source_to_target",
            "score_name": "exact_native_identity_verified_in_operator_checks",
            "score_value": None, "F": None, "expected_F": None,
            "support_id": None, "status": "operator_identity",
            "reason": None, "formula": formula,
            "note": "native float64 identity checked on complete trial "
                    "before adaptation",
        })
    _write_csv(os.path.join(out_dir, "relation_edges.csv"), edges)
    # before_after_relations.csv placeholder; filled by runner if available
    ba_path = os.path.join(out_dir, "before_after_relations.csv")
    if not os.path.exists(ba_path):
        _write_csv(ba_path, [], fieldnames=[
            "dataset", "fold", "scope", "component_id", "treatment_id",
            "before_node", "after_node", "source_node", "target_node",
            "n_pair", "F", "expected_F", "C", "status", "reason"])
    # config / manifest
    SD.write_json(os.path.join(out_dir, "config.json"), {
        "schema": "emg_sequence_info_space_config/v1",
        "dataset": SPECS.DATASET, "fold": int(fold_id),
        "task_version": task_version, "split_hash": split_hash,
        "seed": int(seed),
        "pca": {
            "centering": "source_train_mean_centered",
            "svd": "numpy.linalg.svd full", "scaling": None,
            "whitening": False, "l2_normalization": False,
            "d95_rule": "minimal dim with cumulative explained variance "
                        ">=0.95",
            "fit_scope": "source_train only; frozen for evaluation",
        },
        "kmeans": {
            "k_main": int(k_main), "k_sensitivity": [
                int(x) for x in k_sensitivity],
            "init": "k-means++", "n_init": 50, "max_iter": 300,
            "tol": 1e-4, "random_state": int(seed),
            "algorithm": "lloyd", "input_space": "PCA95",
            "no_implicit_k_reduction": True,
        },
        "discretization": {
            "categories": "preserve original class labels; action IDs not "
                          "numerically binned",
            "numeric_scalars": "unique<=5 preserve original; otherwise "
                               "source_train five quantiles with duplicate "
                               "boundaries merged",
        },
        "relations": {
            "H_and_I_base": 2,
            "F": "1 - H(Qj|Qi)/H(Qj) = I(Qi;Qj)/H(Qj)",
            "expected_F": "exact hypergeometric fixed-marginal E[I]/H(Qj)",
            "C": "F - expected_F; negative values kept",
            "common_support": "per pair intersection of available samples; "
                              "same support for both entropy terms",
            "not_estimable_values": "empty/null, never zero-filled",
        },
        "scopes": ["source_val", "cross_test"],
        "identity_S_note": "subject S readout/relations analyzed on "
                           "source_val; outer cross_test subject is a single "
                           "identity so S relations there are constant and "
                           "marked not_estimable",
        "matplotlib_available": _has_matplotlib(),
    })
    SD.write_json(os.path.join(out_dir, "manifest.json"), {
        "schema": "emg_sequence_info_space_manifest/v1",
        "dataset": SPECS.DATASET, "fold": int(fold_id),
        "task_version": task_version, "task_card_sha256":
            split_spec.get("task_card_sha256"),
        "split_hash": split_hash, "protocol": split_spec.get("protocol"),
        "real_test_subject":
            (fold.get("held_out_identity") or {}).get("subject"),
        "treatment_scope": treatment_scope,
        "n_nodes": len(node_registry),
        "n_pair_relations": len(pair_rows),
        "n_state_relations": len(state_rows),
        "n_task_anchor_relations": len(anchor_rows),
        "files": [
            "config.json", "manifest.json", "node_registry.json",
            "sample_index.csv", "node_status.csv", "coverage.csv",
            "discrete_labels.csv", "pair_relations.csv",
            "state_relations.csv", "task_anchor_relations.csv",
            "cluster_task_composition.csv", "relation_edges.csv",
            "before_after_relations.csv", "pca/", "quantizers/",
            "figures/",
        ],
        "unimplemented_or_limited": [
            "figures are compact static SVG/PNG scatter and composition "
            "bars; full multi-panel paper figures are not generated",
            "physical static reference / body weight attribute nodes are "
            "absent because MovePort EMG has no registered wear weight or "
            "independent static reference",
            "stage2 before_after_relations rows are computed by the runner "
            "for applied treatment feature caches when available",
        ],
    })
    return {
        "out_dir": out_dir,
        "n_nodes": len(node_registry),
        "n_pair_rows": len(pair_rows),
        "n_anchor_rows": len(anchor_rows),
        "n_state_rows": len(state_rows),
        "scopes": list(scope_samples.keys()),
    }


def _has_matplotlib():
    try:
        import matplotlib  # noqa
        return True
    except Exception:
        return False
