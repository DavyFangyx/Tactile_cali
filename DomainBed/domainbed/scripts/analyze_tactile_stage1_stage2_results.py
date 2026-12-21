#!/usr/bin/env python3
"""Organize and visualize completed Stage-1 / Stage-2 formal results.

Reads only existing aggregate result tables, frozen-encoder embeddings and
protocol metadata (no retraining, no result modification).  Outputs tidy CSV
tables and static figures for four evaluation means:

  probes     linear / MLP readout summaries (task_loso and identity protocols)
  pca        shared PCA of the frozen full-field encoding, attribute overlay
             (action / subject / cluster) and PCA95 k-means clustering
  relations  bidirectional F/C relation scores between discretized nodes and
             linear CKA between frozen object / branch embeddings
  recovery   native pairing recovery summary and encoded-level recovery
             (ridge linear probe from frozen branch embeddings)

Subcommands can be run independently or with ``all``.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
from collections import Counter, OrderedDict

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_DOMAINBED_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _DOMAINBED_ROOT not in sys.path:
    sys.path.insert(0, _DOMAINBED_ROOT)

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_stage1_stage2_analysis as A
from domainbed import tactile_stage1_axis_objects as S1

STAGE1_EVAL_OBJECT_IDS = [
    oid for oid, e in S1.STAGE1_OBJECT_REGISTRY.items()
    if (e.get("status") == "implemented" and e.get("representative"))
    or e.get("status") == "derived_equivalence"]


def _setup_cjk_font():
    """Register an available CJK font so Chinese action names render."""
    from matplotlib import font_manager as fm
    candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    )
    for fp in candidates:
        if not os.path.exists(fp):
            continue
        try:
            fm.fontManager.addfont(fp)
            name = fm.FontProperties(fname=fp).get_name()
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
        except Exception:
            continue
    return None


_CJK_FONT = _setup_cjk_font()

DATASETS = ["TactileSelfAction", "TactileUnderPressureAction",
            "TactileMovePortAction"]
DS_SHORT = {
    "TactileSelfAction": "SelfAction",
    "TactileUnderPressureAction": "UnderPressure",
    "TactileMovePortAction": "MovePort",
}
STAGE1_SUBDIR = os.path.join("experiments", "full_sequence_har",
                             "stage1_axis_formal")
STAGE2_SUBDIR = os.path.join("experiments", "full_sequence_har",
                             "stage2_decoupling_formal")
CACHE_SUBDIR = os.path.join(STAGE1_SUBDIR, "adapted_cache")
DEFAULT_OUT = os.path.join("results_display", "stage1_stage2_analysis")
PROTOCOLS = ("task_loso", "identity_multiaction_pooled")
K_MAIN = 5
K_SENS = ()  # Presentation and future clustering use the fixed main k=5.
SEED = 0
BRANCH_ORDER = ["X", "theta", "R", "joint", "theta_mean", "theta_std"]


# ---------------------------------------------------------------------------
def _root(args):
    return os.path.abspath(args.project_root or SD.DEFAULT_PROJECT_ROOT)


def _out(args, *sub):
    base = os.path.abspath(args.out_dir or os.path.join(
        _root(args), DEFAULT_OUT))
    p = os.path.join(base, *sub)
    os.makedirs(p, exist_ok=True)
    return p


PROTOCOL_MAIN = "task_loso"
PROTOCOL_IDENTITY = "identity_multiaction_pooled"
PROTOCOL_IDENTITY_ACTION = "identity_action"
PROTOCOL_DISPLAY = {
    PROTOCOL_MAIN: "任务口径",
    PROTOCOL_IDENTITY: "身份_多动作汇总",
    PROTOCOL_IDENTITY_ACTION: "身份_分动作",
}


def _display_dirs(args):
    root = os.path.abspath(args.out_dir or os.path.join(
        _root(args), DEFAULT_OUT))
    dirs = {
        "root": root,
        "task_by_dataset": os.path.join(root, "任务口径_分数据集"),
        "identity_pooled": os.path.join(
            root, "身份口径", "身份_多动作汇总"),
        "identity_pooled_by_dataset": os.path.join(
            root, "身份口径", "身份_多动作汇总", "分数据集"),
        "identity_action": os.path.join(
            root, "身份口径", "身份_分动作"),
        "all_folds": os.path.join(root, "全折明细"),
    }
    for p in dirs.values():
        os.makedirs(p, exist_ok=True)
    return dirs


def _proto_dir(dirs, proto):
    if proto == PROTOCOL_MAIN:
        return dirs["root"]
    if proto == PROTOCOL_IDENTITY:
        return dirs["identity_pooled"]
    if proto == PROTOCOL_IDENTITY_ACTION:
        return dirs["identity_action"]
    raise ValueError(proto)


def _proto_ds_dir(dirs, proto, ds):
    if proto == PROTOCOL_MAIN:
        base = dirs["task_by_dataset"]
    elif proto == PROTOCOL_IDENTITY:
        base = dirs["identity_pooled_by_dataset"]
    else:
        raise ValueError(proto)
    p = os.path.join(base, ds)
    os.makedirs(p, exist_ok=True)
    return p


def _safe_name(s):
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_"
                   for ch in str(s))


def _fold_ids(ds, root):
    base = os.path.join(root, STAGE1_SUBDIR, ds)
    if not os.path.isdir(base):
        return []
    folds = []
    for name in os.listdir(base):
        if name.startswith("fold_") and name[5:].isdigit():
            folds.append(int(name[5:]))
    return sorted(folds)


def _protocol_result_path(root, ds, fold, protocol):
    return os.path.join(root, STAGE2_SUBDIR, ds, f"fold_{fold}",
                        "protocols", f"{_safe_name(protocol)}.json")


def _suppress_heavy_imports():
    pass


# ===========================================================================
# 1. probes: linear / MLP readout summaries
# ===========================================================================
def _registry_frame():
    rows = []
    for oid, e in S1.STAGE1_OBJECT_REGISTRY.items():
        rows.append({
            "object_id": oid,
            "name": e.get("name"),
            "symbol": e.get("symbol"),
            "value_branch": e.get("value_branch"),
            "axis": e.get("axis"),
            "operator_family": e.get("operator_family"),
            "statistical_type": e.get("statistical_type"),
            "parent_object_id": e.get("parent_object_id"),
            "unit": e.get("unit"),
            "representative": e.get("representative"),
        })
    return pd.DataFrame(rows)


_PROBE_COLS = [
    "test_ce_mean", "test_accuracy_mean", "U_Q_mean",
    "mlp_test_ce_mean", "mlp_test_accuracy_mean",
    "test_no_input_prior_ce_mean", "test_macro_f1_present_classes_mean",
    "test_class_coverage_fraction_mean",
    "recon_test_relative_l2_error_mean",
]


def _heatmap(ax, mat, row_labels, col_labels, title, cmap="viridis",
             vmin=None, vmax=None, annot=False, fmt="{:.2f}"):
    M = np.asarray(mat, dtype=float)
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8, rotation=30, ha="right")
    ax.set_title(title, fontsize=9)
    if annot:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, fmt.format(M[i, j]), ha="center",
                            va="center", fontsize=6,
                            color="white" if M[i, j] < np.nanmedian(M) else
                            "black")
    return im


def _savefig(fig, base_path):
    fig.savefig(base_path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _safe_numeric(df, col):
    if col not in df.columns:
        return pd.Series([np.nan] * len(df), index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def cmd_probes(args):
    root = _root(args)
    dirs = _display_dirs(args)
    s1_path = os.path.join(root, STAGE1_SUBDIR, "aggregate",
                           "stage1_object_protocol_summary.csv")
    b_path = os.path.join(root, STAGE2_SUBDIR, "aggregate",
                          "stage2_branch_summary.csv")
    p_path = os.path.join(root, STAGE2_SUBDIR, "aggregate",
                          "stage2_pairing_summary.csv")
    s1 = pd.read_csv(s1_path, low_memory=False)
    br = pd.read_csv(b_path, low_memory=False)
    pr = pd.read_csv(p_path, low_memory=False)

    reg = _registry_frame()
    s1 = s1.merge(reg, on="object_id", how="left")
    keep = ["dataset", "protocol_type", "action", "object_id", "name",
            "axis", "operator_family", "statistical_type", "value_branch",
            "parent_object_id", "n_evaluated", "n_distinct_folds"] + \
        [c for c in _PROBE_COLS if c in s1.columns]
    s1_out = s1[keep].copy()
    s1_out["mlp_U_Q"] = (pd.to_numeric(s1_out["test_no_input_prior_ce_mean"],
                                        errors="coerce") -
                         pd.to_numeric(s1_out["mlp_test_ce_mean"],
                                       errors="coerce"))

    bkeep = ["dataset", "protocol_type", "action", "pairing_id",
             "branch_role", "n_evaluated", "n_distinct_folds"] + \
        [c for c in _PROBE_COLS if c in br.columns]
    br_out = br[bkeep].copy()
    br_out["mlp_U_Q"] = (pd.to_numeric(br_out["test_no_input_prior_ce_mean"],
                                        errors="coerce") -
                         pd.to_numeric(br_out["mlp_test_ce_mean"],
                                       errors="coerce"))

    pcols = [c for c in pr.columns if c.startswith(("Delta_", "joint_increment",
                                                    "R_", "X_", "theta_",
                                                    "joint_"))]
    pkeep = ["dataset", "protocol_type", "action", "pairing_id",
             "n_evaluated", "n_distinct_folds"] + pcols
    pr_out = pr[[c for c in pkeep if c in pr.columns]].copy()

    # all-protocol tables -> all_folds/
    s1_out.to_csv(os.path.join(
        dirs["all_folds"], "表_阶段1对象探针_全协议.csv"),
        index=False)
    br_out.to_csv(os.path.join(
        dirs["all_folds"], "表_阶段2分支探针_全协议.csv"),
        index=False)
    pr_out.to_csv(os.path.join(
        dirs["all_folds"], "表_阶段2配对效应_全协议.csv"),
        index=False)

    # mainline task_loso tables -> root
    s1_out[s1_out["protocol_type"] == PROTOCOL_MAIN].to_csv(
        os.path.join(dirs["root"], "表_阶段1对象探针_任务口径.csv"),
        index=False)
    br_out[br_out["protocol_type"] == PROTOCOL_MAIN].to_csv(
        os.path.join(dirs["root"],
                     "表_阶段2分支探针_任务口径.csv"),
        index=False)
    pr_out[pr_out["protocol_type"] == PROTOCOL_MAIN].to_csv(
        os.path.join(dirs["root"],
                     "表_阶段2配对效应_任务口径.csv"),
        index=False)
    # identity protocols
    s1_out[s1_out["protocol_type"] == PROTOCOL_IDENTITY].to_csv(
        os.path.join(dirs["identity_pooled"],
                     "表_阶段1对象探针_身份_多动作汇总.csv"),
        index=False)
    br_out[br_out["protocol_type"] == PROTOCOL_IDENTITY].to_csv(
        os.path.join(
            dirs["identity_pooled"],
            "表_阶段2分支探针_身份_多动作汇总.csv"),
        index=False)
    pr_out[pr_out["protocol_type"] == PROTOCOL_IDENTITY].to_csv(
        os.path.join(
            dirs["identity_pooled"],
            "表_阶段2配对效应_身份_多动作汇总.csv"),
        index=False)
    s1_out[s1_out["protocol_type"] == PROTOCOL_IDENTITY_ACTION].to_csv(
        os.path.join(dirs["identity_action"],
                     "表_阶段1对象探针_身份_分动作.csv"),
        index=False)

    _probes_figures(dirs, s1_out, br_out, pr_out)
    print(json.dumps({"stage": "probe_summaries"}, ensure_ascii=False))


def _ordered_objects(s1_task):
    """Order objects by mean linear U_Q across datasets (descending)."""
    p = s1_task.groupby("object_id")["U_Q_mean"].mean().sort_values(
        ascending=False)
    return list(p.index)


def _probes_figures(dirs, s1, br, pr):
    ds_order = [d for d in DATASETS if d in set(s1["dataset"])]
    ds_labels = [DS_SHORT[d] for d in ds_order]

    for proto in (PROTOCOL_MAIN, PROTOCOL_IDENTITY,
                  PROTOCOL_IDENTITY_ACTION):
        sub = s1[s1["protocol_type"] == proto]
        if sub.empty:
            continue
        if proto == PROTOCOL_IDENTITY_ACTION:
            sub = (sub.groupby(["dataset", "object_id"], as_index=False)
                   .agg({"U_Q_mean": "mean", "test_accuracy_mean": "mean",
                         "mlp_U_Q": "mean",
                         "mlp_test_accuracy_mean": "mean"}))
        rows = _ordered_objects(sub)
        mats = {}
        for key, col in (("U_Q_linear", "U_Q_mean"),
                         ("U_Q_mlp", "mlp_U_Q"),
                         ("acc_linear", "test_accuracy_mean"),
                         ("acc_mlp", "mlp_test_accuracy_mean")):
            piv = sub.pivot_table(index="object_id", columns="dataset",
                                  values=col, aggfunc="mean")
            mat = np.full((len(rows), len(ds_order)), np.nan)
            for i, o in enumerate(rows):
                for j, d in enumerate(ds_order):
                    if o in piv.index and d in piv.columns:
                        mat[i, j] = piv.loc[o, d]
            mats[key] = mat

        fig, axes = plt.subplots(2, 2, figsize=(11, 13))
        for ax, (key, title) in zip(
                axes.ravel(),
                (("U_Q_linear", f"{proto}: linear U_Q"),
                 ("acc_linear", f"{proto}: linear test accuracy"),
                 ("U_Q_mlp", f"{proto}: MLP U_Q"),
                 ("acc_mlp", f"{proto}: MLP test accuracy"))):
            im = _heatmap(ax, mats[key], rows, ds_labels, title,
                          cmap="viridis")
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        fig.tight_layout()
        _savefig(fig, os.path.join(_proto_dir(dirs, proto),
                                   f"图_阶段1对象探针_{PROTOCOL_DISPLAY[proto]}"))

    for proto in (PROTOCOL_MAIN, PROTOCOL_IDENTITY):
        sub = br[(br["protocol_type"] == proto) &
                 (br["branch_role"].isin(["X", "theta", "R", "joint"]))]
        if sub.empty:
            continue
        pairings = sorted(sub["pairing_id"].unique())
        fig, axes = plt.subplots(1, len(ds_order),
                                 figsize=(4.2 * len(ds_order), 5.5))
        if len(ds_order) == 1:
            axes = [axes]
        for ax, d in zip(axes, ds_order):
            pv = sub[sub["dataset"] == d].pivot_table(
                index="pairing_id", columns="branch_role", values="U_Q_mean",
                aggfunc="mean")
            pv = pv.reindex(index=pairings,
                            columns=[c for c in ["X", "theta", "R", "joint"]
                                     if c in pv.columns])
            im = _heatmap(ax, pv.values, list(pv.index), list(pv.columns),
                          f"{DS_SHORT[d]} ({proto}) U_Q linear",
                          cmap="viridis")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        _savefig(fig, os.path.join(_proto_dir(dirs, proto),
                                   f"图_阶段2分支探针_{PROTOCOL_DISPLAY[proto]}"))

    delta_cols = [("Delta_Q_R_vs_X_mean", "Delta R vs X"),
                  ("Delta_Q_theta_given_R_mean", "Delta theta | R"),
                  ("Delta_Q_R_given_theta_mean", "Delta R | theta"),
                  ("Delta_Q_best_mean", "Delta best")]
    for proto in (PROTOCOL_MAIN, PROTOCOL_IDENTITY):
        sub = pr[pr["protocol_type"] == proto]
        if sub.empty:
            continue
        pairings = sorted(sub["pairing_id"].unique())
        fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))
        for ax, (col, title) in zip(axes, delta_cols):
            if col not in sub.columns:
                ax.set_axis_off()
                continue
            pv = sub.pivot_table(index="pairing_id", columns="dataset",
                                 values=col, aggfunc="mean")
            pv = pv.reindex(index=pairings,
                            columns=[d for d in ds_order if d in pv.columns])
            im = _heatmap(ax, pv.values, list(pv.index), ds_labels,
                          f"{proto}: {title}", cmap="RdBu_r")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        _savefig(fig, os.path.join(_proto_dir(dirs, proto),
                                   f"图_阶段2配对效应_{PROTOCOL_DISPLAY[proto]}"))

    t = s1[s1["protocol_type"] == PROTOCOL_MAIN]
    i = s1[s1["protocol_type"] == PROTOCOL_IDENTITY]
    if not t.empty and not i.empty:
        fig, axes = plt.subplots(1, len(ds_order),
                                 figsize=(5.5 * len(ds_order), 5.5))
        if len(ds_order) == 1:
            axes = [axes]
        for ax, d in zip(axes, ds_order):
            td = t[t["dataset"] == d].set_index("object_id")
            idd = i[i["dataset"] == d].set_index("object_id")
            common = sorted(set(td.index) & set(idd.index))
            x = td.loc[common, "U_Q_mean"].astype(float).values
            y = idd.loc[common, "U_Q_mean"].astype(float).values
            ax.scatter(x, y, s=20)
            for o, xi, yi in zip(common, x, y):
                ax.annotate(o, (xi, yi), fontsize=6)
            ax.set_xlabel("task_loso linear U_Q")
            ax.set_ylabel("identity pooled linear U_Q")
            ax.set_title(DS_SHORT[d])
        fig.tight_layout()
        _savefig(fig, os.path.join(dirs["root"],
                                   "图_任务与身份可读性对比"))


# ===========================================================================
# 2. pca# ===========================================================================
# 2. pca: shared PCA / attribute overlay / clustering
# ===========================================================================
def _embeddings_path_stage1(root, ds, fold, protocol, obj):
    return os.path.join(root, STAGE1_SUBDIR, ds, f"fold_{fold}",
                        "checkpoints", _safe_name(protocol), obj,
                        "embeddings.npz")


def _stage1_pca_fold(root, ds, fold, protocol, obj="field.load"):
    path = _embeddings_path_stage1(root, ds, fold, protocol, obj)
    if not os.path.exists(path):
        return None
    return A.load_split_embeddings(path)


def cmd_pca(args):
    root = _root(args)
    dirs = _display_dirs(args)
    records = []
    detail = {}
    for ds in DATASETS:
        folds = _fold_ids(ds, root)
        for proto in PROTOCOLS:
            for fold in folds:
                emb = _stage1_pca_fold(root, ds, fold, proto)
                if emb is None:
                    continue
                train = emb["train"]["emb"]
                pca = A.IS.fit_pca_full_svd(train)
                rec = {"dataset": ds, "protocol": proto, "fold": fold,
                       "object_id": "field.load",
                       "n_train": int(train.shape[0]),
                       "latent_dim": int(train.shape[1]) if train.ndim == 2
                       else None,
                       "pca_status": pca.get("status")}
                if pca.get("status") == "ok":
                    rec["pc1_var_ratio"] = float(
                        pca["explained_variance_ratio"][0])
                    rec["pc2_var_ratio"] = float(
                        pca["explained_variance_ratio"][1]
                        if len(pca["explained_variance_ratio"]) > 1 else
                        np.nan)
                    rec["d95"] = int(pca["d95"])
                    km = A.IS.fit_kmeans_pca95(pca, train, K_MAIN, seed=SEED)
                    rec["kmeans_status"] = km.get("status")
                    rec["kmeans_k"] = K_MAIN
                    rec["kmeans_reason"] = km.get("reason")
                records.append(rec)
                if proto == PROTOCOL_MAIN and fold == 0:
                    detail[ds] = (emb, pca)

    sdf = pd.DataFrame(records)
    sdf.to_csv(os.path.join(dirs["all_folds"],
                            "表_PCA聚类摘要_全折.csv"), index=False)
    sdf[sdf["protocol"] == PROTOCOL_MAIN].to_csv(
        os.path.join(dirs["root"], "表_PCA聚类摘要_任务口径.csv"),
        index=False)
    sdf[sdf["protocol"] == PROTOCOL_IDENTITY].to_csv(
        os.path.join(dirs["identity_pooled"],
                     "表_PCA聚类摘要_身份_多动作汇总.csv"),
        index=False)

    # detail figures for fold 0 task_loso -> task_loso_by_dataset/<ds>/
    for ds, (emb, pca) in detail.items():
        if pca.get("status") != "ok":
            continue
        dd = _proto_ds_dir(dirs, PROTOCOL_MAIN, ds)
        meta_path = os.path.join(root, CACHE_SUBDIR, ds, "cache_meta.json")
        record_meta, _ = A.load_record_meta(meta_path)
        psum = A.load_protocol_summary(
            os.path.join(root, STAGE1_SUBDIR, ds, "fold_0", "protocols",
                         "task_loso.json"))
        classes = psum["classes"]
        all_ids = []
        splits = []
        for s in ("train", "val", "test"):
            all_ids.extend(emb[s]["ids"])
            splits.extend([s] * len(emb[s]["ids"]))
        X = np.concatenate([emb[s]["emb"] for s in ("train", "val", "test")],
                           axis=0)
        coords = A.IS.transform_pca(pca, X)
        y, subj, cnames, snames = A.encode_target_labels(
            all_ids, record_meta, classes)
        d95 = int(pca["d95"])
        km = A.IS.fit_kmeans_pca95(pca, emb["train"]["emb"], K_MAIN,
                                   seed=SEED)
        cl = A.IS.predict_kmeans(km, pca, X) if km.get("status") == "ok" \
            else np.full(len(all_ids), -1, dtype=np.int64)

        kcol = min(d95, coords.shape[1])
        coords_df = pd.DataFrame({
            "dataset": ds,
            "instance_id": all_ids,
            "split": splits,
            "action_label": y,
            "action_name": [cnames[v] if v >= 0 else None for v in y],
            "subject": [snames[v] if v >= 0 else None for v in subj],
            "cluster_k5": cl,
        })
        for j in range(kcol):
            coords_df[f"pc{j+1}"] = coords[:, j]
        coords_df.to_csv(
            os.path.join(dd, "表_PCA坐标_载荷场编码_第0折.csv"), index=False)

        for k in (K_MAIN,) + K_SENS:
            kmk = A.IS.fit_kmeans_pca95(pca, emb["train"]["emb"], k,
                                        seed=SEED)
            if kmk.get("status") != "ok":
                continue
            clk = A.IS.predict_kmeans(kmk, pca, X)
            rows = []
            for c in range(k):
                for ai, an in enumerate(cnames):
                    n = int(np.sum((clk == c) & (y == ai)))
                    if n:
                        rows.append({
                            "dataset": ds, "fold": 0, "k": k,
                            "cluster": c, "action_label": ai,
                            "action_name": an, "count": n,
                            "cluster_total": int(np.sum(clk == c)),
                            "action_total": int(np.sum(y == ai)),
                            "row_share": n / max(1, int(np.sum(clk == c))),
                            "col_share": n / max(1, int(np.sum(y == ai))),
                        })
            pd.DataFrame(rows).to_csv(
                os.path.join(dd,
                             f"表_聚类构成_动作_第0折_k{k}.csv"),
                index=False)

        ev = pca["explained_variance_ratio"]
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        ax = axes[0]
        cmap = plt.get_cmap("tab20")
        for ai, an in enumerate(cnames):
            sel = y == ai
            ax.scatter(coords[sel, 0], coords[sel, 1], s=14,
                       color=cmap(ai % 20), label=str(an)[:12])
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)" if len(ev) > 1 else "PC2")
        ax.set_title(f"{DS_SHORT[ds]} field.load PCA - action (Y)")
        ax.legend(fontsize=5, loc="best", markerscale=1.5,
                  frameon=False, ncol=2)
        ax = axes[1]
        for si, sn in enumerate(snames):
            sel = subj == si
            ax.scatter(coords[sel, 0], coords[sel, 1], s=14,
                       color=cmap(si % 20), label=str(sn))
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
        ax.set_title(f"{DS_SHORT[ds]} field.load PCA - subject (S)")
        ax.legend(fontsize=6, loc="best", frameon=False, ncol=2)
        ax = axes[2]
        for c in range(K_MAIN):
            sel = cl == c
            ax.scatter(coords[sel, 0], coords[sel, 1], s=14,
                       color=cmap(c % 20), label=f"c{c} (n={int(sel.sum())})")
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
        ax.set_title(f"{DS_SHORT[ds]} field.load PCA - kmeans k={K_MAIN} "
                     f"(PCA95 d={d95})")
        ax.legend(fontsize=6, loc="best", frameon=False)
        fig.tight_layout()
        _savefig(fig, os.path.join(dd, "图_PCA属性叠加_载荷场编码_第0折"))

    print(json.dumps({"stage": "pca_cluster"}, ensure_ascii=False))


# ===========================================================================
# 3. relations# ===========================================================================
# 3. relations: F/C and CKA
# ===========================================================================
def _load_meta_for_dataset(root, ds):
    meta_path = os.path.join(root, CACHE_SUBDIR, ds, "cache_meta.json")
    return A.load_record_meta(meta_path)


def _protocol_instance_ids(psummary):
    ids = []
    for s in ("train", "val", "test"):
        for iid in psummary["instance_ids"][s]:
            if iid not in ids:
                ids.append(iid)
    return ids


def _protocol_summary_for(root, ds, fold, protocol):
    p1 = os.path.join(root, STAGE1_SUBDIR, ds, f"fold_{fold}",
                      "protocols", f"{_safe_name(protocol)}.json")
    if not os.path.exists(p1):
        return None
    return A.load_protocol_summary(p1)


def _node_labels_for_fold(root, ds, fold, protocol, record_meta,
                          protocol_summary):
    """Return dict node_id -> (labels ndarray, status/reason, k)."""
    psum = protocol_summary
    ids = _protocol_instance_ids(psum)
    nodes = OrderedDict()
    # target nodes
    action_classes = (psum.get("dataset_action_class_names")
                      or psum["classes"])
    y, s, cnames, snames = A.encode_target_labels(ids, record_meta,
                                                  action_classes)
    nodes["target:action_Y"] = {
        "labels": y, "status": "ok" if (y >= 0).all() else "partial",
        "reason": None, "k": len(cnames), "class_names": cnames}
    nodes["target:subject_S"] = {
        "labels": s, "status": "ok" if (s >= 0).all() else "partial",
        "reason": None, "k": len(snames), "class_names": snames}
    # object nodes
    for oid in STAGE1_EVAL_OBJECT_IDS:
        ep = _embeddings_path_stage1(root, ds, fold, protocol, oid)
        if not os.path.exists(ep):
            nodes[oid] = {"labels": np.full(len(ids), -1, dtype=np.int64),
                          "status": "missing_embeddings",
                          "reason": "no_embeddings_file", "k": None}
            continue
        emb = A.load_split_embeddings(ep)
        lab, meta, pca, km = A.discretize_for_ids(emb, ids, k=K_MAIN,
                                                  seed=SEED)
        nodes[oid] = {
            "labels": lab,
            "status": ("ok" if meta.get("kmeans_status") == "ok" else
                       str(meta.get("kmeans_status"))),
            "reason": meta.get("kmeans_reason") or meta.get("pca_reason"),
            "k": K_MAIN}
    return ids, nodes


def _relation_rows_for_fold(root, ds, fold, protocol, record_meta,
                            protocol_summary):
    ids, nodes = _node_labels_for_fold(root, ds, fold, protocol,
                                      record_meta, protocol_summary)
    node_ids = list(nodes.keys())
    # subject/recording counts on the protocol support (all instances)
    subj_all = [record_meta.get(i, {}).get("subject") for i in ids]
    rec_all = [record_meta.get(i, {}).get("recording_id") for i in ids]
    rows = []
    for src in node_ids:
        q_src = nodes[src]["labels"]
        for tgt in node_ids:
            if src == tgt:
                continue
            q_tgt = nodes[tgt]["labels"]
            r = A.relation_score_row(q_src, q_tgt)
            mask = (np.asarray(q_src) >= 0) & (np.asarray(q_tgt) >= 0)
            n_subj = len({subj_all[i] for i in range(len(ids))
                          if mask[i] and subj_all[i] is not None})
            n_rec = len({rec_all[i] for i in range(len(ids))
                         if mask[i] and rec_all[i] is not None})
            rows.append({
                "dataset": ds, "fold": int(fold), "protocol": protocol,
                "scope": "protocol_instances",
                "source_node": src, "target_node": tgt,
                "k_source": nodes[src].get("k"),
                "k_target": nodes[tgt].get("k"),
                "source_status": nodes[src].get("status"),
                "target_status": nodes[tgt].get("status"),
                "n_pair": r.get("n_pair"),
                "n_subjects": n_subj, "n_recordings": n_rec,
                "occupied_source_classes": r.get("occupied_source_classes"),
                "occupied_target_classes": r.get("occupied_target_classes"),
                "H_source_bits": r.get("H_source_bits"),
                "H_target_bits": r.get("H_target_bits"),
                "I_bits": r.get("I_bits"),
                "expected_I_bits": r.get("expected_I_bits"),
                "F": r.get("F"), "expected_F": r.get("expected_F"),
                "C": r.get("C"), "status": r.get("status"),
                "reason": r.get("reason"),
            })
    return rows, ids, nodes


def _fold_relation_worker(args_tuple):
    root, ds, fold, protocol = args_tuple
    record_meta, _ = _load_meta_for_dataset(root, ds)
    psum = _protocol_summary_for(root, ds, fold, protocol)
    if psum is None:
        return []
    rows, _, _ = _relation_rows_for_fold(root, ds, fold, protocol,
                                         record_meta, psum)
    return rows


def _cka_stage1_fold_worker(args_tuple):
    root, ds, fold, protocol = args_tuple
    out = []
    obj_emb = OrderedDict()
    for oid in STAGE1_EVAL_OBJECT_IDS:
        ep = _embeddings_path_stage1(root, ds, fold, protocol, oid)
        if not os.path.exists(ep):
            continue
        emb = A.load_split_embeddings(ep)
        ids, X = A.concatenate_splits(emb)
        obj_emb[oid] = {"ids": ids, "X": X}
    oids = list(obj_emb.keys())
    # align on common instance ids (should be identical)
    common = None
    for o in oids:
        s = set(obj_emb[o]["ids"])
        common = s if common is None else (common & s)
    common = sorted(common) if common else []
    idx_map = {o: {iid: j for j, iid in enumerate(obj_emb[o]["ids"])}
               for o in oids}
    for a in oids:
        for b in oids:
            if b <= a:
                continue
            ia = [idx_map[a][i] for i in common]
            ib = [idx_map[b][i] for i in common]
            cka = A.linear_cka(obj_emb[a]["X"][ia], obj_emb[b]["X"][ib])
            out.append({"dataset": ds, "fold": int(fold),
                        "protocol": protocol, "node_a": a, "node_b": b,
                        "n_common": len(common), "linear_cka": cka})
    return out


def cmd_relations(args):
    root = _root(args)
    dirs = _display_dirs(args)
    worker = args.workers
    tasks = []
    for ds in DATASETS:
        for fold in _fold_ids(ds, root):
            for proto in PROTOCOLS:
                tasks.append((root, ds, fold, proto))
    if worker > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=worker) as ex:
            fut_kind = {}
            for t in tasks:
                fut_kind[ex.submit(_fold_relation_worker, t)] = "fc"
                fut_kind[ex.submit(_cka_stage1_fold_worker, t)] = "cka"
            fc_all, cka_all = [], []
            done = 0
            for fut in as_completed(fut_kind):
                kind = fut_kind[fut]
                rows = fut.result()
                (fc_all if kind == "fc" else cka_all).append(rows)
                done += 1
                print(json.dumps({"progress": done,
                                  "total": len(fut_kind), "kind": kind}),
                      flush=True)
    else:
        fc_all = [_fold_relation_worker(t) for t in tasks]
        cka_all = [_cka_stage1_fold_worker(t) for t in tasks]

    fc_rows = [r for rows in fc_all for r in rows]
    cka_rows = [r for rows in cka_all for r in rows]
    print(json.dumps({"n_fc_rows": len(fc_rows),
                      "n_cka_rows": len(cka_rows)}, ensure_ascii=False),
          flush=True)

    for proto in PROTOCOLS:
        prow = [r for r in fc_rows if r["protocol"] == proto]
        if not prow:
            continue
        df = pd.DataFrame(prow)
        df.to_csv(os.path.join(dirs["all_folds"],
                               f"表_节点关系FC_逐折_{PROTOCOL_DISPLAY[proto]}.csv"), index=False)
        agg = (df.groupby(["dataset", "source_node", "target_node"],
                          as_index=False)
               .agg(n_folds=("fold", "nunique"),
                    n_ok=("status", lambda s: int((s == "ok").sum())),
                    C_mean=("C", "mean"), C_std=("C", "std"),
                    F_mean=("F", "mean"),
                    expected_F_mean=("expected_F", "mean"),
                    I_bits_mean=("I_bits", "mean"),
                    n_pair_mean=("n_pair", "mean")))
        agg.to_csv(os.path.join(
            _proto_dir(dirs, proto),
            f"表_节点关系FC_{PROTOCOL_DISPLAY[proto]}.csv"), index=False)
        ta = df[(df["source_node"] == "target:action_Y") |
                (df["target_node"] == "target:action_Y")]
        ta.to_csv(os.path.join(dirs["all_folds"],
                               f"表_任务锚点关系_逐折_{PROTOCOL_DISPLAY[proto]}.csv"),
                  index=False)
        taa = (ta.groupby(["dataset", "source_node", "target_node"],
                          as_index=False)
               .agg(n_folds=("fold", "nunique"),
                    n_ok=("status", lambda s: int((s == "ok").sum())),
                    C_mean=("C", "mean"), C_std=("C", "std"),
                    F_mean=("F", "mean")))
        taa.to_csv(os.path.join(
            _proto_dir(dirs, proto),
            f"表_任务锚点关系_{PROTOCOL_DISPLAY[proto]}.csv"), index=False)

    ck = pd.DataFrame(cka_rows)
    if len(ck):
        ck.to_csv(os.path.join(dirs["all_folds"],
                               "表_阶段1对象CKA_逐折.csv"), index=False)
        cagg = (ck.groupby(["dataset", "protocol", "node_a", "node_b"],
                           as_index=False)
                .agg(n_folds=("fold", "nunique"),
                     cka_mean=("linear_cka", "mean"),
                     cka_std=("linear_cka", "std")))
        cagg.to_csv(os.path.join(dirs["all_folds"],
                                 "表_阶段1对象CKA_全协议汇总.csv"), index=False)
        for proto in PROTOCOLS:
            cagg[cagg["protocol"] == proto].to_csv(
                os.path.join(_proto_dir(dirs, proto),
                             f"表_阶段1对象CKA_{PROTOCOL_DISPLAY[proto]}.csv"),
                index=False)

    _relations_figures(dirs)
    print(json.dumps({"stage": "relations_fc_cka"}, ensure_ascii=False))


def _relations_figures(dirs):
    for proto in PROTOCOLS:
        path = os.path.join(_proto_dir(dirs, proto),
                            f"表_节点关系FC_{PROTOCOL_DISPLAY[proto]}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        ta = os.path.join(_proto_dir(dirs, proto),
                          f"表_任务锚点关系_{PROTOCOL_DISPLAY[proto]}.csv")
        for ds in DATASETS:
            sub = df[df["dataset"] == ds]
            if sub.empty:
                continue
            dd = _proto_ds_dir(dirs, proto, ds)
            nodes = sorted(set(sub["source_node"]) | set(sub["target_node"]))
            mat = np.full((len(nodes), len(nodes)), np.nan)
            idx = {n: i for i, n in enumerate(nodes)}
            for _, r in sub.iterrows():
                mat[idx[r["source_node"]], idx[r["target_node"]]] = r["C_mean"]
            fig, ax = plt.subplots(figsize=(13, 11))
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                           aspect="auto")
            ax.set_xticks(range(len(nodes)))
            ax.set_xticklabels(nodes, fontsize=6, rotation=90)
            ax.set_yticks(range(len(nodes)))
            ax.set_yticklabels(nodes, fontsize=6)
            ax.set_title(f"{DS_SHORT[ds]} {proto}: mean C "
                         f"(source_node -> target_node)")
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            fig.tight_layout()
            _savefig(fig, os.path.join(dd, "图_双向关系C均值"))

            if os.path.exists(ta):
                t = pd.read_csv(ta)
                td = t[t["dataset"] == ds]
                if len(td):
                    src = td[td["source_node"] == "target:action_Y"]
                    tgt = td[td["target_node"] == "target:action_Y"]
                    names = sorted(set(src["target_node"]) |
                                   set(tgt["source_node"]))
                    fm = {n: 0 for n in names}
                    fb = {n: 0 for n in names}
                    for _, r in src.iterrows():
                        fm[r["target_node"]] = r["F_mean"] or 0
                    for _, r in tgt.iterrows():
                        fb[r["source_node"]] = r["F_mean"] or 0
                    fig, ax = plt.subplots(figsize=(11, 12))
                    yy = np.arange(len(names))
                    ax.barh(yy - 0.2, [fm[n] for n in names], height=0.4,
                            label="Y -> node (F)")
                    ax.barh(yy + 0.2, [fb[n] for n in names], height=0.4,
                            label="node -> Y (F)")
                    ax.set_yticks(yy)
                    ax.set_yticklabels(names, fontsize=6)
                    ax.set_xlabel("mean F (bits ratio)")
                    ax.set_title(f"{DS_SHORT[ds]} {proto}: task anchor F")
                    ax.legend(fontsize=7)
                    fig.tight_layout()
                    _savefig(fig, os.path.join(dd, "图_任务锚点F"))

    cpath = os.path.join(dirs["all_folds"], "表_阶段1对象CKA_全协议汇总.csv")
    if os.path.exists(cpath):
        df = pd.read_csv(cpath)
        for proto in PROTOCOLS:
            for ds in DATASETS:
                sub = df[(df["dataset"] == ds) & (df["protocol"] == proto)]
                if sub.empty:
                    continue
                nodes = sorted(set(sub["node_a"]) | set(sub["node_b"]))
                idx = {n: i for i, n in enumerate(nodes)}
                mat = np.eye(len(nodes))
                for _, r in sub.iterrows():
                    i, j = idx[r["node_a"]], idx[r["node_b"]]
                    mat[i, j] = mat[j, i] = r["cka_mean"]
                fig, ax = plt.subplots(figsize=(13, 11))
                im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1,
                               aspect="auto")
                ax.set_xticks(range(len(nodes)))
                ax.set_xticklabels(nodes, fontsize=6, rotation=90)
                ax.set_yticks(range(len(nodes)))
                ax.set_yticklabels(nodes, fontsize=6)
                ax.set_title(f"{DS_SHORT[ds]} {proto}: mean linear CKA")
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
                fig.tight_layout()
                _savefig(fig, os.path.join(
                    _proto_ds_dir(dirs, proto, ds), "图_阶段1对象CKA"))


# ===========================================================================
# 4. recovery: native + encoded
# ===========================================================================
# ===========================================================================
# 4. recovery: native recovery, adapted recovery, encoded recovery
# ===========================================================================
def _json_dict(x):
    try:
        v = json.loads(x) if isinstance(x, str) else x
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _cache_paths(root, ds):
    base = os.path.join(root, CACHE_SUBDIR, ds)
    meta = A.read_json(os.path.join(base, "cache_meta.json"))
    return base, meta


def _load_cache_array(base, meta, key):
    spec = meta["keys"][key]
    arr = np.asarray(np.load(os.path.join(base, spec["array_file"]),
                             mmap_mode="r"))
    mask = None
    if spec.get("mask_file"):
        mask = np.asarray(np.load(os.path.join(base, spec["mask_file"]),
                                  mmap_mode="r"), dtype=bool)
    return arr, mask


def _cache_availability(meta, key):
    av = (meta["keys"].get(key) or {}).get("availability") or {}
    a = av.get("available")
    if a is None:
        return None
    return np.asarray(a, dtype=bool)


def _adapted_recovery_rows(root, ds):
    """Apply each pairing recovery formula to the adapted cache arrays."""
    base, meta = _cache_paths(root, ds)
    bm = meta.get("branch_map") or {}
    rows = []
    for pid in sorted(bm.keys()):
        b = bm[pid]
        roles = b.get("roles") or {}
        sub = b.get("subterm_roles") or {}
        if not all(k in roles for k in ("X", "R", "theta")):
            continue
        kx = roles["X"]["input_key"]
        kr = roles["R"]["input_key"]
        kt = roles["theta"]["input_key"]
        used = [kx, kr, kt] + [v for v in sub.values() if isinstance(v, str)]
        avail = None
        for k in used:
            a = _cache_availability(meta, k)
            if a is not None:
                avail = a if avail is None else (avail & a)
        X, Xmask = _load_cache_array(base, meta, kx)
        R, _ = _load_cache_array(base, meta, kr)
        th, _ = _load_cache_array(base, meta, kt)
        if pid in ("S1", "S2"):
            rec = th[..., :, None, None] * R
        elif pid == "S3":
            rec = th[..., :, None, None] * R
        elif pid == "T1":
            rec = th[:, None] + R
        elif pid == "T2":
            rec = th[:, None] * R
        elif pid == "T3":
            rec = (np.asarray(_load_cache_array(base, meta, sub["theta_std"])[0])[:, None] * R
                   + np.asarray(_load_cache_array(base, meta, sub["theta_mean"])[0])[:, None])
        elif pid == "T4":
            rec = (np.asarray(_load_cache_array(base, meta, sub["theta_std"])[0])[:, None, :] * R
                   + np.asarray(_load_cache_array(base, meta, sub["theta_mean"])[0])[:, None, :])
        elif pid == "T5":
            rec = th[:, None] + R
        elif pid == "T6":
            rec = th[:, None] * R
        elif pid == "B1":
            rec = th * R
        elif pid in ("D1", "D2"):
            rec = th[:, 0][:, None, None, None] * R
        else:
            continue
        if rec.shape != X.shape:
            rows.append({"dataset": ds, "pairing_id": pid,
                         "status": "shape_mismatch",
                         "recovered_shape": list(rec.shape),
                         "target_shape": list(X.shape)})
            continue
        n = X.shape[0]
        if avail is None:
            avail = np.ones(n, dtype=bool)
        errs = []
        abs_max = 0.0
        n_used = 0
        for i in range(n):
            if not avail[i]:
                continue
            if Xmask is not None:
                v = np.asarray(Xmask[i], dtype=bool)
            else:
                v = np.isfinite(X[i]) & np.isfinite(rec[i])
            if not v.any():
                continue
            den = float(np.linalg.norm(np.asarray(X[i][v], dtype=np.float64)))
            if den <= 0:
                continue
            diff = (np.asarray(rec[i][v], dtype=np.float64) -
                    np.asarray(X[i][v], dtype=np.float64))
            errs.append(float(np.linalg.norm(diff) / den))
            abs_max = max(abs_max, float(np.max(np.abs(diff))))
            n_used += 1
        errs = np.asarray(errs, dtype=np.float64) if errs else np.array([np.nan])
        rows.append({
            "dataset": ds, "pairing_id": pid,
            "status": "ok" if n_used else "no_valid_instances",
            "n_available_instances": int(np.sum(avail)),
            "n_used_instances": int(n_used),
            "rel_err_median": float(np.nanmedian(errs)),
            "rel_err_mean": float(np.nanmean(errs)),
            "rel_err_max": float(np.nanmax(errs)),
            "abs_err_max": float(abs_max),
        })
    return rows


def _prepare_target_array(arr, mask, max_features=4096):
    n = arr.shape[0]
    Y = np.asarray(arr).reshape(n, -1).astype(np.float64)
    if mask is not None:
        M = np.asarray(mask).reshape(mask.shape[0], -1).astype(bool)
    else:
        M = np.isfinite(Y)
    D = Y.shape[1]
    if D > max_features:
        idx = np.arange(0, D, max(1, D // max_features))[:max_features]
    else:
        idx = np.arange(D)
    Y = Y[:, idx]
    M = M[:, idx]
    Y = np.where(M, Y, 0.0)
    return Y, M


def _make_target_getter(base, meta):
    cache = {}

    def get(key):
        if key not in cache:
            tarr, tmask = _load_cache_array(base, meta, key)
            Y, M = _prepare_target_array(tarr, tmask)
            cache[key] = (Y, M, _cache_availability(meta, key))
        return cache[key]

    return get


def _encoded_recovery_fold(root, ds, fold, protocol, meta, base, get_target):
    """Ridge linear probe from frozen branch embeddings to adapted target."""
    rows = []
    pdir = os.path.join(root, STAGE2_SUBDIR, ds, f"fold_{fold}",
                        "checkpoints", _safe_name(protocol))
    if not os.path.isdir(pdir):
        return rows
    bm = meta.get("branch_map") or {}
    for pid in sorted(os.listdir(pdir)):
        pp = os.path.join(pdir, pid)
        if not os.path.isdir(pp):
            continue
        branches = {}
        for b in BRANCH_ORDER:
            ep = os.path.join(pp, b, "embeddings.npz")
            if os.path.exists(ep):
                branches[b] = A.load_split_embeddings(ep)
        if not branches:
            continue
        common = None
        for b, emb in branches.items():
            ids = set(emb["train"]["ids"]) | set(emb["val"]["ids"]) | \
                set(emb["test"]["ids"])
            common = ids if common is None else (common & ids)
        if not common:
            continue
        common = sorted(common)
        pos = {}
        for b, emb in branches.items():
            for s in ("train", "val", "test"):
                for j, iid in enumerate(emb[s]["ids"]):
                    pos[(b, iid)] = (s, j)
        arrs = {}
        for b, emb in branches.items():
            arrs[b] = np.asarray(
                [emb[pos[(b, iid)][0]]["emb"][pos[(b, iid)][1]]
                 for iid in common], dtype=np.float64)
        split_of = {}
        for s in ("train", "val", "test"):
            for iid in branches["X"][s]["ids"] if "X" in branches else []:
                split_of[iid] = s
        if not split_of:
            continue
        # map instance id -> cache row via protocol splits
        psum = _protocol_summary_for(root, ds, fold, protocol)
        if psum is None:
            continue
        id2cache = {str(i): j for j, i in enumerate(meta["instance_ids"])}
        tr_rows, te_rows = [], []
        for k, iid in enumerate(common):
            if iid not in id2cache:
                continue
            if split_of.get(iid) == "train":
                tr_rows.append((k, id2cache[iid]))
            elif split_of.get(iid) == "test":
                te_rows.append((k, id2cache[iid]))
        if len(tr_rows) < 2 or len(te_rows) < 1:
            continue
        if pid not in bm:
            continue
        roles = bm[pid].get("roles") or {}
        sub = bm[pid].get("subterm_roles") or {}
        targets = [("X", roles.get("X", {}).get("input_key")),
                   ("theta", roles.get("theta", {}).get("input_key"))]
        # subterm targets (T3/T4) are not required for this summary
        for tgt_name, tgt_key in targets:
            if not tgt_key:
                continue
            Y, M, avail = get_target(tgt_key)
            tr = [(k, c) for k, c in tr_rows
                  if avail is None or bool(avail[c])]
            te = [(k, c) for k, c in te_rows
                  if avail is None or bool(avail[c])]
            if len(tr) < 2 or len(te) < 1:
                continue
            tr_k = [x[0] for x in tr]
            tr_c = [x[1] for x in tr]
            te_k = [x[0] for x in te]
            te_c = [x[1] for x in te]
            Ytr = Y[tr_c]
            Yte = Y[te_c]
            Mte = M[te_c]
            if not Mte.any():
                continue
            for inp in branches:
                if inp == tgt_name:
                    continue
                Z = arrs[inp]
                Ztr = Z[tr_k]
                Zte = Z[te_k]
                pred = A.ridge_fit_predict(Ztr, Ytr, Zte, alpha=1e-2)
                w = Mte.astype(np.float64)
                mean_te = (Yte * w).sum(axis=0, keepdims=True) / \
                    np.maximum(w.sum(axis=0, keepdims=True), 1.0)
                ssr = float(np.sum((((Yte - pred) * w)) ** 2))
                sst = float(np.sum((((Yte - mean_te) * w)) ** 2))
                r2 = None if sst <= 0 else float(1.0 - ssr / sst)
                den = float(np.linalg.norm(Yte * w))
                rel = (float(np.linalg.norm((Yte - pred) * w) / den)
                       if den > 0 else None)
                cka = A.linear_cka(Z, arrs.get("X", Z))
                rows.append({
                    "dataset": ds, "protocol": protocol, "fold": int(fold),
                    "pairing_id": pid, "target_branch": tgt_name,
                    "target_cache_key": tgt_key,
                    "input_branch": inp,
                    "n_train": len(tr), "n_test": len(te),
                    "r2_test": r2, "rel_l2_test": rel,
                    "linear_cka_input_vs_X": cka,
                })
    return rows


def cmd_recovery(args):
    root = _root(args)
    dirs = _display_dirs(args)
    # ---- native recovery summary ----
    nr_path = os.path.join(root, STAGE2_SUBDIR, "aggregate",
                           "stage2_native_recovery_summary.csv")
    nr = pd.read_csv(nr_path, low_memory=False)
    rows = []
    for _, r in nr.iterrows():
        sc = _json_dict(r.get("recovery_status_counts_json"))
        pc = _json_dict(r.get("recovery_passed_counts_json"))
        executed = _json_dict(r.get("executed_counts_json"))
        rows.append({
            "dataset": r["dataset"], "pairing_id": r["pairing_id"],
            "n_instances": int(r["n_instances"]),
            "n_passed": int(sum(int(v) for k, v in pc.items()
                                if str(k) == "True")),
            "n_failed": int(sum(int(v) for k, v in pc.items()
                                if str(k) == "False")),
            "recovery_status_counts": json.dumps(sc, ensure_ascii=False),
            "recovery_passed_counts": json.dumps(pc, ensure_ascii=False),
            "executed_counts": json.dumps(executed, ensure_ascii=False),
            "max_abs_error": r.get("recovery_max_abs_error_max"),
            "max_rel_error": r.get("recovery_max_rel_error_max"),
        })
    nrd = pd.DataFrame(rows)
    nrd.to_csv(os.path.join(dirs["root"], "表_原生恢复.csv"),
               index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title, logv in (
            (axes[0], "n_failed", "native recovery failed instances", False),
            (axes[1], "max_abs_error", "native recovery max abs error",
             True)):
        pv = nrd.pivot_table(index="pairing_id", columns="dataset",
                             values=col, aggfunc="mean")
        pv = pv.reindex(index=sorted(pv.index),
                        columns=[d for d in DATASETS if d in pv.columns])
        mat = pv.values.astype(float)
        if logv:
            mat = np.log10(np.maximum(mat, 1e-16))
        im = _heatmap(ax, mat, list(pv.index),
                      [DS_SHORT[d] for d in pv.columns], title,
                      cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    _savefig(fig, os.path.join(dirs["root"], "图_原生恢复"))

    # ---- adapted recovery (formula on adapted cache arrays) ----
    ad_rows = []
    for ds in DATASETS:
        ad_rows.extend(_adapted_recovery_rows(root, ds))
    ad = pd.DataFrame(ad_rows)
    if len(ad):
        ad.to_csv(os.path.join(dirs["root"],
                                "表_适配后恢复.csv"), index=False)
        ok = ad[ad["status"] == "ok"]
        fig, ax = plt.subplots(figsize=(10, 5))
        pv = ok.pivot_table(index="pairing_id", columns="dataset",
                            values="rel_err_median", aggfunc="mean")
        pv = pv.reindex(index=sorted(pv.index),
                        columns=[d for d in DATASETS if d in pv.columns])
        mat = np.log10(np.maximum(pv.values.astype(float), 1e-12))
        im = _heatmap(ax, mat, list(pv.index),
                      [DS_SHORT[d] for d in pv.columns],
                      "adapted recovery median relative L2 error (log10)",
                      cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        _savefig(fig, os.path.join(dirs["root"],
                                   "图_适配后恢复"))

    # ---- encoded recovery (ridge from frozen branch embeddings) ----
    enc_rows = []
    for ds in DATASETS:
        base, meta = _cache_paths(root, ds)
        get_target = _make_target_getter(base, meta)
        for fold in _fold_ids(ds, root):
            for proto in PROTOCOLS:
                enc_rows.extend(_encoded_recovery_fold(
                    root, ds, fold, proto, meta, base, get_target))
    enc = pd.DataFrame(enc_rows)
    if len(enc):
        enc.to_csv(os.path.join(dirs["all_folds"],
                                "表_编码恢复_逐折.csv"),
                   index=False)
        agg = (enc.groupby(["dataset", "protocol", "pairing_id",
                            "target_branch", "input_branch"], as_index=False)
               .agg(n_folds=("fold", "nunique"),
                    r2_mean=("r2_test", "mean"),
                    r2_std=("r2_test", "std"),
                    rel_l2_mean=("rel_l2_test", "mean")))
        agg.to_csv(os.path.join(dirs["all_folds"],
                                "表_编码恢复_全协议汇总.csv"), index=False)
        for proto in PROTOCOLS:
            agg[agg["protocol"] == proto].to_csv(
                os.path.join(_proto_dir(dirs, proto),
                             f"表_编码恢复_{PROTOCOL_DISPLAY[proto]}.csv"),
                index=False)
        _recovery_figures(dirs, agg)

    print(json.dumps({"stage": "recovery"}, ensure_ascii=False))


def _recovery_figures(dirs, agg):
    for proto in PROTOCOLS:
        sub = agg[(agg["protocol"] == proto) &
                  (agg["target_branch"] == "X")]
        if sub.empty:
            continue
        for ds in DATASETS:
            sd = sub[sub["dataset"] == ds]
            if sd.empty:
                continue
            inputs = sorted(sd["input_branch"].unique())
            pairings = sorted(sd["pairing_id"].unique())
            mat = np.full((len(pairings), len(inputs)), np.nan)
            for i, p in enumerate(pairings):
                for j, inp in enumerate(inputs):
                    v = sd[(sd["pairing_id"] == p) &
                           (sd["input_branch"] == inp)]
                    if len(v):
                        mat[i, j] = v["r2_mean"].iloc[0]
            fig, ax = plt.subplots(figsize=(8, 5.5))
            im = _heatmap(ax, mat, pairings, inputs,
                          f"{DS_SHORT[ds]} {proto}: encoded recovery "
                          f"R2 (input -> X adapted target)", cmap="viridis",
                          annot=True, fmt="{:.2f}")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            fig.tight_layout()
            _savefig(fig, os.path.join(
                _proto_ds_dir(dirs, proto, ds), "图_编码恢复"))


# ===========================================================================
# 5. stage2 branch CKA
# ===========================================================================
def _branch_cka_fold(root, ds, fold, protocol):
    rows = []
    pdir = os.path.join(root, STAGE2_SUBDIR, ds, f"fold_{fold}",
                        "checkpoints", _safe_name(protocol))
    if not os.path.isdir(pdir):
        return rows
    for pid in sorted(os.listdir(pdir)):
        pp = os.path.join(pdir, pid)
        if not os.path.isdir(pp):
            continue
        branches = {}
        for b in BRANCH_ORDER:
            ep = os.path.join(pp, b, "embeddings.npz")
            if os.path.exists(ep):
                branches[b] = A.load_split_embeddings(ep)
        names = list(branches.keys())
        if len(names) < 2:
            continue
        common = None
        for b in names:
            ids = set()
            for s in ("train", "val", "test"):
                ids |= set(branches[b][s]["ids"])
            common = ids if common is None else (common & ids)
        if not common:
            continue
        common = sorted(common)
        arrs = {}
        for b in names:
            emb = branches[b]
            pos = {}
            for s in ("train", "val", "test"):
                for j, iid in enumerate(emb[s]["ids"]):
                    pos[str(iid)] = emb[s]["emb"][j]
            arrs[b] = np.asarray([pos[i] for i in common],
                                 dtype=np.float64)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                rows.append({
                    "dataset": ds, "protocol": protocol, "fold": int(fold),
                    "pairing_id": pid, "branch_a": a, "branch_b": b,
                    "n_common": len(common),
                    "linear_cka": A.linear_cka(arrs[a], arrs[b]),
                })
    return rows


def cmd_branch_cka(args):
    root = _root(args)
    dirs = _display_dirs(args)
    rows = []
    for ds in DATASETS:
        for fold in _fold_ids(ds, root):
            for proto in PROTOCOLS:
                rows.extend(_branch_cka_fold(root, ds, fold, proto))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(os.path.join(dirs["all_folds"],
                               "表_阶段2分支CKA_逐折.csv"),
                  index=False)
        agg = (df.groupby(["dataset", "protocol", "pairing_id",
                           "branch_a", "branch_b"], as_index=False)
               .agg(n_folds=("fold", "nunique"),
                    cka_mean=("linear_cka", "mean"),
                    cka_std=("linear_cka", "std")))
        agg.to_csv(os.path.join(dirs["all_folds"],
                                "表_阶段2分支CKA_全协议汇总.csv"),
                   index=False)
        for proto in PROTOCOLS:
            agg[agg["protocol"] == proto].to_csv(
                os.path.join(_proto_dir(dirs, proto),
                             f"表_阶段2分支CKA_{PROTOCOL_DISPLAY[proto]}.csv"),
                index=False)
        _branch_cka_figures(dirs, agg)
    print(json.dumps({"stage": "branch_cka", "n_rows": len(df)},
                     ensure_ascii=False))


def _branch_cka_figures(dirs, agg):
    for proto in PROTOCOLS:
        sub = agg[agg["protocol"] == proto]
        if sub.empty:
            continue
        for ds in DATASETS:
            sd = sub[sub["dataset"] == ds]
            if sd.empty:
                continue
            pairings = sorted(sd["pairing_id"].unique())
            branches = ["X", "theta", "R", "joint"]
            mat = np.full((len(pairings), 6), np.nan)
            # columns: CKA(theta,X), CKA(R,X), CKA(joint,X), CKA(R,theta),
            # CKA(joint,theta), CKA(joint,R)
            colkeys = [("X", "theta"), ("X", "R"), ("X", "joint"),
                       ("theta", "R"), ("theta", "joint"), ("R", "joint")]
            colnames = ["theta~X", "R~X", "joint~X", "R~theta",
                        "joint~theta", "joint~R"]
            for i, p in enumerate(pairings):
                for j, (a, b) in enumerate(colkeys):
                    v = sd[(sd["pairing_id"] == p) &
                           (((sd["branch_a"] == a) & (sd["branch_b"] == b)) |
                            ((sd["branch_a"] == b) & (sd["branch_b"] == a)))]
                    if len(v):
                        mat[i, j] = v["cka_mean"].iloc[0]
            fig, ax = plt.subplots(figsize=(8.5, 5.5))
            im = _heatmap(ax, mat, pairings, colnames,
                          f"{DS_SHORT[ds]} {proto}: mean linear CKA "
                          f"between branch embeddings", cmap="viridis",
                          annot=True, fmt="{:.2f}")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            fig.tight_layout()
            _savefig(fig, os.path.join(
                _proto_ds_dir(dirs, proto, ds),
                "图_阶段2分支CKA"))


# ===========================================================================
def cmd_manifest(args):
    root = _root(args)
    out_root = os.path.abspath(args.out_dir or os.path.join(
        _root(args), DEFAULT_OUT))
    files = []
    for dp, _dn, fn in os.walk(out_root):
        for f in fn:
            files.append(os.path.relpath(os.path.join(dp, f), out_root))
    manifest = {
        "schema": "tactile_stage1_stage2_analysis_display/v2",
        "mainline_protocol": PROTOCOL_MAIN,
        "identity_protocols": [PROTOCOL_IDENTITY, PROTOCOL_IDENTITY_ACTION],
        "source": {
            "stage1": os.path.join(STAGE1_SUBDIR),
            "stage2": os.path.join(STAGE2_SUBDIR)},
        "script": "DomainBed/domainbed/scripts/"
                  "analyze_tactile_stage1_stage2_results.py",
        "helper": "DomainBed/domainbed/tactile_stage1_stage2_analysis.py",
        "n_files": len(files),
        "files": sorted(files),
    }
    A.write_json(os.path.join(out_root, "manifest.json"), manifest)
    print(json.dumps({"stage": "manifest", "n_files": len(files)},
                     ensure_ascii=False))


def cmd_all(args):
    cmd_probes(args)
    cmd_pca(args)
    cmd_relations(args)
    cmd_branch_cka(args)
    cmd_recovery(args)
    cmd_manifest(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--out_dir", default=None)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn in (("probes", cmd_probes), ("pca", cmd_pca),
                     ("relations", cmd_relations), ("recovery", cmd_recovery),
                     ("branch_cka", cmd_branch_cka), ("manifest", cmd_manifest),
                     ("all", cmd_all)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        if name == "relations":
            p.add_argument("--workers", type=int, default=4)
        else:
            p.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
