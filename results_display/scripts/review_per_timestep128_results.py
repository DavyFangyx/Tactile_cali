#!/usr/bin/env python3
"""Read-only analysis of the completed per_timestep_128_v1 encoders.

No encoder/probe retraining. Continuous recovery reuses the documented
calibration heads. Temporary features and heads are never saved.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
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
import numpy as np
import pandas as pd

VERSION = "per_timestep_128_v1"
S1 = ROOT / "experiments/full_sequence_har/stage1_axis_formal_per_timestep_128_v1"
S2 = ROOT / "experiments/full_sequence_har/stage2_decoupling_formal_per_timestep_128_v1"
CACHE = ROOT / "experiments/full_sequence_har/stage1_axis_formal/adapted_cache"
SIDES = ("train", "val", "test")
CORE = ["field.load", "spatial.load_total", "time.field_mean"]
EXTRA = ["time.field_std", "time.load_total_mean", "time.load_total_std",
         "time.contact_occupancy_ratio", "time.cop_mean"]
DIRECTIONS = [(CORE[0], CORE[1]), (CORE[1], CORE[0]),
              (CORE[0], CORE[2]), (CORE[2], CORE[0])]


def read(path):
    return json.loads(Path(path).read_text())


def save_rows(path, rows):
    if rows:
        frame = pd.DataFrame(rows)
        if "representation_version" not in frame:
            frame["representation_version"] = VERSION
        frame.to_csv(path, index=False)


def summarize_probes(output):
    """Summarize information readability, keeping protocols separate."""
    source = pd.read_csv(S1 / "aggregate/stage1_branch_metrics_rows.csv", low_memory=False)
    source = source[source.evaluated == True].copy()
    rows = []
    for head, ce in [("linear", "test_ce"), ("mlp", "mlp_test_ce")]:
        source["U"] = source.test_no_input_prior_ce - source[ce]
        source["aux_gain"] = (source["aux_action_only_" + head + "_ce"] -
                              source["aux_joint_XY_" + head + "_ce"])
        for key, group in source.groupby(
                ["dataset", "protocol_type", "action", "object_id"], dropna=False):
            rows.append(dict(zip(["dataset", "protocol", "action", "object"], key)) | {
                "head": head, "n_rows": len(group), "n_folds": group.fold.nunique(),
                "n_test_mean": group.n_test.mean(), "U_mean": group.U.mean(),
                "U_std": group.U.std(ddof=0),
                "U_positive_fraction": (group.U > 0).mean(),
                "aux_gain_over_action_only": group.aux_gain.mean()})
    save_rows(output / "标签信息_阶段一.csv", rows)
    source = pd.read_csv(S2 / "aggregate/stage2_pairing_effects_rows.csv", low_memory=False)
    source = source[source.evaluated == True].copy()
    rows = []
    for head, suffix in [("linear", "test_ce"), ("mlp", "mlp_test_ce")]:
        group_cols = ["dataset", "fold", "protocol_type", "action", "pairing_id", "pairing_name"]
        values = source[group_cols].copy()
        for role in ("X", "theta", "R", "joint"):
            values["U_" + role] = source.X_test_no_input_prior_ce - source[role + "_" + suffix]
        values["joint_over_best"] = values.U_joint - values[["U_theta", "U_R"]].max(axis=1)
        values["R_minus_X"] = values.U_R - values.U_X
        for key, group in values.groupby([c for c in group_cols if c != "fold"], dropna=False):
            row = dict(zip(["dataset", "protocol", "action", "pairing", "pairing_name"], key))
            row.update({"head": head, "n_rows": len(group), "n_folds": group.fold.nunique()})
            for c in ("U_X", "U_theta", "U_R", "U_joint", "joint_over_best", "R_minus_X"):
                row[c] = group[c].mean()
            row["joint_over_best_positive_fraction"] = (group.joint_over_best > 0).mean()
            rows.append(row)
    save_rows(output / "拆分信息_阶段二.csv", rows)


def normalized_probe_summaries(output):
    """Normalize each fold's saved CE before averaging; pair X on exact IDs.

    Original U/CE tables stay in their original units. These two display
    tables explicitly identify the normalized metric and missing references.
    """
    pieces = []
    for stage, root in ((1, S1), (2, S2)):
        name = "stage1_branch_metrics_rows.csv" if stage == 1 else "stage2_branch_metrics_rows.csv"
        source = pd.read_csv(root / "aggregate" / name, low_memory=False)
        source = source[source.evaluated == True].copy().reset_index(drop=True)
        source["stage"] = stage
        source["node"] = source["object_id" if stage == 1 else "branch_role"]
        source["pairing"] = "" if stage == 1 else source.pairing_id
        signatures = {}
        for path, group in source.groupby("protocol_result_file", sort=False):
            protocol = read(path)
            assert protocol.get("representation_version") == VERSION, path
            for index, row in group.iterrows():
                result = (protocol["objects"][row.node] if stage == 1 else
                          protocol["pairings"][row.pairing]["branches"][row.node])
                ids = result.get("instance_ids") or {}
                signatures[index] = tuple(tuple(str(i) for i in ids.get(s, [])) for s in SIDES)
        source["support"] = pd.Series(signatures)
        for head, column in (("linear", "test_ce"), ("mlp", "mlp_test_ce")):
            selected = ["stage", "dataset", "fold", "protocol_type", "protocol_key", "action",
                        "pairing", "node", "n_train", "n_val", "n_test", "support"]
            values = source[selected].copy()
            values["head"] = head
            values["ce"] = pd.to_numeric(source[column], errors="coerce")
            values["prior_ce"] = pd.to_numeric(source.test_no_input_prior_ce, errors="coerce")
            valid = (np.isfinite(values.ce) & np.isfinite(values.prior_ce) &
                     (values.prior_ce > 0))
            values["score"] = np.nan
            values.loc[valid, "score"] = 1 - values.loc[valid, "ce"] / values.loc[valid, "prior_ce"]
            values["score_status"] = np.where(valid, "ok", "missing_ce_or_nonpositive_prior_ce")
            keys = ["stage", "dataset", "fold", "protocol_key", "pairing", "head"]
            reference = values[values.node == ("field.load" if stage == 1 else "X")]
            reference = reference[keys + ["score", "prior_ce", "support"]].rename(
                columns={"score": "reference_score", "prior_ce": "reference_prior_ce", "support": "reference_support"})
            values = values.merge(reference, on=keys, how="left", validate="many_to_one")
            values["same_support"] = [a == b and all(len(s) > 0 for s in a)
                                      for a, b in zip(values.support, values.reference_support)]
            same_prior = np.isclose(values.prior_ce, values.reference_prior_ce,
                                    rtol=1e-10, atol=1e-12, equal_nan=False)
            paired = values.score.notna() & values.same_support & same_prior & np.isfinite(values.reference_score)
            values["delta"] = np.nan
            values.loc[paired, "delta"] = values.loc[paired, "score"] - values.loc[paired, "reference_score"]
            values["delta_status"] = np.where(paired, "ok", "missing_score_reference_or_support_mismatch")
            values["reference_node"] = "field.load" if stage == 1 else "X"
            values["representation_version"] = VERSION
            values["metric"] = "1-ce/prior_ce"
            pieces.append(values.drop(columns=["support", "reference_support"]))
    detail = pd.concat(pieces, ignore_index=True)
    grouping = ["stage", "dataset", "protocol_type", "action", "pairing", "node", "head"]
    rows = []
    for key, group in detail.groupby(grouping, dropna=False, sort=False):
        rows.append(dict(zip(grouping, key)) | {
            "score_mean": group.score.mean(), "score_std": group.score.std(ddof=0),
            "delta_mean": group.delta.mean(), "delta_std": group.delta.std(ddof=0),
            "n_folds": group.fold.nunique(), "n_score_folds": int(group.score.notna().sum()),
            "n_delta_folds": int(group.delta.notna().sum()),
            "n_support_mismatch": int((~group.same_support).sum()),
            "reference_node": group.reference_node.iloc[0],
            "metric": "1-ce/prior_ce", "aggregation": "mean_of_per_fold_normalized_scores",
            "representation_version": VERSION})
    summary = pd.DataFrame(rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "标签读出_归一化逐折.csv.gz", index=False, compression="gzip")
    summary.to_csv(output / "标签读出_归一化汇总.csv", index=False)
    return summary


def collect(input_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    mapping = {"recovery": "双向恢复_逐折.csv", "relations": "派生量关系_代表折.csv",
               "nodes": "PCA与离散化_代表折.csv", "pca_coordinates": "PCA坐标_代表折.csv",
               "fidelity": "自恢复保真_逐折.csv"}
    for name, dest in mapping.items():
        parts = [pd.read_csv(p) for p in sorted(input_dir.glob("*/" + name + ".csv"))]
        pd.concat(parts, ignore_index=True).to_csv(output / dest, index=False)
    summarize_probes(output)
    rows = []
    for dataset_dir in sorted(S2.glob("Tactile*")):
        for fold in sorted(dataset_dir.glob("fold_*")):
            for protocol in ("task_loso", "identity_multiaction_pooled"):
                result = read(fold / "protocols" / (protocol + ".json"))
                for pairing, record in result["pairings"].items():
                    for role, branch in record.get("branches", {}).items():
                        encoder = branch.get("encoder") or {}
                        for split in ("val", "test"):
                            stat = encoder.get("self_reconstruction_" + split) or {}
                            if stat:
                                rows.append({"dataset": dataset_dir.name,
                                    "fold": int(fold.name.split("_")[-1]),
                                    "protocol": protocol, "pairing": pairing,
                                    "role": role, "split": split,
                                    "S": stat.get("self_recovery_S"),
                                    "relative_l2": stat.get("relative_l2_error"),
                                    "status": stat.get("self_recovery_status")})
    save_rows(output / "分支保真_阶段二.csv", rows)


def plot_pca(output, dataset="TactileUnderPressureAction", destination=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "figure.facecolor": "white"})
    ds = dataset
    points = pd.read_csv(output / "PCA坐标_代表折.csv")
    points = points[(points.dataset == ds) & (points.fold == 0)].copy()
    metadata = read(CACHE / ds / "cache_meta.json")["record_metas"]
    meta = {r["instance_id"]: r for r in metadata}
    points["动作"] = [meta[i]["class_name"] for i in points.instance_id]
    points["身份"] = [str(meta[i]["subject"]) for i in points.instance_id]
    info = pd.read_csv(output / "PCA与离散化_代表折.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.4))
    for row, label in enumerate(("动作", "身份")):
        categories = sorted(points[label].unique(),
                            key=(lambda s: int(s.lstrip("S"))) if label == "身份" else None)
        palette = (list(plt.get_cmap("tab10").colors) if len(categories) <= 10 else
                   list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors))
        colors = dict(zip(categories, palette))
        for col, (oid, title) in enumerate((("field.load", "完整载荷场"),
                                          ("time.field_mean", "时间平均空间图"))):
            ax = axes[row,col]
            subset = points[points.object == oid]
            for category in categories:
                group = subset[subset[label] == category]
                for split, marker in (("train", "o"), ("val", "^"), ("test", "D")):
                    g = group[group.split == split]
                    ax.scatter(g.pc1, g.pc2, s=23 if split != "test" else 35,
                               marker=marker, color=colors[category], alpha=.72,
                               linewidths=.35, edgecolors="white", rasterized=True)
            variance = info[(info.dataset == ds) & (info.fold == 0) & (info.object == oid)].iloc[0]
            ax.set_title(title + " · " + label + "着色", loc="left", fontsize=11, pad=10)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.text(.02,.98, f"前两轴解释方差 {variance.pc12_variance:.1%}",
                    transform=ax.transAxes, va="top", fontsize=8, color="#475569")
            ax.tick_params(labelsize=8)
        handles = [Line2D([], [], marker="o", color="none", markerfacecolor=colors[c],
                          markeredgecolor="none", label=c, markersize=5) for c in categories]
        axes[row,1].legend(handles=handles, bbox_to_anchor=(1.03,1.02), loc="upper left",
                           frameon=False, fontsize=8, title=label, title_fontsize=9,
                           ncol=2 if len(categories)>12 else 1)
    short = {"TactileSelfAction":"自采", "TactileUnderPressureAction":"UnderPressure", "TactileMovePortAction":"MovePort"}[ds]
    fig.suptitle(short + " · 不同派生对象的动作／身份视角", x=.08, ha="left", fontsize=14)
    fig.subplots_adjust(left=.08,right=.80 if ds=="TactileMovePortAction" else .84,
                        bottom=.14,top=.9,hspace=.4,wspace=.3)
    fig.text(.08,.025,"fold 0；PCA仅在训练实例拟合。同列点位相同，仅更换着色；各列独立投影。\n"
             "圆 / 三角 / 菱形：训练 / 验证 / 测试。二维投影仅作描述，不判定信息是否存在。",
             fontsize=8,color="#475569")
    fig.savefig(destination or (output / "PCA_动作与身份.png"),dpi=180)
    plt.close(fig)


def features(folder, cache, key, device):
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
        payload = torch.load(folder / "encoder.pt", map_location="cpu", weights_only=False)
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


def clean_targets(cache, key, ids):
    out = {}
    for s in SIDES:
        arrays, masks, _ = C._clean_arrays(cache.get_items(key, ids[s]), ids[s])
        out[s] = {"arrays": arrays, "masks": masks}
    return out


def recover(src, target, target_time, device, mlp=False):
    rows = {s: C._build_rows(src["z"][s], target[s]["arrays"],
                            target[s]["masks"], src["time"], target_time)
            for s in SIDES}
    shape = target["train"]["arrays"][0].shape
    baseline = E.fit_train_mean_baseline(target["train"]["arrays"],
                                        target["train"]["masks"], shape)
    def score(head, arch):
        results = []
        for s in SIDES:
            prediction = C._pred_from_rows(head["predict"](rows[s]), rows[s])
            arrays = np.stack(target[s]["arrays"])
            masks = target[s]["masks"]
            mask = None if all(m is None for m in masks) else np.stack(masks)
            stat = E._self_recovery_stats(prediction, arrays, mask, baseline)
            results.append({"head": arch, "split": s,
                            "S": stat["self_recovery_S"],
                            "mse": stat["mse"],
                            "baseline_mse": stat["train_mean_baseline_mse"],
                            "relative_l2": stat["relative_l2_error"],
                            "n_instances": len(arrays),
                            "n_valid": stat["n_valid_elements"],
                            "mode": rows[s]["mode"],
                            "source_width": rows[s]["X"].shape[1],
                            "target_width": rows[s]["Y"].shape[1]})
        return results
    head = C._std_fit_predict_linear(rows["train"], rows["val"], rows["test"], alpha=1e-2)
    out = score(head, "linear")
    del head
    if mlp:
        head = C._mlp_train_predict(rows["train"], rows["val"], rows["test"],
                                    hidden=32, steps=150, batch_size=2048,
                                    device=device, seed=0)
        out += score(head, "mlp")
    return out


def gram(z, device):
    x = torch.as_tensor(z.reshape(len(z), -1), dtype=torch.float64, device=device)
    x = x - x.mean(0, keepdim=True)
    return (x @ x.T).cpu().numpy()


def cka_from_grams(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / den) if den > 0 else None


def relations(objects, meta, device, common_ids=None):
    if common_ids is None:
        common_ids = {s: list(next(iter(objects.values()))["ids"][s]) for s in SIDES}
        for s in SIDES:
            common_ids[s] = [i for i in common_ids[s]
                             if all(i in o["ids"][s] for o in objects.values())]
    all_ids = [i for s in SIDES for i in common_ids[s]]
    grams, bins, node_rows, coords = {}, {}, [], []
    for oid, obj in objects.items():
        bysplit = {}
        for s in SIDES:
            pos = {i: j for j, i in enumerate(obj["ids"][s])}
            indices = [pos[i] for i in common_ids[s]]
            bysplit[s] = {"ids": common_ids[s],
                          "emb": obj["z"][s][indices].reshape(len(indices), -1)}
        labels, info, pca, _ = A.discretize_for_ids(bysplit, all_ids, k=5, seed=0)
        bins[oid] = labels
        z = np.concatenate([bysplit[s]["emb"] for s in SIDES])
        grams[oid] = gram(z, device)
        node_rows.append({**meta, "object": oid, "n_common": len(all_ids),
                          **{k:v for k,v in info.items() if not isinstance(v,np.ndarray)},
                          "pc12_variance": (float(sum(pca["explained_variance_ratio"][:2]))
                                            if pca.get("status") == "ok" else None)})
        if oid in ("field.load", "time.field_mean") and pca.get("status") == "ok":
            for s in SIDES:
                xy = (bysplit[s]["emb"] - pca["mean"]) @ pca["components"][:2].T
                for iid, point in zip(common_ids[s], xy):
                    coords.append({**meta, "object": oid, "instance_id": iid, "split": s,
                                   "pc1": point[0], "pc2": point[1]})
    out = []
    for a, b in itertools.combinations(objects, 2):
        f = A.relation_score_row(bins[a], bins[b])
        r = A.relation_score_row(bins[b], bins[a])
        x, y = f["F"], r["F"]
        kind = ("not_estimable" if x is None or y is None else
                "coincident" if x >= .9 and y >= .9 else
                "weak" if x <= .1 and y <= .1 else
                "directed_candidate" if x >= .9 or y >= .9 else "partial")
        out.append({**meta, "object_a": a, "object_b": b,
                    "support": "common_train_val_test_descriptive",
                    "n_common": len(all_ids), "F_a_to_b": x, "F_b_to_a": y,
                    "C_a_to_b": f["C"], "C_b_to_a": r["C"],
                    "cka": cka_from_grams(grams[a], grams[b]), "F_class": kind})
    return out, node_rows, coords


def run(args):
    global torch, F, A, E, C
    import torch
    from domainbed import tactile_stage1_stage2_formal as F
    from domainbed import tactile_stage1_stage2_analysis as A
    from domainbed import tactile_sequence_component_encoders as E
    from domainbed.scripts import run_tactile_per_timestep_128_v1_calibration as C
    torch.set_num_threads(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    ds = args.dataset
    cache = F.AdaptedCache(str(CACHE / ds))
    folds = sorted(int(p.name.split("_")[1]) for p in (S1 / ds).glob("fold_*"))
    if args.folds is not None:
        folds = [f for f in folds if f in args.folds]
    relationship_folds = {0, (9 if ds == "TactileSelfAction" else
                               10 if ds == "TactileUnderPressureAction" else 24) // 2,
                          (8 if ds == "TactileSelfAction" else
                           9 if ds == "TactileUnderPressureAction" else 23)}
    recovery, rels, nodes, coords, fidelity = [], [], [], [], []
    for fold in folds:
        started = time.monotonic()
        meta = {"dataset": ds, "fold": fold, "representation_version": VERSION,
                "protocol": "task_loso"}
        objects = {}
        for oid in CORE:
            folder = S1 / ds / f"fold_{fold}/checkpoints/task_loso" / oid
            objects[oid] = features(folder, cache, oid, args.device)
            enc = objects[oid]["result"]["encoder"]
            for s in SIDES:
                stat = enc.get("self_reconstruction_" + s) or {}
                fidelity.append({**meta, "object": oid, "split": s,
                                 "S": stat.get("self_recovery_S"),
                                 "relative_l2": stat.get("relative_l2_error"),
                                 "fidelity_status": enc.get("fidelity_status")})
        for src, tgt in DIRECTIONS:
            assert objects[src]["ids"] == objects[tgt]["ids"], (ds, fold, src, tgt)
            target = clean_targets(cache, tgt, objects[src]["ids"])
            scores = recover(objects[src], target, objects[tgt]["time"], args.device,
                             mlp=fold == 0 and not args.no_mlp)
            recovery += [{**meta, "source": src, "target": tgt, **r} for r in scores]
            del target
            print(json.dumps({**meta, "recovery": [src,tgt],
                              "test": [{"head":r["head"],"S":r["S"]}
                                       for r in scores if r["split"]=="test"]}), flush=True)
        if fold in relationship_folds:
            for oid in EXTRA:
                folder = S1 / ds / f"fold_{fold}/checkpoints/task_loso" / oid
                objects[oid] = features(folder, cache, oid, args.device)
            rr, nn, cc = relations(objects, meta, args.device)
            rels += rr; nodes += nn; coords += cc
            if fold == 0:
                checks = C.native_adapted_relation_checks(None, cache, objects[CORE[0]]["ids"])
                (out / "adapted_operator_checks.json").write_text(json.dumps(checks,indent=2))
            del objects
            # Stage-2: actual branch models on their recorded common support.
            for pairing in ("T1", "T3", "T4", "D1", "D2"):
                group = {}
                for role in ("X", "theta", "R"):
                    folder = S2 / ds / f"fold_{fold}/checkpoints/task_loso" / pairing / role
                    result = read(folder / "branch_result.json")
                    key = cache.branch_map[pairing]["roles"][role]["input_key"]
                    group[role] = features(folder, cache, key, args.device)
                rr, nn, _ = relations(group, {**meta,"stage":"stage2","pairing":pairing},args.device)
                rels += rr; nodes += nn
                del group
        for name, rows in [("recovery",recovery),("relations",rels),("nodes",nodes),
                           ("pca_coordinates",coords),("fidelity",fidelity)]:
            save_rows(out / (name + ".csv"), rows)
        print(json.dumps({**meta,"fold_finished_seconds":round(time.monotonic()-started,2)}),flush=True)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--no-mlp", action="store_true")
    parser.add_argument("--collect", help="combine dataset analysis folders and existing probe summaries")
    parser.add_argument("--plot", action="store_true", help="draw one supplementary PCA figure")
    args = parser.parse_args()
    if args.plot:
        plot_pca(Path(args.output))
    elif args.collect:
        collect(Path(args.collect), Path(args.output))
    elif args.dataset:
        run(args)
    else:
        parser.error("provide --dataset or --collect")
