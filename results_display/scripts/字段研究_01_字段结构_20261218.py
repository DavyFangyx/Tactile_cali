#!/usr/bin/env python3
"""实验二 问题一 展示层（2026-12-12）：32 癌种字段/读出列两两双向结构。

只读 results/experiment2_structure_20261212/ 的 pairwise 产物；不重算、不训练、
不改阈值。旧展示目录 20261205 已由用户改名为 _backup，本脚本只读其样式，
不写入。输出布局沿用经典图式：Main_ 主图主表、逐癌种/、补充材料/、README.md，
并写入展示根目录 结果索引.csv。
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "experiment2_structure_20261212"
OUT = ROOT / "results_display" / "字段研究_完整结果_20261216" / "01_字段结构"
INDEX_PATH = OUT / "结果索引.csv"
THRESH = 0.95

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
GRAY = "#b8b7b2"
BAND = "#e3ecf7"
BAND_CORNER = "#c9dcf2"

PALETTE = (list(plt.get_cmap("tab20").colors)
           + list(plt.get_cmap("tab20b").colors)[:8]
           + list(plt.get_cmap("tab20c").colors)[:4])

INDEX: list[list[str]] = []


def setup_style() -> None:
    cache = Path("/tmp/NotoSansCJKsc-Regular.ttf")
    if not cache.exists():
        from fontTools.ttLib import TTCollection

        tc = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        tc.fonts[2].save(str(cache))
    font_manager.fontManager.addfont(str(cache))
    family = font_manager.FontProperties(fname=str(cache)).get_name()
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "font.size": 10,
    })


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fnum(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def save(fig, path: Path, step: str, question: str, model: str = "—",
         cancer: str = "—") -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    rel = path.relative_to(ROOT)
    INDEX.append([step, question, str(rel), model, cancer, "complete"])
    print(f"wrote {rel}")


def clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)


def plane_frame(ax, lo: float, hi: float) -> None:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        lo, hi = -0.1, 1.1
    hi = max(hi, THRESH + 0.02)
    lo = min(lo, -0.01)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axvspan(THRESH, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axhspan(THRESH, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axvspan(THRESH, hi, ymin=(THRESH - lo) / (hi - lo), ymax=1.0,
               color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
            linewidth=0.8, zorder=1)
    ax.axvline(THRESH, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.axhline(THRESH, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.text((THRESH + hi) / 2, (THRESH + hi) / 2, "角区：\n双向强依赖候选",
            fontsize=8, color=INK2, ha="center", va="center")
    ax.set_xlabel("s(A→B)")
    ax.set_ylabel("s(B→A)")


def load_dataset(dataset: str):
    target = BASE / "pairwise" / dataset / dataset
    edges = read_csv(target / "edges.csv")
    nodes = read_csv(target / "nodes.csv")
    classes = read_csv(target / "equivalence_classes.csv")
    structure = json.loads((target / "structure.json").read_text(encoding="utf-8"))
    lookup = {(row["source"], row["target"]): row for row in edges}
    class_of, class_size = {}, {}
    for row in classes:
        members = json.loads(row["nodes"])
        for member in members:
            class_of[member] = row["class_id"]
            class_size[member] = len(members)
    return dict(edges=edges, nodes=nodes, classes=classes,
                structure=structure, lookup=lookup,
                class_of=class_of, class_size=class_size)


def pair_units(loaded, kind: str) -> tuple[list[dict], int]:
    """One record per unordered node pair; x=s(A→B), y=s(B→A)."""
    units, undefined = [], 0
    for row in loaded["edges"]:
        source, target = row["source"], row["target"]
        sc = source.rsplit(":", 1)[1]
        tc = target.rsplit(":", 1)[1]
        if kind == "RR":
            if not (sc == "R" and tc == "R" and source < target):
                continue
        elif kind == "VV":
            if not (sc == "V" and tc == "V" and source < target):
                continue
        else:  # cross channel: keep the R→V orientation only
            if not (sc == "R" and tc == "V"):
                continue
        reverse = loaded["lookup"][(target, source)]
        x, y = fnum(row["s"]), fnum(reverse["s"])
        if x is None or y is None:
            undefined += 1
            continue
        strict = (loaded["class_size"].get(source, 0) > 1
                  and loaded["class_of"].get(source) == loaded["class_of"].get(target))
        suff_ab = row["support_sufficient"] == "True"
        suff_ba = reverse["support_sufficient"] == "True"
        units.append(dict(
            a=source, b=target, x=x, y=y,
            f_ab=fnum(row["F"]), f_ba=fnum(reverse["F"]),
            s_ab=x, s_ba=y,
            support_n=int(row["support_n"]),
            coverage=fnum(row["coverage"]),
            suff=suff_ab and suff_ba,
            strict=strict,
            strong_both=(not strict and suff_ab and suff_ba
                         and x >= THRESH and y >= THRESH),
            one_side=(suff_ab and x >= THRESH) or (suff_ba and y >= THRESH),
        ))
    return units, undefined


def scatter_units(ax, units: list[dict], sizes: dict[str, int]) -> None:
    for unit in units:
        if unit["strict"]:
            marker, key = "s", "strict"
        elif unit["strong_both"]:
            marker, key = "D", "strong_both"
        elif unit["one_side"]:
            marker, key = "^", "one_side"
        else:
            marker, key = "o", "rest"
        filled = unit["suff"]
        ax.scatter(unit["x"], unit["y"], s=sizes[key], marker=marker,
                   color=INK if key != "rest" else GRAY,
                   facecolors=(INK if key != "rest" else GRAY) if filled else "none",
                   linewidths=0.8 if not filled else 0, zorder=3 if key != "rest" else 2,
                   alpha=0.9 if key != "rest" else 0.8)


def limits_for(units: list[dict]) -> tuple[float, float]:
    values = [v for unit in units for v in (unit["x"], unit["y"])]
    if not values:
        return -0.1, 1.1
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.04 or 0.01
    return lo - pad, hi + pad


def step01(loaded_by_ds: dict[str, dict], datasets: list[str]) -> None:
    d = OUT
    (d / "补充材料" / "附录_RR" / "逐癌种_RR").mkdir(parents=True, exist_ok=True)

    def draw_overview(kind: str, title: str, path: Path, question: str) -> None:
        fig, axes = plt.subplots(4, 8, figsize=(30, 15.5))
        for ax, dataset in zip(axes.ravel(), datasets):
            units, undefined = pair_units(loaded_by_ds[dataset], kind)
            lo, hi = limits_for(units)
            plane_frame(ax, lo, hi)
            scatter_units(ax, units, dict(strict=22, strong_both=20, one_side=15, rest=7))
            ax.set_title(f"{short(dataset)}（可估 {len(units)}，未定义 {undefined}）",
                         fontsize=9, color=INK)
            ax.tick_params(labelsize=6)
            clean_axes(ax)
        fig.suptitle(f"01 字段结构：{title}", fontsize=15,
                     fontweight="bold", color=INK, y=0.995)
        fig.text(0.5, 0.005,
                 "■=严格等价（同支持集双向 F=1 且 s≥0.95）；◆=双向强依赖；"
                 "▲=单向强依赖；灰=其余；空心=支持不足；负 s 原样保留",
                 ha="center", fontsize=9, color=INK2)
        save(fig, path, "01", question)

    draw_overview("VV", "32 癌种 V-V 取值结构总览（主）",
                  d / "01_总览_VV分面.png", "32 癌种 V-V 字段结构总览（主）")
    draw_overview("RR", "32 癌种 R-R 记录关系总览（附录）",
                  d / "补充材料" / "附录_RR" / "01_总览_RR分面.png",
                  "附录_RR：32 癌种 R-R 记录关系总览")

    # overlays coloured by cancer: VV main, RR appendix
    for kind, title, path, question in [
        ("VV", "VV 取值关系（主）", d / "01_总览_VV_全癌种着色.png",
         "32 癌种叠加 V-V 结构（颜色=癌种）"),
        ("RR", "RR 记录关系（附录）",
         d / "补充材料" / "附录_RR" / "01_总览_RR_全癌种着色.png",
         "附录_RR：32 癌种叠加 R-R 结构（颜色=癌种）"),
    ]:
        all_units = {dataset: pair_units(loaded_by_ds[dataset], kind)[0]
                     for dataset in datasets}
        values = [v for units in all_units.values() for unit in units for v in (unit["x"], unit["y"])]
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.03 or 0.01
        fig, ax = plt.subplots(figsize=(10.5, 8.6))
        plane_frame(ax, lo - pad, hi + pad)
        n_est = 0
        for dataset in datasets:
            units = all_units[dataset]
            n_est += len(units)
            ax.scatter([u["x"] for u in units], [u["y"] for u in units],
                       s=8, color=PALETTE[datasets.index(dataset)], zorder=3,
                       alpha=0.65, linewidths=0)
        ax.set_title(f"01 字段结构：32 癌种叠加 {title}（可估 {n_est} 对；颜色=癌种）",
                     fontsize=11.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
        handles = [Line2D([0], [0], marker="o", linestyle="", color=PALETTE[i],
                          label=short(ds)) for i, ds in enumerate(datasets)]
        fig.legend(handles=handles, loc="lower center", ncol=8,
                   bbox_to_anchor=(0.5, 0.005), fontsize=7.5)
        fig.subplots_adjust(bottom=0.20)
        save(fig, path, "01", question)

    # per-cancer: VV only main; RR only appendix
    for dataset in datasets:
        loaded = loaded_by_ds[dataset]
        for kind, title, path, question in [
            ("VV", "VV 取值关系", d / "逐癌种" / f"01_{dataset}_VV.png",
             f"逐癌种 V-V 结构（{dataset}）"),
            ("RR", "RR 记录关系",
             d / "补充材料" / "附录_RR" / "逐癌种_RR" / f"01_{dataset}_RR.png",
             f"附录_RR：逐癌种 R-R 结构（{dataset}）"),
        ]:
            units, undefined = pair_units(loaded, kind)
            lo, hi = limits_for(units)
            fig, ax = plt.subplots(figsize=(7.4, 6.8))
            plane_frame(ax, lo, hi)
            scatter_units(ax, units, dict(strict=34, strong_both=30, one_side=26, rest=14))
            ax.set_title(f"{title}（{short(dataset)}；可估 {len(units)}，未定义 {undefined}）",
                         fontsize=11, color=INK, loc="left", pad=8)
            clean_axes(ax)
            handles = [Line2D([0], [0], marker="s", linestyle="", color=INK, label="严格等价"),
                       Line2D([0], [0], marker="D", linestyle="", color=INK, label="双向强依赖"),
                       Line2D([0], [0], marker="^", linestyle="", color=INK, label="单向强依赖"),
                       Line2D([0], [0], marker="o", linestyle="", color=GRAY, label="其余"),
                       Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
                              color=INK, label="支持不足")]
            fig.legend(handles=handles, loc="lower center", ncol=5,
                       bbox_to_anchor=(0.5, 0.005), fontsize=8)
            save(fig, path, "01", question, cancer=dataset)


def supplement(loaded_by_ds: dict[str, dict], datasets: list[str]) -> None:
    d = OUT / "补充材料"
    # Four-channel aggregated planes (RR / cross RV / VV)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4))
    panels = (("RR", "RR 记录关系"), ("RV", "R→V / V→R 跨通道"), ("VV", "VV 取值关系"))
    for ax, (kind, title) in zip(axes, panels):
        all_units = [unit for dataset in datasets
                     for unit in pair_units(loaded_by_ds[dataset], kind)[0]]
        values = [v for unit in all_units for v in (unit["x"], unit["y"])]
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.03 or 0.01
        plane_frame(ax, lo - pad, hi + pad)
        rest = [u for u in all_units if not (u["strict"] or u["strong_both"] or u["one_side"])]
        strong = [u for u in all_units if u["strict"] or u["strong_both"] or u["one_side"]]
        ax.scatter([u["x"] for u in rest], [u["y"] for u in rest], s=5,
                   color=GRAY, alpha=0.5, linewidths=0, zorder=2)
        ax.scatter([u["x"] for u in strong], [u["y"] for u in strong], s=14,
                   color=INK, alpha=0.8, linewidths=0, zorder=3)
        n_strict = sum(u["strict"] for u in all_units)
        n_both = sum(u["strong_both"] for u in all_units)
        ax.set_title(f"{title}（可估 {len(all_units)} 对；严格等价 {n_strict}，双向强依赖 {n_both}）",
                     fontsize=10.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
    fig.suptitle("01 补充：32 癌种四通道两两结构叠加（0.95 参照；负 s 保留）",
                 fontsize=13.5, fontweight="bold", color=INK, y=0.995)
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color=GRAY, label="其余"),
                        Line2D([0], [0], marker="o", linestyle="", color=INK,
                               label="严格等价/双向或单向强依赖")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005), fontsize=9)
    save(fig, d / "01_四通道双向结构_全癌种.png", "01",
         "四通道两两结构叠加（RR/RV/VV）")
    # Reused pairwise tables, rewritten with the display BOM convention.
    copies = {
        "equivalence_classes.csv": "01_等价类_全表.csv",
        "equivalence_nodes.csv": "01_等价类节点_全表.csv",
        "derivation_edges.csv": "01_派生链_全表.csv",
        "missing_blocks.csv": "01_缺失块_全表.csv",
        "center_fingerprints.csv": "01_中心指纹_全表.csv",
        "nodes.csv": "01_节点支持_全表.csv",
        "edge_channel_counts.csv": "01_边通道统计_全表.csv",
    }
    for source, name in copies.items():
        rows = read_csv(BASE / "structure_reads" / source)
        write_csv(d / name, rows, list(rows[0]) if rows else ["dataset"])
        INDEX.append(["01", f"结构读取表（{source} 复用）",
                      str((d / name).relative_to(ROOT)), "—", "—", "complete"])
        print(f"wrote {(d / name).relative_to(ROOT)}")
    notes = (
        "# 补充材料说明\n\n"
        "- `01_等价类_全表.csv` / `01_等价类节点_全表.csv`：相同支持集上双向 F=1、双向 s≥0.95、"
        "支持人数≥20 且每状态≥5；含单节点类，`class_size>1` 才是合并类。\n"
        "- `01_派生链_全表.csv`：相同支持集上正向 F=1 且 s≥0.95、反向 F<1；不是因果方向。\n"
        "- `01_缺失块_全表.csv`：按完全相同且非常数的 R 缺失掩码分组；互补缺失不叫一起缺失。\n"
        "- `01_中心指纹_全表.csv`：字段/列 R/V→TSS:V 的 `s` 与 TSS:V→字段/列 的 `s_tss_to_field`；"
        "`support_sufficient`/`support_flag` 标明展示阈值下支持不足，`reverse_estimable` 标明反向可估。\n"
        "- `01_节点支持_全表.csv`：每列 R/V 节点的支持人数、状态数、最小状态人数与离散化表示。\n"
        "- `01_边通道统计_全表.csv`：每癌种 RR/RV/VR/VV 的有向边数、可估数、支持不足数与支持充分数。\n"
        "- 全部表直接复用 pairwise 主干输出并按数据集拼接；来源 "
        "`results/experiment2_structure_20261212/pairwise/<dataset>/<dataset>/`，"
        "汇总脚本 `scripts/summarize_experiment2_structure_20261212.py`。\n"
    )
    (d / "01_方法说明.md").write_text(notes, encoding="utf-8")


def main_table(loaded_by_ds: dict[str, dict], datasets: list[str]) -> None:
    summary = read_csv(BASE / "per_dataset_structure_summary.csv")
    rows = []
    for row in summary:
        rows.append({
            "dataset": row["dataset"], "patients": row["patients"],
            "fields": row["fields"], "nodes_R": row["nodes_R"],
            "nodes_V": row["nodes_V"], "edges": row["edges"],
            "edge_support_min": row["edge_support_min"],
            "edge_support_max": row["edge_support_max"],
            "tss_V_support": row["tss_V_support"],
            "equivalence_classes_total": row["equivalence_classes_total"],
            "equivalence_classes_multi": row["equivalence_classes_multi"],
            "equivalence_nodes_multi": row["equivalence_nodes_multi"],
            "derivation_edges": row["derivation_edges"],
            "missing_blocks": row["missing_blocks"],
            "center_fingerprint_rows": row["center_fingerprint_rows"],
            "center_support_sufficient_rows": row["center_support_sufficient_rows"],
            "status": row["status"],
        })
    totals = {
        "dataset": "合计", "patients": sum(int(r["patients"]) for r in rows),
        "fields": sum(int(r["fields"]) for r in rows),
        "nodes_R": sum(int(r["nodes_R"]) for r in rows),
        "nodes_V": sum(int(r["nodes_V"]) for r in rows),
        "edges": sum(int(r["edges"]) for r in rows),
        "edge_support_min": min(int(r["edge_support_min"]) for r in rows),
        "edge_support_max": max(int(r["edge_support_max"]) for r in rows),
        "tss_V_support": "",
        "equivalence_classes_total": sum(int(r["equivalence_classes_total"]) for r in rows),
        "equivalence_classes_multi": sum(int(r["equivalence_classes_multi"]) for r in rows),
        "equivalence_nodes_multi": sum(int(r["equivalence_nodes_multi"]) for r in rows),
        "derivation_edges": sum(int(r["derivation_edges"]) for r in rows),
        "missing_blocks": sum(int(r["missing_blocks"]) for r in rows),
        "center_fingerprint_rows": sum(int(r["center_fingerprint_rows"]) for r in rows),
        "center_support_sufficient_rows": sum(int(r["center_support_sufficient_rows"]) for r in rows),
        "status": "complete",
    }
    rows.append(totals)
    write_csv(OUT / "01_逐癌种结构主表.csv", rows, list(rows[0]))
    INDEX.append(["01", "32 癌种字段双向结构主表",
                  str((OUT / "01_逐癌种结构主表.csv").relative_to(ROOT)), "—", "—", "complete"])
    print(f"wrote {(OUT / '01_逐癌种结构主表.csv').relative_to(ROOT)}")

    # Strong bidirectional pairs (equivalence-class pairs), flattened.
    pairs = []
    for dataset in datasets:
        loaded = loaded_by_ds[dataset]
        seen = set()
        for kind in ("RR", "VV", "RV"):
            for unit in pair_units(loaded, kind)[0]:
                key = tuple(sorted((unit["a"], unit["b"])))
                if key in seen:
                    continue
                if unit["strict"]:
                    seen.add(key)
                    pairs.append({
                        "dataset": dataset,
                        "pair_type": kind,
                        "node_a": unit["a"], "node_b": unit["b"],
                        "support_n": unit["support_n"],
                        "coverage": unit["coverage"],
                        "s_a_to_b": unit["s_ab"], "s_b_to_a": unit["s_ba"],
                        "F_a_to_b": unit["f_ab"], "F_b_to_a": unit["f_ba"],
                        "equivalence_class": loaded["class_of"][unit["a"]],
                        "class_size": loaded["class_size"][unit["a"]],
                    })
    order = {"RR": 0, "RV": 1, "VV": 2}
    pairs.sort(key=lambda r: (r["dataset"], order[r["pair_type"]], r["node_a"], r["node_b"]))
    write_csv(OUT / "01_强双向对_主表.csv", pairs,
              ["dataset", "pair_type", "node_a", "node_b", "support_n", "coverage",
               "s_a_to_b", "s_b_to_a", "F_a_to_b", "F_b_to_a",
               "equivalence_class", "class_size"])
    INDEX.append(["01", "严格等价（强双向）对主表",
                  str((OUT / "01_强双向对_主表.csv").relative_to(ROOT)), "—", "—", "complete"])
    print(f"wrote {(OUT / '01_强双向对_主表.csv').relative_to(ROOT)}")
    return rows, pairs


def write_readme(summary_rows: list[dict], pairs: list[dict]) -> None:
    total = summary_rows[-1]
    lines = [
        "# 01 字段结构",
        "",
        "## 研究问题",
        f"字段/语义读出列的两两结构关系（V-V 内容结构；等价/派生/近似重合、共缺失块、管理关联）。",
        f"范围：32 个 TCGA 癌种、{total['patients']:,} 名固定 split 患者；研究列 {total['fields']:,} 列（850 标量＋780 读出列）；"
        "本步不读结局、不训练模型。",
        "",
        "## 主图主表（章根直接可见）",
        "- `01_总览_VV分面.png`、`01_总览_VV_全癌种着色.png`：32 癌种 V-V 双向结构总览（主）。",
        "- `Main_01B_RV二维热图.png`：同字段两态 R↔V 关系的二维热图（s(R→V) 与 ΔC=C(full)−C(R-only)）。",
        "- `01_逐癌种结构主表.csv`：逐癌种字段/边/节点/结构读取计数；末行合计。",
        "- `01_强双向对_主表.csv`：严格等价（同支持集双向 F=1、双向 s≥0.95，V/R/VV）无序对。",
        "- `逐癌种/`：每癌种 V-V 双向结构详图。",
        "",
        "## 补充材料",
        "- `补充材料/附录_RR/`：R-R 记录关系总览与逐癌种 RR 图（仅附录，不作主图）。",
        "- `补充材料/`：等价类/派生链/缺失块/中心指纹（管理关联）/节点支持/边通道统计/四通道图/方法说明；"
        "以及 01B 逐列汇总与方法说明。",
        "- 数据源：`results/experiment2_structure_20261212/`（views、pairwise、structure_reads）；"
        "01B 另用 `experiment1_statistics_20261212/tables/value_variation.csv` 与 full_vocab per_task_summary。",
        "",
        "## 口径",
        "- 结构阈值 s≥0.95、支持≥20 且每状态≥5 为展示规则，不删列。",
        "- 预测口径 R 为两态（有效实值=1；占位+缺失合并=0、V 全零）；三态 observed/placeholder/missing 仅属于实验一内容统计。",
        "- 当前只有 full 与 R-only 两臂，无独立 V-only 臂；ΔC 明确定义为 C_full−C_Ronly。",
        "",
        "## 生成命令",
        "```bash",
        "PYTHONPATH=src /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python results_display/scripts/字段研究_01_字段结构_20261218.py",
        "```",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {(OUT / 'README.md').relative_to(ROOT)}")


def append_index() -> None:
    header = ["步骤", "问题", "图表路径", "模型", "癌种", "状态"]
    existing: list[list[str]] = []
    if INDEX_PATH.exists():
        with INDEX_PATH.open(encoding="utf-8-sig", newline="") as fh:
            existing = [row for row in csv.reader(fh) if row]
        if existing and existing[0] != header:
            raise ValueError(f"unexpected index header: {existing[0]}")
        existing = existing[1:] if existing else []
    known = {(row[0], row[2]) for row in existing}
    additions = [row for row in INDEX if (row[0], row[2]) not in known]
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in existing + additions:
            writer.writerow(row)
    print(f"index rows: existing {len(existing)}, added {len(additions)} -> {INDEX_PATH.relative_to(ROOT)}")



def _rv_same_field_01b(d: Path) -> None:
    """Same-field two-state R vs V relation (F/s) and ΔC=C(full)-C(R-only)."""
    import sys
    for p in (str(ROOT / "src"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from field_graph.shared_rv_view import project_r, v_view
    from field_graph.pairwise import _scores
    from field_graph.structure import _boundaries, _encode, _token

    FIRST12 = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
               "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
               "TCGA-STAD", "TCGA_LIHC"]
    def _mode_bin(v):
        if pd.isna(v): return "NA"
        if v < 0.5: return "<0.5"
        if v < 0.8: return "0.5–0.8"
        if v <= 0.95: return "0.8–0.95"
        return ">0.95"
    def _unique_bin(v):
        if pd.isna(v): return "NA"
        if v <= 1: return "1"
        if v <= 5: return "2–5"
        if v <= 10: return "6–10"
        return ">10"
    def _rv_class(v_obs, uniq, mode):
        if pd.isna(v_obs) or float(v_obs) <= 0 or pd.isna(uniq) or float(uniq) == 0:
            return "无V"
        if float(uniq) == 1: return "V恒定"
        if pd.notna(mode) and float(mode) > 0.95: return "近常数"
        return "V可变"

    vv = pd.read_csv(ROOT / "results/experiment1_statistics_20261212/tables/value_variation.csv",
                     encoding="utf-8-sig", low_memory=False)
    vv = vv[vv["dataset"].isin(FIRST12)].copy()
    vv = vv[pd.to_numeric(vv["v_observed"], errors="coerce").fillna(0) > 0].copy()
    # full vs R-only C
    summary = pd.read_csv(ROOT / "results/experiment2_readout_full_vocab_20261214/summary/per_task_summary.csv",
                          encoding="utf-8-sig", low_memory=False)
    for c in ("C_mean", "C_ci_low", "C_ci_high"):
        summary[c] = pd.to_numeric(summary[c], errors="coerce")
    piv = summary.pivot_table(index=["dataset", "field", "model"], columns="view",
                              values="C_mean", aggfunc="mean").reset_index()
    if "full" in piv.columns and "r_only" in piv.columns:
        piv["Delta_C"] = piv["full"] - piv["r_only"]
    dc = {}
    for _, r in piv.iterrows():
        dc.setdefault((r["dataset"], r["field"]), {})[r["model"]] = r.get("Delta_C", np.nan)

    per_rows = []
    s_cache = {}
    for ds in FIRST12:
        snap_path = ROOT / "results/experiment2_structure_20261212/views" / ds / "snapshot.json"
        if not snap_path.is_file():
            continue
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        pts = snap.get("patients", [])
        nodes = snap.get("nodes", {})
        pr = project_r(snap)
        vv_view = v_view(snap)
        target = vv[vv["dataset"] == ds]
        for _, row in target.iterrows():
            f = str(row["field"])
            if f not in nodes:
                continue
            rmap = pr.get(f, {})
            vmap = vv_view.get(f, {})
            obs_vals = [vmap.get(p) for p in pts if rmap.get(p) == "observed" and p in vmap]
            numeric = False
            try:
                nums = [float(x) for x in obs_vals if x is not None]
                numeric = len(nums) == len(obs_vals) and len(nums) > 0
            except Exception:
                numeric = False
            cuts = _boundaries(obs_vals, 5) if numeric else []
            if len({_token(x) for x in obs_vals}) <= 5:
                cuts = []
            r_codes, v_codes = [], []
            for p in pts:
                rc = 1 if rmap.get(p) == "observed" else 0
                if rc == 1:
                    val = vmap.get(p)
                    tok = _encode(val, cuts) if val is not None else "<noV>"
                else:
                    tok = "<noV>"
                r_codes.append(rc); v_codes.append(tok)
            if len(set(v_codes)) <= 1:
                res = {"status": "constant_target", "F": np.nan, "permutation_F": np.nan,
                       "s": np.nan, "H_target": 0.0, "min_state_count": None}
            else:
                res = _scores(np.asarray(r_codes), np.asarray(v_codes), s_cache)[0]
            dcs = dc.get((ds, f), {})
            per_rows.append({
                "dataset": ds, "field": f,
                "v_observed": int(row.get("v_observed", 0)),
                "v_unique_count": row.get("v_unique_count"),
                "v_mode_ratio": row.get("v_mode_ratio"),
                "mode_bin": _mode_bin(row.get("v_mode_ratio")),
                "unique_bin": _unique_bin(row.get("v_unique_count")),
                "rv_class": _rv_class(row.get("v_observed"), row.get("v_unique_count"), row.get("v_mode_ratio")),
                "r_to_v_status": res.get("status"),
                "s_R_to_V": res.get("s"), "F_R_to_V": res.get("F"),
                "permutation_F_R_to_V": res.get("permutation_F"),
                "min_state_count_R_to_V": res.get("min_state_count"),
                "n_R_observed": int(sum(r_codes)),
                "dC_clinic_cox": dcs.get("clinic_cox"),
                "dC_mlp_clinic_flatten": dcs.get("mlp_clinic_flatten"),
                "dC_snn_clinic_flatten": dcs.get("snn_clinic_flatten"),
            })
    per = pd.DataFrame(per_rows)
    per["s_R_to_V"] = pd.to_numeric(per["s_R_to_V"], errors="coerce")
    sup = d / "补充材料"
    sup.mkdir(parents=True, exist_ok=True)
    write_csv(sup / "01B_RV热图_逐列汇总.csv", per.to_dict("records"), list(per.columns))
    INDEX.append(["01", "01B R/V 热图逐列汇总（同字段两态 R 与 V）",
                  str((sup / "01B_RV热图_逐列汇总.csv").relative_to(ROOT)), "—", "12 癌种", "complete"])

    UB = ["1", "2–5", "6–10", ">10"]
    MB = ["<0.5", "0.5–0.8", "0.8–0.95", ">0.95"]
    grid = []
    for ub in UB:
        for mb in MB:
            g = per[(per["unique_bin"] == ub) & (per["mode_bin"] == mb)]
            est = g["s_R_to_V"].dropna()
            row = {"unique_bin": ub, "mode_bin": mb, "n_columns": int(len(g)),
                   "n_estimable_s": int(len(est)),
                   "mean_s_R_to_V": float(est.mean()) if len(est) else np.nan,
                   "median_s_R_to_V": float(est.median()) if len(est) else np.nan}
            for m, c in [("clinic_cox", "dC_clinic_cox"),
                         ("mlp_clinic_flatten", "dC_mlp_clinic_flatten"),
                         ("snn_clinic_flatten", "dC_snn_clinic_flatten")]:
                vals = pd.to_numeric(g[c], errors="coerce").dropna()
                row[f"mean_ΔC_{m}"] = float(vals.mean()) if len(vals) else np.nan
                row[f"median_ΔC_{m}"] = float(vals.median()) if len(vals) else np.nan
            grid.append(row)
    gdf = pd.DataFrame(grid)
    write_csv(d / "Main_01B_RV二维热图_主表.csv", gdf.to_dict("records"), list(gdf.columns))
    INDEX.append(["01", "主表01B R/V 二维热图（同字段 s(R→V) 与 ΔC）",
                  str((d / "Main_01B_RV二维热图_主表.csv").relative_to(ROOT)), "—", "12 癌种", "complete"])

    def _mat(col):
        m = np.full((len(UB), len(MB)), np.nan)
        for i, ub in enumerate(UB):
            for j, mb in enumerate(MB):
                r = gdf[(gdf["unique_bin"] == ub) & (gdf["mode_bin"] == mb)]
                if len(r):
                    m[i, j] = r.iloc[0][col]
        return m
    fig = plt.figure(figsize=(18.5, 6.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1, 1, 1], wspace=0.15)
    axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
    panels = [
        (axs[0], _mat("mean_s_R_to_V"), "s(R→V)（同字段；格内=均值）"),
        (axs[1], _mat("mean_ΔC_clinic_cox"), "ΔC（Cox，主）"),
        (axs[2], _mat("mean_ΔC_mlp_clinic_flatten"), "ΔC（MLP，补充）"),
        (axs[3], _mat("mean_ΔC_snn_clinic_flatten"), "ΔC（SNN，补充）"),
    ]
    nmat = _mat("n_columns")
    cmap = plt.get_cmap("RdBu")
    for k, (ax, mat, title) in enumerate(panels):
        vals = mat[np.isfinite(mat)]
        if len(vals):
            vmax = max(float(np.nanmax(np.abs(vals))), 0.05 if k == 0 else 0.01)
            if k == 0:
                im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap="Blues",
                               vmin=0, vmax=1)
            else:
                im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap,
                               vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap="Blues")
        ax.set_xticks(np.arange(len(MB))); ax.set_xticklabels(MB, fontsize=7.8)
        ax.set_yticks(np.arange(len(UB))); ax.set_yticklabels(UB if k == 0 else [], fontsize=8)
        if k == 0:
            ax.set_ylabel("V 种类：唯一值数分箱")
        ax.set_xlabel("V 集中程度：众数比例分箱", fontsize=8)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        for i in range(len(UB)):
            for j in range(len(MB)):
                if np.isfinite(mat[i, j]):
                    n = nmat[i, j]
                    txt = (f"{mat[i,j]:.2f}\n(n={int(n)})" if k == 0
                           else f"{mat[i,j]:+.3f}\n(n={int(n)})")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.3,
                            color="white" if abs(mat[i, j]) > (0.65 if k == 0 else 0.65 * max(float(np.nanmax(np.abs(vals))), 0.01)) else INK)
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=8, color=GRAY)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("01B 同字段 R/V 二维热图：V 集中程度×V 种类分箱 的 s(R→V) 与 ΔC=C(full)−C(R-only)（首批 12 癌种）",
                 fontsize=13, color=INK, y=1.005)
    fig.text(0.5, -0.01,
             "同字段口径：R 为预测两态（有效实值=1；占位+缺失合并=0）；V 变量=observed 取值类别 + R=0 的“无V”状态，"
             "连续 V 按结构同款五分位离散化（唯一值≤5保留原离散值）；F=1−H(V|R)/H(V)，s=F−E_perm[F]（固定边际精确置换期望，同结构 s 定义）。"
             "ΔC 来自 full_vocab per_task_summary（C_full−C_Ronly；Cox 为主，MLP/SNN 为补充；无独立 V-only 臂，不将 full 称 V-only）。"
             "仅 V observed 且可算众数列进入网格；V恒定行应有 s（R 有变化时趋近 1；R 恒定时不可估）。",
             ha="center", fontsize=7.8, color=INK2)
    save(fig, d / "Main_01B_RV二维热图.png", "01",
         "主图01B 同字段 R/V 二维热图（s(R→V) 与 ΔC 同网格）")
    notes = ("# 01B R/V 二维热图方法说明（同字段）\n\n"
             "- 数据源：`results/experiment2_structure_20261212/views/<dataset>/snapshot.json` 的 nodes（患者级 R/V）"
             "与 `results/experiment1_statistics_20261212/tables/value_variation.csv`；只读派生，不改 results/、不训练。\n"
             "- 目标单位：首批 12 癌种研究编码列（V observed>0；V 空列排除）。\n"
             "- 横轴 V 集中程度：众数比例分箱 `<0.5 / 0.5–0.8 / 0.8–0.95 / >0.95`；"
             "纵轴 V 种类：唯一值数分箱 `1 / 2–5 / 6–10 / >10`。\n"
             "- 同字段 R→V：R 用预测两态（有效实值=1；占位+缺失合并=0）；V 变量在 observed 取离散取值，"
             "R=0 时为“无V”状态；连续 V 按结构同款五分位离散化（唯一值≤5保留原离散值）。"
             "F=1−H(V|R)/H(V)，s=F−E_perm[F]（固定边际精确置换期望，与结构 `pairwise._scores` 同实现）。"
             "当 V 恒定且 R 有变化时 s 趋近 1（R≈V 等价）；V 越多样 s(R→V) 越小；target 恒定/R 恒定时记不可估（—）。\n"
             "- ΔC：读取 `results/experiment2_readout_full_vocab_20261214/summary/per_task_summary.csv`，"
             "按 dataset×field×model 取 full 与 r_only 的 C_mean，ΔC=C_full−C_Ronly；Cox 为主面板，MLP/SNN 为补充。"
             "当前只有 full 与 R-only 两臂，无独立 V-only 臂；不将 full 标成 V-only。\n")
    (sup / "01B_RV二维热图_方法说明.md").write_text(notes, encoding="utf-8")
    INDEX.append(["01", "01B R/V 二维热图方法说明",
                  str((sup / "01B_RV二维热图_方法说明.md").relative_to(ROOT)), "—", "12 癌种", "complete"])
    print(f"01B same-field columns={len(per)} estimable={int(per['s_R_to_V'].notna().sum())}", flush=True)


def main() -> int:
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "逐癌种").mkdir(exist_ok=True)
    (OUT / "补充材料").mkdir(exist_ok=True)
    datasets = sorted(p.name for p in (BASE / "views").iterdir()
                      if (p / "snapshot.json").exists())
    loaded_by_ds = {dataset: load_dataset(dataset) for dataset in datasets}
    step01(loaded_by_ds, datasets)
    supplement(loaded_by_ds, datasets)
    summary_rows, pairs = main_table(loaded_by_ds, datasets)
    _rv_same_field_01b(OUT)
    write_readme(summary_rows, pairs)
    INDEX.append(["01", "实验二问题一展示说明（32 癌种）",
                  str((OUT / "README.md").relative_to(ROOT)), "—", "—", "complete"])
    append_index()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
