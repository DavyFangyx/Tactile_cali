#!/usr/bin/env python3
"""Plot the adaptive-K vs fixed-K=5 Stage-1 bidirectional F relation space.

Reads only the adaptive-K comparison table produced by
run_adaptive_k_relation_analysis.py; does not refit encoders or clusters.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN = ROOT / "results_display/阶段一二_结果整理/自适应K版本/数据表/固定K5与自适应K_关系比较.csv"
DEFAULT_OUT = ROOT / "results_display/阶段一二_结果整理/自适应K版本/主图/自适应K对比_阶段一_分区F_动作.png"
DS = {
    "TactileSelfAction": ("自采", "0/4/8"),
    "TactileUnderPressureAction": ("UnderPressure", "0/5/9"),
    "TactileMovePortAction": ("MovePort", "0/12/23"),
}
BLUE = "#326d9d"
INK = "#1f2933"


def setup_style():
    fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        family = font_manager.FontProperties(fname=fp).get_name()
    else:
        family = "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family,
        "font.size": 10,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c9d1da",
        "axes.labelcolor": INK,
        "xtick.color": "#526171",
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_IN))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    setup_style()
    df = pd.read_csv(args.input)
    df = df[df["dataset"].isin(DS)].copy()
    if "stage" in df.columns:
        df = df[df["stage"] == 1].copy()
    elif "pairing" in df.columns:
        df = df[df["pairing"].isna()].copy()
    if len(df) == 0:
        raise RuntimeError("no Stage-1 rows in comparison table")

    keys = ["dataset", "object_a", "object_b"]
    agg = df.groupby(keys, as_index=False)[[
        "F_a_to_b_fixed_k5", "F_b_to_a_fixed_k5",
        "F_a_to_b_adaptive", "F_b_to_a_adaptive", "cka",
        "k_a_adaptive", "k_b_adaptive",
    ]].mean(numeric_only=True)
    agg["n_folds"] = df.groupby(keys).fold.nunique().values

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 10.2))
    fig.subplots_adjust(left=.065, right=.975, top=.84, bottom=.16,
                        wspace=.25, hspace=.38)
    fig.suptitle("阶段一 · 自适应 K 与固定 K=5 的派生量双向 F 关系空间",
                 x=.04, y=.975, ha="left", fontsize=17, fontweight="bold")
    fig.text(.04, .927,
             "task_loso  |  每数据集 3 个代表折均值  |  8 个代表对象  |  "
             "自适应 K 由源训练集 PCA95 空间 silhouette 在 K=2..10 选择",
             fontsize=9.5, color="#627384")
    last_image = None
    for row_idx, mode in enumerate(("fixed_k5", "adaptive")):
        fa, fb = ("F_a_to_b_fixed_k5", "F_b_to_a_fixed_k5") if mode == "fixed_k5" else (
            "F_a_to_b_adaptive", "F_b_to_a_adaptive")
        for col_idx, (ds, (short, folds)) in enumerate(DS.items()):
            ax = axes[row_idx, col_idx]
            for xy, w, h, color in [
                ((0, 0), .1, .1, "#e2e8f0"),
                ((.9, 0), .1, .9, "#f4e6d7"),
                ((0, .9), .9, .1, "#f4e6d7"),
                ((.9, .9), .1, .1, "#d4e6f3"),
            ]:
                ax.add_patch(Rectangle(xy, w, h, color=color, lw=0, zorder=0))
            for value in (.1, .9):
                ax.axvline(value, color="#aab4bf", lw=.7, ls="--")
                ax.axhline(value, color="#aab4bf", lw=.7, ls="--")
            g = agg[agg.dataset == ds]
            image = ax.scatter(g[fa], g[fb], c=g["cka"], cmap="viridis",
                               vmin=0, vmax=1, s=42, edgecolors="white",
                               linewidths=.5, zorder=3)
            last_image = image
            ax.plot([0, 1], [0, 1], ls=":", lw=.7, color="#bac4cf")
            ax.set(xlim=(0, 1), ylim=(0, 1),
                   xlabel="F(A→B)", ylabel="F(B→A)")
            ax.set_aspect("equal")
            ax.set_xticks([0, .1, .5, .9, 1])
            ax.set_yticks([0, .1, .5, .9, 1])
            ax.tick_params(labelsize=8)
            ax.text(.05, .05, "弱\n关联", ha="center", va="center",
                    fontsize=6, color="#64748b")
            ax.text(.95, .95, "近似\n重合", ha="center", va="center",
                    fontsize=6, color=BLUE)
            ax.text(.45, .95, "B→A 方向候选", ha="center", va="center",
                    fontsize=7, color="#99663b")
            ax.text(.95, .45, "A→B 方向候选", ha="center", va="center",
                    rotation=90, fontsize=7, color="#99663b")
            label = "固定 K=5" if mode == "fixed_k5" else "自适应 K"
            ax.set_title(f"{short} · {label}\n代表折 {folds} · {len(g)} 对",
                         loc="left", fontsize=10.5)
            for oid, lab, offset in [
                ("spatial.load_total", "F ↔ L", (5, -14)),
                ("time.field_mean", "F ↔ 平均图", (5, 8)),
            ]:
                point = g[(g.object_a == "field.load") &
                          (g.object_b == oid)]
                if len(point) == 0:
                    continue
                p = point.iloc[0]
                ax.scatter([p[fa]], [p[fb]], marker="*", s=130,
                           facecolors="none", edgecolors="#b75e2a", zorder=4)
                ax.annotate(lab, (p[fa], p[fb]), xytext=offset,
                            textcoords="offset points", fontsize=8,
                            color="#8b4b27")
    cax = fig.add_axes([.33, .075, .34, .020])
    fig.colorbar(last_image, cax=cax, orientation="horizontal",
                 label="CKA：几何相似度")
    fig.text(.04, .025,
             "左下 ≤0.1：弱关联；右上 ≥0.9：近似重合；单边 ≥0.9：方向候选；其余部分关联。"
             "CKA 不随 K 改变（来自同一冻结编码）。F 不替代连续派生核验。",
             fontsize=8, color="#64748b")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)
    print(str(out))


if __name__ == "__main__":
    main()
