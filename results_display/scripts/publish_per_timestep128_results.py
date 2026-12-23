#!/usr/bin/env python3
"""Publish the existing 128-channel tables into the ordinary stage folders.

Presentation only: no encoding, fitting, clustering or metric computation.
"""
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from present_stage12_results import ORDER, NAMES, PAIR_IDS, setup_style
from review_per_timestep128_results import plot_pca, normalized_probe_summaries

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display/阶段一二_结果整理"
SOURCE = OUT / "per_timestep_128_v1"
VERSION = "per_timestep_128_v1"
DS = {"TactileSelfAction": ("自采", 9, "0/4/8"),
      "TactileUnderPressureAction": ("UnderPressure", 10, "0/5/9"),
      "TactileMovePortAction": ("MovePort", 24, "0/12/23")}
PROTOCOLS = {"task_loso": "动作 Y · 跨受试者", "identity_multiaction_pooled": "身份 S · 跨录制、多动作"}
HEAD_LABEL = {"linear": "Linear", "mlp": "MLP"}
BLUE, ORANGE = "#326d9d", "#c77b42"


def publication_name(stage, filename, scope="", head="linear"):
    """One public name per purpose; None denotes a superseded duplicate."""
    stem=Path(filename).stem
    protocol=("同动作" if scope=="identity_action" or "同动作" in stem or "身份分动作" in stem else
              "身份" if "identity_multiaction_pooled" in scope or "identity_multiaction_pooled" in stem or
              "身份多动作" in stem or "多动作身份" in stem or "身份读出" in stem or "_身份_" in stem else "动作")
    dataset=next((s for s in ("UnderPressure","MovePort","自采","UP","MP")
                  if stem.startswith(s+"_") or stem.endswith("_"+s)),None)
    dataset={"UnderPressure":"UP","MovePort":"MP"}.get(dataset,dataset)
    model="MLP" if head.lower()=="mlp" or "_MLP" in stem else "Linear"
    if "阳性对照" in stem or stem=="图_阶段一_双向恢复" or "完整场与全部派生量_恢复关系空间" in stem:
        return None
    if "母量子量" in stem or "母子恢复" in stem:
        return f"母子恢复_{protocol}_{model}.png"
    elif "双向恢复" in stem or any(s in stem for s in ("两两恢复","配对恢复","同动作恢复")):
        return (f"{dataset}_同动作恢复_{model}.png" if protocol=="同动作" else
                f"{'两两恢复' if stage==1 else '配对恢复'}_{protocol}_{model}.png")
    elif "双向F" in stem or "关联F" in stem or "分区F" in stem:
        return f"分区F_{protocol}.png"
    elif "CKA" in stem:
        return f"{dataset}_{protocol}CKA.png"
    elif "PCA" in stem:
        return f"{dataset}_PCA.png"
    else:
        return f"{dataset}_{protocol}读出.png"


def publication_section(filename, scope=""):
    """Use LOSO recovery as the main reference; identity recovery is appendix."""
    stem=Path(filename).stem
    identity_recovery=("恢复" in stem and
                       ("身份" in stem or "同动作" in stem or scope.startswith("identity_")))
    return "补充" if identity_recovery else "主图"


def main():
    setup_style()
    stage1 = pd.read_csv(SOURCE / "标签信息_阶段一.csv")
    stage2 = pd.read_csv(SOURCE / "拆分信息_阶段二.csv")
    relation = pd.read_csv(SOURCE / "派生量关系_代表折.csv")
    recovery = pd.read_csv(SOURCE / "双向恢复_逐折.csv")
    branch = pd.read_csv(ROOT / "experiments/full_sequence_har/stage2_decoupling_formal_per_timestep_128_v1/aggregate/stage2_branch_summary.csv")
    branch["mlp_U"] = branch.test_no_input_prior_ce_mean - branch.mlp_test_ce_mean
    normalized = normalized_probe_summaries(SOURCE)
    native = pd.read_csv(ROOT / "experiments/full_sequence_har/stage2_decoupling_formal_per_timestep_128_v1/aggregate/stage2_native_recovery_summary.csv")
    assert set(relation.representation_version) == {VERSION}
    assert set(recovery.representation_version) == {VERSION}
    catalog = []
    full_recovery = SOURCE / "全量双向恢复"
    full_index = full_recovery / "图表索引.json"

    with tempfile.TemporaryDirectory(prefix="tauch_publish128_") as temp:
        work = Path(temp)
        for stage in (1, 2):
            for sub in ("主图", "补充", "数据表"):
                (work / f"0{stage}_阶段{'一' if stage == 1 else '二'}" / sub).mkdir(parents=True)

        def folder(stage):
            return work / ("01_阶段一" if stage == 1 else "02_阶段二")

        def finish(fig, stage, name, title, scope, table, supplement=False):
            if full_index.exists() and ("阳性对照" in name or name=="图_阶段一_双向恢复"):
                plt.close(fig)
                return
            dest = folder(stage) / ("补充" if supplement else "主图") / (name + ".png")
            fig.savefig(dest, dpi=170, bbox_inches="tight", pad_inches=.15,
                        metadata={"Description": f"{VERSION}; {scope}; {table}"})
            plt.close(fig)
            catalog.append({"stage": stage, "title": title, "scope": scope,
                            "representation_version": VERSION,
                            "png": str(dest.relative_to(folder(stage))),
                            "source_table": str((SOURCE/table).relative_to(ROOT)) if (SOURCE/table).exists() else
                            "experiments/full_sequence_har/stage2_decoupling_formal_per_timestep_128_v1/aggregate/"+table})

        def header(fig, title, scope):
            fig.suptitle(title, x=.04, y=.98, ha="left", fontsize=16, fontweight="bold")
            fig.text(.04, .92, f"{VERSION}  |  {scope}", fontsize=9, color="#64748b")

        def heatmap(ax, frame, limits=None, annotate=False, sequential=False):
            values = np.asarray(frame, float)
            valid = values[np.isfinite(values)]
            if sequential:
                norm = Normalize(0, 1)
                cmap = plt.get_cmap("Blues").copy()
            else:
                if isinstance(limits, tuple):
                    norm = TwoSlopeNorm(vmin=limits[0], vcenter=0, vmax=limits[1])
                else:
                    bound = float(limits) if limits is not None else (max(.1, float(np.max(np.abs(valid)))) if valid.size else 1.)
                    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
                cmap = plt.get_cmap("RdBu_r").copy()
            cmap.set_bad("#edf0f3")
            image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, norm=norm)
            ax.set_xticks(range(frame.shape[1])); ax.set_xticklabels(frame.columns)
            ax.set_yticks(range(frame.shape[0])); ax.set_yticklabels(frame.index)
            ax.tick_params(length=0, labelsize=9)
            if annotate:
                for (i,j), value in np.ndenumerate(values):
                    text = f"{value:.2f}" if np.isfinite(value) else "—"
                    dark = np.isfinite(value) and (norm(value) > .65 if sequential else abs(norm(value)-.5)>.34)
                    ax.text(j,i,text,ha="center",va="center",fontsize=8,
                            color="white" if dark else "#25374a")
            return image

        def readability_limits(frames, absolute):
            values = np.concatenate([np.asarray(f, float).ravel() for f in frames])
            values = values[np.isfinite(values)]
            if absolute:
                return (min(-.05, float(values.min())) if values.size else -.05, 1.)
            return max(.05, float(np.max(np.abs(values)))) if values.size else 1.

        # Ratios and paired changes are computed per fold, before any mean.
        for ds, (short, folds, _) in DS.items():
            for protocol, target in PROTOCOLS.items():
                subset = normalized[(normalized.stage == 1) & (normalized.dataset == ds) &
                                    (normalized.protocol_type == protocol)]
                values = subset.pivot(index="node",columns="head",values="score_mean").reindex(ORDER)
                relative = subset.pivot(index="node",columns="head",values="delta_mean").reindex(ORDER)
                labels = [NAMES[o] + ("（原点）" if o == "field.load" else "") for o in ORDER]
                fig, axes = plt.subplots(2,2,figsize=(10,24))
                fig.subplots_adjust(left=.30,right=.94,top=.90,bottom=.06,hspace=.18,wspace=.30)
                header(fig,f"{short} · 阶段一对象的信息读出（绝对量与相对完整载荷场）",
                       f"{target}；{folds} 折；上排归一化可读性，下排相对完整载荷场变化；逐折计算后平均")
                for row, frame in enumerate((values, relative)):
                    limits = readability_limits([frame.values], absolute=row == 0)
                    for col_idx, arch in enumerate(("linear","mlp")):
                        ax = axes[row][col_idx]
                        data = frame[[arch]].astype(float).copy()
                        data.columns = [HEAD_LABEL[arch]]
                        data.index = labels
                        image = heatmap(ax, data, limits=limits, annotate=True)
                        origin_row = data.index.get_loc("完整载荷场（原点）")
                        ax.add_patch(Rectangle((-0.5, origin_row-0.5), 1, 1, fill=False,
                                               edgecolor="#b45309", lw=1.8, zorder=6))
                        kind = r"绝对 $\widetilde{U}$" if row == 0 else r"相对完整场 $\Delta\widetilde{U}$"
                        ax.set_title(f"{HEAD_LABEL[arch]} · {kind}", pad=10, fontsize=11)
                        if col_idx == 1:
                            ax.set_yticklabels([])
                        plt.colorbar(image, ax=ax, fraction=.07, pad=.04,
                                     label=r"$\widetilde{U}$（无量纲）" if row == 0 else r"$\Delta\widetilde{U}$（无量纲）")
                fig.text(.04,.02,"归一化可读性 = 1 − CE读出 / CE先验：1=零预测损失，0=先验，负值=差于先验。\n"
                         "橙框 = 差分原点：完整载荷场（field.load）。下排按同折、相同实例减去完整场；两列同排共享色标。负值保留，缺测／不可比为灰格，不同协议分别解释。",fontsize=9,color="#64748b")
                finish(fig,1,f"{short}_{protocol}_阶段一",f"{short} · {target}归一化读出（绝对／相对完整载荷场）",f"{folds} folds; metric=1-ce/prior_ce; paired per fold", "标签读出_归一化汇总.csv")

                roles = ["X","theta","R","joint","theta_mean","theta_std"]
                sub = normalized[(normalized.stage==2)&(normalized.dataset==ds)&(normalized.protocol_type==protocol)]
                fig, axes = plt.subplots(2,2,figsize=(14,14))
                fig.subplots_adjust(left=.11,right=.95,top=.87,bottom=.12,wspace=.28,hspace=.34)
                header(fig,f"{short} · 阶段二四输入与因子读出（绝对量与相对母量 X）",
                       f"{target}；{folds} 折；逐折归一化与差分后汇总；共同可评价支持")
                matrices = {}
                for head in ("linear","mlp"):
                    absolute = sub[sub['head']==head].pivot(index="pairing",columns="node",values="score_mean").reindex(index=PAIR_IDS,columns=roles)
                    relative = sub[sub['head']==head].pivot(index="pairing",columns="node",values="delta_mean").reindex(index=PAIR_IDS,columns=roles)
                    absolute.columns=["X（原点）","θ","R","联合","均值子项","标准差子项"]
                    relative.columns=absolute.columns
                    matrices[head] = (absolute, relative)
                for row, kind in enumerate((r"绝对 $\widetilde{U}$", r"相对母量 X：$\Delta\widetilde{U}$")):
                    limits = readability_limits([matrices[h][row].values for h in ("linear","mlp")], absolute=row==0)
                    for col_idx, (head_key, head) in enumerate((("linear","Linear"),("mlp","MLP"))):
                        ax = axes[row][col_idx]
                        image = heatmap(ax, matrices[head_key][row], limits=limits, annotate=True)
                        ax.add_patch(Rectangle((-0.5, -0.5), 1, len(PAIR_IDS), fill=False,
                                               edgecolor="#b45309", lw=1.8, zorder=6))
                        ax.set_title(f"{head} · {kind}", pad=12)
                        plt.colorbar(image,ax=ax,fraction=.025,pad=.025,
                                     label=r"$\widetilde{U}$（无量纲）" if row==0 else r"$\Delta\widetilde{U}$（无量纲）")
                        plt.setp(ax.get_xticklabels(),rotation=30,ha="right")
                fig.text(.04,.03,"归一化可读性 = 1 − CE读出 / CE先验；1=零预测损失，0=先验，负值=差于先验。\n"
                         "橙框 = 差分原点：母量 X。下排按同配对、同折、相同实例减去母量 X；X 差分为0。联合为 concat(Zθ,ZR)，灰格为不适用／不可比；同排共享色标。",fontsize=9,color="#64748b")
                finish(fig,2,f"{short}_{protocol}_阶段二",f"{short} · {target}归一化四输入读出（绝对／相对母量 X）",f"{folds} folds; metric=1-ce/prior_ce; paired per fold", "标签读出_归一化汇总.csv")

            same = normalized[(normalized.stage==1)&(normalized.dataset==ds)&(normalized.protocol_type=="identity_action")]
            if not same.empty:
                fig,axes=plt.subplots(2,2,figsize=(16,26))
                fig.subplots_adjust(left=.24,right=.95,top=.88,bottom=.12,wspace=.10,hspace=.16)
                header(fig,f"{short} · 同动作身份读出（绝对量与相对完整载荷场）",
                       f"{folds} 折；动作分层；逐折归一化与相对同动作完整场的差分后汇总")
                matrices={}
                for arch in ("linear","mlp"):
                    matrices[arch]=[same[same['head']==arch].pivot(index="node",columns="action",values=c).reindex(ORDER)
                                    for c in ("score_mean","delta_mean")]
                for row,(kind,cbl) in enumerate(((r"绝对 $\widetilde{U}$",r"$\widetilde{U}_S$（无量纲）"),
                                                 (r"相对完整场 $\Delta\widetilde{U}$",r"$\Delta\widetilde{U}_S$（无量纲）"))):
                    limits=readability_limits([matrices[h][row].values for h in ("linear","mlp")],absolute=row==0)
                    for col_idx,arch in enumerate(("linear","mlp")):
                        frame=matrices[arch][row].copy()
                        frame.index=[NAMES[o] + ("（原点）" if o=="field.load" else "") for o in ORDER]
                        ax=axes[row][col_idx]
                        image=heatmap(ax,frame,limits=limits,annotate=True)
                        origin_row=frame.index.get_loc("完整载荷场（原点）")
                        ax.add_patch(Rectangle((-0.5, origin_row-0.5), frame.shape[1], 1, fill=False,
                                               edgecolor="#b45309", lw=1.8, zorder=6))
                        ax.set_title(f"{HEAD_LABEL[arch]} · {kind}", pad=10)
                        if col_idx==1: ax.set_yticklabels([])
                        plt.setp(ax.get_xticklabels(),rotation=50,ha="right",fontsize=8)
                        plt.colorbar(image,ax=ax,fraction=.025,pad=.025,label=cbl)
                fig.text(.04,.035,"每格为同动作身份协议的逐折归一化读出均值：1=零预测损失，0=先验，负值=差于先验。\n"
                         "橙框 = 差分原点：完整载荷场（field.load）。下排逐折减去同动作、相同实例的完整场得分；正值表示当前探针读出更好；同排共享色标，缺项灰显。",fontsize=9,color="#64748b")
                finish(fig,1,f"{short}_身份分动作",f"{short} · 同动作身份归一化读出（绝对／相对完整载荷场）",f"{folds} folds; metric=1-ce/prior_ce; paired per fold", "标签读出_归一化汇总.csv")

        # Pair relations use only the newly computed representative folds.
        for stage in (1,2):
            part=relation[relation.pairing.isna() if stage==1 else relation.pairing.notna()]
            keys=["dataset","object_a","object_b"]+([] if stage==1 else ["pairing"])
            averaged=part.groupby(keys,as_index=False)[["F_a_to_b","F_b_to_a","cka"]].mean()
            averaged["representation_version"]=VERSION
            averaged["n_folds"]=3
            fig,axes=plt.subplots(1,3,figsize=(14,5.8))
            fig.subplots_adjust(left=.065,right=.97,top=.80,bottom=.22,wspace=.28)
            header(fig,f"阶段{'一' if stage==1 else '二'} · 派生量的双向 F 关系空间",
                   "task_loso；每数据集 3 个代表折均值；"+("8 个代表对象" if stage==1 else "T1/T3/T4/D1/D2 的 X、θ、R"))
            for ax,(ds,(short,_,folds)) in zip(axes,DS.items()):
                for xy,w,h,color in [((0,0),.1,.1,"#e2e8f0"),((.9,0),.1,.9,"#f4e6d7"),
                                      ((0,.9),.9,.1,"#f4e6d7"),((.9,.9),.1,.1,"#d4e6f3")]:
                    ax.add_patch(Rectangle(xy,w,h,color=color,lw=0,zorder=0))
                for value in (.1,.9):
                    ax.axvline(value,color="#aab4bf",lw=.7,ls="--");ax.axhline(value,color="#aab4bf",lw=.7,ls="--")
                g=averaged[averaged.dataset==ds]
                image=ax.scatter(g.F_a_to_b,g.F_b_to_a,c=g.cka,cmap="viridis",vmin=0,vmax=1,s=40,edgecolors="white",linewidth=.5,zorder=3)
                ax.plot([0,1],[0,1],ls=":",lw=.7,color="#bac4cf")
                ax.set(xlim=(0,1),ylim=(0,1),xlabel="F(A→B)",ylabel="F(B→A)")
                ax.set_aspect("equal");ax.set_xticks([0,.1,.5,.9,1]);ax.set_yticks([0,.1,.5,.9,1]);ax.tick_params(labelsize=8)
                ax.text(.05,.05,"弱\n关联",ha="center",va="center",fontsize=6,color="#64748b")
                ax.text(.95,.95,"近似\n重合",ha="center",va="center",fontsize=6,color=BLUE)
                ax.text(.45,.95,"B→A 方向候选",ha="center",va="center",fontsize=7,color="#99663b")
                ax.text(.95,.45,"A→B 方向候选",ha="center",va="center",rotation=90,fontsize=7,color="#99663b")
                ax.set_title(f"{short} · {len(g)} 对\n代表折 {folds}",loc="left",fontsize=11)
                if stage==1:
                    for oid,label,offset in [("spatial.load_total","F ↔ L",(5,-14)),("time.field_mean","F ↔ 平均图",(5,8))]:
                        point=g[(g.object_a=="field.load")&(g.object_b==oid)].iloc[0]
                        ax.scatter([point.F_a_to_b],[point.F_b_to_a],marker="*",s=115,facecolors="none",edgecolors="#b75e2a",zorder=4)
                        ax.annotate(label,(point.F_a_to_b,point.F_b_to_a),xytext=offset,textcoords="offset points",fontsize=8,color="#8b4b27")
            cax=fig.add_axes([.33,.09,.34,.025]);fig.colorbar(image,cax=cax,orientation="horizontal",label="CKA：几何相似度")
            fig.text(.04,.025,"左下 ≤0.1：弱关联；右上 ≥0.9：近似重合；单边 ≥0.9：方向候选；其余部分关联。F 不替代连续派生核验。",fontsize=8,color="#64748b")
            label="阶段一" if stage==1 else "阶段二"
            finish(fig,stage,f"图_{label}_双向F关系空间",f"{label} · 双向F关系空间","3 representative folds / dataset", "派生量关系_代表折.csv")

            for ds,(short,_,folds) in DS.items():
                g=averaged[averaged.dataset==ds]
                if stage==1:
                    objects=list(dict.fromkeys(part[part.dataset==ds].object_a.tolist()+part[part.dataset==ds].object_b.tolist()))
                    matrix=pd.DataFrame(np.nan,index=objects,columns=objects)
                    for row in g.itertuples(): matrix.loc[row.object_a,row.object_b]=matrix.loc[row.object_b,row.object_a]=row.cka
                    matrix.index=[NAMES[o] for o in objects];matrix.columns=[NAMES[o] for o in objects]
                else:
                    matrix=g.pivot(index="pairing",columns=["object_a","object_b"],values="cka")
                    matrix=matrix.reindex([p for p in PAIR_IDS if p in matrix.index])
                    matrix.columns=[a+" ↔ "+b for a,b in matrix.columns]
                fig,ax=plt.subplots(figsize=(10,8))
                fig.subplots_adjust(left=.27,right=.88,top=.83,bottom=.27)
                header(fig,f"{short} · {label} CKA",f"task_loso；代表折 {folds}；所选对象／配对")
                image=heatmap(ax,matrix,annotate=True,sequential=True)
                plt.setp(ax.get_xticklabels(),rotation=40,ha="right",fontsize=8)
                fig.colorbar(image,ax=ax,fraction=.04,pad=.04)
                finish(fig,stage,f"{short}_task_loso_{label}CKA",f"{short} · {label} CKA","3 representative folds", "派生量关系_代表折.csv")
            part.to_csv(folder(stage)/"数据表/表_对象关系逐折.csv.gz",index=False,compression="gzip")
            averaged.to_csv(folder(stage)/"数据表/表_对象关系与证据.csv",index=False)

        test=recovery[(recovery['head']=="linear")&(recovery.split=="test")]
        mean=test.groupby(["dataset","source","target"],as_index=False).S.mean()
        fig,axes=plt.subplots(1,2,figsize=(12,5.8))
        fig.subplots_adjust(left=.11,right=.96,top=.8,bottom=.2,wspace=.3)
        header(fig,"阶段一 · 已知派生方向的连续恢复","task_loso；Linear 时间对齐读回；三个数据集全部 43 折")
        for ax,target,title in zip(axes,["spatial.load_total","time.field_mean"],["完整场 ↔ 总载荷","完整场 ↔ 平均图"]):
            for j,(ds,(short,folds,_)) in enumerate(DS.items()):
                g=mean[mean.dataset==ds]
                a=g[(g.source=="field.load")&(g.target==target)].S.iloc[0]
                b=g[(g.source==target)&(g.target=="field.load")].S.iloc[0]
                ax.plot([a,b],[j,j],color="#c5ced8",lw=1.5)
                ax.scatter([a],[j],color=BLUE,s=50,label="完整场→子量" if j==0 else None)
                ax.scatter([b],[j],color=ORANGE,s=50,marker="D",label="子量→完整场" if j==0 else None)
                for value,offset in [(a,12),(b,-20)]:ax.annotate(f"{value:.3f}",(value,j),xytext=(0,offset),textcoords="offset points",ha="center",fontsize=9)
            ax.axvline(0,color="#94a3b8",lw=.8);ax.set_yticks(range(3));ax.set_yticklabels([f"{v[0]}（{v[1]}折）" for v in DS.values()])
            ax.set_ylim(2.6,-.6);ax.set_xlim(-1.1,1.1);ax.set_title(title,pad=12);ax.set_xlabel("测试 S 的折均值（负值保留）")
        axes[1].set_yticklabels([])
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,frameon=False,loc="lower center",bbox_to_anchor=(.5,.085),ncol=2,fontsize=9)
        fig.text(.04,.045,"S=1−MSE/训练均值基线MSE；不同目标采用各自基线。单折离群值与 fold0 MLP 补充均保留在明细。",fontsize=8,color="#64748b")
        finish(fig,1,"图_阶段一_双向恢复","阶段一 · 已知关系阳性对照","43 folds; linear", "双向恢复_逐折.csv",
               supplement=full_index.exists())

        # Same two-direction square model as the F plot, now on continuous S.
        # S may be negative: preserve it and use equal, shared axis limits.
        fig,axes=plt.subplots(1,3,figsize=(14,6.4))
        fig.subplots_adjust(left=.065,right=.97,top=.80,bottom=.25,wspace=.28)
        header(fig,"阶段一 · 双向连续恢复关系空间",
               "A 固定为完整场 F；B 为总载荷 L 或平均图；task_loso；Linear；全部 43 折测试 S 均值")
        square_rows=[]
        for ax,(ds,(short,folds,_)) in zip(axes,DS.items()):
            ax.set_facecolor("#f4f6f8")
            ax.add_patch(Rectangle((0,0),1,1,facecolor="white",edgecolor="#94a3b8",lw=.8,zorder=0))
            ax.axvline(0,color="#a6b3c0",lw=.8);ax.axhline(0,color="#a6b3c0",lw=.8)
            ax.plot([-1,1],[-1,1],color="#b5c0cb",lw=.8,ls=":",zorder=1)
            ax.axvline(1,color="#94a3b8",lw=.7,ls="--")
            ax.axhline(1,color="#94a3b8",lw=.7,ls="--")
            for target,label,color,marker in (("spatial.load_total","总载荷 L",BLUE,"o"),
                                              ("time.field_mean","平均图",ORANGE,"D")):
                g=mean[mean.dataset==ds]
                a=float(g[(g.source=="field.load")&(g.target==target)].S.iloc[0])
                b=float(g[(g.source==target)&(g.target=="field.load")].S.iloc[0])
                ax.plot([a,a],[0,b],color=color,lw=.7,alpha=.45,zorder=1)
                ax.plot([0,a],[b,b],color=color,lw=.7,alpha=.45,zorder=1)
                ax.scatter([a],[b],s=90,c=color,marker=marker,edgecolors="white",linewidth=.8,zorder=4)
                ax.annotate(f"{label}\n({a:.3f}, {b:.3f})",(a,b),xytext=(-9,10),
                            textcoords="offset points",ha="right",va="bottom",fontsize=9,color=color)
                square_rows.append({"dataset":ds,"A":"field.load","B":target,
                                    "S_A_to_B":a,"S_B_to_A":b,"n_folds":folds,
                                    "protocol":"task_loso","head":"linear","split":"test",
                                    "aggregation":"arithmetic_mean_over_folds",
                                    "representation_version":VERSION})
            ax.set(xlim=(-1.05,1.08),ylim=(-1.05,1.08),
                   xlabel="S(A→B)：完整场 → 子量",ylabel="S(B→A)：子量 → 完整场")
            ax.set_aspect("equal")
            ax.set_xticks([-1,-.5,0,.5,1]);ax.set_yticks([-1,-.5,0,.5,1])
            ax.tick_params(labelsize=8)
            ax.set_title(f"{short} · {folds} 折",loc="left",fontsize=12,pad=12)
        handles=[Line2D([],[],marker=marker,color="none",markerfacecolor=color,
                        markeredgecolor="white",markersize=8,label=label)
                 for label,color,marker in (("F ↔ 总载荷 L",BLUE,"o"),("F ↔ 平均图",ORANGE,"D"))]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.125),ncol=2,frameon=False,fontsize=10)
        fig.text(.04,.065,"白色单位方形为 0≤S≤1；灰区保留负 S（比训练均值基线更差）；虚线对角表示两向恢复分数相同。",
                 fontsize=9,color="#64748b")
        fig.text(.04,.025,"S=1−MSE/训练有效均值基线MSE；不套用 F 的 0.1/0.9 阈值。两向目标与基线不同，不据此证明原生可逆或不可逆。",
                 fontsize=8,color="#64748b")
        finish(fig,1,"图_阶段一_阳性对照_双向恢复关系空间" if full_index.exists() else "图_阶段一_双向恢复关系空间",
               "阶段一 · 已知关系阳性对照方形图",
               "43 folds; linear; mean S; negative scores retained", "双向恢复_逐折.csv",
               supplement=full_index.exists())
        pd.DataFrame(square_rows).to_csv(folder(1)/("数据表/表_阳性对照_双向恢复关系空间.csv" if full_index.exists()
                                                  else "数据表/表_双向恢复关系空间.csv"),index=False)

        # Current tables, not the old cached presentation copies.
        normalized[normalized.stage==1].to_csv(folder(1)/"数据表/表_对象信息读出.csv",index=False)
        recovery.to_csv(folder(1)/("数据表/表_阳性对照_双向恢复_逐折.csv" if full_index.exists() else "数据表/表_双向恢复_逐折.csv"),index=False)
        mean.to_csv(folder(1)/("数据表/表_阳性对照_双向恢复_汇总.csv" if full_index.exists() else "数据表/表_双向恢复_汇总.csv"),index=False)
        normalized[normalized.stage==2].to_csv(folder(2)/"数据表/表_四输入与因子读出.csv",index=False)
        stage2.to_csv(folder(2)/"数据表/表_配对效应.csv",index=False)
        native.to_csv(folder(2)/"数据表/表_原生恢复.csv",index=False)
        for ds,(short,_,_) in DS.items():
            path=folder(1)/"补充"/(short+"_PCA第0折.png")
            plot_pca(SOURCE,dataset=ds,destination=path)
            catalog.append({"stage":1,"title":short+" · PCA标签着色","scope":"fold 0; train PCA",
                            "representation_version":VERSION,"png":str(path.relative_to(folder(1))),
                            "source_table":str((SOURCE/"PCA坐标_代表折.csv").relative_to(ROOT))})

        if full_index.exists():
            full_table=full_recovery/"双向恢复_全对象汇总.csv"
            complete=pd.read_csv(full_table)
            shutil.copyfile(full_recovery/"表_对象编号.csv",folder(1)/"数据表/表_对象编号.csv")
            for entry in json.loads(full_index.read_text()):
                stage=int(entry['stage'])
                if publication_name(stage,entry['file'],entry['scope'],entry.get('head','linear')) is None:
                    continue
                target=folder(stage)/publication_section(entry['file'],entry['scope'])/entry['file']
                source=(OUT/entry['png'] if entry.get('png') else full_recovery/"图"/entry['file'])
                shutil.copyfile(source,target)
                catalog.append({"stage":stage,"title":target.stem.replace('图_',''),
                    "scope":entry['scope']+'; all recorded folds; '+entry.get('head','linear'),
                    "head":entry.get('head','linear'),
                    "representation_version":VERSION,"png":str(target.relative_to(folder(stage))),
                    "source_table":str(full_table.relative_to(ROOT))})
            for stage in (1,2):
                complete[complete.stage==stage].to_csv(folder(stage)/"数据表/表_全量双向恢复_汇总.csv",index=False)
                complete[(complete.stage==stage)&(complete.protocol=='task_loso')].to_csv(
                    folder(stage)/"数据表/表_双向恢复关系空间.csv",index=False)

        # The stage folders are the only public PNG location. Preserve custom
        # mother/child images byte-for-byte while standardizing their names.
        names={}
        for entry in catalog:
            stage=entry['stage'];old=folder(stage)/entry['png']
            canonical=publication_name(stage,old.name,entry['scope'],entry.get('head','linear'))
            assert canonical is not None,old
            supplement=(old.parent.name=='补充' or "CKA" in canonical or canonical.startswith('分区F_') or
                        publication_section(canonical,entry['scope'])=='补充')
            target=folder(stage)/('补充' if supplement else '主图')/canonical
            target.parent.mkdir(exist_ok=True)
            assert target==old or not target.exists(),target
            if target!=old:old.rename(target)
            names[str(old.relative_to(folder(stage)))]=str(target.relative_to(folder(stage)))
            entry['png']=str(target.relative_to(folder(stage)))
            entry['title']=target.stem.replace('_',' · ')

        for stage in (1,2):
            current=[r for r in catalog if r['stage']==stage]
            current.sort(key=lambda r:(r['png'].split('/')[0]!='主图',
                                       "母子恢复" not in r['png'],r['png']))
            pd.DataFrame(current).to_csv(folder(stage)/"图表索引.csv",index=False)
            lines=[f"# 阶段{'一' if stage==1 else '二'} · 当前128通道结果","",f"**版本：`{VERSION}`。**",
                   "", "标签／拆分读出使用全部43折。F／CKA只覆盖每个数据集3个代表折，图上写明对象／配对范围；不混用覆盖。",
                   "", "标签／身份热力图使用归一化可读性 `Ũ = 1 − CE读出 / CE先验`（无量纲）。1=零预测损失，0=先验，负值保留；下排是同折同支撑下相对母量的差分。先逐折计算再平均，Linear／MLP同排共享色标。",
                   "", "短文件名省略目录已有的阶段。UP=UnderPressure，MP=MovePort；动作=task_loso，身份=多动作跨录制身份，同动作=按动作分层的身份协议。恢复图中的Linear／MLP是恢复头；标签读出图每张同时展示两种探针。",
                   "", "恢复关系以动作LOSO为主图参照，多动作／同动作身份恢复放补充，核对协议变化下的一致性。动作／身份标签读出仍分别保留在主图。",
                   "", "[研究结论与恢复解释](../per_timestep_128_v1/README.md)"]
            for section in ('主图','补充'):
                lines += ["", "## "+section, ""]
                lines += [f"- [{r['title']}]({r['png']}) · {r['scope']}" for r in current
                          if r['png'].split('/')[0]==section]
            lines += ["", "## 数据表", ""]+[f"- [{p.name}](数据表/{p.name})" for p in sorted((folder(stage)/"数据表").iterdir())]
            if full_index.exists():
                lines += ["", "全量恢复覆盖全部登记对象、12组配对、全部外层折及所有已保存协议；头为Linear。"
                          "[逐折数值、覆盖与方法](../per_timestep_128_v1/全量双向恢复/README.md)。"
                          "负S全部保留，仅显示坐标压缩负半轴。身份协议F／CKA仍未重算。MLP母子量恢复图待生成后纳入。"]
                if stage==2 and (full_recovery/'总体关系_阶段二.md').exists():
                    lines += ["", "[总体分布与联合平均改善](../per_timestep_128_v1/全量双向恢复/总体关系_阶段二.md)：先看数据集／配对汇总，再看个别关系。"]
            else:
                lines += ["", "身份协议F／CKA及阶段二学习式联合恢复尚未重算，本目录不展示旧版对应图。历史结果移至上级 `历史_全局8维/`。"]
            (folder(stage)/"README.md").write_text("\n".join(lines)+"\n")

        for stage in (1,2):
            name=folder(stage).name
            if (OUT/name).exists(): shutil.rmtree(OUT/name)
            shutil.move(str(work/name),str(OUT/name))
        if full_index.exists():
            entries=[]
            for entry in json.loads(full_index.read_text()):
                source_name=entry.get('file',Path(entry.get('png','')).name)
                canonical=publication_name(entry['stage'],source_name,entry['scope'],entry.get('head','linear'))
                if canonical is None:continue
                public=next(r['png'] for r in catalog if Path(r['png']).name==canonical)
                entries.append({**entry,'file':canonical,
                    'png':('01_阶段一/' if entry['stage']==1 else '02_阶段二/')+public})
            full_index.write_text(json.dumps(entries,ensure_ascii=False,indent=2))
            # Remove staging duplicates only after public files are committed.
            if (full_recovery/'图').exists():shutil.rmtree(full_recovery/'图')
        (OUT/"manifest.json").write_text(json.dumps({"representation_version":VERSION,
            "generated_at":datetime.now(timezone.utc).isoformat(),"presentation_only":True,
            "label_readout_metric":{"definition":"1-ce/prior_ce","unit":"dimensionless",
                                    "aggregation":"normalize_and_pair_by_fold_then_average",
                                    "reference_support":"exact_train_val_test_instance_ids",
                                    "negative_values_retained":True,"same_row_shared_color_limits":True},
            "probe_folds":{"TactileSelfAction":9,"TactileUnderPressureAction":10,"TactileMovePortAction":24},
            "relation_coverage":"8 stage1 objects; T1/T3/T4/D1/D2 X/theta/R; 3 folds per dataset; task_loso",
            "continuous_recovery_coverage": (json.loads((full_recovery/"manifest.json").read_text())
                                             if full_index.exists() else "positive_controls_only"),
            "figure_index":[{**r,"png":("01_阶段一/" if r['stage']==1 else "02_阶段二/")+r['png']} for r in catalog]},ensure_ascii=False,indent=2))
        (OUT/"README.md").write_text("# 阶段一、阶段二 · 当前结果\n\n"
            "当前版本：**per_timestep_128_v1**。主图与阶段数据表均已切换到此版本。\n\n"
            "- [阶段一：派生量、标签关系与双向恢复](01_阶段一/README.md)\n"
            "- [阶段二：因子、剩余与联合信息](02_阶段二/README.md)\n"
            "- [简明结果说明与覆盖边界](per_timestep_128_v1/README.md)\n\n"+
            ("双向连续恢复现覆盖43个登记对象的全部两两关系、阶段二12组配对及子项，全部43折和已保存协议；主头为Linear。\n\n" if full_index.exists() else "")+
            "探针／拆分为全部43折；F／CKA为每数据集3个代表折，不是全对象全折矩阵。"
            "旧8维展示、重复图已清理；当前图只保存在两阶段的主图／补充中，分析目录保存数据和说明。MLP母子量恢复图待用户生成后加入。\n\n"
            "文件名省略目录已有的阶段，采用短名：母子恢复、两两恢复、配对恢复、动作读出、身份读出。UP=UnderPressure、MP=MovePort；身份指多动作身份，同动作指按动作分层的身份。恢复图标明Linear／MLP，标签读出图同时展示两者。\n\n"
            "重绘：`python results_display/scripts/publish_per_timestep128_results.py`。仅使用已算结果，不训练或拟合。\n")
    print(json.dumps({"version":VERSION,"published_figures":len(catalog),"root":str(OUT)},ensure_ascii=False))


if __name__=="__main__":
    main()
