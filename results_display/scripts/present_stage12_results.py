#!/usr/bin/env python3
"""Present existing Stage 1/2 results. No fitting, metrics, or interpretation.

Only reads the existing result tables and saved PCA coordinates. Exports
an immutable-input table snapshot, redrawn figures, and static PNG/CSV navigation.
"""
from __future__ import annotations

import ast
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from datetime import datetime, timezone

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results_display/stage1_stage2_analysis'
OUT = ROOT / 'results_display/阶段一二_结果整理'
DATASETS = ['TactileSelfAction', 'TactileUnderPressureAction', 'TactileMovePortAction']
DS_NAMES = dict(zip(DATASETS, ['自采', 'UnderPressure', 'MovePort']))
FOLDS = dict(zip(DATASETS, [9, 10, 24]))
PROTOCOLS = {
    'task_loso': ('动作 Y · 跨受试者', '', '任务口径'),
    'identity_multiaction_pooled': ('身份 S · 跨独立录制（多动作）', '身份口径/身份_多动作汇总', '身份_多动作汇总'),
}
PAIR_IDS = ['S1', 'S2', 'S3', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'B1', 'D1', 'D2']
ROLE_IDS = ['X', 'theta', 'R', 'joint']
ROLE_LABELS = ['母量 X', '因子 θ', '剩余 R', '联合 (θ,R)']
INK = '#25374a'
BLUE, ORANGE, TEAL, PURPLE = '#386b9b', '#c17b45', '#32827d', '#8270a1'
PALETTE = [BLUE, ORANGE, TEAL, PURPLE, '#b15965', '#7a934e', '#5d88a0', '#9b875e', '#947d9d', '#577765', '#ab6652']
GROUPS = [
    ('输入参照', [('field.load', '完整载荷场'), ('mask.contact', '接触掩码')]),
    ('足内空间', [
        ('spatial.load_total', '单脚总载荷'), ('spatial.region_load', '区域载荷'),
        ('spatial.peak_load', '峰值单元载荷'), ('spatial.load_nonsmoothness', '接触内载荷不均匀度'),
        ('spatial.cop', 'COP 过程'), ('spatial.contact_center', '接触中心'),
        ('spatial.load_expansion', '载荷空间展开'), ('spatial.contact_expansion', '接触空间展开'),
        ('spatial.contact_area', '接触面积'), ('spatial.region_contact_area', '区域接触面积'),
        ('spatial.grad_grid_row', '网格行向梯度'), ('spatial.grad_grid_col', '网格列向梯度')]),
    ('左右脚', [('bilateral.load_pair', '左右脚载荷对'), ('bilateral.load_sum', '双脚载荷和'),
               ('bilateral.load_diff', '左右载荷差'), ('bilateral.load_asymmetry', '相对不对称')]),
    ('时间统计与变化', [
        ('time.field_mean', '时间平均载荷图'), ('time.field_std', '时间波动图'),
        ('time.field_max', '时间峰值图'), ('time.field_integral', '载荷积分图 J'),
        ('time.contact_occupancy_ratio', '接触占用比例图 ρ'),
        ('time.contact_cumulative_duration', '接触累计时长图 C'),
        ('time.load_total_mean', '平均总载荷'), ('time.load_total_std', '总载荷标准差'),
        ('time.load_total_max', '峰值总载荷'), ('time.global_peak', '全局峰值'),
        ('time.cop_mean', '等时平均 COP'), ('time.field_mean_cop', '平均图 COP'),
        ('time.cop_std', 'COP 时间波动'), ('time.field_diff', '载荷时间变化率'),
        ('time.load_total_diff', '总载荷变化率'), ('time.cop_diff', 'COP 变化率')]),
    ('事件与观测支撑', [
        ('time.field_first_contact', '首次观测接触图'), ('time.field_last_contact', '末次观测接触图'),
        ('event.foot_contact_state', '单脚接触状态'), ('event.contact_intervals', '接触区间'),
        ('instance.duration_support', '实例支持时长 D')]),
    ('派生路径对照', [
        ('spatial.contact_mask_std_derived', '掩码空间标准差'), ('spatial.contact_mask_max_derived', '掩码空间最大值'),
        ('time.contact_mask_std_derived', '掩码时间标准差'), ('time.contact_mask_max_derived', '掩码时间最大值')]),
]
OBJECTS = [(oid, name, group) for group, objects in GROUPS for oid, name in objects]
ORDER = [x[0] for x in OBJECTS]
NAMES = {oid: name for oid, name, _ in OBJECTS}
CODES = {oid: f'{i+1:02d}' for i, oid in enumerate(ORDER)}
CATALOG = []
INPUTS = []
READS = set()
CLIPPED = []
CLUSTER_K = 5


def keep_figure(path):
    """Compact presentation policy; underlying result tables are retained."""
    stem = Path(path).stem
    return not (stem.endswith(('_聚类构成_k3', '_聚类构成_k10', '_F',
                               '_聚类构成_k5', '_C', '_标签锚点', '_配对增量', '_原生恢复')))


def compact_existing_figures():
    # Only presentation PNGs in the four named result folders are removed.
    for folder in ['01_探针','02_PCA辅助','03_关系与CKA','04_恢复']:
        for p in (OUT/folder).glob('*.png'):
            if not keep_figure(p):
                p.unlink()
    for c in CATALOG:
        c.pop('pdf', None)
        c.pop('svg', None)
    CATALOG[:] = [c for c in CATALOG if keep_figure(c['png'])]
    preview = OUT/'预览/浏览页.png'
    if preview.exists():
        preview.unlink()
    if preview.parent.exists() and not any(preview.parent.iterdir()):
        preview.parent.rmdir()


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot():
    for p in sorted(SOURCE.rglob('*.csv')):
        rel = p.relative_to(SOURCE)
        target = OUT / '数据表/原表' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        old = digest(p)
        shutil.copyfile(p, target)
        if digest(target) != old or digest(p) != old:
            raise RuntimeError(f'Input changed during snapshot: {p}')
        INPUTS.append({'source': str(p.relative_to(ROOT)), 'snapshot': str(target.relative_to(OUT)),
                       'sha256': old, 'bytes': p.stat().st_size})


def read_table(rel):
    READS.add(str(rel))
    return pd.read_csv(OUT / '数据表/原表' / rel, low_memory=False)


def table_for(proto, stem):
    _, folder, suffix = PROTOCOLS[proto]
    return read_table(Path(folder) / f'表_{stem}_{suffix}.csv')


def write_table(frame, path):
    p = OUT / '数据表' / path
    p.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(p, index=False, encoding='utf-8-sig')
    return str(p.relative_to(OUT))


def setup_style():
    fp = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(fp)
    family = font_manager.FontProperties(fname=fp).get_name()
    plt.rcParams.update({
        'font.family': family, 'font.size': 10, 'axes.titlesize': 12,
        'axes.labelsize': 10, 'axes.unicode_minus': False,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#c9d1da', 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': '#526171', 'ytick.color': INK,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'pdf.fonttype': 3, 'svg.fonttype': 'path',
    })


def chart_header(fig, number, title, subtitle):
    fig.text(.045, .975, number.upper(), fontsize=9, color=TEAL, weight='bold', va='top')
    fig.text(.045, .943, title, fontsize=18, weight='bold', va='top')
    fig.text(.045, .908, subtitle, fontsize=9, color='#627384', va='top')


def save(fig, section, slug, title, dataset='', protocol='', note='', tables=()):
    if not keep_figure(slug):
        plt.close(fig)
        return
    stage = figure_stage({'section':section,'png':slug})
    folder = '补充' if section in ['02_PCA辅助','04_恢复'] else '主图'
    dest = OUT / STAGE_FOLDERS[stage] / folder / slug
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Check figure-level text and tick labels before exporting.
    bbox = fig.bbox
    for ax in fig.axes:
        labels=[]
        for locations, ticks, limits in [(ax.get_xticks(),ax.get_xticklabels(),ax.get_xlim()),
                                          (ax.get_yticks(),ax.get_yticklabels(),ax.get_ylim())]:
            lo,hi=sorted(limits)
            labels.extend(label for loc,label in zip(locations,ticks) if lo<=loc<=hi)
        for label in labels:
            if label.get_visible() and label.get_text():
                box = label.get_window_extent(renderer)
                if box.x0 < -2 or box.y0 < -2 or box.x1 > bbox.width + 2 or box.y1 > bbox.height + 2:
                    CLIPPED.append({'figure': str(dest.relative_to(OUT)), 'label': label.get_text()})
    fig.savefig(str(dest) + '.png', dpi=155, bbox_inches='tight', pad_inches=.22)
    plt.close(fig)
    entry={'section': section, 'title': title, 'dataset': dataset,
                    'protocol': protocol, 'note': note,
                    'png': str(dest.relative_to(OUT)) + '.png',
                    'tables': list(tables)}
    for i,old in enumerate(CATALOG):
        if old['png']==entry['png']:
            CATALOG[i]=entry
            break
    else:
        CATALOG.append(entry)


def figure_sources(c):
    section, proto, ds = c['section'], c['protocol'], c['dataset']
    slug=Path(c['png']).stem
    if proto in PROTOCOLS:
        _,folder,suffix=PROTOCOLS[proto]
        source=lambda stem: str(Path('数据表/原表')/folder/f'表_{stem}_{suffix}.csv')
    if section=='05_派生量四类关系':
        return ['数据表/关系计算/表_四类关系与证据对照.csv']
    if section=='01_探针':
        if proto=='identity_action':
            return ['数据表/原表/身份口径/身份_分动作/表_阶段1对象探针_身份_分动作.csv']
        return [source('阶段2配对效应' if '配对增量' in slug else '阶段2分支探针' if '阶段二' in slug else '阶段1对象探针')]
    if section=='02_PCA辅助':
        b=Path('数据表/原表/任务口径_分数据集')/ds
        if 'PCA' in slug:
            return [str(b/'表_PCA坐标_载荷场编码_第0折.csv'),source('PCA聚类摘要')]
        k=slug.rsplit('_k',1)[-1]
        return [str(b/f'表_聚类构成_动作_第0折_k{k}.csv')]
    if section=='03_关系与CKA':
        stem='阶段二' if '阶段二CKA' in slug else '阶段一' if '阶段一CKA' in slug else ''
        return [source('阶段2分支CKA' if stem=='阶段二' else '阶段1对象CKA' if stem=='阶段一' else '节点关系FC')]
    if proto=='native': return ['数据表/原表/表_原生恢复.csv']
    if proto=='adapted': return ['数据表/原表/表_适配后恢复.csv']
    return [source('编码恢复')]


def finite_bounds(*arrays, symmetric=False):
    a = np.concatenate([np.asarray(x, float).ravel() for x in arrays])
    a = a[np.isfinite(a)]
    if not len(a):
        return (-1, 1) if symmetric else (0, 1)
    if symmetric:
        m = max(abs(a.min()), abs(a.max()), .01)
        return -m, m
    lo, hi = min(0, a.min()), max(0, a.max())
    pad = max((hi-lo)*.08, .05)
    return lo-pad, hi+pad


def diverging_matrix(ax, data, rowlabels, collabels, bounds, annotate=False, fmt='.2f', cmap=None):
    cmap = cmap or colors.LinearSegmentedColormap.from_list('muted_diverging', ['#a56a4d', '#faf9f6', '#3d7798'])
    cmap = cmap.copy()
    cmap.set_bad('#e9edf0')
    lo, hi = bounds
    norm = colors.TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi) if lo < 0 < hi else colors.Normalize(lo, hi)
    arr = np.asarray(data, float)
    im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
    ax.set_yticks(np.arange(len(rowlabels)))
    ax.set_yticklabels(rowlabels)
    ax.set_xticks(np.arange(len(collabels)))
    ax.set_xticklabels(collabels)
    ax.tick_params(length=0, pad=7)
    ax.spines[['top','bottom','left','right']].set_visible(False)
    if annotate:
        for (i,j), v in np.ndenumerate(arr):
            text = format(v, fmt) if np.isfinite(v) else '—'
            if text == '-0.00': text = '0.00'
            fg = 'white' if np.isfinite(v) and abs(norm(v)-.5)>.33 else INK
            ax.text(j, i, text, ha='center', va='center', fontsize=8, color=fg)
    return im


def group_marks(ax, size):
    start = 0
    for group, objects in GROUPS:
        if start:
            ax.axhline(start-.5, color='#c8d1d8', lw=.8)
        start += len(objects)
    if size > len(ORDER): ax.axhline(len(ORDER)-.5, color='#c8d1d8', lw=.8)


def pair_specs():
    p = ROOT / 'DomainBed/domainbed/tactile_stage2_decoupling.py'
    tree = ast.parse(p.read_text())
    specs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == '_spec_entry' and node.args:
            try: pid = ast.literal_eval(node.args[0])
            except (ValueError, TypeError): continue
            if pid in PAIR_IDS:
                specs[pid] = {}
                for kw in node.keywords:
                    try: specs[pid][kw.arg] = ast.literal_eval(kw.value)
                    except (ValueError, TypeError): pass
    return specs


def object_and_pair_tables():
    s1 = table_for('task_loso', '阶段1对象探针').drop_duplicates('object_id').set_index('object_id')
    rows = []
    for oid,name,group in OBJECTS:
        meta = s1.loc[oid] if oid in s1.index else {}
        rows.append({'编号': CODES[oid], '中文名称': name, '展示分组': group, 'object_id': oid,
                     '原名称': meta.get('name',''), '轴': meta.get('axis',''),
                     '算子族': meta.get('operator_family',''), '统计类型':meta.get('statistical_type','')})
    write_table(pd.DataFrame(rows), '对象目录.csv')
    specs = pair_specs()
    rows = []
    for pid in PAIR_IDS:
        s=specs[pid]
        rows.append({'配对':pid,'名称':s['name'],'母量':s.get('mother_object_id',''),
                     '因子':'; '.join(s.get('factor_object_ids',[])), '剩余表示':s.get('remainder_formula',''),
                     '恢复关系':s.get('recovery_formula',''), '轴':s.get('axis',''),
                     '有效条件':s.get('valid_condition',''), '登记说明':'支撑时长对照' if pid.startswith('D') else ('源结果保留的 T2 配对' if pid=='T2' else '')})
    write_table(pd.DataFrame(rows), '配对目录.csv')
    return specs


def display_tables():
    """Select existing columns/rows only; retain full input files separately."""
    source=Path('全折明细')
    for filename,outname in [
        ('表_阶段1对象探针_全协议.csv','阶段1_任务与身份探针.csv'),
        ('表_阶段2分支探针_全协议.csv','阶段2_四输入与子因子探针.csv')]:
        d=read_table(source/filename)
        if 'object_id' in d:
            d.insert(4,'对象中文短名',d.object_id.map(NAMES))
        write_table(d,Path('展示表')/outname)
    d=read_table(source/'表_阶段2配对效应_全协议.csv')
    columns=['dataset','protocol_type','action','pairing_id','n_evaluated','n_distinct_folds',
             'Delta_Q_R_vs_X_mean','Delta_Q_theta_given_R_mean','Delta_Q_R_given_theta_mean','Delta_Q_best_mean',
             'joint_increment_over_X_mean','joint_increment_over_best_single_mean']
    write_table(d[[c for c in columns if c in d]],'展示表/阶段2_配对效应.csv')
    d=read_table(source/'表_编码恢复_全协议汇总.csv')
    write_table(d,'展示表/编码恢复_全部分支.csv')
    write_table(d[(d.target_branch=='theta')&(d.input_branch=='R')],
                '展示表/因子读回_R编码到theta.csv')
    anchors=[]
    for proto in PROTOCOLS:
        d=table_for(proto,'节点关系FC')
        d=d[d.source_node.isin(['target:action_Y','target:subject_S'])|
            d.target_node.isin(['target:action_Y','target:subject_S'])].copy()
        d.insert(1,'protocol',proto)
        anchors.append(d)
    write_table(pd.concat(anchors,ignore_index=True),'展示表/双向关系_动作与身份锚点.csv')


def stage1_probes():
    for proto,(pname,_,_) in PROTOCOLS.items():
        d = table_for(proto, '阶段1对象探针')
        limits = finite_bounds(d.U_Q_mean,d.mlp_U_Q)
        for ds in DATASETS:
            g=d[d.dataset==ds].set_index('object_id').reindex(ORDER)
            fig,ax=plt.subplots(figsize=(10.8,17.0))
            fig.subplots_adjust(left=.33,right=.94,top=.87,bottom=.07)
            title=f'{DS_NAMES[ds]} · 阶段一对象读出'
            chart_header(fig,'01 / 探针',title,f'{pname}  |  {FOLDS[ds]} 折均值  |  对象按轴与路径排序，不按分数排序')
            y=np.arange(len(ORDER))
            for col,c,off,marker,label in [('U_Q_mean',BLUE,-.12,'o','Linear'),('mlp_U_Q',ORANGE,.12,'D','MLP')]:
                ax.scatter(g[col],y+off,s=28,c=c,marker=marker,label=label,zorder=3)
            ax.axvline(0,color='#92a0ad',lw=1)
            ax.set_xlim(*limits)
            ax.set_ylim(len(ORDER)-.4,-.7)
            ax.set_yticks(y)
            ax.set_yticklabels([f'{CODES[o]}  {NAMES[o]}' for o in ORDER],fontsize=9)
            ax.grid(axis='x',color='#edf0f3',lw=.8)
            ax.tick_params(axis='y',length=0)
            group_marks(ax,len(ORDER))
            ax.set_xlabel('可读性增量 U_Q（nats）')
            ax.legend(frameon=False,loc='upper right',ncol=2)
            fig.text(.045,.028,'U_Q = 无输入先验交叉熵 − 当前读出交叉熵。空位置表示该对象在此数据集中无对应评价行。',fontsize=9,color='#627384')
            save(fig,'01_探针',f'{DS_NAMES[ds]}_{proto}_阶段一',title,ds,proto,
                 'Linear / MLP 并列；保留负值；完整指标和覆盖见原表。')
    # Same-action identity results remain distinct rather than mixed with pooled identity.
    p=Path('身份口径/身份_分动作/表_阶段1对象探针_身份_分动作.csv')
    d=read_table(p)
    for ds in DATASETS:
        g=d[d.dataset==ds]
        if g.empty: continue
        actions=list(g.action.dropna().drop_duplicates())
        fig,axes=plt.subplots(1,2,figsize=(18,16))
        fig.subplots_adjust(left=.19,right=.92,top=.86,bottom=.22,wspace=.25)
        chart_header(fig,'01 / 探针',f'{DS_NAMES[ds]} · 同动作身份读出','身份 S · 跨独立录制  |  每列一个动作  |  数值为源表已有折均值')
        bounds=finite_bounds(g.U_Q_mean,g.mlp_U_Q,symmetric=True)
        for ax,col,title in zip(axes,['U_Q_mean','mlp_U_Q'],['Linear','MLP']):
            matrix=g.pivot(index='object_id',columns='action',values=col).reindex(index=ORDER,columns=actions)
            im=diverging_matrix(ax,matrix,[f'{CODES[o]} {NAMES[o]}' for o in ORDER] if ax==axes[0] else ['']*len(ORDER),actions,bounds)
            ax.set_title(title,pad=16)
            plt.setp(ax.get_xticklabels(),rotation=55,ha='right',fontsize=8)
            group_marks(ax,len(ORDER))
        cax=fig.add_axes([.945,.23,.009,.51]);fig.colorbar(im,cax=cax,label='U_S（nats）')
        save(fig,'01_探针',f'{DS_NAMES[ds]}_身份分动作',f'{DS_NAMES[ds]} · 同动作身份读出',ds,'identity_action','灰格为无对应评价；动作与多动作汇总口径分开。')


def stage2_probes(specs):
    roles=ROLE_IDS+['theta_mean','theta_std']
    rolelabels=ROLE_LABELS+['均值因子','波动因子']
    for proto,(pname,_,_) in PROTOCOLS.items():
        d=table_for(proto,'阶段2分支探针')
        fx=table_for(proto,'阶段2配对效应')
        bounds=finite_bounds(d.U_Q_mean,d.mlp_U_Q,symmetric=True)
        effcols=['Delta_Q_R_vs_X_mean','Delta_Q_theta_given_R_mean','Delta_Q_R_given_theta_mean','Delta_Q_best_mean']
        eb=finite_bounds(fx[effcols].to_numpy(),symmetric=True)
        for ds in DATASETS:
            g=d[d.dataset==ds]
            labels=[f'{p}  {specs[p]["name"].replace("（支撑时长对照）","")}' for p in PAIR_IDS]
            fig,axes=plt.subplots(1,2,figsize=(15.5,9.0))
            fig.subplots_adjust(left=.23,right=.91,top=.83,bottom=.15,wspace=.2)
            chart_header(fig,'01 / 探针',f'{DS_NAMES[ds]} · 阶段二四输入与因子子项',f'{pname}  |  {FOLDS[ds]} 折已有均值  |  灰格表示该配对无此分支')
            for ax,col,title in zip(axes,['U_Q_mean','mlp_U_Q'],['Linear','MLP']):
                mat=g.pivot(index='pairing_id',columns='branch_role',values=col).reindex(index=PAIR_IDS,columns=roles)
                im=diverging_matrix(ax,mat,labels if ax==axes[0] else ['']*12,rolelabels,bounds,True)
                ax.set_title(title,pad=14)
                plt.setp(ax.get_xticklabels(),rotation=35,ha='right',fontsize=9)
                ax.axvline(3.5,color='#b4c0c9',lw=1)
                ax.axhline(9.5,color='#b4c0c9',lw=1)
            cax=fig.add_axes([.935,.22,.009,.52]);fig.colorbar(im,cax=cax,label='U_Q（nats）')
            fig.text(.045,.04,'四输入固定为 X / θ / R / (θ,R)；T3、T4 同时保留均值与标准差子因子。D1、D2 单列为支撑时长对照。',fontsize=9,color='#627384')
            save(fig,'01_探针',f'{DS_NAMES[ds]}_{proto}_阶段二',f'{DS_NAMES[ds]} · 阶段二分支读出',ds,proto)
            eff=fx[fx.dataset==ds].set_index('pairing_id').reindex(PAIR_IDS)
            fig,ax=plt.subplots(figsize=(12,8.8));fig.subplots_adjust(left=.31,right=.85,top=.83,bottom=.19)
            chart_header(fig,'01 / 探针',f'{DS_NAMES[ds]} · 阶段二配对增量',f'{pname}  |  只展示原表的四项配对量，不重新计算指标')
            labels2=['剩余相对母量\nΔ(R;X)','补回因子\nΔ(θ|R)','补回剩余\nΔ(R|θ)','联合相对较好单项\nΔ_best']
            im=diverging_matrix(ax,eff[effcols],labels,labels2,eb,True)
            ax.axhline(9.5,color='#b4c0c9',lw=1)
            cax=fig.add_axes([.89,.25,.014,.48]);fig.colorbar(im,cax=cax,label='交叉熵差（nats）')
            fig.text(.045,.045,'正负号沿用源结果；完整定义、共同支持和折覆盖保留在配对效应原表。',fontsize=9,color='#627384')
            save(fig,'01_探针',f'{DS_NAMES[ds]}_{proto}_配对增量',f'{DS_NAMES[ds]} · 配对增量',ds,proto)


def pca_attribute_overlays():
    # Display only real action/subject labels on the existing fixed coordinates.
    # Quantization used by F is kept in its source tables, never shown as PCA evidence.
    summ=table_for('task_loso','PCA聚类摘要')
    for ds in DATASETS:
        base=Path('任务口径_分数据集')/ds
        d=read_table(base/'表_PCA坐标_载荷场编码_第0折.csv')
        meta=summ[(summ.dataset==ds)&(summ.fold==0)].iloc[0]
        actions=list(d[['action_label','action_name']].drop_duplicates().sort_values('action_label').action_name)
        subjects=sorted(d.subject.unique(),key=lambda x:int(''.join(c for c in x if c.isdigit())))
        fig,axes=plt.subplots(1,2,figsize=(13.8,7.7))
        fig.subplots_adjust(left=.075,right=.98,top=.80,bottom=.30,wspace=.24)
        chart_header(fig,'补充 / PCA 标签着色',f'{DS_NAMES[ds]} · 完整场编码的标签分布','第 0 折  |  既有 PCA 点位  |  仅按真实标签着色，不聚类  |  辅助展示，不承担关系判定')
        for ax,col,cats,title in zip(axes,['action_name','subject'],[actions,subjects],['按动作 Y 着色','按身份 S 着色']):
            n=len(cats)
            palette=PALETTE if col=='action_name' else [plt.cm.tab20(i) if i<20 else plt.cm.tab20b(i-20) for i in range(n)]
            for i,cat in enumerate(cats):
                for split,marker in [('train','o'),('val','s'),('test','^')]:
                    q=d[(d[col]==cat)&(d['split']==split)]
                    ax.scatter(q.pc1,q.pc2,s=26 if split!='test' else 43,marker=marker,color=palette[i%len(palette)],alpha=.8,edgecolors='white',linewidths=.35)
                ax.scatter([],[],s=30,color=palette[i%len(palette)],label=str(cat))
            ax.set_title(title,loc='left',pad=15,weight='bold')
            ax.set_xlabel(f'PC1 · {meta.pc1_var_ratio:.1%}')
            ax.set_ylabel(f'PC2 · {meta.pc2_var_ratio:.1%}')
            ax.grid(color='#edf0f3',lw=.7)
            ax.legend(loc='upper left',bbox_to_anchor=(0,-.18),frameon=False,ncol=4 if n>10 else 3,fontsize=7.5,columnspacing=1,handletextpad=.25)
        fig.text(.045,.035,'两面板点位相同。圆点／方块／三角：训练／验证／测试。分离图仅用于辅助佐证，不能证明独立或信息消失。',fontsize=9,color='#627384')
        save(fig,'02_PCA辅助',f'{DS_NAMES[ds]}_PCA第0折',f'{DS_NAMES[ds]} · PCA 真实标签着色（辅助）',ds,'task_loso','仅动作／身份着色；无聚类面板；固定第0折，不择优选折。')


def relation_figures():
    nodes=ORDER+['target:action_Y','target:subject_S']
    labels=[f'{CODES[o]} {NAMES[o]}' for o in ORDER]+['Y 动作标签','S 身份标签']
    short=[CODES[o] for o in ORDER]+['Y','S']
    seq=colors.LinearSegmentedColormap.from_list('seq_cka',['#f7fafb','#2e6a82'])
    for proto,(pname,_,_) in PROTOCOLS.items():
        ck=table_for(proto,'阶段1对象CKA')
        ck2=table_for(proto,'阶段2分支CKA')
        for ds in DATASETS:
            g=ck[ck.dataset==ds]
            mat=pd.DataFrame(np.nan,index=ORDER,columns=ORDER)
            for row in g.itertuples():
                if row.node_a in mat.index and row.node_b in mat.columns:
                    mat.loc[row.node_a,row.node_b]=row.cka_mean
                    mat.loc[row.node_b,row.node_a]=row.cka_mean
            fig,ax=plt.subplots(figsize=(15.6,16.2));fig.subplots_adjust(left=.23,right=.88,top=.87,bottom=.10)
            chart_header(fig,'03 / 对象关系',f'{DS_NAMES[ds]} · 阶段一编码 CKA',f'{pname}  |  {FOLDS[ds]} 折已有均值  |  固定对象顺序；与 F 关系图配合阅读')
            im=diverging_matrix(ax,mat,labels[:-2],short[:-2],(0,1),cmap=seq)
            ax.tick_params(axis='x',labelsize=7);ax.tick_params(axis='y',labelsize=8)
            group_marks(ax,len(ORDER));cax=fig.add_axes([.91,.20,.012,.55]);fig.colorbar(im,cax=cax,label='线性 CKA')
            fig.text(.045,.04,'同一折、共同实例上的中心化线性 CKA；灰色对角未填造自关系数值。原表中的折数与缺项保留。',fontsize=9,color='#627384')
            save(fig,'03_关系与CKA',f'{DS_NAMES[ds]}_{proto}_阶段一CKA',f'{DS_NAMES[ds]} · 阶段一 CKA',ds,proto)
            pairs=[('X','theta'),('X','R'),('X','joint'),('theta','R'),('theta','joint'),('R','joint')]
            arr=[]
            for pid in PAIR_IDS:
                vals=[]
                for a,b in pairs:
                    h=ck2[(ck2.dataset==ds)&(ck2.pairing_id==pid)&(((ck2.branch_a==a)&(ck2.branch_b==b))|((ck2.branch_a==b)&(ck2.branch_b==a)))]
                    vals.append(h.cka_mean.iloc[0] if len(h) else np.nan)
                arr.append(vals)
            fig,ax=plt.subplots(figsize=(11,8.4));fig.subplots_adjust(left=.15,right=.87,top=.82,bottom=.16)
            chart_header(fig,'03 / 配对结构',f'{DS_NAMES[ds]} · 阶段二分支 CKA',f'{pname}  |  六组主分支对照  |  子因子关系保留在完整原表')
            im=diverging_matrix(ax,arr,PAIR_IDS,['X ↔ θ','X ↔ R','X ↔ 联合','θ ↔ R','θ ↔ 联合','R ↔ 联合'],(0,1),True,cmap=seq)
            ax.axhline(9.5,color='#b4c0c9',lw=1)
            cax=fig.add_axes([.91,.23,.014,.50]);fig.colorbar(im,cax=cax,label='线性 CKA')
            save(fig,'03_关系与CKA',f'{DS_NAMES[ds]}_{proto}_阶段二CKA',f'{DS_NAMES[ds]} · 阶段二分支 CKA',ds,proto)


def recovery_figures():
    native=read_table('表_原生恢复.csv')
    adapted=read_table('表_适配后恢复.csv')
    write_table(native[['dataset','pairing_id','n_instances','n_passed','n_failed','max_abs_error','max_rel_error','recovery_status_counts']], '原生恢复_展示列.csv')
    for ds in DATASETS:
        g=native[native.dataset==ds].set_index('pairing_id').reindex(PAIR_IDS)
        # Counts displayed as counts; not reinterpreted as a percentage or zero error.
        fig,ax=plt.subplots(figsize=(11,8.7));fig.subplots_adjust(left=.13,right=.95,top=.82,bottom=.16)
        chart_header(fig,'04 / 原生恢复',f'{DS_NAMES[ds]} · 原生公式恢复记录','按配对保留通过数、失败数与参与数；未执行原因见原表状态列')
        ax.axis('off')
        values=[]
        for pid,row in g.iterrows():
            values.append([pid,f'{row.n_passed:.0f} / {row.n_instances:.0f}',f'{row.n_failed:.0f}',f'{row.max_abs_error:.2e}',f'{row.max_rel_error:.2e}'])
        tab=ax.table(cellText=values,colLabels=['配对','通过 / 参与','失败','最大绝对误差','最大相对误差'],loc='center',cellLoc='center',colLoc='center',bbox=[0,0,1,1])
        tab.auto_set_font_size(False);tab.set_fontsize(11)
        for (i,j),cell in tab.get_celld().items():
            cell.set_edgecolor('white');cell.set_linewidth(2)
            cell.set_facecolor('#e6eef2' if i==0 else ('#f2f5f7' if i%2 else '#fbfcfd'))
            cell.set_text_props(color=INK,weight='bold' if i==0 else 'normal')
        fig.text(.045,.055,'绝对误差单位随母量而异，原表逐配对登记；不跨不同物理量比较大小。',fontsize=9,color='#627384')
        save(fig,'04_恢复',f'{DS_NAMES[ds]}_原生恢复',f'{DS_NAMES[ds]} · 原生恢复',ds,'native')
        g=adapted[adapted.dataset==ds].set_index('pairing_id').reindex(PAIR_IDS)
        fig,ax=plt.subplots(figsize=(10.7,8.5));fig.subplots_adjust(left=.14,right=.86,top=.82,bottom=.16)
        chart_header(fig,'04 / 长度适配后恢复',f'{DS_NAMES[ds]} · 适配对象的公式恢复','源结果已有的逐实例相对 L2 误差汇总；T=1024 或该对象原静态结构')
        y=np.arange(len(PAIR_IDS))
        for col,c,off,label in [('rel_err_median',BLUE,-.12,'中位数'),('rel_err_max',ORANGE,.12,'最大值')]:
            ax.scatter(g[col],y+off,color=c,s=40,label=label,zorder=3)
        ax.set_xscale('symlog',linthresh=1e-8,linscale=.8)
        ax.set_xlim(-1e-10,max(1.0,adapted.rel_err_max.max()*1.15))
        ax.set_ylim(11.5,-.5);ax.set_yticks(y);ax.set_yticklabels(PAIR_IDS)
        ax.set_xticks([0,1e-8,1e-6,1e-4,1e-2,1]);ax.set_xticklabels(['0',r'$10^{-8}$',r'$10^{-6}$',r'$10^{-4}$',r'$10^{-2}$','1'])
        ax.grid(axis='x',color='#e8edf1');ax.legend(frameon=False,loc='lower right')
        ax.set_xlabel('相对 L2 恢复误差 · 0 附近线性，其余对数刻度')
        for i,(_,row) in enumerate(g.iterrows()):
            ax.text(1.025,i,f'n={int(row.n_used_instances)}',transform=ax.get_yaxis_transform(),va='center',fontsize=9,color='#627384')
        fig.text(.045,.05,'原生公式恢复与适配后恢复分开呈现；实际数值、最大绝对误差、可用实例数均保留在数据表。',fontsize=9,color='#627384')
        save(fig,'04_恢复',f'{DS_NAMES[ds]}_适配后恢复',f'{DS_NAMES[ds]} · 适配后恢复',ds,'adapted')
    for proto,(pname,_,_) in PROTOCOLS.items():
        d=table_for(proto,'编码恢复')
        for ds in DATASETS:
            g=d[d.dataset==ds]
            cols=[('X','theta'),('X','R'),('X','joint'),('theta','X'),('theta','R'),('theta','joint')]
            arr=[]; foldcounts=[]
            for pid in PAIR_IDS:
                row=[];cnt=[]
                for target,inp in cols:
                    h=g[(g.pairing_id==pid)&(g.target_branch==target)&(g.input_branch==inp)]
                    row.append(h.r2_mean.iloc[0] if len(h) else np.nan)
                    cnt.append(int(h.n_folds.iloc[0]) if len(h) else None)
                arr.append(row);foldcounts.append(cnt)
            fig,ax=plt.subplots(figsize=(12.0,9.0));fig.subplots_adjust(left=.13,right=.88,top=.82,bottom=.18)
            chart_header(fig,'04 / 编码恢复与因子读回',f'{DS_NAMES[ds]} · 母量恢复与因子读回',f'{pname}  |  冻结编码 → 适配目标阵列  |  ridge 线性读出  |  使用已有跨折均值')
            im=diverging_matrix(ax,arr,PAIR_IDS,['θ → X','R → X','联合 → X','X → θ','R → θ','联合 → θ'],(-1,1),True)
            ax.axvline(2.5,color='#a0b1be',lw=1.5);ax.axhline(9.5,color='#b4c0c9',lw=1)
            cax=fig.add_axes([.92,.25,.014,.46]);cb=fig.colorbar(im,cax=cax,extend='min');cb.set_label('测试 R² · 折均值')
            fig.text(.045,.07,'颜色在 R² < −1 时饱和；格内标注真实均值，不截断数值。负值、缺项与不同目标分别保留。',fontsize=9,color='#627384')
            fig.text(.045,.045,'θ 的均值／标准差子项、相对 L2 误差与实际折数见完整编码恢复表；此图不代表原生直接读回。',fontsize=9,color='#627384')
            save(fig,'04_恢复',f'{DS_NAMES[ds]}_{proto}_编码恢复',f'{DS_NAMES[ds]} · 编码恢复与因子读回',ds,proto)


STAGE_FOLDERS={'stage1':'01_阶段一','stage2':'02_阶段二'}


def figure_stage(c):
    if c.get('stage') in STAGE_FOLDERS:return c['stage']
    slug=Path(c['png']).stem
    return 'stage2' if c['section']=='04_恢复' or '阶段二' in slug else 'stage1'


def split_existing_csv(source,target,field=None,value=None):
    """Only split existing rows; retain numerical strings unchanged."""
    source=Path(source);target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    opener=gzip.open if source.suffix=='.gz' else open
    outopener=gzip.open if target.suffix=='.gz' else open
    with opener(source,'rt',encoding='utf-8-sig',newline='') as src,outopener(target,'wt',encoding='utf-8-sig',newline='') as dst:
        reader=csv.DictReader(src)
        fields=reader.fieldnames
        if value=='stage1' and target.name=='表_对象关系与证据.csv':
            cross_stage={'recovery_pairings','recovery_record_count','recovery_note',
                         'encoded_recovery_directions_json','native_joint_recovery_json','native_joint_recovery_target'}
            fields=[k for k in fields if k not in cross_stage]
        writer=csv.DictWriter(dst,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in reader:
            if field is None or row[field]==value:writer.writerow(row)


def write_navigation():
    relation=OUT/'数据表/关系计算'
    # Register the two existing F figures and existing trial figures.
    for stage,folder in STAGE_FOLDERS.items():
        title='阶段一' if stage=='stage1' else '阶段二'
        filename=f'图_{title}_双向F关系空间.png'
        candidates=[OUT/'05_派生量四类关系'/filename,relation/filename,OUT/folder/'主图'/filename]
        path=next((p for p in candidates if p.exists()),None)
        if path and not any(Path(c['png']).name==filename for c in CATALOG):
            CATALOG.append({'stage':stage,'section':'05_派生量四类关系','title':title+' · 双向F关系空间','dataset':'all','protocol':'separate','note':'双向F阈值0.1/0.9','png':str(path.relative_to(OUT)),'tables':['数据表/关系计算/表_四类关系与证据对照.csv']})
        filename=('stage1' if stage=='stage1' else 'stage2')+'_2d.png'
        candidates=[relation/'双向恢复试算'/filename,OUT/folder/'补充'/filename]
        path=next((p for p in candidates if p.exists()),None)
        if path and not any(Path(c['png']).name==filename for c in CATALOG):
            CATALOG.append({'stage':stage,'section':'补充_双向恢复试算','title':title+' · 双向恢复试算','dataset':'all','protocol':'task_loso','note':'既有试算；两阶段分别收纳','png':str(path.relative_to(OUT)),'tables':[f'{folder}/数据表/表_双向恢复试算_汇总.csv']})
    for c in CATALOG:
        stage=figure_stage(c);c['stage']=stage
        supplement=c['section'] in ['02_PCA辅助','04_恢复','补充_双向恢复试算']
        c['evidence_role']='补充' if supplement else '主要展示'
        c['research_relation']='派生量与动作／身份' if c['section'] in ['01_探针','02_PCA辅助'] else '派生量之间'
        old=OUT/c['png'];target=OUT/STAGE_FOLDERS[stage]/('补充' if supplement else '主图')/old.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and old!=target:shutil.move(str(old),str(target))
        c['png']=str(target.relative_to(OUT))
        if not c['section'].startswith('补充_'):c['tables']=figure_sources(c)
    # Separate the shared row-level results without refitting or recomputing scores.
    for stage,folder in STAGE_FOLDERS.items():
        base=OUT/folder;tables=base/'数据表';tables.mkdir(parents=True,exist_ok=True)
        splits=[(relation/'表_四类关系与证据对照.csv','表_对象关系与证据.csv','stage',stage),
                (relation/'表_对象对逐折.csv.gz','表_对象关系逐折.csv.gz','stage',stage)]
        trial=relation/'双向恢复试算'
        for src,dst in [('bidirectional_recovery_summary.csv','表_双向恢复试算_汇总.csv'),('bidirectional_recovery_per_fold.csv','表_双向恢复试算_逐折.csv')]:
            if (trial/src).exists():splits.append((trial/src,dst,'stage',stage))
        if stage=='stage1':
            splits.append((OUT/'数据表/展示表/阶段1_任务与身份探针.csv','表_对象信息读出.csv',None,None))
        else:
            splits += [(OUT/'数据表/展示表/阶段2_四输入与子因子探针.csv','表_四输入与因子读出.csv',None,None),
                       (OUT/'数据表/展示表/阶段2_配对效应.csv','表_配对效应.csv',None,None),
                       (relation/'表_原生恢复.csv','表_原生恢复.csv',None,None),
                       (relation/'表_适配后恢复.csv','表_适配后恢复.csv',None,None),
                       (OUT/'数据表/展示表/编码恢复_全部分支.csv','表_编码恢复.csv',None,None)]
        for src,dst,key,value in splits:
            if src.exists():split_existing_csv(src,tables/dst,key,value)
        entries=[c for c in CATALOG if c['stage']==stage]
        pd.DataFrame([{**{k:v for k,v in c.items() if k not in ['png','tables']},'png':str(Path(c['png']).relative_to(folder)),'source_tables':'; '.join(c['tables'])} for c in entries]).to_csv(base/'图表索引.csv',index=False,encoding='utf-8-sig')
        plot_links=['- ['+c['title']+' · '+PROTOCOLS.get(c['protocol'],(c['protocol'],))[0]+'](./'+str(Path(c['png']).relative_to(folder))+')' for c in entries if c['evidence_role']=='主要展示']
        supp_links=['- ['+c['title']+'](./'+str(Path(c['png']).relative_to(folder))+')' for c in entries if c['evidence_role']=='补充']
        if stage=='stage1':
            lines=['# 阶段一｜沿轴提取与对象关系','','**过程：完整触觉场 → 沿轴统计对象。**','','研究侧重：各对象承载什么动作／身份信息，沿压缩路径保留什么，以及对象之间怎样等价、派生或联合恢复。','','比较对象是完整场与第一阶段派生量；不把第二阶段的剩余表示和四输入结果混进来。','','## 阅读顺序','','1. 看对象的 Linear／MLP 动作、身份读出。','2. 看双向 F 关系空间与对象 CKA。','3. 需要时查看真实标签着色 PCA，以及已知派生边的恢复试算。','','## 主图','']+plot_links+['','## 补充','']+supp_links+['','## 数据表','','- [对象信息读出](./数据表/表_对象信息读出.csv) · [对象关系与证据](./数据表/表_对象关系与证据.csv) · [逐折关系](./数据表/表_对象关系逐折.csv.gz)。','- [阶段一双向恢复试算](./数据表/表_双向恢复试算_汇总.csv) · [图表索引](./图表索引.csv)。','- [对象定义](../../数据表/对象目录.csv)。','','PCA仅按真实动作／身份着色，不聚类；C与恢复为补充。恢复试算尚未充分读出已知派生关系，不能据此否定原生公式。']
        else:
            lines=['# 阶段二｜统计因子与剩余表示的显式拆分','','**过程：母量 X → 因子 θ、剩余表示 R → 联合输入 (θ,R)。**','','研究侧重：拆出的因子带走什么信息，剩余结构保留什么；因子能否从剩余结构读回，以及联合后能否恢复母量。','','固定同一配对的 X／θ／R／联合输入，比较共同支持下的动作／身份读出与关系；不把第一阶段不同派生量的排序当作拆分效果。','','## 阅读顺序','','1. 看每组四输入及均值／标准差子因子的 Linear／MLP。','2. 看配对内部双向 F 与分支 CKA。','3. 核对原生、适配、编码恢复与 R→θ 因子读回；恢复试算单列。','','## 主图','']+plot_links+['','## 补充','']+supp_links+['','## 数据表','','- [四输入与因子读出](./数据表/表_四输入与因子读出.csv) · [配对效应](./数据表/表_配对效应.csv)。','- [分支关系与证据](./数据表/表_对象关系与证据.csv) · [逐折关系](./数据表/表_对象关系逐折.csv.gz)。','- [原生恢复](./数据表/表_原生恢复.csv) · [适配后恢复](./数据表/表_适配后恢复.csv) · [编码恢复／因子读回](./数据表/表_编码恢复.csv)。','- [阶段二双向恢复试算](./数据表/表_双向恢复试算_汇总.csv) · [图表索引](./图表索引.csv)。','- [配对定义](../../数据表/配对目录.csv)。','','已有原生联合恢复与编码读出分层解释；joint的8维编码不等于未压缩的原生联合输入。C与恢复为补充。']
        # Paths from stage README to common canonical tables require one parent.
        lines=[x.replace('(../../数据表/','(../数据表/') for x in lines]
        (base/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Combined index is provenance only, not a mixed result reading entry.
    pd.DataFrame([{**{k:v for k,v in c.items() if k!='tables'},'source_tables':'; '.join(c['tables'])} for c in CATALOG]).to_csv(OUT/'数据表/全图索引.csv',index=False,encoding='utf-8-sig')
    old=OUT/'图表索引.csv'
    if old.exists():old.unlink()
    root=['# 阶段一、阶段二｜结果导航','','两个阶段分别阅读，各自收纳主图、补充和数据表。','','| 阶段 | 研究过程与侧重 | 入口 |','|---|---|---|','| 阶段一 | 完整场沿轴提取：对象承载什么信息，彼此怎样派生与压缩 | [阶段一结果](./01_阶段一/README.md) |','| 阶段二 | 从母量显式拆分：因子、剩余与联合输入分别保留什么 | [阶段二结果](./02_阶段二/README.md) |','','## 共同展示口径','','| 研究关系 | 主要展示 | 补充证据 |','|---|---|---|','| 派生量之间 | 双向 F 关系空间；CKA 几何相似度 | C 机会校正、已知算子与恢复结果 |','| 派生量与动作／身份 | Linear／MLP 读出 | PCA按真实动作、身份着色，辅助展示分离情况 |','','PCA不主动聚类、不展示簇。F所用离散化单独作为计算口径；C保留在补充数据中。动作和身份协议各自解释，不跨协议混算。','','本轮只移动图件、分阶段筛选已有数据行，不重训、不新增实验。`数据表/`为共享原表和计算追溯，PDF／SVG为旧版收纳，不作为阶段主结果。','','脚本在 `results_display/scripts/`；仅重新收纳可运行 `python results_display/scripts/present_stage12_results.py --organize-only`。']
    (OUT/'README.md').write_text('\n'.join(root)+'\n',encoding='utf-8')
    for name in ['01_探针','02_PCA辅助','03_关系与CKA','04_恢复']:
        p=OUT/name
        if p.exists() and not any(p.iterdir()):p.rmdir()


def verify_and_manifest():
    errors=[]
    for item in INPUTS:
        if digest(ROOT/item['source']) != item['sha256']:errors.append('source changed: '+item['source'])
        if digest(OUT/item['snapshot']) != item['sha256']:errors.append('snapshot mismatch: '+item['source'])
    for c in CATALOG:
        for ext in ['png']:
            if not (OUT/c[ext]).exists(): errors.append('missing: '+c[ext])
    # Existing Markdown and direct PNG/CSV paths are the only navigation.
    import re
    for link in re.findall(r'\]\(([^)]+)\)',(OUT/'README.md').read_text()):
        if '://' not in link and not (OUT/link).exists(): errors.append('broken link: '+link)
    result={'schema':'stage12_presentation/v1','generated_at':datetime.now(timezone.utc).isoformat(),
            'script':str(Path(__file__).relative_to(ROOT)), 'script_sha256':digest(Path(__file__)), 'source_directory':str(SOURCE.relative_to(ROOT)),
            'scope':'presentation_only_existing_results', 'new_training':False,'new_fitting':False,'new_mechanism_analysis':False,
            'n_source_csv':len(INPUTS),'n_figures':len(CATALOG),'formats':['png'],
            'F_discretization_k':CLUSTER_K,'PCA_display_clustering':False,'primary_measures':['F','CKA','Linear/MLP'],'supplementary_measures':['C','PCA label overlays','recovery'],'archived_formats_preserved':['pdf','svg'],
            'tables_used_for_figures':sorted(READS),'source_snapshot':INPUTS,'figure_index':CATALOG,
            'checks':{'source_tables_unchanged':not any('source changed' in e for e in errors),
                      'snapshot_byte_identical':not any('snapshot mismatch' in e for e in errors),
                      'files_and_links_exist':not errors,'tick_label_bounds':CLIPPED,'errors':errors}}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['n_source_csv','n_figures','scope']},ensure_ascii=False))
    print('checks:',len(errors),'errors;',len(CLIPPED),'tick labels outside original canvas')
    if errors: raise RuntimeError(errors)




def main():
    ap=argparse.ArgumentParser();ap.add_argument('--organize-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.organize_only:
        d=json.loads((OUT/'manifest.json').read_text());CATALOG[:]=d['figure_index'];INPUTS[:]=d['source_snapshot'];READS.update(d['tables_used_for_figures'])
        write_navigation();verify_and_manifest();return
    snapshot();setup_style()
    specs=object_and_pair_tables();display_tables()
    print('snapshot ready',flush=True)
    stage1_probes();stage2_probes(specs);print('probes ready',flush=True)
    pca_attribute_overlays();print('PCA real-label overlays ready',flush=True)
    relation_figures();print('relations ready',flush=True)
    recovery_figures();print('recovery ready',flush=True)
    compact_existing_figures();write_navigation();verify_and_manifest()


if __name__=='__main__':
    main()
