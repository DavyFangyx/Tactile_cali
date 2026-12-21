#!/usr/bin/env python3
"""Present existing Stage 1/2 results. No fitting, metrics, or interpretation.

Only reads the existing result tables and saved PCA coordinates. Exports
an immutable-input table snapshot, redrawn figures, and a local HTML gallery.
"""
from __future__ import annotations

import ast
import hashlib
import html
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

ROOT = Path(__file__).resolve().parents[1]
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
                               '_配对增量', '_原生恢复')))


def compact_existing_figures():
    # Only presentation PNGs in the four named result folders are removed.
    for folder in ['01_探针','02_PCA与聚类','03_关系与CKA','04_恢复']:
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
    dest = OUT / section / slug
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
    if section=='01_探针':
        if proto=='identity_action':
            return ['数据表/原表/身份口径/身份_分动作/表_阶段1对象探针_身份_分动作.csv']
        return [source('阶段2配对效应' if '配对增量' in slug else '阶段2分支探针' if '阶段二' in slug else '阶段1对象探针')]
    if section=='02_PCA与聚类':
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


def pca_and_clusters():
    summ=table_for('task_loso','PCA聚类摘要')
    for ds in DATASETS:
        base=Path('任务口径_分数据集')/ds
        d=read_table(base/'表_PCA坐标_载荷场编码_第0折.csv')
        s=summ[(summ.dataset==ds)&(summ.fold==0)].iloc[0]
        action_order=list(d[['action_label','action_name']].drop_duplicates().sort_values('action_label').action_name)
        subject_order=sorted(d.subject.unique(),key=lambda x:int(''.join(c for c in x if c.isdigit())))
        fig,axes=plt.subplots(1,3,figsize=(18,7.0))
        fig.subplots_adjust(left=.065,right=.98,top=.81,bottom=.30,wspace=.23)
        chart_header(fig,'02 / PCA 与聚类',f'{DS_NAMES[ds]} · 完整场共同坐标',f'第 0 折  |  沿用已保存 PCA 坐标与 k=5 簇标签  |  PCA95 维数 {int(s.d95)}  |  不重新拟合')
        for ax,col,cats,title in zip(axes,['action_name','subject','cluster_k5'],[action_order,subject_order,sorted(d.cluster_k5.unique())],['动作 Y','身份 S','聚类 k=5']):
            n=len(cats)
            palette=PALETTE if col!='subject' else [plt.cm.tab20(i) if i<20 else plt.cm.tab20b(i-20) for i in range(n)]
            for i,cat in enumerate(cats):
                sub=d[d[col]==cat]
                for split,marker in [('train','o'),('val','s'),('test','^')]:
                    q=sub[sub['split']==split]
                    ax.scatter(q.pc1,q.pc2,s=25 if split!='test' else 42,marker=marker,
                               color=palette[i%len(palette)],alpha=.78,
                               edgecolors='white',linewidths=.35,label=None)
                ax.scatter([],[],s=30,color=palette[i%len(palette)],label=f'C{int(cat)}' if col=='cluster_k5' else str(cat))
            ax.set_title(title,loc='left',pad=15,weight='bold')
            ax.set_xlabel(f'PC1 · {s.pc1_var_ratio:.1%}')
            ax.set_ylabel(f'PC2 · {s.pc2_var_ratio:.1%}')
            ax.grid(color='#edf0f3',lw=.7,zorder=0)
            ax.legend(loc='upper left',bbox_to_anchor=(0,-.19),frameon=False,ncol=3 if n>10 else 2,fontsize=7.5,columnspacing=1.0,handletextpad=.25)
        fig.text(.045,.04,'圆点：训练  /  方块：验证  /  三角：测试。三面板点位相同；簇编号仅在该折内有效。',fontsize=9,color='#627384')
        save(fig,'02_PCA与聚类',f'{DS_NAMES[ds]}_PCA第0折',f'{DS_NAMES[ds]} · 共同 PCA 与属性着色',ds,'task_loso','固定第0折展示；未按显示效果选择折。')
        for k in [CLUSTER_K]:
            g=read_table(base/f'表_聚类构成_动作_第0折_k{k}.csv')
            labels=[f'C{i}' for i in range(k)]
            # These existing composition tables store only occupied cells.
            # A missing occupied combination has count zero, not missing observation.
            mats=[g.pivot(index='cluster',columns='action_name',values=c).reindex(index=range(k),columns=action_order).fillna(0) for c in ['count','row_share','col_share']]
            fig,axes=plt.subplots(1,3,figsize=(17.3,7.3))
            fig.subplots_adjust(left=.07,right=.95,top=.80,bottom=.30,wspace=.28)
            chart_header(fig,'02 / PCA 与聚类',f'{DS_NAMES[ds]} · 簇与动作对应',f'第 0 折  |  k={k}（'+('主设置' if k==5 else '已运行的敏感性设置')+'） |  使用原表计数与比例')
            for ax,m,title,fmt,bounds in zip(axes,mats,['实例数','簇内动作比例 P(Y|C)','动作落簇比例 P(C|Y)'],['.0f','.2f','.2f'],[(0,max(1,mats[0].to_numpy().max())),(0,1),(0,1)]):
                im=diverging_matrix(ax,m,labels,action_order,bounds,True,fmt,
                    colors.LinearSegmentedColormap.from_list('seq',['#f7fafb','#2e6a82']))
                ax.set_title(title,fontsize=11,loc='left',pad=14)
                plt.setp(ax.get_xticklabels(),rotation=50,ha='right',fontsize=8)
            fig.text(.045,.055,'统计范围为该协议全部实例；PCA 与聚类仅在源训练拟合。未出现的簇×动作组合计为 0。',fontsize=9,color='#627384')
            save(fig,'02_PCA与聚类',f'{DS_NAMES[ds]}_聚类构成_k{k}',f'{DS_NAMES[ds]} · k={k} 聚类构成',ds,'task_loso')


def relation_figures():
    nodes=ORDER+['target:action_Y','target:subject_S']
    labels=[f'{CODES[o]} {NAMES[o]}' for o in ORDER]+['Y 动作标签','S 身份标签']
    short=[CODES[o] for o in ORDER]+['Y','S']
    seq=colors.LinearSegmentedColormap.from_list('seq_cka',['#f7fafb','#2e6a82'])
    allc=[table_for(p,'节点关系FC') for p in PROTOCOLS]
    cmin=min(-.02,min(d.C_mean.min() for d in allc))
    for proto,(pname,_,_) in PROTOCOLS.items():
        d=table_for(proto,'节点关系FC')
        ck=table_for(proto,'阶段1对象CKA')
        ck2=table_for(proto,'阶段2分支CKA')
        for ds in DATASETS:
            g=d[d.dataset==ds]
            for metric,col,bounds in [('C','C_mean',(cmin,1))]:
                m=g.pivot(index='source_node',columns='target_node',values=col).reindex(index=nodes,columns=nodes)
                fig,ax=plt.subplots(figsize=(16,16.8));fig.subplots_adjust(left=.23,right=.88,top=.87,bottom=.10)
                chart_header(fig,'03 / 对象关系',f'{DS_NAMES[ds]} · 有向关系 {metric}',f'{pname}  |  {FOLDS[ds]} 折已有均值  |  行是来源，列是目标  |  固定对象顺序')
                im=diverging_matrix(ax,m,labels,short,bounds,cmap=None if metric=='C' else seq)
                ax.set_xlabel('目标对象编号；名称见左侧同编号行')
                ax.set_ylabel('来源对象',labelpad=10)
                ax.tick_params(axis='x',labelsize=7)
                ax.tick_params(axis='y',labelsize=8)
                group_marks(ax,len(nodes))
                start=0
                for _,oo in GROUPS:
                    start+=len(oo);ax.axvline(start-.5,color='#c8d1d8',lw=.65)
                cax=fig.add_axes([.91,.20,.012,.55]);fig.colorbar(im,cax=cax,label=metric+'（无量纲）')
                fig.text(.045,.045,'F = I / H(目标)；C = F − 固定边际机会期望。灰格保留对角空项、缺编码或不可估计。',fontsize=9,color='#627384')
                fig.text(.045,.027,'关系计分范围为协议 train + val + test；离散化只在 train 拟合。各折独立编码、独立分区，不拼接坐标。',fontsize=9,color='#627384')
                save(fig,'03_关系与CKA',f'{DS_NAMES[ds]}_{proto}_{metric}',f'{DS_NAMES[ds]} · 有向关系 {metric}',ds,proto)
            g=ck[ck.dataset==ds]
            mat=pd.DataFrame(np.nan,index=ORDER,columns=ORDER)
            for row in g.itertuples():
                if row.node_a in mat.index and row.node_b in mat.columns:
                    mat.loc[row.node_a,row.node_b]=row.cka_mean
                    mat.loc[row.node_b,row.node_a]=row.cka_mean
            fig,ax=plt.subplots(figsize=(15.6,16.2));fig.subplots_adjust(left=.23,right=.88,top=.87,bottom=.10)
            chart_header(fig,'03 / 对象关系',f'{DS_NAMES[ds]} · 阶段一编码 CKA',f'{pname}  |  {FOLDS[ds]} 折已有均值  |  与 F/C 相同对象顺序')
            im=diverging_matrix(ax,mat,labels[:-2],short[:-2],(0,1),cmap=seq)
            ax.tick_params(axis='x',labelsize=7);ax.tick_params(axis='y',labelsize=8)
            group_marks(ax,len(ORDER));cax=fig.add_axes([.91,.20,.012,.55]);fig.colorbar(im,cax=cax,label='线性 CKA')
            fig.text(.045,.04,'同一折、共同实例上的中心化线性 CKA；灰色对角未填造自关系数值。原表中的折数与缺项保留。',fontsize=9,color='#627384')
            save(fig,'03_关系与CKA',f'{DS_NAMES[ds]}_{proto}_阶段一CKA',f'{DS_NAMES[ds]} · 阶段一 CKA',ds,proto)
            # Task and identity anchor columns are kept side by side in the SAME protocol.
            arr=[]
            for oid in ORDER:
                vals=[]
                for a,b in [(oid,'target:action_Y'),('target:action_Y',oid),(oid,'target:subject_S'),('target:subject_S',oid)]:
                    h=d[(d.dataset==ds)&(d.source_node==a)&(d.target_node==b)]
                    vals.append(h.C_mean.iloc[0] if len(h) else np.nan)
                arr.append(vals)
            fig,ax=plt.subplots(figsize=(10.2,16.6));fig.subplots_adjust(left=.37,right=.85,top=.87,bottom=.09)
            chart_header(fig,'03 / 标签锚点',f'{DS_NAMES[ds]} · 双向标签关系',f'{pname}  |  与动作 Y、身份 S 的有向 C 分别展示')
            im=diverging_matrix(ax,arr,labels[:-2],['对象→Y','Y→对象','对象→S','S→对象'],(cmin,1),True)
            group_marks(ax,len(ORDER));ax.axvline(1.5,color='#b4c0c9',lw=1)
            cax=fig.add_axes([.89,.22,.015,.50]);fig.colorbar(im,cax=cax,label='校正关系 C')
            fig.text(.045,.035,'同一协议内的描述性关系；不以此替代各自独立评价划分下的动作／身份探针。',fontsize=9,color='#627384')
            save(fig,'03_关系与CKA',f'{DS_NAMES[ds]}_{proto}_标签锚点',f'{DS_NAMES[ds]} · 双向标签锚点',ds,proto)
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


def write_navigation():
    for c in CATALOG:
        c['tables']=figure_sources(c)
    csvpath=OUT/'图表索引.csv'
    pd.DataFrame([{**{k:v for k,v in row.items() if k!='tables'},'source_tables':'; '.join(row['tables'])} for row in CATALOG]).to_csv(csvpath,index=False,encoding='utf-8-sig')
    sections=['01_探针','02_PCA与聚类','03_关系与CKA','04_恢复']
    lines=['# 阶段一、阶段二｜结果整理', '',
           '**[打开浏览页](./index.html)** · [图件索引](./图表索引.csv)', '',
           '保留 **53 张 PNG**，聚类统一 **k=5**。PDF／SVG 已收纳，保持原样，本阶段不展示、不再自动导出。', '',
           '| 类别 | 保留内容 | 图数 |', '|---|---|---:|',
           '| 探针 | 阶段一 Linear／MLP、同动作身份；阶段二四输入及因子子项 | 14 |',
           '| PCA 与聚类 | 每数据集一张共同 PCA、一张 k=5 簇构成 | 6 |',
           '| 关系与 CKA | 校正关系 C、双向标签锚点、对象与分支 CKA | 24 |',
           '| 恢复 | 适配后恢复、编码恢复与因子读回 | 9 |', '',
           '已移除 k=3/10 参数变体、单列 F 热图、配对增量图和原生恢复表格截图；对应数值保留在表中。', '',
           '## 数据表', '',
           '- [对象目录](./数据表/对象目录.csv) · [配对目录](./数据表/配对目录.csv)。',
           '- [阶段一探针](./数据表/展示表/阶段1_任务与身份探针.csv) · [阶段二四输入探针](./数据表/展示表/阶段2_四输入与子因子探针.csv) · [配对增量](./数据表/展示表/阶段2_配对效应.csv)。',
           '- [双向标签关系](./数据表/展示表/双向关系_动作与身份锚点.csv)。',
           '- [原生恢复](./数据表/原表/表_原生恢复.csv) · [适配后恢复](./数据表/原表/表_适配后恢复.csv) · [编码恢复](./数据表/展示表/编码恢复_全部分支.csv) · [因子读回](./数据表/展示表/因子读回_R编码到theta.csv)。',
           '- [完整原表](./数据表/原表/) · [来源校验](./manifest.json)。', '',
           '## 口径', '',
           '动作 Y 与身份 S 分开评价；同动作身份与多动作汇总不混合。图内使用已有均值，保留负值与缺项；灰格不作为零值。', '',
           'PCA沿用已保存的第0折坐标。关系 C 与 CKA 的描述范围为每协议 train+val+test，拟合仅用训练集；探针与恢复按各自独立评价划分。', '',
           'k=5沿用当前关系分析的主簇数，不按标签分离效果挑参数。原生、适配、编码层恢复分别保留；编码恢复色标低于−1时饱和，格内仍为真实数值。', '',
           '只精简展示，不重训、不重聚类、不修改原始结果。重绘：`python scripts/present_stage12_results.py`。', '']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    cards=[]
    for c in CATALOG:
        proto=PROTOCOLS.get(c['protocol'],(c['protocol'],))[0]
        downloads=''.join(f'<a href="{html.escape(p)}">原表 CSV'+(f' {i+1}' if len(c['tables'])>1 else '')+'</a>' for i,p in enumerate(c['tables']))
        cards.append(f'''<article class="card" data-section="{c['section']}" data-dataset="{c['dataset']}" data-protocol="{c['protocol']}">
<a class="preview" href="{c['png']}" target="_blank"><img loading="lazy" src="{c['png']}" alt="{html.escape(c['title'])}"></a>
<div class="body"><div class="eyebrow">{c['section'].replace('_',' · ')} / {html.escape(proto)}</div>
<h3>{html.escape(c['title'])}</h3><p>{html.escape(c['note'])}</p>
<div class="formats"><a href="{c['png']}" target="_blank">打开 PNG ↗</a></div><div class="formats">{downloads}</div></div></article>''')
    options=lambda items: ''.join(f'<option value="{html.escape(k)}">{html.escape(v)}</option>' for k,v in items)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>阶段一与阶段二 · 实验结果</title><style>
:root{--ink:#25374a;--muted:#647487;--line:#dce3e8;--paper:#f6f8fa;--teal:#32827d}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}a{color:inherit;text-decoration:none}header{background:#fff;border-bottom:1px solid var(--line);padding:52px max(28px,calc((100vw - 1320px)/2)) 34px}.kicker{font-size:12px;font-weight:700;color:var(--teal);letter-spacing:2px}h1{font-size:34px;letter-spacing:-1px;margin:14px 0}header p{line-height:1.85;color:var(--muted);max-width:850px;margin:0}.toplinks{display:flex;gap:12px;flex-wrap:wrap;margin-top:22px}.toplinks a{font-size:13px;padding:9px 14px;background:var(--paper);border:1px solid var(--line);border-radius:5px}.scope{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border:1px solid var(--line);margin:28px 0 0}.scope div{background:#fff;padding:15px}.scope b{display:block;font-size:14px;margin-bottom:7px}.scope span{font-size:12px;color:var(--muted)}main{max-width:1380px;margin:auto;padding:24px 28px 60px}.toolbar{position:sticky;top:0;z-index:2;display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:15px 0;background:var(--paper);border-bottom:1px solid var(--line);margin-bottom:25px}select{background:#fff;border:1px solid #cbd5de;border-radius:5px;padding:9px 30px 9px 12px;font-size:13px;color:var(--ink)}#count{margin-left:auto;color:var(--muted);font-size:13px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px}.card{border:1px solid var(--line);background:#fff;border-radius:7px;overflow:hidden}.preview{display:flex;align-items:center;justify-content:center;background:#fff;height:290px;padding:15px;border-bottom:1px solid #edf0f3}.preview img{max-width:100%;max-height:100%;object-fit:contain}.body{padding:20px}.eyebrow{font-size:10px;line-height:1.8;color:var(--teal);font-weight:650}h3{font-size:17px;margin:9px 0 8px}.body p{font-size:12px;line-height:1.7;color:var(--muted);min-height:20px}.formats{display:flex;gap:17px;margin-top:16px;font-size:11px;color:#436b88;font-weight:650}.note{font-size:12px;line-height:1.9;color:var(--muted);border-top:1px solid var(--line);padding-top:20px;margin-top:35px}[hidden]{display:none!important}@media(max-width:1000px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.scope{grid-template-columns:repeat(2,1fr)}}@media(max-width:640px){.grid{grid-template-columns:1fr}header{padding:32px 20px}h1{font-size:28px}main{padding:16px}.toolbar{gap:8px}#count{margin-left:0}.scope{grid-template-columns:1fr 1fr}}
</style><header><div class="kicker">TACTILE FIELD · STAGE 01 / 02</div><h1>派生对象与显式拆分｜实验结果</h1><p>三个数据集，43个外层折。按四类证据浏览已完成结果：对象的任务／身份读出、样本空间、对象关系，以及原生—适配—编码恢复。此页只整理呈现，不附加机制判断。</p><div class="toplinks"><a href="README.md">口径与阅读说明</a><a href="数据表/对象目录.csv">对象目录 CSV</a><a href="数据表/配对目录.csv">配对目录 CSV</a><a href="图表索引.csv">图件索引 CSV</a><a href="数据表/原表/全折明细/表_阶段1对象探针_全协议.csv">全协议探针表</a><a href="manifest.json">来源与校验</a></div><div class="scope"><div><b>01 · 探针</b><span>Linear / MLP · X / θ / R / 联合</span></div><div><b>02 · PCA 与聚类</b><span>固定点位 · Y / S / 簇 · 已有 k 敏感性</span></div><div><b>03 · 关系与 CKA</b><span>双向 F / C · 对象与分支关系</span></div><div><b>04 · 恢复</b><span>原生 / 适配 / 编码 · 因子读回</span></div></div></header><main><div class="toolbar"><select id="section" aria-label="结果类别"><option value="">全部结果类别</option>SECTION_OPTIONS</select><select id="dataset" aria-label="数据集"><option value="">全部数据集</option>DATASET_OPTIONS</select><select id="protocol" aria-label="评价口径"><option value="">全部评价口径</option>PROTOCOL_OPTIONS</select><span id="count"></span></div><div class="grid">CARDS</div><div class="note">源数据：experiments/full_sequence_har/stage1_axis_formal 与 stage2_decoupling_formal 的既有结果表。图片重绘不训练、不重聚类。灰色保留缺项，不作为零值。F/C 与 CKA 的描述范围为协议全部实例，探针与恢复按各自独立评价划分报告。每图请以图内口径和所链接原表为准。</div></main><script>const cards=[...document.querySelectorAll('.card')];function filter(){let n=0;for(const c of cards){c.hidden=['section','dataset','protocol'].some(k=>document.getElementById(k).value&&c.dataset[k]!==document.getElementById(k).value);if(!c.hidden)n++}document.getElementById('count').textContent=n+' / '+cards.length+' 张图'}for(const k of ['section','dataset','protocol'])document.getElementById(k).addEventListener('change',filter);filter();</script></html>'''
    page=page.replace('SECTION_OPTIONS',options([(x,x.replace('_',' · ')) for x in sections])).replace('DATASET_OPTIONS',options(DS_NAMES.items())).replace('PROTOCOL_OPTIONS',options([(p,v[0]) for p,v in PROTOCOLS.items()]+[('identity_action','身份 S · 同动作'),('adapted','适配后恢复')])).replace('CARDS','\n'.join(cards))
    page=page.replace('固定点位 · Y / S / 簇 · 已有 k 敏感性','固定点位 · Y / S / 簇 · 统一 k=5').replace('双向 F / C · 对象与分支关系','双向校正 C · 对象与分支关系').replace('原生 / 适配 / 编码 · 因子读回','适配 / 编码 · 因子读回；原生见表')
    (OUT/'index.html').write_text(page,encoding='utf-8')
    (ROOT/'results_display/README.md').write_text('# 阶段一与阶段二实验结果\n\n[统一整理入口：阶段一二_结果整理](./阶段一二_结果整理/README.md) · [本地浏览页](./阶段一二_结果整理/index.html)\n\n按 Linear／MLP 探针、PCA与聚类、双向关系与CKA、原生与编码恢复四类结果组织。动作与身份协议分别保留；只整理结果，不新增机制分析。\n\n原整理目录：[stage1_stage2_analysis](./stage1_stage2_analysis/README.md)。\n',encoding='utf-8')


def verify_and_manifest():
    errors=[]
    for item in INPUTS:
        if digest(ROOT/item['source']) != item['sha256']:errors.append('source changed: '+item['source'])
        if digest(OUT/item['snapshot']) != item['sha256']:errors.append('snapshot mismatch: '+item['source'])
    for c in CATALOG:
        for ext in ['png']:
            if not (OUT/c[ext]).exists(): errors.append('missing: '+c[ext])
    # Link check local HTML, excluding external references and fragment identifiers.
    import re
    for link in re.findall(r'(?:src|href)="([^"]+)"',(OUT/'index.html').read_text()):
        if link == 'manifest.json': continue  # This function writes it below.
        if '://' not in link and not link.startswith('#') and not (OUT/link).exists():errors.append('broken link: '+link)
    result={'schema':'stage12_presentation/v1','generated_at':datetime.now(timezone.utc).isoformat(),
            'script':str(Path(__file__).relative_to(ROOT)), 'script_sha256':digest(Path(__file__)), 'source_directory':str(SOURCE.relative_to(ROOT)),
            'scope':'presentation_only_existing_results', 'new_training':False,'new_fitting':False,'new_mechanism_analysis':False,
            'n_source_csv':len(INPUTS),'n_figures':len(CATALOG),'formats':['png'],
            'display_cluster_k':CLUSTER_K,'archived_formats_preserved':['pdf','svg'],
            'tables_used_for_figures':sorted(READS),'source_snapshot':INPUTS,'figure_index':CATALOG,
            'checks':{'source_tables_unchanged':not any('source changed' in e for e in errors),
                      'snapshot_byte_identical':not any('snapshot mismatch' in e for e in errors),
                      'files_and_links_exist':not errors,'tick_label_bounds':CLIPPED,'errors':errors}}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['n_source_csv','n_figures','scope']},ensure_ascii=False))
    print('checks:',len(errors),'errors;',len(CLIPPED),'tick labels outside original canvas')
    if errors: raise RuntimeError(errors)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    snapshot();setup_style()
    specs=object_and_pair_tables();display_tables()
    print('snapshot ready',flush=True)
    stage1_probes();stage2_probes(specs);print('probes ready',flush=True)
    pca_and_clusters();print('PCA/cluster ready',flush=True)
    relation_figures();print('relations ready',flush=True)
    recovery_figures();print('recovery ready',flush=True)
    compact_existing_figures();write_navigation();verify_and_manifest()


if __name__=='__main__':
    main()
