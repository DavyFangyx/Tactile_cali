#!/usr/bin/env python3
"""Registered mother/child edges and broad Stage-2 patterns, existing scores only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'DomainBed'))
from domainbed.tactile_stage1_axis_objects import STAGE1_OBJECT_REGISTRY as REG
from domainbed.tactile_stage1_axis_objects import STAGE1_COMPRESSION_RELATIONS as COMP
from present_stage12_results import setup_style,NAMES
from publish_per_timestep128_results import publication_name, publication_section

BASE=ROOT/'results_display/阶段一二_结果整理'
OUT=BASE/'per_timestep_128_v1/全量双向恢复'
DS={'TactileSelfAction':'自采','TactileUnderPressureAction':'UnderPressure','TactileMovePortAction':'MovePort'}
PROTOS={'task_loso':'动作LOSO协议','identity_multiaction_pooled':'多动作身份协议'}


def transform(x):
    x=np.asarray(x,float).copy();negative=x<0;x[negative]=x[negative]/(1-x[negative]);return x


def run():
    setup_style()
    summary=pd.read_csv(OUT/'双向恢复_全对象汇总.csv').fillna({'pairing':''})
    raw=pd.read_csv(OUT/'双向恢复_全部折.csv.gz',low_memory=False).fillna({'pairing':''})
    nodes=set(summary.A)|set(summary.B)
    direct=[(v['parent_object_id'],k) for k,v in REG.items()
            if v.get('parent_object_id') and k in nodes and k!='bilateral.load_pair']
    known={(v['mother'],v['child']):rid for rid,v in COMP.items()}
    edges_to_show=direct+[edge for edge in known if edge not in direct]
    records=[]
    for a,b in edges_to_show:
        g=summary[(summary.stage==1)&(((summary.A==a)&(summary.B==b))|((summary.A==b)&(summary.B==a)))]
        for r in g.itertuples():
            f,rev=(r.S_A_to_B,r.S_B_to_A) if r.A==a else (r.S_B_to_A,r.S_A_to_B)
            records.append({'dataset':r.dataset,'protocol':r.protocol,'mother':a,'child':b,
                'mother_name':NAMES[a],'child_name':NAMES[b],'S_mother_to_child':f,'S_child_to_mother':rev,
                'n_folds':r.n_folds,'n_estimable_folds':r.n_estimable_folds,
                'registered_compression':(a,b) in known,'relation_id':known.get((a,b),''),
                'direct_parent':(a,b) in direct,
                'extra_reference_required':b in ['time.field_integral','time.contact_cumulative_duration',
                    'time.field_first_contact','time.field_last_contact','time.field_diff','time.load_total_diff',
                    'time.cop_diff','event.contact_intervals'],
                'interpretation':'native registered parent; array adaptation and external references can change encoded recoverability'})
    edges=pd.DataFrame(records)
    edges.to_csv(OUT/'母量子量_登记边汇总.csv',index=False)
    catalog=[{'number':f'{i+1:02d}','mother':a,'child':b,'mother_name':NAMES[a],'child_name':NAMES[b],
              'registered_compression':(a,b) in known,'reference_rule':REG[b].get('time_reference',''),
              'condition':REG[b].get('valid_condition','')} for i,(a,b) in enumerate(edges_to_show)]
    pd.DataFrame(catalog).to_csv(OUT/'母量子量_边目录.csv',index=False)
    index=json.loads((OUT/'图表索引.json').read_text())
    for proto,title in PROTOS.items():
        fig,axes=plt.subplots(2,3,figsize=(14,11))
        fig.subplots_adjust(left=.065,right=.97,top=.87,bottom=.19,hspace=.50,wspace=.28)
        fig.suptitle('阶段一 · 单独查看已登记的母量→子量',x=.04,ha='left',fontsize=17,fontweight='bold')
        fig.text(.04,.93,f'per_timestep_128_v1 | {title} | 全部外层折 | Linear | 横轴正向、纵轴反向',fontsize=10,color='#64748b')
        for row in range(2):
            for ax,(ds,name) in zip(axes[row],DS.items()):
                g=edges[(edges.dataset==ds)&(edges.protocol==proto)]
                if row==0:g=g[g.registered_compression]
                else:g=g[g.direct_parent]
                valid=g[g.n_estimable_folds>0]
                ax.set_facecolor('#f3f5f7');ax.add_patch(Rectangle((0,0),1,1,facecolor='white',edgecolor='#94a3b8',lw=.7))
                ax.plot([-1,1],[-1,1],ls=':',lw=.8,color='#94a3b8')
                ax.axhline(0,color='#b8c2cf',lw=.7);ax.axvline(0,color='#b8c2cf',lw=.7)
                for r in valid.itertuples():
                    color='#326d9d' if r.registered_compression else '#8295a5'
                    px,py=transform([r.S_mother_to_child,r.S_child_to_mother])
                    ax.scatter(px,py,s=48 if row==0 else 25,color=color,alpha=.85,edgecolors='white',lw=.4,zorder=3)
                    number=next(c['number'] for c in catalog if c['mother']==r.mother and c['child']==r.child)
                    ax.annotate(number,(px,py),xytext=(3,3),textcoords='offset points',fontsize=8 if row==0 else 6,color=color)
                count=int((valid.S_mother_to_child>valid.S_child_to_mother).sum())
                ax.set_title(name+' · '+('6条已登记压缩边' if row==0 else '40条直接母子边（去掉重复表达）'),loc='left',fontsize=10)
                ax.set(xlim=(-1.04,1.04),ylim=(-1.04,1.04),xlabel='S(母量→子量)',ylabel='S(子量→母量)')
                ax.set_aspect('equal');ticks=[-100,-1,0,.5,1];positions=transform(ticks)
                ax.set_xticks(positions);ax.set_xticklabels(['−100','−1','0','0.5','1'])
                ax.set_yticks(positions);ax.set_yticklabels(['−100','−1','0','0.5','1']);ax.tick_params(labelsize=8)
                ax.text(.5,-.25,f'可估计 {len(valid)}/{len(g)} 条；正向均值较高 {count}/{len(valid)}',
                        transform=ax.transAxes,ha='center',fontsize=8,color='#64748b')
        fig.text(.04,.055,'每点对应原生登记母子边；不是任意对象对。编号见 母量子量_边目录.csv；蓝色标出6条压缩核验关系。',fontsize=9,color='#64748b')
        fig.text(.04,.02,'正S线性，负S显示坐标按 S/(1−S) 压缩；原始负值不删。时间、坐标、阈值或mask等随附参考仍按原定义，恢复分数不等于数学派生证明。',fontsize=8,color='#64748b')
        suffix='' if proto=='task_loso' else '_身份多动作'
        filename=publication_name(1,'图_阶段一_母量子量_双向恢复关系空间'+suffix,proto,'linear')
        target=BASE/'01_阶段一'/publication_section(filename,proto)/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(target,dpi=170,bbox_inches='tight');plt.close(fig)
        index=[r for r in index if r['file']!=filename]
        index.append({'file':filename,'png':str(target.relative_to(BASE)),'stage':1,'scope':proto,'representation_version':'per_timestep_128_v1','head':'linear'})
    (OUT/'图表索引.json').write_text(json.dumps(index,ensure_ascii=False,indent=2))
    stats=[];gains=[]
    for (proto,ds),group in raw[raw.stage==2].groupby(['protocol','dataset'],sort=False):
        for relation,a,b in [('mother_remainder','X','R'),('factor_remainder','theta','R')]:
            data=group[(group.A==a)&(group.B==b)].copy()
            for unit in ['fold_pair','dataset_pair']:
                z=data if unit=='fold_pair' else data.groupby('pairing')[['S_A_to_B','S_B_to_A']].mean()
                f,r=z.S_A_to_B,z.S_B_to_A;ok=f.notna()&r.notna();f,r=f[ok],r[ok]
                stats.append({'protocol':proto,'dataset':ds,'relation':relation,'unit':unit,'n':len(f),
                    'forward_median':f.median(),'reverse_median':r.median(),
                    'forward_q25':f.quantile(.25),'forward_q75':f.quantile(.75),
                    'reverse_q25':r.quantile(.25),'reverse_q75':r.quantile(.75),
                    'forward_gt_reverse':int((f>r).sum()),'both_explain_half_error':int(((f>=.5)&(r>=.5)).sum()),
                    'one_explains_half_error':int(((f>=.5)^(r>=.5)).sum()),
                    'neither_explains_half_error':int(((f<.5)&(r<.5)).sum()),
                    'threshold_note':'.5 only descriptive: reduces baseline MSE by half; not a relation-class threshold'})
        x=group[(group.A=='X')&group.B.isin(['theta','R','joint'])]
        pivot=x.pivot(index=['fold','pairing'],columns='B',values='S_B_to_A')
        delta=pivot['joint']-pivot[['theta','R']].max(axis=1)
        for (fold,pair),value in delta.items():
            gains.append({'dataset':ds,'protocol':proto,'fold':fold,'pairing':pair,
                          'joint_S':pivot.loc[(fold,pair),'joint'],
                          'best_single_S':pivot.loc[(fold,pair),['theta','R']].max(),
                          'joint_gain_over_best':value})
    pd.DataFrame(stats).to_csv(OUT/'总体分布_阶段二.csv',index=False)
    gain=pd.DataFrame(gains);gain.to_csv(OUT/'联合补回_逐折增量.csv',index=False)
    mother=summary[(summary.stage==2)&(summary.A=='X')&summary.B.isin(['theta','R','joint'])]
    mean_scores=mother.pivot(index=['protocol','dataset','pairing'],columns='B',values='S_B_to_A').reset_index()
    mean_scores['best_single_mean']=mean_scores[['theta','R']].max(axis=1)
    mean_scores['joint_gain_mean']=mean_scores.joint-mean_scores.best_single_mean
    mean_scores.to_csv(OUT/'联合补回_平均分数.csv',index=False)
    overall=mean_scores.groupby(['protocol','dataset'])[['theta','R','joint','best_single_mean','joint_gain_mean']].mean()
    overall.to_csv(OUT/'联合补回_数据集总体均值.csv')
    report=['# 阶段二：先看总体分布','',
            '每套协议：3个数据集 × 12组配对=36个数据集–配对组合。先对各组汇总，再等权看组合分布；不以多少折改善替代总体改善。',
            '所有分数为当前Linear头的测试S，保留负值；中位数与算术均值分别命名。',
            '总体默认包含全部12组，D1/D2另有支撑时长含义；不把同动作、多动作、动作协议混合。','',
            '## 母量、因子、剩余的典型分布','',
            '| 协议 | 母量→剩余 / 反向，36组中位数 | 因子→剩余 / 反向，36组中位数 |',
            '|---|---:|---:|']
    for proto,title in PROTOS.items():
        z=summary[(summary.stage==2)&(summary.protocol==proto)]
        mr=z[(z.A=='X')&(z.B=='R')];fr=z[(z.A=='theta')&(z.B=='R')]
        report.append(f'| {title} | {mr.S_A_to_B.median():.3f} / {mr.S_B_to_A.median():.3f} | '
                      f'{fr.S_A_to_B.median():.3f} / {fr.S_B_to_A.median():.3f} |')
    report+=['','总体上母量与剩余仍保留较强共享可读性；因子→剩余接近基线，剩余→因子通常仍有部分可读性，因此是相对较弱且不对称，而非普遍独立。',
             '', '## 联合补回：直接比较平均恢复分数','',
             '每组先计算theta→X、R→X、joint→X的平均S，取两个单支平均S中较好的一个；再对各数据集12组等权平均。不是统计改善折数。',
             '', '| 协议 | 数据集 | 较好单支平均S | 联合平均S | 平均增量 |',
             '|---|---|---:|---:|---:|']
    for proto,title in PROTOS.items():
        for ds,name in DS.items():
            row=overall.loc[(proto,ds)]
            report.append(f'| {title} | {name} | {row.best_single_mean:.3f} | {row.joint:.3f} | {row.joint_gain_mean:+.3f} |')
    sensitivity=mean_scores[(mean_scores.protocol=='task_loso')&(mean_scores.dataset=='TactileMovePortAction')&(mean_scores.pairing!='T2')]
    report+=['', '自采、UnderPressure在两套主协议下的整体平均均有改善；MovePort多动作身份协议也改善。MovePort动作协议的T2有极端负分，使完整12组的算术平均恶化，必须保留报告，不能以多数分组／折改善将其盖过。',
             f'若将T2作为异常诊断单列，MovePort动作协议其余11组的较好单支均值约{sensitivity.best_single_mean.mean():.3f}、联合约{sensitivity.joint.mean():.3f}；这是附加敏感性描述，不替代上述完整总体。']
    report+=['','## 结论与比例','']
    for proto,title in PROTOS.items():
        z=summary[(summary.stage==2)&(summary.protocol==proto)]
        mr=z[(z.A=='X')&(z.B=='R')];fr=z[(z.A=='theta')&(z.B=='R')]
        report += [f'- {title}：36组中，母量与剩余两向S均≥0.5有 {int(((mr.S_A_to_B>=.5)&(mr.S_B_to_A>=.5)).sum())}/36组；'
                   f'因子与剩余两向S均≥0.5为 {int(((fr.S_A_to_B>=.5)&(fr.S_B_to_A>=.5)).sum())}/36组。']
    report += ['', '0.5仅表示相对训练均值基线减少一半MSE，用于描述覆盖比例，未定义新的“重合／派生／独立”分类。',
        '总体结构：母量–剩余仍有较强共享可读性；因子–剩余关联较弱且明显不对称，剩余往往还可读回部分因子；联合通常比任一单支更能恢复同一母量。',
        '', '少数例外单列：UnderPressure触及原生零基准时去均值可逆；MovePort T2有极端负分，不把异常恢复失败解释成信息消除。',
        '所有数字来自现有结果，无重训、无新增恢复拟合。', '',
        '- [总体分布逐数据集／协议](总体分布_阶段二.csv)',
        '- [各配对平均恢复分数](联合补回_平均分数.csv)',
        '- [数据集总体平均](联合补回_数据集总体均值.csv)',
        '- [已登记母子边数值](母量子量_登记边汇总.csv)',
        '- [母子边目录](母量子量_边目录.csv)']
    (OUT/'总体关系_阶段二.md').write_text('\n'.join(report)+'\n')
    readme=OUT/'README.md'
    marker='\n## 总体关系与母子边筛选\n'
    body=readme.read_text().split(marker)[0]
    body+=marker+'\n- [阶段二总体分布与平均恢复改善](总体关系_阶段二.md)\n'
    body+='- [母量→子量单独关系图](../../01_阶段一/主图/母子恢复_动作_Linear.png)\n'
    body+='- [母子边编号与定义](母量子量_边目录.csv)\n'
    readme.write_text(body)
    print(json.dumps({'parent_edges':len(direct),'registered_compressions':len(known),
                      'parent_plots':2,'source':'existing full recovery scores only'},ensure_ascii=False))


if __name__=='__main__':run()
