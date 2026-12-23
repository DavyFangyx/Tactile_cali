#!/usr/bin/env python3
"""Publish matched Linear/MLP recovery heatmaps; no fitting or score changes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from present_stage12_results import setup_style,ORDER,NAMES,PAIR_IDS

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'DomainBed'))
BASE=ROOT/'results_display/阶段一二_结果整理'
VERSION='per_timestep_128_v1'
SOURCES={head:BASE/'per_timestep_128_v1'/folder/'双向恢复_全对象汇总.csv'
         for head,folder in [('linear','全量双向恢复'),('mlp','全量双向恢复_MLP')]}


def main():
    setup_style()
    tables={head:pd.read_csv(path).fillna({'pairing':''}) for head,path in SOURCES.items()}
    for head,table in tables.items():
        assert set(table['head'])=={head} and set(table.representation_version)=={VERSION}
        assert len(table)==24825,'full matching matrices required; partial results are not published'
    identities=['dataset','protocol','stage','pairing','A','B']
    joined=tables['linear'].merge(tables['mlp'],on=identities,suffixes=('_linear','_mlp'),validate='one_to_one')
    assert len(joined)==24825
    assert (joined.n_folds_linear==joined.n_folds_mlp).all()
    datasets={'TactileSelfAction':'自采','TactileUnderPressureAction':'UnderPressure','TactileMovePortAction':'MovePort'}
    protocols={'task_loso':'动作LOSO','identity_multiaction_pooled':'多动作身份'}
    roles=['X','theta','R','joint','theta_mean','theta_std']
    role_names={'X':'X','theta':'θ','R':'R','joint':'联合','theta_mean':'均值子项','theta_std':'标准差子项'}
    entries=[]
    def directed(table):
        values={}
        for r in table.itertuples():
            if r.n_estimable_folds>0:
                values[(r.A,r.B)]=r.S_A_to_B;values[(r.B,r.A)]=r.S_B_to_A
        return values
    def panel(ax,array,rows,cols,title,small=False):
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#edf0f3')
        image=ax.imshow(np.ma.masked_invalid(array),aspect='auto',interpolation='nearest',
                        cmap=cmap,norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1))
        ax.set_title(title,fontsize=13,pad=14)
        ax.set_yticks(range(len(rows)));ax.set_yticklabels(rows,fontsize=7)
        ax.set_xticks(range(len(cols)));ax.set_xticklabels(cols,fontsize=7,rotation=55,ha='right')
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        for (i,j),v in np.ndenumerate(array):
            if not np.isfinite(v):continue
            text=f'{v:.2f}' if abs(v)<100 else f'{v:.0e}'
            ax.text(j,i,text,ha='center',va='center',fontsize=4.5 if small else 6,
                    color='white' if abs(v)>.65 else '#25374a')
        return image
    def header(fig,title,scope):
        fig.suptitle(title,x=.03,y=.985,ha='left',fontsize=18,fontweight='bold')
        fig.text(.03,.955,VERSION+' | '+scope+' | 对象恢复S，不是动作／身份分类分数',fontsize=10,color='#64748b')
    def note(fig):
        fig.text(.03,.015,'相同对象顺序、划分、目标掩码与训练均值基线。两头共用[-1,1]色标；低于−1时颜色饱和，格内原始S不截断。'
                 '灰格为未评价／不可估计；对角自关系不填造为1。',fontsize=9,color='#64748b')
    def save(fig,stage,name,title,scope):
        folder=BASE/('01_阶段一' if stage==1 else '02_阶段二')
        path=folder/('补充' if scope=='identity_action' else '主图')/(name+'.png')
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,dpi=175,bbox_inches='tight',pad_inches=.2,
                    metadata={'Description':VERSION+'; matched Linear/MLP recovery matrices; '+scope})
        plt.close(fig)
        entries.append({'stage':stage,'title':title,'scope':scope,'head':'linear+mlp',
            'representation_version':VERSION,'png':str(path.relative_to(BASE)),
            'source_table':str(SOURCES['mlp'].relative_to(ROOT)),
            'source_tables':[str(p.relative_to(ROOT)) for p in SOURCES.values()]})
    for ds,short in datasets.items():
        for protocol,scope in protocols.items():
            fig,axes=plt.subplots(1,2,figsize=(29,22))
            fig.subplots_adjust(left=.13,right=.94,top=.91,bottom=.14,wspace=.31)
            header(fig,f'{short} · 阶段一双向恢复矩阵',scope+'；全部外层折')
            for ax,head in zip(axes,['linear','mlp']):
                t=tables[head];values=directed(t[(t.dataset==ds)&(t.protocol==protocol)&(t.stage==1)])
                array=np.array([[values.get((a,b),np.nan) for b in ORDER] for a in ORDER])
                image=panel(ax,array,[f'{i+1:02d} {NAMES[a]}' for i,a in enumerate(ORDER)],
                            [f'{i+1:02d}' for i in range(len(ORDER))],head.upper(),small=True)
                ax.set_xlabel('目标B（编号与行一致）');ax.set_ylabel('来源A')
            cax=fig.add_axes([.96,.23,.008,.50]);fig.colorbar(image,cax=cax,label='测试S',extend='min')
            note(fig);save(fig,1,f'{short}_{protocol}_对象双向恢复_Linear_MLP',f'{short} · 对象双向恢复矩阵',protocol)
            cols=list(itertools.permutations(roles,2))
            fig,axes=plt.subplots(1,2,figsize=(29,10))
            fig.subplots_adjust(left=.08,right=.94,top=.84,bottom=.25,wspace=.18)
            header(fig,f'{short} · 阶段二配对双向恢复矩阵',scope+'；全部12组及因子子项')
            for ax,head in zip(axes,['linear','mlp']):
                t=tables[head];g=t[(t.dataset==ds)&(t.protocol==protocol)&(t.stage==2)]
                array=np.full((len(PAIR_IDS),len(cols)),np.nan)
                for i,pair in enumerate(PAIR_IDS):
                    values=directed(g[g.pairing==pair])
                    for j,key in enumerate(cols):array[i,j]=values.get(key,np.nan)
                image=panel(ax,array,PAIR_IDS,[role_names[a]+'→'+role_names[b] for a,b in cols],head.upper())
            cax=fig.add_axes([.96,.30,.008,.40]);fig.colorbar(image,cax=cax,label='测试S',extend='min')
            note(fig);save(fig,2,f'{short}_{protocol}_配对双向恢复_Linear_MLP',f'{short} · 配对双向恢复矩阵',protocol)
    from domainbed.tactile_stage1_axis_objects import STAGE1_OBJECT_REGISTRY as REG
    parents=[(v['parent_object_id'],k) for k,v in REG.items() if v.get('parent_object_id') and k in ORDER and k!='bilateral.load_pair']
    for ds,short in datasets.items():
        valid=tables['mlp'][(tables['mlp'].dataset==ds)&(tables['mlp'].stage==1)&(tables['mlp'].n_estimable_folds>0)]
        actions=sorted(p for p in valid.protocol.unique() if p.startswith('identity_action__'))
        if not actions:continue
        fig,axes=plt.subplots(2,2,figsize=(24,29))
        fig.subplots_adjust(left=.22,right=.94,top=.93,bottom=.12,wspace=.2,hspace=.3)
        header(fig,f'{short} · 同动作母量／子量双向恢复','各动作分别汇总；上排母→子，下排子→母')
        for col,head in enumerate(['linear','mlp']):
            t=tables[head]
            for row,reverse in enumerate([False,True]):
                array=np.full((len(parents),len(actions)),np.nan)
                for j,protocol in enumerate(actions):
                    values=directed(t[(t.dataset==ds)&(t.stage==1)&(t.protocol==protocol)])
                    for i,(a,b) in enumerate(parents):array[i,j]=values.get((b,a) if reverse else (a,b),np.nan)
                names=[NAMES[a]+' ↔ '+NAMES[b] for a,b in parents]
                image=panel(axes[row,col],array,names if col==0 else ['']*len(names),
                            [p.split('__',1)[1] for p in actions],head.upper()+' · '+('子→母' if reverse else '母→子'))
        cax=fig.add_axes([.96,.20,.008,.65]);fig.colorbar(image,cax=cax,label='测试S',extend='min')
        note(fig);save(fig,1,f'{short}_同动作母量子量恢复_Linear_MLP',f'{short} · 同动作母子恢复矩阵','identity_action')
    target=BASE/'per_timestep_128_v1/全量双向恢复_MLP'
    (target/'矩阵图索引.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2))
    manifest=BASE/'manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text());names={e['png'] for e in entries}
        m['figure_index']=[e for e in m.get('figure_index',[]) if e.get('png') not in names]+entries
        m['mlp_recovery_manifest']=str((target/'manifest.json').relative_to(ROOT))
        manifest.write_text(json.dumps(m,ensure_ascii=False,indent=2))
    for stage in [1,2]:
        folder=BASE/('01_阶段一' if stage==1 else '02_阶段二');readme=folder/'README.md'
        marker='\n## Linear／MLP恢复矩阵\n'
        body=readme.read_text().split(marker)[0] if readme.exists() else ''
        body+=marker+'\n每格为对象恢复S。Linear、MLP共用对象顺序、划分、掩码及色标。\n\n'
        for e in entries:
            if e['stage']==stage:
                body+=f"- [{e['title']}]({(BASE/e['png']).relative_to(folder)}) · {e['scope']}\n"
        readme.write_text(body)
        index=folder/'图表索引.csv';old=pd.read_csv(index) if index.exists() else pd.DataFrame()
        current=pd.DataFrame([{**e,'png':str((BASE/e['png']).relative_to(folder))} for e in entries if e['stage']==stage])
        if len(old) and 'png' in old:old=old[~old.png.isin(current.png)]
        pd.concat([old,current],ignore_index=True).to_csv(index,index=False)
    print(json.dumps({'matrix_figures':len(entries),'MLP_source':str(target)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
