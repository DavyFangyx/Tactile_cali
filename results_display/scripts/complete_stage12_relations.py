#!/usr/bin/env python3
"""Complete frozen-embedding PCA/k=5 analysis and classify existing relations.

No encoder/probe training, raw-data changes, new subjects, or new treatments.
Stage 1 F/C values are reused. Stage 2 within-pair F/C is completed using the
same frozen embeddings and train-only quantization as the existing analysis.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'DomainBed'))
from domainbed import tactile_stage1_stage2_analysis as A

BASE=ROOT/'results_display/阶段一二_结果整理'
SOURCE=BASE/'数据表/原表'
OUT=BASE/'数据表/关系计算'
RUN=ROOT/'experiments/full_sequence_har'
DATASETS={'TactileSelfAction':9,'TactileUnderPressureAction':10,'TactileMovePortAction':24}
DS_NAMES={'TactileSelfAction':'自采','TactileUnderPressureAction':'UnderPressure','TactileMovePortAction':'MovePort'}
PROTOS={'task_loso':('', '任务口径'),'identity_multiaction_pooled':('身份口径/身份_多动作汇总','身份_多动作汇总')}
CLASSES=['无关（弱关联）','一致（近似）','派生（单向包含候选）','部分关联']
ROLES=['X','theta','R','joint','theta_mean','theta_std']
INPUTS={}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(path):
    path=Path(path);INPUTS[str(path.relative_to(ROOT))]=sha(path)
    return pd.read_csv(path,low_memory=False)

def classify(f,g):
    if f is None or g is None or not np.isfinite(float(f)+float(g)):return '不可估计'
    if min(f,g)>=.9:return CLASSES[1]
    if max(f,g)<=.1:return CLASSES[0]
    if max(f,g)>=.9:return CLASSES[2]
    return CLASSES[3]

def cka_comparison(relation,cka,same_support=True):
    if relation=='不可估计' or not np.isfinite(cka):return '证据不足','F或CKA不可估计'
    if not same_support:return '支撑不同','F与CKA的共同实例计数不同，暂不作直接印证'
    if relation==CLASSES[2]:return '方向不可由CKA验证','CKA是对称量，不能确认单向派生'
    # Auxiliary display bands only: they never determine the F category.
    band=CLASSES[1] if cka>=.9 else CLASSES[0] if cka<=.1 else CLASSES[3]
    if band==relation:return '相互印证（描述层）','分区F与几何CKA落在同一强/中/弱展示区间'
    return '不一致（层次或程度不同）','F描述离散分区，CKA描述整体几何；不同区间不等于数学矛盾'

def jsonable(x):
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items() if k!='_model'}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    return x

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(jsonable(obj),ensure_ascii=False,separators=(',',':')),encoding='utf-8')

def frame_write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig',compression='infer')

def simple_f(a,b):
    valid=(a>=0)&(b>=0);a=a[valid];b=b[valid]
    if len(a)==0 or len(np.unique(a))<2 or len(np.unique(b))<2:return np.nan,np.nan
    _,a=np.unique(a,return_inverse=True);_,b=np.unique(b,return_inverse=True)
    t=np.bincount(a*(b.max()+1)+b,minlength=(a.max()+1)*(b.max()+1)).reshape(a.max()+1,b.max()+1).astype(float)
    t/=t.sum();pa=t.sum(1);pb=t.sum(0);mask=t>0
    mi=np.sum(t[mask]*np.log2((t/(pa[:,None]*pb[None,:]))[mask]))
    return mi/(-np.sum(pb*np.log2(pb))),mi/(-np.sum(pa*np.log2(pa)))

def fit_node(path,global_ids,where,cache):
    digest=sha(path)
    with np.load(path,allow_pickle=True) as z:
        emb={s:{'ids':[str(i) for i in z[s+'_instance_ids']],
                'emb':np.asarray(z[s+'_embeddings'],dtype=np.float64)} for s in ('train','val','test')}
    ids=[];mat=[];split=[]
    for i,s in enumerate(('train','val','test')):
        ids+=emb[s]['ids'];mat.append(emb[s]['emb']);split += [i]*len(emb[s]['ids'])
    if len(ids)!=len(set(ids)):raise ValueError(f'duplicate/split leakage: {path}')
    X=np.concatenate(mat)
    if not np.isfinite(X).all():raise ValueError(f'nonfinite embedding: {path}')
    key=hashlib.sha256(X.tobytes()+json.dumps([ids,split]).encode()).hexdigest()
    if key not in cache:
        labels,meta,pca,km=A.discretize_for_ids(emb,ids,k=5,seed=0)
        coords=A.IS.transform_pca(pca,X) if pca.get('status')=='ok' else np.empty((len(ids),0))
        cache[key]=(labels,meta,pca,km,coords)
    labels,meta,pca,km,coords=cache[key]
    where.parent.mkdir(parents=True,exist_ok=True)
    ev=pca.get('explained_variance_ratio',[])
    np.savez_compressed(where,instance_ids=np.asarray(ids),split=np.asarray(split),
                        coordinates=coords,cluster_k5=labels,
                        pca_mean=pca.get('mean'),pca_components=pca.get('components'),
                        explained_variance_ratio=np.asarray(ev),
                        cluster_centers_pca95=np.asarray(km.get('cluster_centers_pca95',[]) if km else []))
    node={'ids':ids,'X':X,'q':labels,'split':split,'coords':coords,
          'pca':pca,'meta':meta,'model':str(where.relative_to(OUT))}
    if not set(ids).issubset(global_ids):raise ValueError('embedding instance absent from source metadata')
    plot={'variance':[float(v) for v in ev[:2]],'d95':meta.get('d95'),
          'status':meta.get('kmeans_status') or meta.get('pca_status'),
          'reason':meta.get('kmeans_reason') or meta.get('pca_reason'),
          'model':node['model']}
    if len(coords)!=len(ids):raise ValueError('coordinate length mismatch')
    return node,plot,digest

def align(a,b,common=None):
    common=sorted(set(a['ids'])&set(b['ids'])) if common is None else common
    ia={x:i for i,x in enumerate(a['ids'])};ib={x:i for i,x in enumerate(b['ids'])}
    ai=[ia[x] for x in common];bi=[ib[x] for x in common]
    if any(a['split'][i]!=b['split'][j] for i,j in zip(ai,bi)):raise ValueError('cross-node split mismatch')
    return common,a['q'][ai],b['q'][bi],a['X'][ai],b['X'][bi]

def worker(dataset):
    import sklearn
    oldframes=[]
    for proto,(_,suffix) in PROTOS.items():
        p=SOURCE/'全折明细'/f'表_节点关系FC_逐折_{suffix}.csv'
        d=pd.read_csv(p,low_memory=False)
        oldframes.append(d[(d.dataset==dataset)&~d.source_node.str.startswith('target:')&~d.target_node.str.startswith('target:')])
    old=pd.concat(oldframes,ignore_index=True)
    object_table=pd.read_csv(BASE/'数据表/对象目录.csv')
    objects=list(object_table.object_id)
    meta_path=RUN/'stage1_axis_formal/adapted_cache'/dataset/'cache_meta.json'
    records=json.loads(meta_path.read_text())['record_metas'];ids=[x['instance_id'] for x in records]
    global_ids={iid:i for i,iid in enumerate(ids)}
    statuses=[];newpairs=[];sources={str(meta_path.relative_to(ROOT)):sha(meta_path)}
    checks=[];n_cached=0
    for fold in range(DATASETS[dataset]):
        for proto in PROTOS:
            model_root=OUT/'PCA模型'/dataset/proto/f'fold{fold}'
            cache={};nodes={}
            for oid in objects:
                nodeid='s1:'+oid
                path=RUN/'stage1_axis_formal'/dataset/f'fold_{fold}'/'checkpoints'/proto/oid/'embeddings.npz'
                if not path.exists():
                    statuses.append({'stage':'stage1','dataset':dataset,'protocol':proto,'fold':fold,'node':nodeid,'status':'missing_embeddings','model':''})
                    continue
                before=len(cache)
                node,plot,hashval=fit_node(path,global_ids,model_root/'s1'/f'{oid}.npz',cache)
                n_cached+=int(before==len(cache));nodes[oid]=node
                sources[str(path.relative_to(ROOT))]=hashval
                statuses.append({'stage':'stage1','dataset':dataset,'protocol':proto,'fold':fold,'node':nodeid,**node['meta'],'status':plot['status'],'n_train':node['split'].count(0),'n_val':node['split'].count(1),'n_test':node['split'].count(2),'model':node['model']})
            subset=old[(old.fold==fold)&(old.protocol==proto)]
            lookup={(r.source_node,r.target_node):r for r in subset.itertuples()}
            maxdiff=0.;ncheck=0
            for a,b in itertools.combinations(objects,2):
                if (a,b) not in lookup:continue
                row=lookup[a,b];rev=lookup[b,a]
                if a in nodes and b in nodes:
                    common,qa,qb,_,_=align(nodes[a],nodes[b]);fa,fb=simple_f(qa,qb)
                    for new,prev in [(fa,row.F),(fb,rev.F)]:
                        if np.isfinite(new) and np.isfinite(prev):maxdiff=max(maxdiff,abs(new-prev));ncheck+=1
                        elif np.isfinite(new)!=np.isfinite(prev):raise ValueError(f'old/new estimability differs: {dataset}/{fold}/{proto}/{a}/{b}')
            checks.append({'dataset':dataset,'protocol':proto,'fold':fold,'n_F_checks':ncheck,'max_abs_F_difference':maxdiff})
            if maxdiff>1e-9:raise ValueError(f'PCA/k5 does not reproduce existing F: {checks[-1]}')
            pairroot=RUN/'stage2_decoupling_formal'/dataset/f'fold_{fold}'/'checkpoints'/proto
            if pairroot.exists():
                for pairing in sorted(p for p in pairroot.iterdir() if p.is_dir()):
                    ns={}
                    for role in ROLES:
                        path=pairing/role/'embeddings.npz'
                        if not path.exists():continue
                        nodeid=f's2:{pairing.name}:{role}'
                        before=len(cache)
                        node,plot,hashval=fit_node(path,global_ids,model_root/'s2'/pairing.name/f'{role}.npz',cache)
                        ns[role]=node
                        n_cached+=int(before==len(cache));sources[str(path.relative_to(ROOT))]=hashval
                        statuses.append({'stage':'stage2','dataset':dataset,'protocol':proto,'fold':fold,'node':nodeid,**node['meta'],'status':plot['status'],'n_train':node['split'].count(0),'n_val':node['split'].count(1),'n_test':node['split'].count(2),'model':node['model']})
                    if not ns:continue
                    common=sorted(set.intersection(*(set(n['ids']) for n in ns.values())))
                    for a,b in itertools.combinations(ns,2):
                        _,qa,qb,xa,xb=align(ns[a],ns[b],common)
                        forward=A.relation_score_row(qa,qb)
                        reverse=A.relation_score_row(qb,qa)
                        ck=A.linear_cka(xa,xb)
                        rec={'stage':'stage2','dataset':dataset,'protocol':proto,'fold':fold,'pairing_id':pairing.name,'object_a':f's2:{pairing.name}:{a}','object_b':f's2:{pairing.name}:{b}','branch_a':a,'branch_b':b,'F_AB':forward['F'],'F_BA':reverse['F'],'C_AB':forward['C'],'C_BA':reverse['C'],'CKA':ck,'n_pair':forward['n_pair'],'n_common':len(common),'support_ids_sha256':A.sha256_ids(common),'status':forward['status'],'reason':forward['reason']}
                        rec['relation']=classify(rec['F_AB'],rec['F_BA']);newpairs.append(rec)
        print(f'{dataset}: fold {fold+1}/{DATASETS[dataset]} PCA + stage2 F completed',flush=True)
    shard=OUT/'计算记录'/dataset
    frame_write(shard/'PCA状态.csv',statuses);frame_write(shard/'阶段二F逐折.csv',newpairs);frame_write(shard/'复现已有F校验.csv',checks)
    write_json(shard/'来源.json',{'sources':sources,'fit_cache_hits':n_cached,'sklearn_version':sklearn.__version__})
    return dataset

def aggregate():
    names=read(BASE/'数据表/对象目录.csv');name_map=dict(zip(names.object_id,names['中文名称']))
    objects=list(names.object_id);order={o:i for i,o in enumerate(objects)}
    pairspec=read(BASE/'数据表/配对目录.csv').set_index('配对')
    stage1=[]
    ck=read(SOURCE/'全折明细/表_阶段1对象CKA_逐折.csv')
    ck_lookup={(r.dataset,r.protocol,int(r.fold),frozenset([r.node_a,r.node_b])):r for r in ck.itertuples()}
    for proto,(_,suffix) in PROTOS.items():
        d=read(SOURCE/'全折明细'/f'表_节点关系FC_逐折_{suffix}.csv')
        d=d[d.source_node.isin(objects)&d.target_node.isin(objects)]
        lookup={(r.dataset,int(r.fold),r.source_node,r.target_node):r for r in d.itertuples()}
        for r in d.itertuples():
            if order[r.source_node]>=order[r.target_node]:continue
            b=lookup[r.dataset,int(r.fold),r.target_node,r.source_node]
            if r.n_pair!=b.n_pair:raise ValueError('directions have different support')
            c=ck_lookup.get((r.dataset,proto,int(r.fold),frozenset([r.source_node,r.target_node])))
            rec={'stage':'stage1','dataset':r.dataset,'protocol':proto,'fold':int(r.fold),'pairing_id':'','object_a':'s1:'+r.source_node,'object_b':'s1:'+r.target_node,'branch_a':'','branch_b':'','F_AB':r.F,'F_BA':b.F,'C_AB':r.C,'C_BA':b.C,'CKA':c.linear_cka if c else np.nan,'n_pair':r.n_pair,'n_common':c.n_common if c else np.nan,'status':r.status,'reason':r.reason}
            rec['relation']=classify(rec['F_AB'],rec['F_BA']);stage1.append(rec)
    new=pd.concat([read(OUT/'计算记录'/ds/'阶段二F逐折.csv') for ds in DATASETS],ignore_index=True)
    folds=pd.concat([pd.DataFrame(stage1),new],ignore_index=True)
    frame_write(OUT/'表_对象对逐折.csv.gz',folds)
    pca=pd.concat([read(OUT/'计算记录'/ds/'PCA状态.csv') for ds in DATASETS],ignore_index=True)
    frame_write(OUT/'表_PCA与聚类状态.csv',pca)
    rec=read(SOURCE/'全折明细/表_编码恢复_逐折.csv')
    rec['record_id']=['enc:'+str(i) for i in range(len(rec))]
    frame_write(OUT/'表_已有编码恢复逐折.csv',rec)
    native=read(SOURCE/'表_原生恢复.csv');adapt=read(SOURCE/'表_适配后恢复.csv')
    frame_write(OUT/'表_原生恢复.csv',native);frame_write(OUT/'表_适配后恢复.csv',adapt)
    oldck=read(SOURCE/'全折明细/表_阶段2分支CKA_逐折.csv')
    oldmap={(r.dataset,r.protocol,int(r.fold),r.pairing_id,frozenset([r.branch_a,r.branch_b])):r for r in oldck.itertuples()}
    cka_error=0.;support_mismatch=0
    for r in new.itertuples():
        old=oldmap.get((r.dataset,r.protocol,int(r.fold),r.pairing_id,frozenset([r.branch_a,r.branch_b])))
        if old:
            if np.isfinite(r.CKA) and np.isfinite(old.linear_cka):cka_error=max(cka_error,abs(r.CKA-old.linear_cka))
            support_mismatch+=int(old.n_common!=r.n_common)
    if cka_error>1e-9 or support_mismatch:raise ValueError('existing stage2 CKA/support not reproduced')
    parents=read(SOURCE/'表_阶段1对象探针_任务口径.csv').drop_duplicates('object_id').set_index('object_id').parent_object_id.to_dict()
    summaries=[]
    for key,g in folds.groupby(['stage','dataset','protocol','pairing_id','object_a','object_b'],dropna=False,sort=False):
        stage,ds,proto,pid,a,b=key;pid='' if pd.isna(pid) else pid
        valid=g[g.relation!='不可估计'];n=len(valid)
        f=float(valid.F_AB.mean()) if n else np.nan;h=float(valid.F_BA.mean()) if n else np.nan
        relation=classify(f,h);c=float(g.CKA.mean())
        matching_support=bool((g.n_pair==g.n_common).all())
        agreement,note=cka_comparison(relation,c,matching_support)
        counts=Counter(g.relation);matches=int((valid.relation==relation).sum())
        if stage=='stage1':
            oa=a[3:];ob=b[3:];na=name_map.get(oa,oa);nb=name_map.get(ob,ob)
            path=(f'{oa} → {ob}' if parents.get(ob)==oa else f'{ob} → {oa}' if parents.get(oa)==ob else '')
            recovery_ids=[]
            for pair,row in pairspec.iterrows():
                factors=str(row['因子']).split('; ')
                if len(factors)==1 and {str(row['母量']),factors[0]}=={oa,ob}:recovery_ids.append(pair)
            rk=rec[(rec.dataset==ds)&(rec.protocol==proto)&rec.pairing_id.isin(recovery_ids)&
                   (((rec.input_branch=='X')&(rec.target_branch=='theta'))|
                    ((rec.input_branch=='theta')&(rec.target_branch=='X')))]
            # These are stage-2 encoders/support, not the stage-1 nodes above.
            recovery_note='已有阶段二同语义配对的恢复；另套编码/共同支持，仅并列对照' if len(rk) else '未提供该对象对的编码恢复'
        else:
            rolea=a.rsplit(':',1)[1];roleb=b.rsplit(':',1)[1]
            role_names={'X':'母量 X','theta':'因子 θ','R':'剩余 R','joint':'联合 (θ,R)','theta_mean':'均值因子','theta_std':'波动因子'}
            na=str(pid)+' '+role_names[rolea];nb=str(pid)+' '+role_names[roleb];path=''
            rk=rec[(rec.dataset==ds)&(rec.protocol==proto)&(rec.pairing_id==pid)&(((rec.input_branch==rolea)&(rec.target_branch==roleb))|((rec.input_branch==roleb)&(rec.target_branch==rolea)))]
            recovery_note='已有同配对定向线性恢复，按独立test评价；与F全协议描述分开阅读' if len(rk) else '该分支对未提供定向线性恢复'
        recoveries=[]
        for (pair,inp,tgt),rr in rk.groupby(['pairing_id','input_branch','target_branch'],sort=False):
            vv=pd.to_numeric(rr.r2_test,errors='coerce')
            recoveries.append({'pairing':pair,'input':inp,'target':tgt,
                               'r2_mean':vv.mean(),'n_evaluable_folds':int(vv.notna().sum()),
                               'n_positive_folds':int((vv>0).sum()),
                               'relative_l2_mean':pd.to_numeric(rr.rel_l2_test,errors='coerce').mean()})
        nn=native[(native.dataset==ds)&(native.pairing_id==pid)] if stage=='stage2' else native[(native.dataset==ds)&native.pairing_id.isin(recovery_ids)]
        native_records=nn[['pairing_id','n_instances','n_passed','n_failed','max_rel_error']].to_dict('records')
        summaries.append({'stage':stage,'dataset':ds,'protocol':proto,'pairing_id':pid,'object_a':a,'object_b':b,'name_a':na,'name_b':nb,'F_AB':f,'F_BA':h,'C_AB':valid.C_AB.mean(),'C_BA':valid.C_BA.mean(),'CKA':c,'relation':relation,'direction':(a+' → '+b if f>=.9 else b+' → '+a) if relation==CLASSES[2] else '',
                          'n_valid_folds':n,'n_total_folds':len(g),'fold_class_counts':json.dumps(counts,ensure_ascii=False),'n_folds_matching_summary':matches,'fold_agreement_fraction':matches/n if n else np.nan,'n_pair_min':g.n_pair.min(),'n_pair_max':g.n_pair.max(),
                          'n_expected_folds':DATASETS[ds],
                          'agreement_status':agreement,'agreement_scope':'F—CKA描述层对照','agreement_note':note,'pca_evidence':'PCA仅作真实动作/身份着色辅助；F计算的k=5离散化不作为聚类展示','native_declared_parent_path':path,'recovery_pairings':';'.join(sorted(rk.pairing_id.unique())),'recovery_record_count':len(rk),'recovery_note':recovery_note,
                          'encoded_recovery_directions_json':json.dumps(jsonable(recoveries),ensure_ascii=False),
                          'native_joint_recovery_json':json.dumps(jsonable(native_records),ensure_ascii=False),
                          'native_joint_recovery_target':'(θ,R)→X；不代表任意两个分支互逆' if native_records else ''})
    summary=pd.DataFrame(summaries)
    frame_write(OUT/'表_四类关系与证据对照.csv',summary)
    counts=summary.groupby(['stage','dataset','protocol','relation'],dropna=False).size().reset_index(name='n_object_pairs')
    frame_write(OUT/'表_四类关系数量.csv',counts)
    pca_checks=pd.concat([read(OUT/'计算记录'/ds/'复现已有F校验.csv') for ds in DATASETS])
    frame_write(OUT/'表_补算一致性校验.csv',pca_checks)
    # Copy full precision computed summary separately from rounded UI fields.
    return summary,counts,pca,{'stage2_cka_max_abs_difference':cka_error,'stage2_common_support_mismatches':support_mismatch,'stage1_F_max_abs_difference':float(pca_checks.max_abs_F_difference.max()),'stage1_F_values_checked':int(pca_checks.n_F_checks.sum())}

def plot_relation_spaces():
    """Static two-direction F model; reads summaries only."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle, Patch
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    family=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'figure.facecolor':'#fcfcfb','axes.facecolor':'#fcfcfb','text.color':'#25374a','axes.labelcolor':'#526171','xtick.color':'#526171','ytick.color':'#526171'})
    d=pd.read_csv(OUT/'表_四类关系与证据对照.csv')
    colors={'无关（弱关联）':'#929997','一致（近似）':'#326c91','派生（单向包含候选）':'#af7543','部分关联':'#607f85'}
    for stage in ['stage1','stage2']:
        fig,axes=plt.subplots(2,3,figsize=(15,10.6))
        fig.subplots_adjust(left=.07,right=.98,bottom=.20,top=.85,wspace=.25,hspace=.38)
        fig.text(.06,.97,('阶段一' if stage=='stage1' else '阶段二')+' · 派生量的双向 F 关系空间',fontsize=20,weight='bold',va='top')
        fig.text(.06,.925,'每点一对对象；横轴 F(A→B)，纵轴 F(B→A)。分类阈值固定 0.1 / 0.9；A、B沿原表固定顺序。',fontsize=10,color='#627384')
        for i,proto in enumerate(PROTOS):
            for j,ds in enumerate(DATASETS):
                ax=axes[i,j];g=d[(d.stage==stage)&(d.dataset==ds)&(d.protocol==proto)]
                ax.add_patch(Rectangle((0,0),.1,.1,color='#e5e6e2',lw=0,zorder=0))
                ax.add_patch(Rectangle((.9,0),.1,.9,color='#f4e9dd',lw=0,zorder=0))
                ax.add_patch(Rectangle((0,.9),.9,.1,color='#f4e9dd',lw=0,zorder=0))
                ax.add_patch(Rectangle((.9,.9),.1,.1,color='#ccdfed',lw=0,zorder=0))
                for v in [.1,.9]:
                    ax.axvline(v,color='#a3afaF',lw=.8,ls=(0,(3,4)),zorder=1)
                    ax.axhline(v,color='#a3afaF',lw=.8,ls=(0,(3,4)),zorder=1)
                ax.plot([0,1],[0,1],color='#ccd3d8',lw=.7,ls=':',zorder=0)
                for cls in [CLASSES[3],CLASSES[0],CLASSES[2],CLASSES[1]]:
                    q=g[g.relation==cls]
                    ax.scatter(q.F_AB,q.F_BA,s=12 if cls==CLASSES[3] else 25,alpha=.42 if cls==CLASSES[3] else .85,c=colors[cls],marker='D' if cls==CLASSES[1] else '^' if cls==CLASSES[2] else 'o',edgecolors='none',zorder=3)
                ax.text(.05,.05,'弱\n关联',fontsize=7,ha='center',va='center',color='#687674',zorder=2)
                ax.text(.95,.95,'近似\n一致',fontsize=7,ha='center',va='center',color='#326c91',zorder=2)
                ax.text(.95,.46,'A→B 单向包含候选',fontsize=7,rotation=90,ha='center',va='center',color='#9a6a43')
                ax.text(.46,.95,'B→A 单向包含候选',fontsize=7,ha='center',va='center',color='#9a6a43')
                ax.text(.50,.49,'部分关联',fontsize=13,color='#d4dcdd',ha='center',va='center',zorder=0)
                ax.set(xlim=(0,1),ylim=(0,1),xlabel='F(A→B)',ylabel='F(B→A)')
                ax.set_aspect('equal');ax.set_xticks([0,.1,.5,.9,1]);ax.set_yticks([0,.1,.5,.9,1])
                ax.tick_params(labelsize=8,length=0)
                for spine in ax.spines.values():spine.set_color('#cbd3d8')
                ax.set_title(DS_NAMES[ds]+' · '+('动作协议' if proto=='task_loso' else '身份协议'),loc='left',fontsize=12,pad=10)
                n=int((g.relation!='不可估计').sum());missing=int((g.relation=='不可估计').sum())
                ax.text(.5,-.24,f'可估计 {n} 对 / 不可估计 {missing} 对',transform=ax.transAxes,ha='center',fontsize=9,color='#627384')
        fig.legend(handles=[Patch(facecolor=colors[c],label=c) for c in CLASSES],loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False,fontsize=10)
        fig.text(.06,.025,'阈值判定使用未四舍五入的折均值；不可估计不画成零点。单向包含是统计候选，原生派生仍看算子与恢复。',fontsize=9,color='#627384')
        folder=BASE/('01_阶段一' if stage=='stage1' else '02_阶段二')/'主图';folder.mkdir(parents=True,exist_ok=True)
        fig.savefig(folder/('图_'+('阶段一' if stage=='stage1' else '阶段二')+'_双向F关系空间.png'),dpi=170,bbox_inches='tight')
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);ap.add_argument('--aggregate-only',action='store_true');ap.add_argument('--plot-only',action='store_true');args=ap.parse_args()
    manifest=BASE/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('representation_version')=='per_timestep_128_v1':
        raise RuntimeError('此脚本读取旧8维结果；当前图请用 publish_per_timestep128_results.py 重绘，禁止旧数据覆盖新版。')
    OUT.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        plot_relation_spaces();print('PNG: 阶段一／阶段二双向F关系空间');return
    if not args.aggregate_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(worker,ds) for ds in DATASETS]):print('completed',future.result(),flush=True)
    summary,counts,pca,checks=aggregate()
    provenance=dict(INPUTS)
    for ds in DATASETS:
        p=OUT/'计算记录'/ds/'来源.json';d=json.loads(p.read_text());provenance.update(d['sources'])
    changed=[p for p,h in provenance.items() if sha(ROOT/p)!=h]
    if changed:raise RuntimeError(f'source changed: {changed[:5]}')
    write_json(OUT/'manifest.json',{'schema':'stage12_four_relation_analysis/v1','script':str(Path(__file__).relative_to(ROOT)),'script_sha256':sha(Path(__file__)),'F_thresholds':{'low':.1,'high':.9},'classification_uses':'bidirectional F, not C/CKA','auxiliary_CKA_display_bounds':[.1,.9],'cluster_k':5,'encoder_training':False,'probe_or_recovery_training':False,'new_PCA_and_clustering_on_existing_embeddings':True,'fit_scope':'node-specific train only','relation_scope':'common protocol instances; train+val+test','n_pair_summaries':len(summary),'n_PCA_nodes':len(pca),'PCA_status_counts':dict(Counter(pca.status)),'agreement_counts':dict(Counter(summary.agreement_status)),'checks':checks,'input_sha256':provenance,'sources_unchanged':not changed})
    print(json.dumps({'object_pairs':len(summary),'PCA_nodes':len(pca),'checks':checks},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
