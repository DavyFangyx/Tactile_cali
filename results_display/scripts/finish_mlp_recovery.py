#!/usr/bin/env python3
"""Monitor the authorized full MLP run, validate, then publish its matrices.

CPU-only finalization. No model/config modifications or partial publication.
"""
import json
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/full_sequence_har/full_bidirectional_recovery_mlp_per_timestep_128_v1'
PUBLIC=ROOT/'results_display/阶段一二_结果整理/per_timestep_128_v1/全量双向恢复_MLP'
PYTHON='/usr/local/anaconda3/bin/python'


def read(path):return json.loads(path.read_text())


def validate():
    import pandas as pd
    import numpy as np
    linear=PUBLIC.parent/'全量双向恢复'
    meta=read(PUBLIC/'manifest.json');old=read(linear/'manifest.json')
    assert meta['head']=='mlp' and meta['method']=='time_aligned_mlp32_150_full_v1'
    for key in ['n_stage_protocol_files','n_direction_split_rows','n_paired_fold_rows','n_summary_pairs']:
        assert meta[key]==old[key],(key,meta[key],old[key])
    x=pd.read_csv(PUBLIC/'定向恢复_全部折.csv.gz',low_memory=False).fillna({'pairing':''})
    assert set(x['head'])=={'mlp'} and set(x.representation_version)=={'per_timestep_128_v1'}
    keys=['dataset','fold','protocol','stage','pairing','source','target','split']
    assert not x.duplicated(keys).any()
    valid=x.status=='ok';assert np.isfinite(x.loc[valid,'S']).all()
    single=x[(x.target_aggregation=='single_native_object')&valid]
    assert np.allclose(single.S,1-single.mse/single.baseline_mse,rtol=1e-9,atol=1e-7)
    assert single.best_step.isin([0,25,50,75,100,125,150]).all()
    assert single.updates.eq(150).all() and single.hidden.eq(32).all()
    joint=x[(x.target_aggregation=='equal_mean_S_of_theta_R_blocks')&valid]
    assert np.allclose(joint.S,(joint.theta_block_S+joint.R_block_S)/2,rtol=1e-9,atol=1e-7)
    binding=keys+['train_ids_hash','val_ids_hash','test_ids_hash']
    a=x[binding]
    b=pd.read_csv(linear/'定向恢复_全部折.csv.gz',usecols=binding,low_memory=False).fillna({'pairing':''})
    matched=a.merge(b,on=binding,validate='one_to_one')
    assert len(matched)==len(x),'Linear/MLP support mismatch'
    meta['validation']={'valid':True,'n_raw_rows':len(x),'matching_linear_support_rows':len(matched),
                        'single_target_baseline_formula':True,'joint_block_formula':True,
                        'validation_selected_mlp':True}
    (PUBLIC/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(json.dumps({'validation_passed':meta['validation']},ensure_ascii=False),flush=True)


def main():
    last=-1
    while True:
        state=RUN/'queue_state.json'
        if not state.exists():time.sleep(15);continue
        q=read(state);count=len(q['completed'])
        if count!=last:
            print(json.dumps({'completed_folds':count,'running':len(q['running']),
                              'pending':q['pending'],'errors':q['errors'],'time_unix':time.time()}),flush=True)
            last=count
        if q['errors']:raise RuntimeError('MLP recovery workers failed; inspect queue logs')
        if count==43 and not q['running'] and q['pending']==0:break
        time.sleep(45)
    cmd=[PYTHON,str(ROOT/'results_display/scripts/full_bidirectional_recovery.py'),'--head','mlp','--summarize','--output',str(RUN)]
    subprocess.run(cmd,check=True,cwd=ROOT,timeout=3600)
    validate()
    subprocess.run([PYTHON,str(ROOT/'results_display/scripts/plot_recovery_matrices.py')],
                   check=True,cwd=ROOT,timeout=3600)
    readme=PUBLIC.parent/'README.md'
    body=readme.read_text()
    lines=body.splitlines()
    lines=[('MLP全量恢复：**已完成并校验**。[矩阵图与方法](全量双向恢复_MLP/README.md)；'
            'Linear、MLP同图、同对象顺序与色标，恢复S与标签探针U分开。')
           if line.startswith('MLP全量恢复：') else line for line in lines]
    readme.write_text('\n'.join(lines)+'\n')
    (RUN/'finalization.json').write_text(json.dumps({'status':'completed_validated_published',
        'MLP_manifest':str(PUBLIC/'manifest.json'),'matrix_index':str(PUBLIC/'矩阵图索引.json'),
        'finished_unix':time.time()},ensure_ascii=False,indent=2))
    print('MLP FULL RUN VALIDATED; LINEAR/MLP MATRIX FIGURES PUBLISHED',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        RUN.mkdir(exist_ok=True,parents=True)
        (RUN/'finalization.json').write_text(json.dumps({'status':'failed','error':repr(exc),'time_unix':time.time()},indent=2))
        raise
