"""Fixed historical calibration CPU regression for complete baseline-A intervals.

This acceptance does not rerun masks/removal and is not a GPU acceptance.
Only new files below pressure_unit/fixed_A_cpu are allowed.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from Data_Process.common.sources import resolve_session_source
from Data_Process.common.storage import ensure_new_output, file_sha256, payload_sha256
from Data_Process.common.timeline import build_sampling_plan
from Data_Process.pressure.processing import discover_session_inputs, process_session
from Data_Process.pressure.align import align_session

ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'3_Result/processed/dataset_builds/rgb_20261026_005414/run'
BASE=ROOT/'3_Result/processed/dataset_builds/20261027_multimodal_v1_artifacts/pressure_unit/fixed_A_cpu'
SESSIONS=('S5051','S8052','S5052')
EXPECTED={'S5051':(311,25,335),'S8052':(352,12,363),'S5052':(376,26,401)}


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def compare_csv(old,new):
    expected,actual=read_csv(old),read_csv(new)
    differences=[]
    for i,(a,b) in enumerate(zip(expected,actual)):
        if a!=b:
            fields=[k for k in a if a[k]!=b.get(k)]
            differences.append({'row0':i,'fields':fields,'old':a,'new':b})
            if len(differences)>=3:break
    same_rows=len(expected)==len(actual) and not differences
    return {'old_path':str(old),'new_path':str(new),'old_sha256':file_sha256(old),'new_sha256':file_sha256(new),
            'rows_old':len(expected),'rows_new':len(actual),'rows_exact':same_rows,
            'bytes_exact':file_sha256(old)==file_sha256(new),'first_differences':differences}


def compare_npz(old,new):
    with np.load(old,allow_pickle=False) as expected,np.load(new,allow_pickle=False) as actual:
        fields=[]
        for name in sorted(set(expected.files)|set(actual.files)):
            if name not in expected or name not in actual:
                fields.append(dict(field=name,exact=False,reason='missing field'));continue
            a,b=expected[name],actual[name]
            equal=a.shape==b.shape and a.dtype==b.dtype and (np.array_equal(a,b,equal_nan=True) if np.issubdtype(a.dtype,np.inexact) else np.array_equal(a,b))
            fields.append(dict(field=name,exact=bool(equal),shape=list(b.shape),dtype=str(b.dtype)))
    return dict(old_path=str(old),new_path=str(new),exact=all(f['exact'] for f in fields),fields=fields)


def nearest_linear(times,targets):
    """Independent scan for the frozen insertion-bracket nearest-row rule.

    A global argmin is incorrect for duplicate source timestamps: the last
    duplicate is the left bracket just after that clock time.
    """
    times=np.asarray(times)
    if len(times)==1:return np.zeros(len(targets),dtype=np.int64)
    result=[]
    for target in targets:
        greater_equal=np.flatnonzero(times>=target)
        insertion=int(greater_equal[0]) if len(greater_equal) else len(times)
        right=min(max(insertion,1),len(times)-1)
        left=right-1
        result.append(left if abs(times[left]-target)<=abs(times[right]-target) else right)
    return np.asarray(result,dtype=np.int64)


def expected_quality(native,side,targets,epoch):
    raw=native[side+'_raw_t_us'];fake_rows=native[side+'_fake'];valid_rows=native[side+'_valid']
    finite=np.flatnonzero(np.isfinite(raw));times=epoch+raw[finite]/1e6
    qi=finite[nearest_linear(times,targets)]
    fake=fake_rows[qi].astype(np.uint8).copy()
    for i in range(len(finite)-1):
        if finite[i+1]-finite[i]>1 and fake_rows[finite[i]+1:finite[i+1]].any():
            fake[(targets>times[i])&(targets<times[i+1])]=1
    if finite[0]>0 and fake_rows[:finite[0]].any():fake[targets<times[0]]=1
    if finite[-1]<len(fake_rows)-1 and fake_rows[finite[-1]+1:].any():fake[targets>times[-1]]=1
    return qi,valid_rows[qi],fake


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=BASE/'verified_v2')
    args=parser.parse_args()
    if not args.output.resolve().is_relative_to(BASE):
        raise ValueError('this acceptance owns only the fixed_A_cpu artifact directory')
    out=ensure_new_output(args.output,project_root=ROOT)
    out.mkdir()
    start=time.monotonic()
    print('[fixed-A CPU] freezing referenced sources',flush=True)
    selection=json.loads((OLD/'alignment_selection.json').read_text())
    assert selection['mocap_time_shift']==.4
    quality_root=ROOT/'tactile_pipeline/data/quality_rows'
    anchors=ROOT/'Data_Process/pressure/configs/calibration_anchors.json'
    raw_manifest=ROOT/'tactile_pipeline/inputs/raw_manifest.csv'
    sources=[resolve_session_source(ROOT,s) for s in SESSIONS]
    refs={OLD/'alignment_selection.json',OLD/'RUN_MANIFEST.json',anchors,raw_manifest,
          quality_root/'provenance.json'}
    image_paths=set()
    for source in sources:
        refs.update((source.align_path,source.bvh_path,source.trc_path))
        refs.add(OLD/'alignment_calibration'/source.date/(source.date+'.json'))
        for kwargs in discover_session_inputs(source,quality_root=quality_root).values():
            refs.update(Path(p) for p in kwargs.values() if p is not None)
        old_training=OLD/'mocap_camera_alignment'/source.session_id/'from_bvh/training_data'
        refs.update(old_training/name for name in ('frames.csv','joints_3d_world.csv','projections_2d.csv'))
        image_paths.update(Path(row['image_path']) for row in read_csv(old_training/'frames.csv'))
        for side in ('left','right'):
            refs.add(ROOT/'tactile_pipeline/data/dataset'/source.date/source.group_id/source.session_id/(side+'.npz'))
    # Record all current modules, but only raw/oracle and runtime call-chain
    # changes invalidate this run; unrelated pipeline development is separate.
    refs.update((ROOT/'Data_Process').rglob('*.py'))
    refs.update((ROOT/'Data_Process/pressure/configs').glob('*.json'))
    refs.update(image_paths)
    source_hashes={str(p):file_sha256(p) for p in sorted(refs)}
    write_json(out/'sources_before.json',source_hashes)
    commands=[]
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
    run=out/'run'
    # Date-separated explicit calibration; no binding or default calibration fallback.
    for date,target in [('20260804','S5051+S5052'),('20260807','S8052')]:
        calibration=OLD/'alignment_calibration'/date/(date+'.json')
        command=[sys.executable,'-m','Data_Process.vision.mocap_camera_alignment.cli',target,'train-data',
                 '--project-root',str(ROOT),'--run-dir',str(run),'--calibration-json',str(calibration),
                 '--stride','1','--mocap-time-shift','0.40']
        commands.append(dict(argv=command,shell=shlex.join(command),cwd=str(ROOT),
                             environment={'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':'unset'}))
        print(f'[fixed-A CPU] BVH train-data {date}: {target}',flush=True)
        with (out/f'train_{date}.log').open('xb') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_json(out/'commands.json',commands)
    print('[fixed-A CPU] building shared sampling plan',flush=True)
    plan=build_sampling_plan(ROOT,sources,stride=1,bound_bvh_shift=.40)
    write_json(out/'SAMPLING_PLAN.json',plan)
    results=[]
    for source,session in zip(sources,plan['sessions']):
        sid=source.session_id
        print(f'[fixed-A CPU] native/aligned pressure and comparison: {sid}',flush=True)
        native=process_session(source,out/'pressure_native'/source.date/source.group_id/sid,
            quality_root=quality_root,anchors_path=anchors,raw_manifest_path=raw_manifest,project_root=ROOT)
        aligned=align_session(native['native_paths'],session['observations'],out/'pressure_aligned'/sid/'aligned_pressure.npz',project_root=ROOT)
        write_json(out/'pressure_manifests'/(sid+'.json'),dict(native=native,aligned=aligned))
        old_training=OLD/'mocap_camera_alignment'/sid/'from_bvh/training_data'
        new_training=run/'mocap_camera_alignment'/sid/'from_bvh/training_data'
        comparisons={name:compare_csv(old_training/name,new_training/name) for name in ('frames.csv','joints_3d_world.csv','projections_2d.csv')}
        frames=read_csv(old_training/'frames.csv')
        by_key={(int(row['camera']),int(row['visual_frame'])):row for row in frames}
        frame_count,start_frame,end_frame=EXPECTED[sid]
        observations=session['observations']
        frame_ids=sorted({int(o['visual_frame']) for o in observations})
        assert len(frame_ids)==frame_count and (frame_ids[0],frame_ids[-1])==(start_frame,end_frame)
        assert len(observations)==frame_count*4==len(frames)
        assert len(by_key)==len(frames)
        plan_differences=[]
        for o in observations:
            key=(o['camera'],o['visual_frame']);row=by_key[key]
            values=dict(image_path=o['image_path'],visual_time_s=f"{o['visual_time_s']:.8f}",mocap_frame=f"{o['bvh_frame_float0']:.8f}")
            for field,value in values.items():
                if value!=row[field]:plan_differences.append(dict(camera=key[0],visual_frame=key[1],field=field,old=row[field],new=value))
            assert o['image_sha256']==source_hashes[o['image_path']]
        native_comparisons={side:compare_npz(ROOT/'tactile_pipeline/data/dataset'/source.date/source.group_id/sid/(side+'.npz'),Path(native['native_paths'][side])) for side in ('left','right')}
        # Independent brute-force value mapping and legacy quality replay for every observation.
        side_checks={}
        with np.load(aligned['aligned_path'],allow_pickle=False) as z:
            expected_flags={}
            for side in ('left','right'):
                with np.load(native['native_paths'][side],allow_pickle=False) as n:
                    targets=np.asarray([o['target_wall_time_s'] for o in observations])
                    expected_rows=nearest_linear(n['wall_time_day_s'],targets)
                    values_exact=np.array_equal(z[side+'48'],n['processed48'][expected_rows],equal_nan=True)
                    rows_exact=np.array_equal(z[side+'_value_row0'],expected_rows)
                    qi,valid,fake=expected_quality(n,side,targets,native['sides'][side]['pressure_epoch_day_s'])
                    expected_flags[side]=(valid,fake)
                    quality_rows_exact=np.array_equal(z[side+'_quality_row0'],qi)
                    flags_exact=np.array_equal(z[side+'_valid'],valid) and np.array_equal(z[side+'_fake'],fake)
                    times=n['wall_time_day_s']
                    side_checks[side]=dict(value_rows_exact=rows_exact,values_exact=values_exact,
                        quality_rows_exact=quality_rows_exact,flags_exact=flags_exact,
                        native_duplicate_timestamp_rows=int(np.isin(times,times[np.r_[False,np.diff(times)==0]]).sum()),
                        selected_conflicting_timestamp_observations=int(((z[side+'_row_quality_flags']&4)!=0).sum()))
                    assert rows_exact and values_exact and quality_rows_exact and flags_exact
            total_fake=np.maximum(expected_flags['left'][1],expected_flags['right'][1]).astype(np.uint8)
            total_valid=np.minimum(np.minimum(expected_flags['left'][0],expected_flags['right'][0]),1-total_fake).astype(np.uint8)
            assert np.array_equal(z['fake'],total_fake) and np.array_equal(z['valid'],total_valid)
            camera_keys=list(zip(z['camera'].tolist(),z['visual_frame'].tolist()))
            assert camera_keys==sorted(by_key)
        result=dict(session_id=sid,date=source.date,group=source.group_id,logical_frames=frame_count,
            visual_start=start_frame,visual_end=end_frame,observations=len(observations),stride=1,bvh_shift=.4,
            csv_comparisons=comparisons,sampling_plan_matches_old_csv_at_declared_8_decimal_precision=not plan_differences,
            plan_differences=plan_differences[:10],native_reference_comparisons=native_comparisons,
            aligned_value_independent_checks=side_checks,aligned=aligned,
            camera_origins=session['camera_origins'])
        result['status']='PASS' if all(c['rows_exact'] and c['bytes_exact'] for c in comparisons.values()) and not plan_differences and all(c['exact'] for c in native_comparisons.values()) else 'FAIL'
        results.append(result)
    print('[fixed-A CPU] verifying all referenced source hashes unchanged',flush=True)
    after={str(p):file_sha256(p) for p in sorted(refs)}
    changed=[p for p in source_hashes if source_hashes[p]!=after[p]]
    # This code tree has parallel writers; report their unrelated changes
    # independently, while enforcing raw/oracle and used runtime module hashes.
    unrelated_changes=[p for p in changed if '/Data_Process/' in p and
        '/common/' not in p and '/pressure/' not in p and '/vision/mocap_camera_alignment/' not in p
        and not p.endswith('/vision/alignment_review.py')]
    changed=[p for p in changed if p not in unrelated_changes]
    write_json(out/'sources_after.json',after)
    report=dict(status='PASS' if not changed and all(r['status']=='PASS' for r in results) else 'FAIL',
        acceptance_kind='fixed_old_calibration_CPU_BVH23_and_pressure_only',classification='alignment + derived_data + code',
        reference_run=str(OLD),output=str(out),created_at=datetime.datetime.now().isoformat(),
        requested_sessions=list(SESSIONS),completed_sessions=len(results),logical_frames=sum(r['logical_frames'] for r in results),
        observations=sum(r['observations'] for r in results),sessions=results,
        shared_plan_sha256=payload_sha256(plan),frozen_calibration_hashes=selection['calibration_hashes'],
        source_files_verified_unchanged=len(source_hashes)-len(unrelated_changes),raw_selected_image_files_verified=len(image_paths),changed_sources=changed,unrelated_parallel_code_changes=unrelated_changes,
        commands_path=str(out/'commands.json'),
        environment=dict(python=sys.version,numpy=np.__version__,executable=sys.executable,conda_env=os.environ.get('CONDA_DEFAULT_ENV')),
        seconds=time.monotonic()-start,
        initial_oracle_failure=dict(path=str(BASE),reason='Initial independent global argmin chose first duplicate instead of frozen insertion-bracket semantics; corrected to independent linear bracket scan. Initial outputs retained.'),
        limitations=['Existing accepted historical calibration was explicitly supplied; raw calibration was not refitted.',
                     'CPU BVH23 and pressure were regenerated for complete baseline-A intervals.',
                     'Masks, tracking and marker-removal were not rerun; this does not satisfy fixed-context GPU acceptance A.',
                     'Plan full-precision times are compared against historical CSVs at their declared eight-decimal export precision.',
                     'Only referenced source/oracle files and selected raw images are claimed hash-unchanged, not unrelated files.'])
    write_json(out/'report.json',report)
    print(json.dumps({k:report[k] for k in ('status','logical_frames','observations','source_files_verified_unchanged','seconds')},indent=2),flush=True)
    if report['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
