"""Exact keyed geometry/source/time comparison; never inspects tracking or repair outputs."""
from pathlib import Path
import csv
import hashlib
import io
import json
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[3]
BUILDS=ROOT/'3_Result/processed/dataset_builds'
OLD=BUILDS/'rgb_20261026_005414'
NEW=BUILDS/'20261027_multimodal_fresh_A_v1_artifacts'
OUT=BUILDS/'20261027_multimodal_v1_artifacts/vision_unit/fresh_A_numerical/attempt_02'
SESSIONS={'S5051':'20260804','S5052':'20260804','S8052':'20260807'}


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):
    with (OUT/name).open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def csv_data(path):
    raw=path.read_bytes();rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    return rows,hashlib.sha256(raw).hexdigest()


def compare_csv(session,name,keys,numeric):
    relative=Path(f'run/mocap_camera_alignment/{session}/from_bvh/training_data/{name}.csv')
    old_rows,old_hash=csv_data(OLD/relative);new_rows,new_hash=csv_data(NEW/relative)
    key=lambda row:tuple(row[k] for k in keys)
    old_index={key(row):row for row in old_rows};new_index={key(row):row for row in new_rows}
    if len(old_index)!=len(old_rows) or len(new_index)!=len(new_rows):raise ValueError(f'Duplicate key: {session}/{name}')
    if not new_index.keys()<=old_index.keys():raise ValueError(f'New keys absent from old: {session}/{name}')
    if old_rows[0].keys()!=new_rows[0].keys():raise ValueError('CSV schema changed')
    counts={field:0 for field in new_rows[0]};maxima={field:0.0 for field in numeric}
    first=None;numeric_diff_rows=0;string_diff_rows=0;different=[]
    for row in new_rows:
        row_key=key(row);reference=old_index[row_key];has_numeric=False;has_string=False
        for field,value in row.items():
            old=reference[field]
            if field in numeric:
                a,b=float(old),float(value)
                if not np.isfinite([a,b]).all():raise ValueError('Nonfinite comparison')
                delta=b-a
                maxima[field]=max(maxima[field],abs(delta))
                mismatch=a!=b
                if mismatch:has_numeric=True
            else:
                delta=None;mismatch=old!=value
                if mismatch:has_string=True
            if mismatch:
                counts[field]+=1
                record={'session':session,'table':name,'key':list(row_key),'field':field,'old':old,'new':value,'numeric_delta_new_minus_old':delta}
                different.append(record)
                if first is None:first=record
        numeric_diff_rows+=int(has_numeric);string_diff_rows+=int(has_string)
    result={'session':session,'table':name,'key_columns':keys,'old_rows':len(old_rows),'new_rows':len(new_rows),
        'matched_rows':len(new_rows),'old_rows_outside_new_scope':len(old_rows)-len(new_rows),
        'old_logical_frames':len({r['visual_frame'] for r in old_rows}),'new_logical_frames':len({r['visual_frame'] for r in new_rows}),
        'numeric_fields':numeric,'numeric_cells_compared':len(new_rows)*len(numeric),
        'numeric_different_cells':sum(counts[x] for x in numeric),'numeric_different_rows':numeric_diff_rows,
        'string_different_cells':sum(v for k,v in counts.items() if k not in numeric),'string_different_rows':string_diff_rows,
        'per_field_exact_difference_counts':counts,'per_numeric_field_max_abs_difference':maxima,'first_difference':first,
        'old_file_sha256':old_hash,'new_file_sha256':new_hash,
        'numeric_exact':numeric_diff_rows==0,'all_compared_cells_exact':sum(counts.values())==0,'tolerance':None}
    if sha(OLD/relative)!=old_hash or sha(NEW/relative)!=new_hash:raise ValueError('Source CSV changed while comparing')
    return result,different


def compare_array(label,old,new):
    a,b=np.asarray(old,dtype=float),np.asarray(new,dtype=float)
    if a.shape!=b.shape:raise ValueError(f'Shape mismatch {label}')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite calibration')
    delta=b-a;different=np.argwhere(a!=b)
    first=None
    if len(different):
        index=tuple(different[0]);first={'index':[int(i) for i in index],'old':float(a[index]),'new':float(b[index]),'delta':float(delta[index])}
    return {'field':label,'shape':list(a.shape),'compared_values':int(a.size),'exact_different_values':int(np.count_nonzero(a!=b)),
            'max_abs_difference':float(np.abs(delta).max()),'first_difference':first,'exact':bool(np.array_equal(a,b))}


def project(camera,points):
    rvec,_=cv2.Rodrigues(np.asarray(camera['R']))
    pixels,_=cv2.projectPoints(points,rvec,np.asarray(camera['t']),np.asarray(camera['K']),np.asarray(camera['D']))
    return pixels.reshape(-1,2)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    old_selection,new_selection=read(OLD/'run/alignment_selection.json'),read(NEW/'run/alignment_selection.json')
    old_fit,new_fit=read(OLD/'candidates_fit/fitting/RAW_FIT_MANIFEST.json'),read(NEW/'candidates_fit/fitting/RAW_FIT_MANIFEST.json')
    a={r['path']:r['sha256'] for r in old_fit['inputs']};b={r['path']:r['sha256'] for r in new_fit['inputs']}
    sources=[]
    for session in SESSIONS:
        old=next(s for s in old_selection['sources'] if s['session_id']==session)
        new=next(s for s in new_selection['sources'] if s['session_id']==session)
        differences={k:{'old':old.get(k),'new':new.get(k)} for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
        actual=[]
        for path_key,digest_key in [('align_path','align_sha256'),('bvh_path','bvh_sha256'),('trc_path','trc_sha256')]:
            actual.append({'kind':path_key,'path':new[path_key],'actual_sha256':sha(Path(new[path_key])),
                           'old_recorded_sha256':old[digest_key],'new_recorded_sha256':new[digest_key],
                           'all_three_exact':sha(Path(new[path_key]))==old[digest_key]==new[digest_key]})
        sources.append({'session':session,'selection_source_fields_exact':not differences,'differences':differences,'current_raw_source_hash_verification':actual})
    provenance={'old_raw_fit_manifest':str(OLD/'candidates_fit/fitting/RAW_FIT_MANIFEST.json'),
        'new_raw_fit_manifest':str(NEW/'candidates_fit/fitting/RAW_FIT_MANIFEST.json'),'old_raw_input_count':len(a),'new_raw_input_count':len(b),
        'recorded_raw_paths_exact':a.keys()==b.keys(),'recorded_raw_hashes_exact':a==b,
        'only_old_paths':sorted(a.keys()-b.keys()),'only_new_paths':sorted(b.keys()-a.keys()),
        'recorded_hash_differences':[{'path':k,'old':a[k],'new':b[k]} for k in a.keys()&b.keys() if a[k]!=b[k]],
        'raw_full_manifest_rehash_scope':'compare historical and new recorded SHA256 maps; additionally rehash reviewed/BVH/TRC for three sessions now',
        'old_choice':old_selection['choice'],'new_choice':new_selection['choice'],'choice_exact':old_selection['choice']==new_selection['choice'],
        'old_bvh_shift':old_selection['mocap_time_shift'],'new_bvh_shift':new_selection['mocap_time_shift'],
        'sessions':sources,'intrinsic_image_lists':[]}
    calibrations=[]
    for date in sorted(set(SESSIONS.values())):
        old=read(OLD/f'run/alignment_calibration/{date}/{date}.json')
        new=read(NEW/f'run/alignment_calibration/{date}/{date}.json')
        arrays=[]
        for camera in range(1,5):
            for field in ['K','D','R','t']:
                arrays.append(compare_array(f'cam{camera}.{field}',old['cameras'][f'cam{camera}'][field],new['cameras'][f'cam{camera}'][field]))
        for field in ['R','t','input_scale']:
            arrays.append(compare_array('bridge.'+field,old['mocap_raw_to_checkerboard_world'][field],new['mocap_raw_to_checkerboard_world'][field]))
        calibrations.append({'date':date,'fields':arrays,'exact_different_values':sum(x['exact_different_values'] for x in arrays),
            'all_numeric_exact':all(x['exact'] for x in arrays),'first_difference':next((x for x in arrays if not x['exact']),None)})
        old_summary=read(OLD/f'candidates_fit/fitting/intrinsics/{date}/single_camera_calibration_summary.json')
        new_summary=read(NEW/f'candidates_fit/fitting/intrinsics/{date}/single_camera_calibration_summary.json')
        for aa,bb in zip(old_summary['cameras'],new_summary['cameras'],strict=True):
            provenance['intrinsic_image_lists'].append({'date':date,'camera':aa['camera'],'old_used':aa['used_count'],'new_used':bb['used_count'],
                'used_names_and_order_exact':aa['used_images']==bb['used_images'],'skipped_exact':aa['skipped_images']==bb['skipped_images'],
                'old_rms':aa['calibrate_camera_rms_px'],'new_rms':bb['calibrate_camera_rms_px']})
    save('calibration_comparison.json',calibrations)
    save('raw_sources_and_time.json',provenance)
    tables=[];all_differences=[];projected=[]
    for session,date in SESSIONS.items():
        for name,keys,numeric in [
            ('joints_3d_world',['session','visual_frame','joint'],['visual_time_s','mocap_frame','x_world','y_world','z_world']),
            ('projections_2d',['session','camera','visual_frame','joint'],['visual_time_s','mocap_frame','u','v']),
            ('frames',['session','camera','visual_frame'],['visual_time_s','mocap_frame'])]:
            result,differences=compare_csv(session,name,keys,numeric);tables.append(result);all_differences+=differences
        old_camera=read(OLD/f'run/alignment_calibration/{date}/{date}.json')['cameras']
        new_camera=read(NEW/f'run/alignment_calibration/{date}/{date}.json')['cameras']
        relative=f'run/mocap_camera_alignment/{session}/from_bvh/training_data/joints_3d_world.csv'
        rows,_=csv_data(NEW/relative)
        points=np.asarray([[float(r[k]) for k in ['x_world','y_world','z_world']] for r in rows])
        for camera in range(1,5):
            uv_a=project(old_camera[f'cam{camera}'],points);uv_b=project(new_camera[f'cam{camera}'],points)
            delta=uv_b-uv_a;l2=np.linalg.norm(delta,axis=1)
            projected.append({'session':session,'date':date,'camera':camera,'points':len(points),'max_component_abs_px':float(np.abs(delta).max()),
                'max_l2_px':float(l2.max()),'mean_l2_px':float(l2.mean()),'exact_different_components':int(np.count_nonzero(delta)),
                'integer_rounding_different_points':int(np.count_nonzero(np.any(np.rint(uv_a)!=np.rint(uv_b),axis=1)))})
    save('csv_keyed_comparison.json',tables)
    save('all_exact_differences.json',all_differences)
    save('independent_projection_comparison.json',projected)
    summary={'scope':'fresh raw recalibration comparison at matched sparse keys; not fixed-context bitwise regression and not SAM tracking equivalence',
        'old':str(OLD),'new':str(NEW),'sessions':list(SESSIONS),'new_frames_per_session':24,'new_stride':4,
        'calibration_numeric_exact':all(x['all_numeric_exact'] for x in calibrations),
        'calibration_different_numeric_values':sum(x['exact_different_values'] for x in calibrations),
        'world_numeric_different_cells':sum(x['numeric_different_cells'] for x in tables if x['table']=='joints_3d_world'),
        'projection_numeric_different_cells':sum(x['numeric_different_cells'] for x in tables if x['table']=='projections_2d'),
        'frame_time_and_image_different_cells':sum(x['numeric_different_cells']+x['string_different_cells'] for x in tables if x['table']=='frames'),
        'world_matched_rows':sum(x['matched_rows'] for x in tables if x['table']=='joints_3d_world'),
        'projection_matched_rows':sum(x['matched_rows'] for x in tables if x['table']=='projections_2d'),
        'frame_observations_matched':sum(x['matched_rows'] for x in tables if x['table']=='frames'),
        'max_independent_projection_l2_px':max(x['max_l2_px'] for x in projected),'recorded_raw_hashes_exact':a==b,
        'old_new_choice_exact':provenance['choice_exact'],'tolerance_used':None,
        'explicit_exclusions':['No tracking masks, removed RGB, repair masks, dynamic QC, or actively written removal outputs read.',
             'Sparse fresh tracking context differs from old full tracking; no mask equivalence claim.',
             'Recalibration numerical drift is separately quantified, without widening an exact regression gate.'],
        'gpu_executed_by_this_diagnostic':False,'production_or_run_modified':False}
    save('summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
