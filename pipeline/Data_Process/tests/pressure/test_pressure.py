from __future__ import annotations
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from Data_Process.pressure.align import nearest_indices, resample_quality_targets, align_session
from Data_Process.pressure.processing import process_side, process_session, sha
from Data_Process.pressure.quality_rows import load_quality_file

ROOT = Path(__file__).resolve().parents[3]


def write_csv(path, values, times=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        fields = ['t_us'] + list(map(str,range(1,49))) if times is not None else list(map(str,range(1,49)))
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for i,row in enumerate(values):
            data = {str(c+1):v for c,v in enumerate(row)}
            if times is not None: data['t_us'] = times[i]
            writer.writerow(data)


def output(tmp_path,name):
    return tmp_path/'3_Result'/'processed'/name


def quality(path,times,*,fake=None,raw=None):
    fake = np.zeros(len(times),np.uint8) if fake is None else np.asarray(fake,np.uint8)
    payload = {}
    for side in ('left','right'):
        payload.update({side+'_t_us':np.asarray(times),side+'_raw_t_us':np.asarray(times if raw is None else raw),
                        side+'_valid':np.ones(len(times),np.uint8),side+'_fake':fake})
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,**payload)
    return path


@pytest.mark.parametrize('times,targets,expected',[
    ([0,2],[1],[0]), ([4],[0,4,8],[0,0,0]),
    ([0,0,1],[0,.5,1],[0,1,2]), ([0,2],[],[]),
])
def test_nearest_definition(times,targets,expected):
    np.testing.assert_array_equal(nearest_indices(times,targets),expected)


@pytest.mark.parametrize('times,targets', [([], [1]), ([1,0],[.5]), ([0,float('nan')],[0]), ([0],[float('nan')])])
def test_unsupported_clocks_fail(times,targets):
    with pytest.raises(ValueError): nearest_indices(times,targets)


def test_explicit_quality_exact_old_algorithm():
    # Expected is the preserved old standalone mapper, not the migrated wrapper.
    spec = importlib.util.spec_from_file_location('legacy_pressure_align',ROOT/'tactile_pipeline'/'align.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    pack = (np.arange(7)*25000,np.array([0.,25000,np.nan,np.nan,100000,125000,150000]),
            np.array([1,1,0,0,1,1,1],np.uint8),np.array([0,0,1,1,0,0,0],np.uint8))
    target = 1000+np.arange(12)/40
    expected = old.resample_quality(pack,pack,12,video_start_day_s=1000,pressure_epoch_day_s=1000)
    actual = resample_quality_targets(pack,pack,target,pressure_epoch_day_s=1000)
    for i in range(3): np.testing.assert_array_equal(actual[i],expected[i])
    assert actual[3]['out_of_span_frames_left']==expected[3]['out_of_span_frames_left']
    np.testing.assert_array_equal(actual[3]['left']['row0'][:5],[0,1,1,4,4])


def test_native_new_session_no_inventory_empty_single_nan(tmp_path):
    for name,values,times in [('empty',np.empty((0,48)),[]),('single',np.ones((1,48)),[0]),
                              ('nan',np.full((1,48),np.nan),[0])]:
        src = tmp_path/(name+'.csv')
        write_csv(src,values,times)
        result=process_side(src,session_id='S99001',side='left',output_path=output(tmp_path,name+'.npz'),project_root=tmp_path)
        json.dumps(result,allow_nan=False)
        assert result['status']=='LIMITED'
        assert 'missing_quality_rows' in result['limitations']
        with np.load(result['native_path']) as z:
            np.testing.assert_array_equal(z['original48'],values)
            assert z['processed48'].shape==values.shape
            assert np.isnan(z['wall_time_day_s']).all()
    with pytest.raises(FileExistsError):
        process_side(tmp_path/'single.csv',session_id='S99001',side='left',output_path=output(tmp_path,'single.npz'),project_root=tmp_path)


def test_anchors_require_original_rows_hash(tmp_path):
    src=tmp_path/'raw.csv'
    write_csv(src,np.ones((6,48)),np.arange(6)*25000)
    meta=tmp_path/'meta.json'; meta.write_text('{"started_at_iso":"2026-08-04T12:00:00"}')
    anchors=tmp_path/'anchors.json'; anchors.write_text(json.dumps([dict(session='S99001',side='left',fit_rows=[2],holdout_rows=[],tier='human_confirmed_center',anchor_id='a')]))
    with pytest.raises(ValueError,match='hash binding'):
        process_side(src,session_id='S99001',side='left',metadata_path=meta,anchors_path=anchors,
                     output_path=output(tmp_path,'anchor.npz'),project_root=tmp_path)
    assert not output(tmp_path,'anchor.npz').exists()


def test_raw_session_and_aligned_independent_quality_rows(tmp_path):
    recording=tmp_path/'1_Data'/'20260804'/'S99'/'rec20260804_120000_test_S9900_1'
    for side in ('left','right'):
        write_csv(recording/f'pressure_{side}.csv',np.arange(4*48).reshape(4,48),[0,50000,100000,150000])
    (recording/'meta.json').write_text('{"started_at_iso":"2026-08-04T12:00:00"}')
    quality_root=tmp_path/'quality'
    quality(quality_root/'20260804'/'S99'/(recording.name+'.npz'),[0,25000,50000,75000,100000,125000,150000],
            fake=[0,0,1,1,0,0,0],raw=[0,25000,np.nan,np.nan,100000,125000,150000])
    inventory=tmp_path/'inventory.csv'
    with inventory.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['session','side','date','rows','raw_csv_sha256','legacy_advisory_channels0'])
        writer.writeheader()
        for side in ('left','right'):
            writer.writerow(dict(session='S99001',side=side,date='20260804',rows=4,raw_csv_sha256=sha(recording/f'pressure_{side}.csv'),legacy_advisory_channels0='[]'))
    identity=SimpleNamespace(session_id='S99001',group_id='S99',date='20260804',session_dir=recording)
    native=process_session(identity,output(tmp_path,'session'),quality_root=quality_root,anchors_path=None,raw_manifest_path=inventory,project_root=tmp_path)
    assert native['status']=='COMPLETE'
    targets=[43199.99,43200.025,43200.05,43200.075,43200.2]
    obs=[dict(camera=c,visual_frame=i,target_wall_time_s=t) for c in (1,2,3,4) for i,t in enumerate(targets)]
    result=align_session(native['native_paths'],obs,output(tmp_path,'aligned.npz'),project_root=tmp_path)
    assert result['out_of_span_observations']==8
    with np.load(result['aligned_path']) as z:
        assert not z['usable'][0] and not z['usable'][4]
        assert z['fake'][2] and z['fake'][3]
        assert z['left_value_row0'][1]==0  # equal-distance nearest row selects left
        assert z['left_quality_row0'][1]==1
        np.testing.assert_array_equal(z['camera'],np.repeat([1,2,3,4],5))
        np.testing.assert_array_equal(z['left48'][1],np.arange(48))
    with pytest.raises(FileExistsError):
        align_session(native['native_paths'],obs,output(tmp_path,'aligned.npz'),project_root=tmp_path)
    with pytest.raises(ValueError,match='camera-major'):
        align_session(native['native_paths'],obs[::-1],output(tmp_path,'bad.npz'),project_root=tmp_path)
    # Entire grids modestly outside either edge must clamp, not imply a day mismatch.
    for name,grid,expected_row in [('before',[43199.,43199.5],0),('after',[43201.,43202.],3)]:
        outside=[dict(camera=1,visual_frame=i,target_wall_time_s=t) for i,t in enumerate(grid)]
        clamped=align_session(native['native_paths'],outside,output(tmp_path,name+'.npz'),project_root=tmp_path)
        with np.load(clamped['aligned_path']) as z:
            assert z['out_of_span'].all() and not z['usable'].any()
            np.testing.assert_array_equal(z['left_value_row0'],[expected_row,expected_row])



@pytest.mark.parametrize('times,error', [([0,50000,25000],'nonmonotonic'),([np.nan,np.nan,np.nan],'empty pressure')])
def test_alignment_rejects_undefined_native_clocks(tmp_path,times,error):
    src=tmp_path/'raw.csv'; write_csv(src,np.ones((3,48)),times)
    meta=tmp_path/'meta.json';meta.write_text('{"started_at_iso":"2026-08-04T12:00:00"}')
    qp=quality(tmp_path/'quality.npz',[0,25000,50000])
    native={}
    for side in ('left','right'):
        native[side]=process_side(src,session_id='S99001',side=side,metadata_path=meta,quality_path=qp,expected_raw_sha256=sha(src),
            output_path=output(tmp_path,side+'.npz'),project_root=tmp_path)['native_path']
    with pytest.raises(ValueError,match=error):
        align_session(native,[dict(camera=1,visual_frame=1,target_wall_time_s=43200.)],output(tmp_path,'aligned.npz'),project_root=tmp_path)


def test_duplicate_conflicts_unusable_and_crossday_policy(tmp_path):
    src=tmp_path/'raw.csv'; write_csv(src,np.arange(3*48).reshape(3,48),[0,0,25000])
    meta=tmp_path/'meta.json';meta.write_text('{"started_at_iso":"2026-08-04T23:59:59.990000"}')
    qp=quality(tmp_path/'quality.npz',[0,0,25000])
    paths={}
    for side in ('left','right'):
        paths[side]=process_side(src,session_id='S99001',side=side,metadata_path=meta,quality_path=qp,expected_raw_sha256=sha(src),
            output_path=output(tmp_path,side+'.npz'),project_root=tmp_path)['native_path']
    observations=[dict(camera=1,visual_frame=i,target_wall_time_s=t) for i,t in enumerate([86399.99,86400.015])]
    result=align_session(paths,observations,output(tmp_path,'unwrapped.npz'),project_root=tmp_path)
    with np.load(result['aligned_path']) as z:
        assert z['left_value_row0'][0]==0 and not z['usable'][0] and z['usable'][1]
    with pytest.raises(ValueError,match='day unwrap'):
        align_session(paths,[dict(camera=1,visual_frame=1,target_wall_time_s=.015)],output(tmp_path,'wrapped.npz'),project_root=tmp_path)


def test_missing_quality_cannot_align(tmp_path):
    src=tmp_path/'raw.csv'; write_csv(src,np.ones((1,48)),[0])
    result=process_side(src,session_id='S99001',side='left',output_path=output(tmp_path,'left.npz'),project_root=tmp_path)
    with pytest.raises(ValueError,match='missing quality'):
        align_session(dict(left=result['native_path'],right=result['native_path']),
                      [dict(camera=1,visual_frame=1,target_wall_time_s=0)],output(tmp_path,'aligned.npz'),project_root=tmp_path)


def test_representative_actual_raw_native_exact(tmp_path):
    # One representative native sample; the independent integration suite owns 890-foot regression.
    with (ROOT/'tactile_pipeline/inputs/raw_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        record=next(r for r in csv.DictReader(f) if r['session']=='S5051' and r['side']=='left')
    recording=next((ROOT/'1_Data/20260804/S5').glob('rec*_S505_1'))
    qp=ROOT/'tactile_pipeline/data/quality_rows/20260804/S5'/(recording.name+'.npz')
    result=process_side(recording/'pressure_left.csv',metadata_path=recording/'meta.json',quality_path=qp,
        raw_manifest_path=ROOT/'tactile_pipeline/inputs/raw_manifest.csv',anchors_path=ROOT/'Data_Process/pressure/configs/calibration_anchors.json',
        session_id='S5051',side='left',date='20260804',output_path=output(tmp_path,'actual.npz'),project_root=tmp_path)
    with np.load(result['native_path']) as actual,np.load(ROOT/'tactile_pipeline/data/dataset/20260804/S5/S5051/left.npz') as expected:
        assert set(actual.files)==set(expected.files)
        for k in actual.files:
            assert actual[k].dtype==expected[k].dtype
            np.testing.assert_array_equal(actual[k],expected[k],err_msg=k)


def test_quality_requires_raw_binding(tmp_path):
    src=tmp_path/'raw.csv';write_csv(src,np.ones((1,48)),[0])
    qp=quality(tmp_path/'q.npz',[0])
    with pytest.raises(ValueError,match='quality source rows'):
        process_side(src,session_id='S99001',side='left',quality_path=qp,
            output_path=output(tmp_path,'unbound.npz'),project_root=tmp_path)
    assert not output(tmp_path,'unbound.npz').exists()


def test_native_output_protection_and_symlink(tmp_path):
    src=tmp_path/'raw.csv';write_csv(src,np.ones((1,48)),[0])
    protected=tmp_path/'1_Data'/'bad.npz'
    with pytest.raises(ValueError,match='Protected output'):
        process_side(src,session_id='S99001',side='left',output_path=protected,project_root=tmp_path)
    target=output(tmp_path,'safe');target.mkdir(parents=True)
    link=output(tmp_path,'link');link.symlink_to(target,target_is_directory=True)
    with pytest.raises(ValueError,match='symlink'):
        process_side(src,session_id='S99001',side='left',output_path=link/'bad.npz',project_root=tmp_path)
    assert not (target/'bad.npz').exists()
