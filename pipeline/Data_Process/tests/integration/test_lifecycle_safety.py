"""Independent failure-injection checks across shared production boundaries."""
import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from Data_Process.pipeline import runner
from Data_Process.common.storage import validate_output_path

publish = importlib.import_module('Data_Process.pipeline.publish')


def test_runner_direct_entry_rejects_symlink_before_resolve(tmp_path):
    real = tmp_path / '3_Result/processed/real'
    real.mkdir(parents=True)
    link = tmp_path / '3_Result/processed/alias'
    link.symlink_to(real, target_is_directory=True)
    args = argparse.Namespace(run_dir=link / 'run', run_id=None)
    with pytest.raises(ValueError, match='symlink'):
        runner.resolve_output_run_dir(tmp_path, args)


def test_publisher_direct_entry_rejects_symlink_before_planning(tmp_path, monkeypatch):
    real = tmp_path / '3_Result/processed/real'
    real.mkdir(parents=True)
    link = tmp_path / '3_Result/processed/alias'
    link.symlink_to(real, target_is_directory=True)
    calibration = tmp_path / '3_Result/processed/calibration'
    calibration.mkdir()
    monkeypatch.setattr(publish, 'selected_calibration_root', lambda *a, **kw: (calibration, None))
    def should_not_plan(*a, **kw):
        raise AssertionError('publisher reached planning through symlink output')
    monkeypatch.setattr(publish, 'build_plan', should_not_plan)
    args = argparse.Namespace(project_root=tmp_path, run_dir=tmp_path / '3_Result/processed/run', snapshot_dir=link / 'dataset', evidence_dir=tmp_path / '3_Result/processed/evidence', dry_run=True, rgb='repaired', calibration_root=None, target='S1', modalities='full')
    with pytest.raises(ValueError, match='symlink'):
        publish.publish(args)


@pytest.mark.parametrize('missing', ['pressure_native', 'pressure_aligned', 'validate'])
def test_full_publish_rejects_failed_required_stage(tmp_path, monkeypatch, missing):
    from Data_Process.pipeline import pressure_stages
    run = tmp_path / 'run'
    run.mkdir()
    stages = {name: {'status': 'COMPLETE'} for name in ('bvh', 'masks', 'removal', 'pressure_native', 'pressure_aligned', 'validate')}
    stages[missing]['status'] = 'FAILED'
    (run / 'RUN_MANIFEST.json').write_text(json.dumps({'requested_modalities': 'full', 'stages': stages, 'coverage_complete': True, 'status': 'COMPLETE'}))
    monkeypatch.setattr(publish, 'resolve_target_sources', lambda *a: [SimpleNamespace(session_id='S1')])
    monkeypatch.setattr(publish, 'selected_calibration_root', lambda *a, **kw: (tmp_path / 'calibration', None))
    monkeypatch.setattr(pressure_stages, 'verify_run_identity', lambda *a: None)
    with pytest.raises(ValueError, match='completed stage: ' + missing):
        publish.build_plan(tmp_path, run, 'S1', 'repaired', modalities='full')


def test_default_protected_output_and_ancestor_rejected(tmp_path):
    for target in (tmp_path / '1_Data/new', tmp_path / '4_Dataset/new', tmp_path):
        with pytest.raises(ValueError):
            validate_output_path(target, tmp_path)


def test_explicit_new_protected_output_has_exact_scope(tmp_path):
    from Data_Process.common.storage import output_scope
    target = tmp_path / '4_Dataset/new_snapshot'
    with output_scope(tmp_path, [target]):
        assert validate_output_path(target / 'pressure/x.npz', tmp_path) == target / 'pressure/x.npz'
        with pytest.raises(ValueError):
            validate_output_path(tmp_path / '4_Dataset/other/x.npz', tmp_path)


def test_duplicate_clock_oracle_preserves_source_row_space():
    from Data_Process.tests.integration.offset_controls import nearest
    from Data_Process.pressure.align import nearest_indices
    times = np.array([1., 1., 2., 2., 4.])
    targets = np.array([0., 1., 1.1, 1.5, 2., 2.1, 3., 5.])
    assert nearest(times, targets).tolist() == [0, 0, 1, 1, 2, 3, 3, 4]
    np.testing.assert_array_equal(nearest_indices(times, targets), nearest(times, targets))


def frozen_fixture(tmp_path):
    """Minimal recorded source identity, independent of production discovery."""
    from Data_Process.common.storage import file_sha256, payload_sha256
    directory = tmp_path / 'pressure_inputs'
    directory.mkdir()
    source = tmp_path / 'source_quality.npz'
    source.write_bytes(b'frozen-quality')
    anchor = tmp_path / 'source_anchors.json'
    anchor.write_text('[]')
    raw_manifest = tmp_path / 'raw_manifest.csv'
    raw_manifest.write_text('session,side\nS1,left\n')
    (directory / 'anchors.json').write_bytes(anchor.read_bytes())
    payload = {'frozen_files': {'anchors.json': file_sha256(anchor)}, 'paths': {'quality_root': str(tmp_path), 'anchors': str(directory / 'anchors.json'), 'raw_manifest': None}, 'source_inventory': {'configs': {}, 'materials': {'anchors': {'path': str(anchor), 'sha256': file_sha256(anchor)}, 'raw_manifest': {'path': str(raw_manifest), 'sha256': file_sha256(raw_manifest)}}, 'sessions': [{'session_id': 'S1', 'sides': {'left': {'quality_path': {'path': str(source), 'sha256': file_sha256(source)}}}}]}}
    payload['identity_sha256'] = payload_sha256(payload)
    (directory / 'MANIFEST.json').write_text(json.dumps(payload))
    return directory, source, anchor, raw_manifest


@pytest.mark.parametrize('changed', ['quality', 'anchors', 'raw_manifest', 'frozen_anchors'])
def test_frozen_input_change_rejected(tmp_path, changed):
    from Data_Process.pipeline.prepare import verify_frozen_inputs
    directory, quality, anchor, raw_manifest = frozen_fixture(tmp_path)
    verify_frozen_inputs(directory)
    target = {'quality': quality, 'anchors': anchor, 'raw_manifest': raw_manifest, 'frozen_anchors': directory / 'anchors.json'}[changed]
    target.write_bytes(target.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='changed'):
        verify_frozen_inputs(directory)


@pytest.mark.parametrize('changed', ['reviewed_sha256', 'bound_bvh_shift', 'observations'])
def test_bound_sampling_change_rejected(tmp_path, monkeypatch, changed):
    import copy
    from Data_Process.pipeline import pressure_stages
    plan = {'schema_version': 1, 'sessions': [{'reviewed_sha256': 'reviewed-v1', 'bound_bvh_shift': .4, 'observations': [{'camera': 1, 'visual_frame': 1, 'target_wall_time_s': 12.}]}]}
    monkeypatch.setattr(pressure_stages, 'build_sampling_plan', lambda *a, **kw: plan)
    args = SimpleNamespace(visual_frame=None, frame_count=None, stride=1, mocap_time_shift=.4)
    pressure_stages.bind_plan(tmp_path, tmp_path, [], args)
    changed_plan = copy.deepcopy(plan)
    changed_plan['sessions'][0][changed] = {'reviewed_sha256': 'reviewed-v2', 'bound_bvh_shift': .5, 'observations': [{'camera': 1, 'visual_frame': 2, 'target_wall_time_s': 13.}]}[changed]
    monkeypatch.setattr(pressure_stages, 'build_sampling_plan', lambda *a, **kw: changed_plan)
    with pytest.raises(ValueError, match='Sampling plan changed'):
        pressure_stages.bind_plan(tmp_path, tmp_path, [], args)


def transaction_fixture(tmp_path, monkeypatch):
    from Data_Process.pipeline import pressure_stages
    inputs = {'identity_sha256': 'frozen-id', 'paths': {'quality_root': tmp_path, 'anchors': None, 'raw_manifest': None}}
    monkeypatch.setattr(pressure_stages, 'frozen', lambda *a: inputs)
    source = SimpleNamespace(date='20260804', group_id='S5', session_id='S5091')
    run = tmp_path / '3_Result/processed/run'
    run.mkdir(parents=True)
    plan = {'sessions': [{'date': source.date, 'session_id': source.session_id, 'observations': [{'camera': 1, 'visual_frame': 27, 'target_wall_time_s': 100.}]}]}
    (run / 'SAMPLING_PLAN.json').write_text(json.dumps(plan))
    return pressure_stages, source, run


def write_fake_native(output):
    from Data_Process.common.storage import file_sha256
    output.mkdir(parents=True)
    sides, paths = {}, {}
    for side in ('left', 'right'):
        p = output / (side + '.npz')
        np.savez(p, processed48=np.zeros((2, 48)))
        paths[side] = str(p)
        sides[side] = {'native_path': str(p), 'npz_sha256': file_sha256(p), 'rows': 2}
    return {'status': 'COMPLETE', 'native_paths': paths, 'sides': sides}


def test_native_mid_write_failure_retry_and_committed_resume(tmp_path, monkeypatch):
    stages, source, run = transaction_fixture(tmp_path, monkeypatch)
    calls = []
    def injected(_source, output, **kwargs):
        calls.append(output)
        if len(calls) == 1:
            output.mkdir(parents=True)
            np.savez(output / 'left.npz', processed48=np.zeros((2, 48)))
            raise RuntimeError('injected right-foot failure')
        return write_fake_native(output)
    monkeypatch.setattr(stages, 'process_session', injected)
    with pytest.raises(RuntimeError, match='right-foot failure'):
        stages.process_native(tmp_path, run, [source])
    final = stages.session_root(run, source)
    assert not final.exists()
    stages.process_native(tmp_path, run, [source])
    assert (final / 'native_manifest.json').is_file()
    assert len(calls) == 2 and calls[0] != calls[1]
    assert (calls[0] / 'left.npz').is_file()  # failed evidence retained
    receipt = json.loads((final / 'native_manifest.json').read_text())
    assert all(Path(p).is_relative_to(final) for p in receipt['native_paths'].values())
    stages.process_native(tmp_path, run, [source])
    assert len(calls) == 2  # completed source/hash validation then reuse


def test_aligned_after_npz_failure_retry_and_receipt_binding(tmp_path, monkeypatch):
    stages, source, run = transaction_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(stages, 'process_session', lambda _s, output, **kw: write_fake_native(output))
    stages.process_native(tmp_path, run, [source])
    calls = []
    def injected(native_paths, observations, output, **kwargs):
        calls.append(output)
        output.parent.mkdir(parents=True)
        np.savez(output, camera=[1], visual_frame=[27], target_wall_time_s=[100.], left48=np.zeros((1, 48)), right48=np.zeros((1, 48)), usable=[False], out_of_span=[False], valid=np.asarray([0], np.uint8), fake=np.asarray([1], np.uint8))
        if len(calls) == 1:
            raise RuntimeError('injected after aligned NPZ write')
        return {'status': 'COMPLETE'}
    monkeypatch.setattr(stages, 'align_session', injected)
    with pytest.raises(RuntimeError, match='after aligned NPZ'):
        stages.process_aligned(tmp_path, run, [source])
    final = stages.session_root(run, source) / 'aligned'
    assert not final.exists()
    stages.process_aligned(tmp_path, run, [source])
    assert (final / 'aligned_manifest.json').is_file()
    assert calls[0] != calls[1] and calls[0].exists()
    stages.process_aligned(tmp_path, run, [source])
    assert len(calls) == 2
    summary = stages.validate_pressure('pressure_aligned', [source], run)
    assert summary[source.session_id]['invalid'] == 1  # uint8 inversion regression
