"""Pressure stages under the same run state and immutable sampling identity."""
from pathlib import Path
import json
import uuid
import numpy as np

from Data_Process.common.storage import file_sha256, payload_sha256, write_json_atomic
from Data_Process.common.timeline import build_sampling_plan
from Data_Process.pipeline.prepare import verify_frozen_inputs
from Data_Process.pressure.processing import process_session
from Data_Process.pressure.align import align_session


def bind_plan(project_root, run_dir, sources, args):
    path = Path(run_dir) / 'SAMPLING_PLAN.json'
    payload = build_sampling_plan(project_root, sources, visual_frame=args.visual_frame,
        frame_count=args.frame_count, stride=args.stride, bound_bvh_shift=args.mocap_time_shift)
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError('Sampling plan changed; use a new run for frame/shift/reviewed/image changes')
    else:
        write_json_atomic(path, payload)
    return payload_sha256(payload)


def frozen(run_dir):
    return verify_frozen_inputs(Path(run_dir).parent/'pressure_inputs')


def code_identity():
    base = Path(__file__).resolve().parents[1]
    paths = [base/'run_pipeline.py'] + [p for module in ('common','pipeline','vision','pressure')
                                      for p in sorted((base/module).rglob('*.py'))]
    return {str(p.relative_to(base)):file_sha256(p) for p in paths}


def session_root(run_dir, source):
    return Path(run_dir)/'pressure'/source.date/source.group_id/source.session_id


def process_native(project_root, run_dir, sources):
    inputs = frozen(run_dir)
    for source in sources:
        directory = session_root(run_dir, source)
        manifest_path = directory/'native_manifest.json'
        if manifest_path.is_file():
            validate_pressure('pressure_native', [source], run_dir)
            continue
        attempt = directory.with_name(directory.name + '.native-attempt-' + uuid.uuid4().hex)
        result = process_session(source, attempt/'native', project_root=project_root,
                                 quality_root=inputs['paths']['quality_root'],
                                 anchors_path=inputs['paths']['anchors'],
                                 raw_manifest_path=inputs['paths']['raw_manifest'])
        result['input_identity_sha256'] = inputs['identity_sha256']
        for side in result['native_paths']:
            result['native_paths'][side] = str(directory/'native'/(side+'.npz'))
            result['sides'][side]['native_path'] = result['native_paths'][side]
        write_json_atomic(attempt/'native_manifest.json', result)
        if directory.exists():
            raise ValueError(f'Uncommitted pressure directory conflicts: {directory}')
        attempt.rename(directory)


def process_aligned(project_root, run_dir, sources):
    plan = json.loads((Path(run_dir)/'SAMPLING_PLAN.json').read_text())
    indexed = {(s['date'],s['session_id']):s for s in plan['sessions']}
    for source in sources:
        directory = session_root(run_dir, source)
        bundle = directory/'aligned'
        path = bundle/'aligned_manifest.json'
        if path.is_file():
            validate_pressure('pressure_aligned', [source], run_dir)
            continue
        native = json.loads((directory/'native_manifest.json').read_text())
        attempt = directory/('.aligned-attempt-' + uuid.uuid4().hex)
        result = align_session(native['native_paths'], indexed[source.date,source.session_id]['observations'],
                               attempt/'aligned_pressure.npz', project_root=project_root)
        result.update(sampling_plan_sha256=payload_sha256(plan),
                      input_identity_sha256=frozen(run_dir)['identity_sha256'],
                      npz_sha256=file_sha256(attempt/'aligned_pressure.npz'),
                      aligned_path=str(bundle/'aligned_pressure.npz'))
        write_json_atomic(attempt/'aligned_manifest.json', result)
        if bundle.exists():
            raise ValueError(f'Uncommitted aligned directory conflicts: {bundle}')
        attempt.rename(bundle)


def validate_pressure(stage, sources, run_dir):
    inputs = frozen(run_dir)
    plan_path = Path(run_dir)/'SAMPLING_PLAN.json'
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    summary = {}
    for source in sources:
        directory = session_root(run_dir, source)
        native = json.loads((directory/'native_manifest.json').read_text())
        if native['input_identity_sha256'] != inputs['identity_sha256']:
            raise ValueError('Pressure native input identity mismatch')
        for side, entry in native['sides'].items():
            path = Path(native['native_paths'][side])
            if file_sha256(path) != entry['npz_sha256']:
                raise ValueError(f'Native output changed: {path}')
            with np.load(path, allow_pickle=False) as data:
                if data['processed48'].shape != (entry['rows'],48):
                    raise ValueError(f'Native value shape mismatch: {path}')
        if stage == 'pressure_native':
            summary[source.session_id] = {'status':native['status'], 'rows':{k:v['rows'] for k,v in native['sides'].items()}}
            continue
        manifest = json.loads((directory/'aligned/aligned_manifest.json').read_text())
        path = directory/'aligned/aligned_pressure.npz'
        if file_sha256(path) != manifest['npz_sha256'] or manifest['sampling_plan_sha256'] != payload_sha256(plan):
            raise ValueError(f'Aligned output or sampling identity changed: {source.session_id}')
        observations = next(s['observations'] for s in plan['sessions']
                            if s['date']==source.date and s['session_id']==source.session_id)
        with np.load(path, allow_pickle=False) as data:
            keys = list(zip(data['camera'].tolist(), data['visual_frame'].tolist()))
            if keys != [(r['camera'],r['visual_frame']) for r in observations]:
                raise ValueError('Pressure observation keys differ from shared plan')
            if not np.array_equal(data['target_wall_time_s'], [r['target_wall_time_s'] for r in observations]):
                raise ValueError('Pressure targets differ from shared plan')
            for side in ('left','right'):
                if data[side+'48'].shape != (len(keys),48):
                    raise ValueError('Pressure aligned shape mismatch')
            summary[source.session_id] = dict(observations=len(keys), usable=int(data['usable'].sum()),
                out_of_span=int(data['out_of_span'].sum()), invalid=int(np.count_nonzero(data['valid'] == 0)),
                fake=int(data['fake'].sum()))
    return summary


def verify_run_identity(run_dir, manifest):
    if manifest.get('requested_modalities') != 'full':
        return
    if manifest.get('pressure_input_identity') != frozen(run_dir)['identity_sha256']:
        raise ValueError('Pressure source identity changed')
    if manifest.get('code_identity') != code_identity():
        raise ValueError('Production code changed; create a new run')
    for stage in manifest.get('stages', {}).values():
        for path, digest in stage.get('parameters', {}).get('model_hashes', {}).items():
            if file_sha256(path) != digest:
                raise ValueError(f'Model checkpoint changed: {path}')
    plan = json.loads((Path(run_dir)/'SAMPLING_PLAN.json').read_text())
    for session in plan['sessions']:
        for row in session['observations']:
            if file_sha256(row['image_path']) != row['image_sha256']:
                raise ValueError(f'Selected RGB source changed: {row["image_path"]}')
    if manifest.get('sampling_plan_sha256') != payload_sha256(plan):
        raise ValueError('Run sampling plan identity changed')
