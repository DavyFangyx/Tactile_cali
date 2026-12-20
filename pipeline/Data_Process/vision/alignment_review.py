"""CPU overlay comparison and explicit, immutable per-run alignment selection."""
from __future__ import annotations

# Allow absolute script execution without relying on the caller's working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
    __package__ = "Data_Process.vision"

import argparse
import copy
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from Data_Process.common.storage import validate_output_path

from Data_Process.vision.calibration.date_config import read_date_calibration, validate_date_payload
from Data_Process.vision.alignment_dates import group_sources, public_plan, print_plan, candidate_for_choice, candidate_calibration_path
from Data_Process.common.sources import DEFAULT_PROJECT_ROOT, file_sha256, resolve_target_sources, resolve_session_source

SCHEMA = 'tactile_alignment_review/v1'
DIRECTIONS = {'current': (1, 1, 1), 'body0_r180': (-1, -1, 1),
              'body0_flip_rows': (1, -1, -1), 'body0_flip_cols': (-1, 1, -1)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def resolve(project_root, value):
    path = Path(value)
    return (path if path.is_absolute() else Path(project_root) / path).resolve()


def source_proof(source):
    # Selected date JSONs have their own hashes; don't bind to a different default JSON.
    return {'session_id': source.session_id, 'group_id': source.group_id, 'date': source.date,
            'align_path': str(source.align_path), 'align_sha256': file_sha256(source.align_path),
            'session_dir': str(source.session_dir), 'skeleton_id': source.skeleton_id,
            'bvh_path': str(source.bvh_path), 'bvh_sha256': file_sha256(source.bvh_path),
            'trc_path': str(source.trc_path), 'trc_sha256': file_sha256(source.trc_path)}


def direction_payload(payload, direction):
    """Four proper 3D rotations realizing the rectangular Body_0 planar symmetries.

    Hold world->camera fixed: changing both would cancel the ambiguity in RGB.
    Single-axis planar flips also invert the plane normal (det(R)=+1).
    The 12 marker positions span x=12..30, y=6..18, hence centre=(21,12,0).
    """
    result = copy.deepcopy(payload)
    if direction != 'current':
        rotation = np.diag(DIRECTIONS[direction]).astype(float)
        centre = np.array([21., 12., 0.])
        offset = centre - rotation @ centre
        bridge = result['mocap_raw_to_checkerboard_world']
        bridge['R'] = (rotation @ np.asarray(bridge['R'])).tolist()
        bridge['t'] = (rotation @ np.asarray(bridge['t']) + offset).tolist()
    return result


def camera_direction_payload(payload, direction):
    result = copy.deepcopy(payload)
    if direction == 'current':
        return result
    rotation = np.diag(DIRECTIONS['body0_' + direction]).astype(float)
    centre = np.array([21., 12., 0.])
    offset = centre - rotation @ centre
    for camera in result['cameras'].values():
        original_r = np.asarray(camera['R'])
        camera['R'] = (original_r @ rotation).tolist()
        camera['t'] = (np.asarray(camera['t']) + original_r @ offset).tolist()
    return result


def compose_profiles(root, out, dates, sources, args):
    review_path = resolve(root, args.compose_review) / 'REVIEW_MANIFEST.json'
    previous = read(review_path)
    if previous.get('date_reviews'):
        raise ValueError('Compose one date at a time: use --compose-review REVIEW/DATE and that date target')
    if previous.get('status') != 'AWAITING_HUMAN_SELECTION':
        raise ValueError('Composition requires complete candidate videos')
    verify_sources(root, previous['sources'])
    if not {s.session_id for s in sources}.issubset(previous['sessions']):
        raise ValueError('Composition target not covered by previews')
    choices = {}
    for item in args.camera_choices or []:
        camera, sep, name = item.partition('=')
        if not sep or camera in choices or camera not in ('cam1','cam2','cam3','cam4'):
            raise ValueError('Use one camN=CANDIDATE per camera')
        choices[camera] = name
    if set(choices) != {'cam1','cam2','cam3','cam4'}:
        raise ValueError('Explicit choices for all four cameras required')
    candidates = {camera: previous['candidates'][name] for camera,name in choices.items()}
    shifts = {c['mocap_time_shift'] for c in candidates.values()}
    if len(shifts) != 1 or any(c['status'] != 'COMPLETE' for c in candidates.values()):
        raise ValueError('Camera choices must have the same time shift and complete videos')
    shift = next(iter(shifts))
    if args.time_shifts is not None and args.time_shifts != [shift]:
        raise ValueError('Composition cannot change the reviewed time shift')
    args.time_shifts = [shift]
    args.directions = ['current']
    args.camera_directions = ['current']
    proof = {str(review_path): file_sha256(review_path)}
    for candidate in candidates.values():
        for key in ('assets','original_calibrations'):
            verify_hashes(candidate[key]); proof.update(candidate[key])
    profile = out / 'composition'
    for date in dates:
        parameters = {camera: read(Path(c['calibration_root'])/date/f'{date}.json')
                      for camera,c in candidates.items()}
        value = copy.deepcopy(parameters['cam1'])
        for camera, payload in parameters.items():
            if (payload['mocap_raw_to_checkerboard_world'] != value['mocap_raw_to_checkerboard_world']
                    or payload['image_size_px'] != value['image_size_px']):
                raise ValueError('Compose only a common Body_0/world hypothesis; do not mix skeleton transforms')
            value['cameras'][camera] = payload['cameras'][camera]
        write_new(profile/date/f'{date}.json', validate_date_payload(value,date))
        write_new(profile/date/'manifest.json', {'status':'composed_requires_human_review',
                  'camera_choices':choices, 'sources':[{'path':p,'sha256':h} for p,h in proof.items()]})
    return {'composed': profile}


def verify_hashes(assets):
    if not assets:
        raise ValueError('Missing alignment evidence hashes')
    for path, digest in assets.items():
        if not Path(path).is_file() or file_sha256(Path(path)) != digest:
            raise ValueError(f'Alignment evidence changed or missing: {path}')


def verify_sources(project_root, proofs):
    if not proofs or len({row['session_id'] for row in proofs}) != len(proofs):
        raise ValueError('Invalid alignment source coverage')
    for old in proofs:
        current = source_proof(resolve_session_source(project_root, old['session_id']))
        if current != old:
            raise ValueError(f"Alignment source changed: {old['session_id']}; prepare a new review")


def decode_video(path):
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.size == 0:
                raise ValueError(f'Empty overlay frame: {path}')
            count += 1
    finally:
        cap.release()
    if not count:
        raise ValueError(f'Unreadable/empty overlay: {path}')
    return count


def prepare(args):
    root = Path(args.project_root).resolve()
    out = resolve(root, args.review_dir)
    validate_output_path(out, root)
    if out.exists():
        raise FileExistsError(f'Review directory already exists: {out}')
    evidence = out.with_name(out.name + '_evidence')
    if args.step != 'fit':
        validate_output_path(evidence, root)
    if args.step == 'preview' and evidence.exists():
        raise FileExistsError(f'Review evidence directory already exists: {evidence}')
    if args.stride <= 0 or args.fps <= 0 or not math.isfinite(args.fps):
        raise ValueError('stride and fps must be positive and finite')
    if args.frame_count is not None and args.frame_count <= 0:
        raise ValueError('frame-count must be positive')
    shifts = list(dict.fromkeys(args.time_shifts or [0.40]))
    if not shifts or not all(math.isfinite(x) for x in shifts):
        raise ValueError('Finite candidate time shifts required')
    sources = resolve_target_sources(root, args.target)
    if not sources:
        raise ValueError('No sessions selected')
    groups = group_sources(sources, args.representative)
    dates = list(groups)
    print_plan(public_plan(groups))
    if args.step == 'fit':
        if args.calibration_candidate or args.compose_review or args.camera_choices:
            raise ValueError('fit accepts raw inputs only, not an existing parameter root')
        from Data_Process.vision.calibration.raw_review import build_raw_profiles
        profiles = build_raw_profiles(root, out / 'fitting', dates, args.date_config)
        write_new(out / 'DATE_PLAN.json', {'status': 'AWAITING_FIT_REVIEW', 'target': args.target,
                  'date_plan': public_plan(groups), 'sources': [source_proof(s) for s in sources],
                  'profiles': {k: str(v) for k,v in profiles.items()}})
        print(f'[fit] COMPLETE: date_sets={len(dates)}; report={out}/DATE_PLAN.json', flush=True)
        return out
    profiles = {}
    for value in args.calibration_candidate or []:
        name, sep, directory = value.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in profiles:
            raise ValueError('Use unique --calibration-candidate NAME=ROOT')
        profiles[name] = resolve(root, directory)
    if args.compose_review:
        if profiles or args.date_config:
            raise ValueError('Composition cannot also request fresh fitting inputs')
        profiles = compose_profiles(root, evidence, dates, sources, args)
        shifts = args.time_shifts
    elif args.camera_choices:
        raise ValueError('--camera-choices requires --compose-review')
    if not profiles:
        raise ValueError('preview requires --calibration-candidate NAME=ROOT from the reviewed fit step; no implicit fitting')
    # Explicit inputs are isolated candidates, never an implicit legacy fallback.
    for directory in profiles.values():
        if directory.is_relative_to(root / '4_Dataset'):
            validate_output_path(directory, root)
    fit_assets = {}
    for directory in profiles.values():
        fit_proof = directory.parent / 'RAW_FIT_MANIFEST.json'
        if fit_proof.is_file():
            fit = read(fit_proof)
            if fit.get('status') != 'COMPLETE_REQUIRES_HUMAN_REVIEW':
                raise ValueError('Raw fitting is not complete')
            if fit.get('camera_geometry_method') != 'independent_raw_multiview_corner_order':
                raise ValueError('Raw fit lacks independent multi-view camera-order verification; rerun --step fit')
            fit_assets[str(fit_proof)] = file_sha256(fit_proof)
            fit_assets.update({item['path']: item['sha256'] for item in fit['inputs']})
    verify_hashes(fit_assets) if fit_assets else None
    parameters = {name: {date: read_date_calibration(root, date, directory/date/f'{date}.json')
                        for date in dates} for name, directory in profiles.items()}
    parameters = {f'{name}_camera_{order}': {date: (path, camera_direction_payload(value, order))
                  for date,(path,value) in values.items()}
                  for name,values in parameters.items() for order in args.camera_directions}
    index = {'schema': SCHEMA, 'status': 'PREPARING', 'target': args.target,
             'sessions': [s.session_id for s in sources], 'sources': [source_proof(s) for s in sources],
             'date_plan': public_plan(groups), 'date_reviews': {}}
    out.mkdir(parents=True, exist_ok=True)
    write_new(evidence/'REQUEST.json', index)
    lines = ['# 日期级对齐候选：等待人工选择', '',
             '每日期只拟合/选择一组空间参数，同日期所有group/session共享。',
             '选择值就是候选目录名：多日期使用 --alignment-choice \"YYYYMMDD=目录名,YYYYMMDD=目录名\"；不包含日期后的子路径。',
             '每日期仅用一个代表session展示空间候选；各session的时间同步在选定参数后的alignment步骤另行复核。', '']
    for date, group in groups.items():
        child_out = out / date
        child_evidence = evidence / date
        representative = next(s for s in group['sources'] if s.session_id == group['representative'])
        child_parameters = {name: {date: values[date]} for name,values in parameters.items()}
        render_date_candidates(args, root, child_out, group['sources'], [representative],
                               child_parameters, shifts, fit_assets, child_evidence)
        path = child_evidence / 'REVIEW_MANIFEST.json'
        index['date_reviews'][date] = {'manifest': str(path), 'sha256': file_sha256(path),
                                      'representative_session': representative.session_id}
        lines.append(f"- {date}: [{representative.session_id} 候选视频]({date}/REVIEW.md); "
                     f"共享session：{', '.join(s.session_id for s in group['sources'])}")
    index['status'] = 'AWAITING_HUMAN_SELECTION'
    write_new(evidence/'REVIEW_MANIFEST.json', index)
    (evidence/'REVIEW.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if getattr(args, 'auto_select', False):
        print(f'[alignment-review] previews COMPLETE: media={out}; proceeding to independent mask scoring', flush=True)
    else:
        print(f'[alignment-review] STOP: media={out}; review={evidence}/REVIEW.md; '
              f'use --alignment-review {evidence} after human review; no GPU processing', flush=True)
    return out


def render_date_candidates(args, root, out, sources, preview_sources, parameters, shifts, fit_assets, evidence):
    from Data_Process.vision.mocap_camera_alignment.cli import main as bvh_main
    manifest = {'schema': SCHEMA, 'status': 'PREPARING', 'target': '+'.join(s.session_id for s in sources),
                'sessions': [s.session_id for s in sources], 'sources': [source_proof(s) for s in sources],
                'preview_sessions': [s.session_id for s in preview_sources],
                'preview': {'visual_frame': args.visual_frame, 'frame_count': args.frame_count,
                            'stride': args.stride, 'fps': args.fps}, 'candidates': {}}
    out.mkdir(parents=True)
    write_new(evidence/'REQUEST.json', manifest)
    lines = ['# 本日期空间候选（同日所有session共享）', '',
             '固定已独立校核的camera几何，默认仅比较Body_0四方向；只在代表session生成一套候选。',
             '每候选仅一张BVH静态四路图、一个BVH动态四路视频；绑定参数和hash证据集中在本目录。',
             '这不是同日其他session的时间对齐验收，选定后逐session检查时间。',
             '下面的选择值与媒体候选目录名完全一致；多日期运行将各日期选择值用逗号连接。', '']
    for profile, date_parameters in parameters.items():
        for direction in args.directions:
            cal_root = evidence / 'parameters' / profile / direction
            parameter_assets, originals = {}, dict(fit_assets)
            for date, (original, payload) in date_parameters.items():
                value = direction_payload(payload, direction)
                value['date'] = date
                validate_date_payload(value, date)
                # Reuse the fitted file unchanged; store transformed parameters
                # once per spatial hypothesis, shared by all time candidates.
                if value == read(original):
                    cal_root = original.resolve().parents[1]
                    path = original.resolve()
                else:
                    path = cal_root / date / f'{date}.json'
                    write_new(path, value)
                parameter_assets[str(path)] = file_sha256(path)
                originals[str(original.resolve())] = file_sha256(original)
                build_proof = original.parent / 'manifest.json'
                if build_proof.is_file():
                    originals[str(build_proof)] = file_sha256(build_proof)
                    for item in read(build_proof).get('sources', []):
                        originals[item['path']] = item['sha256']
            for shift in shifts:
                tag = format(shift, '.12g').replace('-', 'm').replace('.', 'p').replace('+', '')
                name = f'{profile}_{direction}_t{tag}'
                if name in manifest['candidates']:
                    raise ValueError('Candidate names collide; use distinct shifts')
                candidate_root = out / name
                assets, videos, previews = dict(parameter_assets), [], []
                for source in preview_sources:
                    common = [source.session_id, 'validation', '--media-only', '--project-root', str(root),
                              '--run-dir', str(candidate_root), '--calibration-json',
                              str(cal_root/source.date/f'{source.date}.json'),
                              '--stride', str(args.stride), '--fps', str(args.fps),
                              '--mocap-time-shift', str(shift)]
                    for flag, value in (('--frame-count', args.frame_count), ('--visual-frame', args.visual_frame)):
                        if value is not None:
                            common.extend([flag, str(value)])
                    result = bvh_main(common)
                    if len(result) != 1 or result[0]['session'] != source.session_id or result[0]['date'] != source.date:
                        raise ValueError(f'Overlay session/date coverage mismatch: {source.session_id}')
                    preview = result[0]
                    static, video = Path(preview['static_output']), Path(preview['dynamic_output'])
                    if (cv2.imread(str(static)) is None
                            or decode_video(video) != len(preview['frame_pairs'])):
                        raise ValueError(f'Overlay coverage mismatch: {candidate_root}')
                    for path in (static, video):
                        assets[str(path)] = file_sha256(path)
                    previews.append(preview)
                    videos.append({'session': source.session_id, 'kind': 'bvh', 'path': str(video),
                                   'frames': len(preview['frame_pairs'])})
                    lines.append(f'- 选择值 `{source.date}={name}` / {source.session_id}: [static]({static}) / [dynamic]({video})')
                manifest['candidates'][name] = {'status': 'COMPLETE', 'calibration_root': str(cal_root),
                    'mocap_time_shift': shift, 'direction': direction, 'assets': assets,
                    'original_calibrations': originals, 'videos': videos, 'previews': previews}
                print(f'[alignment-review] date={date} done candidate={name} videos={len(videos)}', flush=True)
    manifest['status'] = 'AWAITING_HUMAN_SELECTION'
    write_new(evidence/'REVIEW_MANIFEST.json', manifest)
    (evidence/'REVIEW.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def bind_selection(project_root, run_dir, review_dir, choice, sessions):
    root, run = Path(project_root).resolve(), Path(run_dir).resolve()
    auto_assets = {}
    if choice is None:
        from Data_Process.vision.alignment_auto import default_choice
        choice, auto_assets = default_choice(root, resolve(root, review_dir))
    review_path = resolve(root, review_dir) / 'REVIEW_MANIFEST.json'
    manifest = read(review_path)
    if manifest.get('schema') != SCHEMA or manifest.get('status') != 'AWAITING_HUMAN_SELECTION':
        raise ValueError('Review is not complete')
    candidate = candidate_for_choice(manifest, choice)
    if not set(sessions).issubset(manifest['sessions']):
        raise ValueError('Target contains sessions absent from the reviewed overlays')
    verify_sources(root, manifest['sources'])
    verify_hashes(candidate['assets'])
    verify_hashes(candidate['original_calibrations'])
    existing = run/'alignment_selection.json'
    if existing.exists():
        selected = load_selection(root, run, sessions, required=True)
        if selected['review_sha256'] != file_sha256(review_path) or selected['choice'] != choice:
            raise ValueError('Run already bound to another alignment; use a new run')
        return selected
    validate_output_path(run, root)
    if run.exists() and any(run.iterdir()):
        raise ValueError('Cannot attach a new alignment to existing outputs; use a new run')
    dates = {s['date'] for s in manifest['sources'] if s['session_id'] in sessions}
    selected_root = run/'alignment_calibration'
    hashes = {}
    for date in sorted(dates):
        original = candidate_calibration_path(candidate, date)
        # Every copied parameter must be among the hashed preview inputs.
        if str(original) not in candidate['assets']:
            raise ValueError('Missing reviewed calibration hash')
        dest = selected_root/date/f'{date}.json'
        write_new(dest, validate_date_payload(read(original), date))
        hashes[str(dest)] = file_sha256(dest)
    selection = {'schema': SCHEMA, 'choice': choice,
                 'confirmation': 'automatic default accepted by proceeding without explicit override' if auto_assets
                                 else 'explicit --alignment-choice after human review',
                 'review_manifest': str(review_path), 'review_sha256': file_sha256(review_path),
                 'calibration_root': str(selected_root), 'calibration_hashes': hashes,
                 'mocap_time_shift': candidate['mocap_time_shift'], 'sessions': list(sessions),
                 'sources': [s for s in manifest['sources'] if s['session_id'] in sessions]}
    if auto_assets:
        selection['automatic_selection_assets'] = auto_assets
    write_new(existing, selection)
    return load_selection(root, run, sessions, required=True)


def load_selection(project_root, run_dir, sessions=None, required=False):
    path = Path(run_dir)/'alignment_selection.json' if run_dir is not None else None
    if path is None or not path.exists():
        if required:
            raise ValueError('Alignment review required before masks/removal: prepare with run_alignment_review.py, '
                             'watch BVH overlays, then specify --alignment-review EVIDENCE_DIR --alignment-choice ID '
                             'in run_preprocessing.py using a new run')
        return None
    payload = read(path)
    if payload.get('schema') != SCHEMA or not payload.get('choice'):
        raise ValueError('Invalid alignment selection')
    if sessions is not None and not set(sessions).issubset(payload['sessions']):
        raise ValueError('Target not covered by alignment selection')
    verify_sources(Path(project_root).resolve(), payload['sources'])
    review_path = Path(payload['review_manifest'])
    verify_hashes({str(review_path): payload['review_sha256']})
    manifest = read(review_path)
    candidate = candidate_for_choice(manifest, payload['choice'])
    if (manifest['status'] != 'AWAITING_HUMAN_SELECTION' or candidate['status'] != 'COMPLETE'
            or payload['mocap_time_shift'] != candidate['mocap_time_shift']
            or not set(payload['sessions']).issubset(manifest['sessions'])):
        raise ValueError('Selection differs from reviewed candidate')
    verify_hashes(candidate['assets'])
    verify_hashes(candidate['original_calibrations'])
    verify_hashes(payload['calibration_hashes'])
    if payload.get('automatic_selection_assets'):
        verify_hashes(payload['automatic_selection_assets'])
        from Data_Process.vision.alignment_auto import default_choice
        choice, _ = default_choice(project_root, review_path.parent)
        if choice != payload['choice']:
            raise ValueError('Automatic default differs from bound choice')
    for source in payload['sources']:
        date = source['date']
        dest = Path(payload['calibration_root'])/date/f'{date}.json'
        original = candidate_calibration_path(candidate, date)
        if str(dest) not in payload['calibration_hashes'] or read(dest) != read(original):
            raise ValueError('Run calibration differs from reviewed parameters')
    return payload


def prepare_and_preview(args):
    """Fit each date once, then render its candidates without another manual gate."""
    if args.calibration_candidate or args.compose_review or args.camera_choices:
        raise ValueError('prepare accepts raw inputs only; use preview for existing fits')
    root = Path(args.project_root).resolve()
    out = resolve(root, args.review_dir)
    fit = out.with_name(out.name + '_fit')
    for path in (out, fit, out.with_name(out.name + '_evidence')):
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}')
    fit_args = argparse.Namespace(**vars(args))
    fit_args.step, fit_args.review_dir = 'fit', str(fit)
    prepare(fit_args)
    preview_args = argparse.Namespace(**vars(args))
    preview_args.step = 'preview'
    preview_args.calibration_candidate = [f'fresh={fit / "fitting/world"}']
    result = prepare(preview_args)
    if args.auto_select:
        from Data_Process.vision.alignment_auto import infer_selection
        infer_selection(root, out.with_name(out.name + '_evidence'), gpu_ids=args.gpu_ids,
                        sample_count=args.auto_sample_count, model_dir=args.sam_model_dir,
                        checkpoint=args.sam_checkpoint)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', help='session/group/+/all')
    parser.add_argument('--step', choices=('inspect','prepare','select','fit','preview','collect'), default='inspect',
                        help='inspect inputs; prepare fits and renders candidates; select saves reviewed parameters')
    parser.add_argument('--representative', action='append', metavar='DATE=SESSION',
                        help='One spatial-review representative per date; default first target session of that date')
    parser.add_argument('--project-root', default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument('--review-dir', required=True, help='New media directory; select instead takes its _evidence directory')
    parser.add_argument('--run-dir', help='select: new processing run receiving the chosen parameters')
    parser.add_argument('--alignment-choice', help='select: DATE=candidate-directory-name, comma-separated for multiple dates')
    parser.add_argument('--auto-select', action='store_true', help='prepare: after previews infer a default from independent person masks')
    parser.add_argument('--auto-sample-count', type=int, default=8, help='Independent sparse frames per date for automatic selection')
    parser.add_argument('--gpu-ids', default='auto', help='Automatic selection uses the first selected GPU')
    parser.add_argument('--max-gpus', type=int, default=1, help='Accepted for shared workflow configuration; sparse review uses one GPU')
    parser.add_argument('--sam-model-dir')
    parser.add_argument('--sam-checkpoint')
    parser.add_argument('--calibration-candidate', action='append', metavar='NAME=ROOT',
                        help='preview: repeat for freshly fitted date/date.json roots from the fit step')
    parser.add_argument('--date-review', action='append', metavar='DATE=DIR',
                        help='collect: combine separately composed date reviews without refitting')
    parser.add_argument('--date-config', action='append', metavar='DATE=JSON',
                        help='Optional explicit Body_0/camera corner hypothesis for raw fitting')
    parser.add_argument('--compose-review', help='Complete review to compose per-camera choices from')
    parser.add_argument('--camera-choices', nargs='+', metavar='camN=CANDIDATE')
    parser.add_argument('--camera-directions', nargs='+', choices=('current','r180','flip_rows','flip_cols'),
                        default=['current'], help='Default fixes independently verified camera geometry; optional explicit diagnostic alternatives')
    parser.add_argument('--directions', nargs='+', choices=tuple(DIRECTIONS), default=list(DIRECTIONS))
    parser.add_argument('--time-shifts', nargs='+', type=float, default=None, help='Default 0.40 for fresh fitting; inherited when composing')
    parser.add_argument('--visual-frame', type=int)
    parser.add_argument('--frame-count', type=int, help='Omit for full reviewed interval per session')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--fps', type=float, default=10.)
    args = parser.parse_args(argv)
    if args.auto_select and args.step != 'prepare':
        parser.error('--auto-select is only valid with --step prepare')
    if args.auto_sample_count < 4:
        parser.error('--auto-sample-count must be at least 4')
    if args.step == 'select':
        if not args.run_dir:
            parser.error('select requires --run-dir')
        root = Path(args.project_root).resolve()
        sources = resolve_target_sources(root, args.target)
        if not sources:
            raise ValueError('No sessions selected')
        run = resolve(root, args.run_dir)
        selected = bind_selection(root, run, args.review_dir, args.alignment_choice,
                                  [source.session_id for source in sources])
        print(f'[select] parameters={selected["calibration_root"]}; selection={run / "alignment_selection.json"}', flush=True)
        return selected
    if args.run_dir or args.alignment_choice:
        parser.error('--run-dir and --alignment-choice are only valid with --step select')
    if args.step == 'prepare':
        return prepare_and_preview(args)
    if args.step == 'inspect':
        from Data_Process.vision.alignment_dates import inspect_target
        return inspect_target(args)
    if args.step == 'collect':
        from Data_Process.vision.alignment_dates import collect_date_reviews
        return collect_date_reviews(args)
    return prepare(args)


if __name__ == "__main__":
    main()
