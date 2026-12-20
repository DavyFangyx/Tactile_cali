"""Compare complete, matched tracking-context runs using decoded pixels.

No production modules are imported. NPZ/video encoding bytes are not used as
pixel equivalence. Every nonexact result remains DIFFERENT until reviewed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def decode(path):
    with Image.open(path) as image:
        image.load()
        return np.asarray(image).copy()


def save_difference(left, right, directory, modality, key_label):
    directory.mkdir(parents=True, exist_ok=True)
    a, b = decode(left), decode(right)
    Image.fromarray(a).save(directory / (modality + '_reference.png'))
    Image.fromarray(b).save(directory / (modality + '_candidate.png'))
    if a.shape == b.shape:
        diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
        # Preserve all nonzero locations visibly, while retaining actual values
        # as a separate uint8 difference image and numeric JSONL statistics.
        Image.fromarray(np.minimum(diff, 255).astype(np.uint8)).save(directory / (modality + '_absolute_difference.png'))
        changed = np.any(a != b, axis=2) if a.ndim == 3 else a != b
        Image.fromarray((changed * 255).astype(np.uint8)).save(directory / (modality + '_changed_pixels.png'))
    (directory / (modality + '_source.json')).write_text(json.dumps({'sample': key_label, 'reference': str(left), 'candidate': str(right)}, ensure_ascii=False, indent=2) + '\n')


def pixels(left, right, mask=False):
    a = decode(left)
    b = a if Path(left).resolve() == Path(right).resolve() else decode(right)
    if a.shape != b.shape or a.dtype != b.dtype:
        return {'exact': False, 'shape_or_dtype_mismatch': [list(a.shape), list(b.shape), str(a.dtype), str(b.dtype)]}
    difference = np.abs(a.astype(np.int32) - b.astype(np.int32))
    result = {'exact': bool(np.array_equal(a, b)), 'changed_components': int(np.count_nonzero(a != b)), 'max_abs': int(difference.max()) if difference.size else 0, 'mean_abs': float(difference.mean()) if difference.size else 0.0}
    if mask:
        foreground_a, foreground_b = a != 0, b != 0
        union = int(np.count_nonzero(foreground_a | foreground_b))
        result.update(iou=float(np.count_nonzero(foreground_a & foreground_b) / union) if union else 1.0, codes_expected=np.unique(a).tolist(), codes_actual=np.unique(b).tolist())
    return result


def key(row):
    return int(row['camera']), int(row['visual_frame'])


def indexed(rows):
    result = {key(r): r for r in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate observation keys')
    return result


def compare(root, reference, candidate, output, selected_sessions=None, comparison_kind='fixed_context', allow_pending_removal_manifest=False):
    root, reference, candidate, output = map(lambda p: Path(p).resolve(), (root, reference, candidate, output))
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    old_state = json.loads((reference / 'RUN_MANIFEST.json').read_text())
    new_state = json.loads((candidate / 'RUN_MANIFEST.json').read_text())
    sessions = old_state['sessions']
    if set(sessions) != set(new_state['sessions']):
        raise ValueError('run session sets differ')
    if selected_sessions:
        if not set(selected_sessions).issubset(sessions):
            raise ValueError('requested comparison session outside run')
        sessions = [s for s in sessions if s in selected_sessions]
    results, failures, summaries, first_differences, calibrations = [], [], [], {}, {}
    for session in sessions:
        base = Path('mocap_camera_alignment') / session / 'from_bvh'
        old_train, new_train = [json.loads((r / base / 'train_manifest.json').read_text()) for r in (reference, candidate)]
        if old_train['date'] != new_train['date']:
            raise ValueError('date mismatch')
        date = old_train['date']
        if date not in calibrations:
            matrices = [json.loads((r / 'alignment_calibration' / date / (date + '.json')).read_text()) for r in (reference, candidate)]
            fields = {}
            for camera in ('cam1', 'cam2', 'cam3', 'cam4'):
                for field in ('K', 'D', 'R', 't'):
                    a, b = [np.asarray(m['cameras'][camera][field], dtype=float) for m in matrices]
                    fields[camera + '/' + field] = {'exact': bool(np.array_equal(a, b)), 'max_abs': float(np.max(np.abs(a - b))) if a.shape == b.shape else None, 'shape_expected': list(a.shape), 'shape_actual': list(b.shape)}
            for field in ('R', 't', 'input_scale'):
                a, b = [np.asarray(m['mocap_raw_to_checkerboard_world'][field], dtype=float) for m in matrices]
                fields['mocap_bridge/' + field] = {'exact': bool(np.array_equal(a, b)), 'max_abs': float(np.max(np.abs(a - b)))}
            calibrations[date] = {'classification': 'raw_calibration_refit' if comparison_kind == 'fresh_calibration' else 'fixed_context_parameters', 'fields': fields}
        old_frames, new_frames = [indexed(read_csv(r / base / 'training_data/frames.csv')) for r in (reference, candidate)]
        if set(old_frames) != set(new_frames):
            failures.append({'session': session, 'field': 'frame_keys', 'missing': sorted(set(old_frames) - set(new_frames)), 'extra': sorted(set(new_frames) - set(old_frames))})
        old_mask, new_mask = [indexed(read_csv(r / 'rgb_human_masks' / session / 'masks_index.csv')) for r in (reference, candidate)]
        if set(old_mask) != set(old_frames) or set(new_mask) != set(new_frames):
            failures.append({'session': session, 'field': 'mask_frame_keys'})
        masks = [json.loads((r / 'rgb_human_masks' / session / 'segmentation_manifest.json').read_text()) for r in (reference, candidate)]
        tracked_context = ('prompt', 'conf', 'clip_frame_count', 'clip_init_search', 'postprocess', 'min_area_ratio', 'max_area_ratio', 'model_dir', 'checkpoint')
        context_diff = {k: [masks[0].get(k), masks[1].get(k)] for k in tracked_context if masks[0].get(k) != masks[1].get(k)}
        if context_diff:
            failures.append({'session': session, 'field': 'tracking_context', 'differences': context_diff})
        contracts = [json.loads((r / 'marker_removal/method_1_offset/deepfillv2' / session / 'run_contract.json').read_text()) for r in (reference, candidate)]
        manifest_paths = [r / 'marker_removal/method_1_offset/deepfillv2' / session / 'manifest.json' for r in (reference, candidate)]
        pending_manifest = not all(p.is_file() for p in manifest_paths)
        if pending_manifest and not allow_pending_removal_manifest:
            raise ValueError('Removal global manifest pending; explicit completed-camera receipt mode is required')
        removal_diff = {}
        if not pending_manifest:
            removal_contexts = [json.loads(p.read_text()) for p in manifest_paths]
            removal_diff = {k: [removal_contexts[0].get(k), removal_contexts[1].get(k)] for k in ('method', 'inpainting') if removal_contexts[0].get(k) != removal_contexts[1].get(k)}
            batches = [r['execution']['batch_size'] for r in removal_contexts]
            if batches[0] != batches[1]:
                removal_diff['batch_size'] = batches
        else:
            # Camera outputs commit before the producer writes its global
            # manifest. Compare the already frozen algorithm settings directly;
            # final run acceptance still requires the completed global manifest.
            fields = ('batch_size', 'checkpoint', 'blend_feather_px', 'roi_pad_px', 'roi_min_size_px', 'roi_max_size_px', 'roi_merge_distance_px', 'method', 'bright_threshold', 'edge_distance_px', 'high_residual_threshold', 'stride', 'frame_count', 'visual_frame', 'mocap_time_shift_s')
            for field in fields:
                values = [c['settings'].get(field) for c in contracts]
                if values[0] != values[1]:
                    removal_diff['contract/' + field] = values
            expected_per_camera = len(old_frames) // 4
            for camera in (1, 2, 3, 4):
                receipt = candidate / 'marker_removal/method_1_offset/deepfillv2' / session / f'camera_{camera}/resume.json'
                actual_receipts = json.loads(receipt.read_text())
                if len(actual_receipts) != expected_per_camera:
                    raise ValueError(f'Camera {camera} receipt coverage is incomplete: {len(actual_receipts)} != {expected_per_camera}')
        checkpoints = [{p: digest for p, digest in c['inputs'].items() if Path(p).suffix in ('.pth', '.pt', '.safetensors')} for c in contracts]
        if checkpoints[0] != checkpoints[1]:
            removal_diff['checkpoint_hashes'] = checkpoints
        if removal_diff:
            failures.append({'session': session, 'field': 'removal_context', 'differences': removal_diff})
        old_receipts = {camera: json.loads((reference / 'marker_removal/method_1_offset/deepfillv2' / session / f'camera_{camera}/resume.json').read_text()) for camera in (1, 2, 3, 4)}
        for observation in sorted(set(old_frames) & set(new_frames)):
            camera, frame = observation
            old, new = old_frames[observation], new_frames[observation]
            item = {'date': date, 'session': session, 'camera': camera, 'visual_frame': frame}
            item['time_exact'] = {k: float(old[k]) == float(new[k]) for k in ('visual_time_s', 'mocap_frame')}
            oldraw, newraw = root / old['image_path'], root / new['image_path']
            item['source_image_path_exact'] = oldraw.resolve() == newraw.resolve()
            item['source_image_sha_exact'] = sha(oldraw) == sha(newraw)
            item['raw_rgb'] = pixels(oldraw, newraw)
            om, nm = old_mask.get(observation), new_mask.get(observation)
            if om is None or nm is None:
                item['error'] = 'missing mask observation'
                results.append(item)
                continue
            item['human_mask'] = pixels(root / om['mask_path'], root / nm['mask_path'], True)
            boxkeys = ('bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2')
            a, b = [np.asarray([float(row[k]) for k in boxkeys]) for row in (om, nm)]
            item['bbox'] = {'exact': bool(np.array_equal(a, b)), 'max_abs': float(np.max(np.abs(a - b))), 'expected': a.tolist(), 'actual': b.tolist()}
            stem_old, stem_new = [f'frame{frame}_{Path(r["image_path"]).stem}' for r in (old, new)]
            repair_relative = Path('marker_removal/method_1_offset/deepfillv2') / session / f'camera_{camera}'
            receipt = old_receipts[camera][stem_old]
            item['reference_receipt_unchanged'] = {
                'raw_rgb': sha(oldraw) == receipt['inputs']['image_sha256'],
                'human_mask': sha(root / om['mask_path']) == receipt['inputs']['human_mask_sha256'],
                'repair_mask': sha(reference / repair_relative / 'masks' / (stem_old + '.png')) == receipt['mask_sha256'],
                'repaired_rgb': sha(reference / repair_relative / 'deepfillv2' / (stem_old + '.jpg')) == receipt['rgb_sha256']}
            item['repair_mask'] = pixels(reference / repair_relative / 'masks' / (stem_old + '.png'), candidate / repair_relative / 'masks' / (stem_new + '.png'), True)
            item['repaired_rgb'] = pixels(reference / repair_relative / 'deepfillv2' / (stem_old + '.jpg'), candidate / repair_relative / 'deepfillv2' / (stem_new + '.jpg'))
            item['exact'] = item['source_image_path_exact'] and item['source_image_sha_exact'] and all(item['reference_receipt_unchanged'].values()) and all(item['time_exact'].values()) and all(item[k]['exact'] for k in ('raw_rgb', 'human_mask', 'bbox', 'repair_mask', 'repaired_rgb'))
            results.append(item)
            paths = {'raw_rgb': (oldraw, newraw), 'human_mask': (root / om['mask_path'], root / nm['mask_path']), 'repair_mask': (reference / repair_relative / 'masks' / (stem_old + '.png'), candidate / repair_relative / 'masks' / (stem_new + '.png')), 'repaired_rgb': (reference / repair_relative / 'deepfillv2' / (stem_old + '.jpg'), candidate / repair_relative / 'deepfillv2' / (stem_new + '.jpg'))}
            for modality, pair in paths.items():
                if not item[modality]['exact'] and modality not in first_differences:
                    sample = {'date': date, 'session': session, 'camera': camera, 'visual_frame': frame}
                    save_difference(*pair, output / 'first_differences', modality, sample)
                    first_differences[modality] = sample
            if not item['bbox']['exact'] and 'bbox' not in first_differences:
                sample = {'date': date, 'session': session, 'camera': camera, 'visual_frame': frame, 'bbox': item['bbox']}
                first_differences['bbox'] = sample
                save_difference(oldraw, newraw, output / 'first_differences', 'bbox_rgb', sample)
            if len(results) % 50 == 0:
                print('compared observations', len(results), flush=True)
        oldj, newj = [read_csv(r / base / 'training_data/joints_3d_world.csv') for r in (reference, candidate)]
        jointkey = lambda r: (int(r['visual_frame']), r['joint'])
        aj, bj = {jointkey(r): r for r in oldj}, {jointkey(r): r for r in newj}
        jointdiff, joint_max = [], {k: 0. for k in ('visual_time_s', 'mocap_frame', 'x_world', 'y_world', 'z_world')}
        if len(aj) != len(oldj) or len(bj) != len(newj) or set(aj) != set(bj):
            failures.append({'session': session, 'field': 'bvh23_keys'})
        else:
            for k in sorted(aj):
                for field in ('visual_time_s', 'mocap_frame', 'x_world', 'y_world', 'z_world'):
                    joint_max[field] = max(joint_max[field], abs(float(aj[k][field]) - float(bj[k][field])))
                    if float(aj[k][field]) != float(bj[k][field]):
                        jointdiff.append({'key': k, 'field': field, 'expected': aj[k][field], 'actual': bj[k][field]})
        current = [r for r in results if r['session'] == session]
        summaries.append({'session': session, 'date': date, 'observations': len(current), 'logical_frames': len({r['visual_frame'] for r in current}), 'nonexact_observations': sum(not r.get('exact', False) for r in current), 'nonexact_by_modality': {k: sum(not r.get(k, {}).get('exact', False) for r in current) for k in ('raw_rgb', 'human_mask', 'bbox', 'repair_mask', 'repaired_rgb')}, 'joint_rows_expected': len(oldj), 'joint_rows_actual': len(newj), 'joint_numeric_differences': len(jointdiff), 'joint_max_abs_difference': joint_max, 'joint_difference_examples': jointdiff[:20], 'tracking_context_differences': context_diff, 'removal_context_differences': removal_diff, 'removal_manifest_pending_during_camera_receipt_comparison': pending_manifest, 'human_mask_min_iou': min((r['human_mask']['iou'] for r in current if 'iou' in r.get('human_mask', {})), default=None), 'repair_mask_min_iou': min((r['repair_mask']['iou'] for r in current if 'iou' in r.get('repair_mask', {})), default=None)})
    with (output / 'observations.jsonl').open('w') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    calibration_exact = all(v['exact'] for date in calibrations.values() for v in date['fields'].values())
    status = 'EXACT' if not failures and calibration_exact and all(r.get('exact') for r in results) and all(not r['joint_numeric_differences'] for r in summaries) else 'DIFFERENT'
    report = {'status': status, 'comparison_kind': comparison_kind, 'calibration_comparison': calibrations, 'first_differences': first_differences, 'reference_run': str(reference), 'candidate_run': str(candidate), 'run_manifest_sha256': {'reference': sha(reference / 'RUN_MANIFEST.json'), 'candidate': sha(candidate / 'RUN_MANIFEST.json')}, 'production_imports': False, 'sessions': summaries, 'failures': failures, 'policy': 'No numerical/pixel tolerance automatically grants PASS; GPU nondeterminism must be reproduced and reviewed. JPEG decoded differences are distinct from archive/file encoding bytes.'}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))
    return status != 'EXACT'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sessions', nargs='+', help='Explicit subset, primarily for comparator self-checks')
    p.add_argument('--comparison-kind', choices=('fixed_context', 'fresh_calibration'), default='fixed_context')
    p.add_argument('--allow-pending-removal-manifest', action='store_true', help='Compare completed camera receipts before producer global manifest, then require a final context check separately')
    a = p.parse_args()
    raise SystemExit(compare(a.project_root, a.reference_run, a.candidate_run, a.output, a.sessions, a.comparison_kind, a.allow_pending_removal_manifest))
