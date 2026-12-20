"""Finalize reused session comparisons only after formal visual stages commit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(reference, candidate, output):
    reference, candidate, output = map(lambda p: Path(p).resolve(), (reference, candidate, output))
    old_state, new_state = [read(p / 'RUN_MANIFEST.json') for p in (reference, candidate)]
    sessions = old_state['sessions']
    failures, expected_keys, observed_keys, reports, final_contexts, identities = [], set(), [], [], [], []
    if set(sessions) != set(new_state['sessions']):
        failures.append('Producer session set differs from reference')
    for stage in ('bvh', 'masks', 'removal', 'pressure_native', 'pressure_aligned'):
        if new_state['stages'].get(stage, {}).get('status') != 'COMPLETE':
            raise ValueError('Producer process stage has not committed: ' + stage)
    if not new_state.get('coverage_complete'):
        raise ValueError('Producer process coverage is incomplete')
    all_observations = []
    for sid in sessions:
        part = output / 'parts' / sid
        report = read(part / 'report.json')
        reports.append(report)
        if Path(report['reference_run']) != reference or Path(report['candidate_run']) != candidate:
            failures.append('Shard source identity mismatch: ' + sid)
        if report['status'] != 'EXACT' or report['failures']:
            failures.append('Shard is nonexact: ' + sid)
        for summary in report['sessions']:
            if summary['tracking_context_differences'] or summary['removal_context_differences']:
                failures.append('Shard context is nonexact: ' + sid)
        projection = read(part / 'projection_comparison.json')
        if projection['status'] != 'EXACT':
            failures.append('Projection numeric comparison is nonexact: ' + sid)
        training = Path('mocap_camera_alignment') / sid / 'from_bvh'
        date = read(reference / training / 'train_manifest.json')['date']
        with (reference / training / 'training_data/frames.csv').open(encoding='utf-8-sig', newline='') as f:
            expected_keys.update((date, sid, int(row['camera']), int(row['visual_frame'])) for row in csv.DictReader(f))
        observations = [json.loads(line) for line in (part / 'observations.jsonl').read_text().splitlines()]
        sealed = read(part / 'output_identity.json')
        if sealed['status'] != 'SEALED_REFERENCE_BYTE_EXACT' or sha(part / 'report.json') != sealed['part_report_sha256'] or sha(part / 'observations.jsonl') != sealed['observations_sha256']:
            failures.append('Reused comparison identity differs: ' + sid)
        identity_changes = []
        for group in ('receipt_hashes', 'metadata_hashes'):
            for name, expected in sealed[group].items():
                if sha(Path(name)) != expected:
                    identity_changes.append(name)
        output_records = [json.loads(line) for line in (part / 'output_identity.jsonl').read_text().splitlines()]
        for record in output_records:
            if sha(Path(record['path'])) != record['actual_sha256']:
                identity_changes.append(record['path'])
        if identity_changes:
            failures.append('Producer outputs changed after decoded comparison: ' + sid)
        identities.append({'session': sid, 'status': 'UNCHANGED' if not identity_changes else 'CHANGED', 'verified_output_hashes': len(output_records), 'verified_receipt_and_metadata_hashes': len(sealed['receipt_hashes']) + len(sealed['metadata_hashes']), 'changes': identity_changes})
        all_observations.extend(observations)
        observed_keys.extend((r['date'], r['session'], r['camera'], r['visual_frame']) for r in observations)
        if any(not r.get('exact') for r in observations):
            failures.append('Nonexact decoded observation: ' + sid)
        with (candidate / 'rgb_human_masks' / sid / 'masks_index.csv').open(encoding='utf-8-sig', newline='') as f:
            current_index = {(int(r['camera']), int(r['visual_frame'])): r for r in csv.DictReader(f)}
        for observation in observations:
            row = current_index[observation['camera'], observation['visual_frame']]
            if [float(row[k]) for k in ('bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2')] != observation['bbox']['actual']:
                failures.append('BBox metadata changed since compared result: ' + sid)
                break
        for name in ('frames.csv', 'joints_3d_world.csv', 'projections_2d.csv'):
            if sha(reference / training / 'training_data' / name) != sha(candidate / training / 'training_data' / name):
                failures.append('Current training CSV archive differs from exact reference: ' + sid + '/' + name)
        maskfiles = [r / 'rgb_human_masks' / sid / 'segmentation_manifest.json' for r in (reference, candidate)]
        maskmanifests = [read(p) for p in maskfiles]
        tracking = ('model_dir', 'checkpoint', 'prompt', 'conf', 'clip_frame_count', 'clip_init_search', 'postprocess', 'min_area_ratio', 'max_area_ratio')
        maskdiff = {k: [m.get(k) for m in maskmanifests] for k in tracking if maskmanifests[0].get(k) != maskmanifests[1].get(k)}
        paths = [r / 'marker_removal/method_1_offset/deepfillv2' / sid / 'manifest.json' for r in (reference, candidate)]
        manifests = [read(p) for p in paths]
        removal_diff = {k: [m[k] for m in manifests] for k in ('method', 'inpainting') if manifests[0][k] != manifests[1][k]}
        if manifests[0]['execution']['batch_size'] != manifests[1]['execution']['batch_size']:
            removal_diff['batch_size'] = [m['execution']['batch_size'] for m in manifests]
        if maskdiff or removal_diff:
            failures.append('Final formal context mismatch: ' + sid)
        final_contexts.append({'session': sid, 'formal_manifests_present': True, 'tracking_differences': maskdiff, 'removal_differences': removal_diff, 'manifest_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in maskfiles + paths}})
    if len(set(observed_keys)) != len(observed_keys) or set(observed_keys) != expected_keys:
        failures.append('Global observation coverage missing, extra or duplicated')
    combined = {'status': 'EXACT' if not failures else 'DIFFERENT', 'scope': 'Fixed-context complete-interval visual regression. Pressure and full-pipeline acceptance are separately validated by main.', 'reference_run': str(reference), 'candidate_run': str(candidate), 'expected_observations': len(expected_keys), 'compared_observations': len(observed_keys), 'session_reports_reused': True, 'reused_result_output_identity_checks': identities, 'producer_status_at_finalize': new_state['status'], 'producer_visual_stages': {k: new_state['stages'].get(k, {}).get('status') for k in ('bvh', 'masks', 'removal')}, 'formal_context_checks': final_contexts, 'sessions': [s for r in reports for s in r['sessions']], 'projection_comparison': {'sessions': [s for sid in sessions for s in read(output / 'parts' / sid / 'projection_comparison.json')['sessions']]}, 'first_differences': {r['sessions'][0]['session']: r['first_differences'] for r in reports if r['first_differences']}, 'failures': failures}
    target = output / 'report.json'
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + '\n')
    with (output / 'observations.jsonl').open('x') as f:
        for row in all_observations:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'status': combined['status'], 'expected': len(expected_keys), 'compared': len(observed_keys), 'failures': failures}))
    return combined['status'] != 'EXACT'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    raise SystemExit(main(a.reference_run, a.candidate_run, a.output))
