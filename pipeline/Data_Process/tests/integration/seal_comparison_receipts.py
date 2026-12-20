"""Bind a completed decoded comparison to current receipt/output archive hashes.

No image decoding is repeated. Exact reference archive bytes independently
connect current outputs to the already checked historical expected pixels.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(reference, candidate, part, session):
    reference, candidate, part = map(lambda p: Path(p).resolve(), (reference, candidate, part))
    report = json.loads((part / 'report.json').read_text())
    if report['status'] != 'EXACT' or [r['session'] for r in report['sessions']] != [session]:
        raise ValueError('seal requires the exact completed session comparison')
    target = part / 'output_identity.json'
    if target.exists():
        raise FileExistsError(target)
    receipt_hashes, rows, differences = {}, [], []
    relative = Path('marker_removal/method_1_offset/deepfillv2') / session
    for camera in (1, 2, 3, 4):
        paths = [root / relative / f'camera_{camera}/resume.json' for root in (reference, candidate)]
        packs = [json.loads(p.read_text()) for p in paths]
        receipt_hashes.update({str(p): sha(p) for p in paths})
        if set(packs[0]) != set(packs[1]):
            differences.append({'camera': camera, 'reason': 'receipt key sets differ'})
        for stem in sorted(set(packs[0]) & set(packs[1])):
            old, new = [p[stem] for p in packs]
            sources = {
                'raw_rgb': (Path(new['inputs']['image']), old['inputs']['image_sha256'], new['inputs']['image_sha256']),
                'human_mask': (Path(new['inputs']['human_mask']), old['inputs']['human_mask_sha256'], new['inputs']['human_mask_sha256']),
                'repair_mask': (candidate / relative / f'camera_{camera}/masks/{stem}.png', old['mask_sha256'], new['mask_sha256']),
                'repaired_rgb': (candidate / relative / f'camera_{camera}/deepfillv2/{stem}.jpg', old['rgb_sha256'], new['rgb_sha256'])}
            for role, (path, expected, recorded) in sources.items():
                digest = sha(path)
                row = {'camera': camera, 'stem': stem, 'role': role, 'path': str(path), 'actual_sha256': digest, 'reference_receipt_sha256': expected, 'candidate_receipt_sha256': recorded, 'reference_byte_exact': digest == expected, 'candidate_receipt_verified': digest == recorded}
                rows.append(row)
                if not row['reference_byte_exact'] or not row['candidate_receipt_verified']:
                    differences.append({'camera': camera, 'stem': stem, 'role': role, 'reason': 'archive hash identity differs'})
    metadata = []
    for root in (reference, candidate):
        metadata.extend([root / 'rgb_human_masks' / session / 'masks_index.csv', root / 'rgb_human_masks' / session / 'segmentation_manifest.json', root / 'mocap_camera_alignment' / session / 'from_bvh/train_manifest.json'])
        metadata.extend((root / 'mocap_camera_alignment' / session / 'from_bvh/training_data').glob('*.csv'))
    with (part / 'output_identity.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    sealed = {'status': 'SEALED_REFERENCE_BYTE_EXACT' if not differences else 'UNRESOLVED', 'session': session, 'compared_observations': report['sessions'][0]['observations'], 'hash_records': len(rows), 'part_report_sha256': sha(part / 'report.json'), 'observations_sha256': sha(part / 'observations.jsonl'), 'receipt_hashes': receipt_hashes, 'metadata_hashes': {str(p): sha(p) for p in metadata}, 'differences': differences, 'basis': 'Current candidate raw/mask/repair/RGB archive hashes equal both producer receipts and historical reference receipt hashes. Historical expected pixels/receipt hashes were checked in decoded comparison; no PIL decode repeated.'}
    target.write_text(json.dumps(sealed, indent=2) + '\n')
    print(json.dumps({'status': sealed['status'], 'observations': sealed['compared_observations'], 'hash_records': len(rows), 'differences': len(differences)}))
    return bool(differences)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--part', type=Path, required=True)
    p.add_argument('--session', required=True)
    a = p.parse_args()
    raise SystemExit(main(a.reference_run, a.candidate_run, a.part, a.session))
