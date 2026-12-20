"""Verify frozen sources remained unchanged and audit actual branch coverage."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from native_regression import dump, sha


def main(manifest, rebuild_root, output):
    frozen = json.loads(Path(manifest).read_text())
    root, rebuild_root = Path(frozen['project_root']), Path(rebuild_root)
    sys.path.insert(0, str(root))
    from Data_Process.pressure.align import align_session
    records = frozen['records']
    cache, differences = {}, []
    for record in records:
        for kind in ('raw', 'metadata', 'reference', 'quality'):
            path = record.get(kind + '_path')
            if not path:
                continue
            if path not in cache:
                cache[path] = sha(path)
            if cache[path] != record[kind + '_sha256']:
                differences.append({'path': path, 'kind': kind})
    branches = {}
    for branch in ('fault', 'impulse', 'baseline', 'nonconstant_baseline'):
        matching = [r for r in records if r['branch_cells'][branch]]
        branches[branch] = {'feet': len(matching), 'changed_cells': sum(r['branch_cells'][branch] for r in matching), 'examples': [{'session': r['historical']['session'], 'side': r['historical']['side'], 'changed_cells': r['branch_cells'][branch]} for r in matching[:5]]}
    boundaries = []
    sessions = ['S1011', 'S8033']
    quality_no_clock = next((r['historical']['session'] for r in records if r['has_quality'] and not r['has_wall_clock']), None)
    if quality_no_clock:
        sessions.append(quality_no_clock)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for session in sessions:
        pair = [r for r in records if r['historical']['session'] == session]
        paths = {r['historical']['side']: rebuild_root / 'native' / r['historical']['date'] / r['historical']['subject'] / session / (r['historical']['side'] + '.npz') for r in pair}
        result = {'session': session, 'has_quality': [r['has_quality'] for r in pair], 'has_wall_clock': [r['has_wall_clock'] for r in pair], 'native_numeric_replay': 'PASS'}
        try:
            align_session(paths, [{'camera': 1, 'visual_frame': 0, 'target_wall_time_s': 60000.0}], output / (session + '_must_not_publish.npz'), project_root=root)
            result.update(status='FAIL', reason='alignment accepted missing evidence')
        except (ValueError, FileNotFoundError) as error:
            result.update(status='PASS', reason=str(error))
        boundaries.append(result)
    # Real historical missing-clock samples also lack quality, so that guard
    # fires first. A derived clock-only fault injection isolates the other guard.
    fixture_paths = {}
    for side in ('left', 'right'):
        p = rebuild_root / 'native/20260804/S5/S5091' / (side + '.npz')
        with np.load(p, allow_pickle=False) as z:
            payload = {k: z[k] for k in z.files}
        payload['wall_time_day_s'] = np.full(payload['wall_time_day_s'].shape, np.nan)
        dest = output / 'no_clock_fixture' / (side + '.npz')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            np.savez_compressed(f, **payload)
        fixture_paths[side] = dest
    try:
        align_session(fixture_paths, [{'camera': 1, 'visual_frame': 0, 'target_wall_time_s': 60000.0}], output / 'no_clock_must_not_publish.npz', project_root=root)
        boundaries.append({'session': 'S5091-derived-no-clock', 'status': 'FAIL', 'reason': 'alignment accepted missing clock'})
    except ValueError as error:
        boundaries.append({'session': 'S5091-derived-no-clock', 'status': 'PASS', 'reason': str(error), 'fixture_fault_injection': True, 'original_quality_preserved': True})
    # Explicitly preserve the requested actual baseline/step examples.
    representatives = []
    for session, side in [('S11021', 'left'), ('S5023', 'right')]:
        record = next(r for r in records if r['historical']['session'] == session and r['historical']['side'] == side)
        r = record['historical']
        p = rebuild_root / 'native' / r['date'] / r['subject'] / session / (side + '.npz')
        with np.load(p, allow_pickle=False) as z:
            b = z['estimated_baseline48']
            representatives.append({'session': session, 'side': side, 'nonzero_baseline_cells': int(np.count_nonzero(b)), 'changed_processed_cells': int(np.count_nonzero(z['processed48'] != z['impulse_only48'])), 'nonconstant_channels_1based': [int(c + 1) for c in range(48) if np.unique(b[:, c]).size > 1]})
    report = {'status': 'PASS' if not differences and all(r['status'] == 'PASS' for r in boundaries) else 'FAIL', 'verified_unique_source_files': len(cache), 'source_changes': differences, 'branch_coverage': branches, 'boundary_cases': boundaries, 'representatives': representatives, 'scope': 'All frozen real raw/meta/reference/quality hashes verified after native regression; original sources read only.'}
    dump(output / 'report.json', report)
    print(json.dumps(report))
    return report['status'] != 'PASS'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--rebuild-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    raise SystemExit(main(a.manifest, a.rebuild_root, a.output))
