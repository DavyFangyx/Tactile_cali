"""Independent S5091 sampling-grid and offset-only diagnostic, no lag modules.

External facts are a read-only historical reference, never a production input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

FACTS = Path('/data/fangyuxuan/projects/gait/AnysoleWorkspace/shared/facts/sessions/cam3/20260804/S5/S5091')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nearest(times, targets):
    """Brute-force oracle, independent of production searchsorted code."""
    times, targets = np.asarray(times), np.asarray(targets)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError('oracle requires finite, ordered, nonempty times')
    # Duplicate times are retained in source row space. The first exact row
    # wins; just after that timestamp the last duplicate is the left neighbour.
    result = []
    for target in targets:
        greater_equal = np.flatnonzero(times >= target)
        if not greater_equal.size:
            result.append(len(times) - 1)
            continue
        right = int(greater_equal[0])
        if right == 0:
            result.append(0)
            continue
        left = right - 1
        result.append(left if abs(times[left] - target) <= abs(times[right] - target) else right)
    return np.asarray(result, dtype=np.int64)


def expected(native, targets, side, epoch):
    times = native['wall_time_day_s']
    vi = nearest(times, targets)
    raw = native[side + '_raw_t_us']
    real = np.flatnonzero(np.isfinite(raw))
    qt = epoch + raw[real] / 1e6
    qi = real[nearest(qt, targets)]
    fake = native[side + '_fake'][qi].astype(np.uint8).copy()
    original_fake = native[side + '_fake']
    # For each target, look for a fake quality row between its bounding real rows.
    for i, target in enumerate(targets):
        before = real[qt <= target]
        after = real[qt >= target]
        if before.size and after.size:
            lo, hi = int(before[-1]), int(after[0])
            if hi > lo + 1 and original_fake[lo + 1:hi].any():
                fake[i] = 1
        elif not before.size and original_fake[:real[0]].any():
            fake[i] = 1
        elif not after.size and original_fake[real[-1] + 1:].any():
            fake[i] = 1
    return {'values': native['processed48'][vi], 'value_idx': vi, 'quality_idx': qi,
            'valid': native[side + '_valid'][qi], 'fake': fake,
            'out_of_span': (targets < times[0]) | (targets > times[-1])}


def both(native, targets, epoch):
    result = {side: expected(native[side], targets, side, epoch) for side in ('left', 'right')}
    result['fake'] = np.maximum(result['left']['fake'], result['right']['fake']).astype(np.uint8)
    result['valid'] = np.minimum(np.minimum(result['left']['valid'], result['right']['valid']), 1 - result['fake']).astype(np.uint8)
    return result


def main(root, native_root, output):
    root, native_root, output = Path(root), Path(native_root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    facts_meta = json.loads((FACTS / 'session.json').read_text())
    with np.load(FACTS / 'frames.npz', allow_pickle=False) as z:
        oldframes = {k: z[k] for k in z.files}
    with np.load(FACTS / 'pressure_48.npz', allow_pickle=False) as z:
        oldpressure = {k: z[k] for k in z.files}
    native = {}
    source_hashes = {}
    for side in ('left', 'right'):
        p = native_root / '20260804/S5/S5091' / (side + '.npz')
        with np.load(p, allow_pickle=False) as z:
            native[side] = {k: z[k] for k in z.files}
        source_hashes[str(p)] = sha(p)
    reviewed = root / 'AlignReviews_csv/S5091.csv'
    with reviewed.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    start = next(r for r in rows if r['标记'] == 'start')
    end = next(r for r in rows if r['标记'] == 'end')
    f0, f1 = int(start['视觉帧']), int(end['视觉帧'])
    v0, v1 = float(start['视觉时间(s)']), float(end['视觉时间(s)'])
    vf = np.arange(f0, f1 + 1)
    visual = v0 + (vf - f0) / (f1 - f0) * (v1 - v0)
    old_offset, new_offset = float(facts_meta['offset_s']), float(start['偏移量(s)'])
    old_shift, new_shift = 0.0, 0.4
    provenance = facts_meta['pressure_provenance']
    origin, epoch = float(provenance['video_frame0_wall_s']), float(provenance['pressure_epoch_wall_s'])
    camera_path = root / '1_Data/20260804/S5' / str(Path(start['cam3_路径'].replace('\\', '/')).parent.name) / '3'
    first_image = sorted(camera_path.glob('*.jpg'))[0]
    match = re.search(r'_(\d{2})(\d{2})(\d{2}\.\d+)\.', first_image.name)
    if match is None:
        raise ValueError('cannot parse camera origin: ' + first_image.name)
    actual_origin = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
    if actual_origin != origin:
        raise ValueError('facts camera origin differs from raw first image')
    oldtargets = origin + np.arange(len(oldframes['frame_id']), dtype=np.float64) / float(facts_meta['fps'])
    newtargets = actual_origin + visual
    legacy, new = both(native, oldtargets, epoch), both(native, newtargets, epoch)
    # Implementation under test is called only after all independent expected
    # rows, flags and values have been calculated from the native inputs.
    sys.path.insert(0, str(root))
    from Data_Process.pressure.align import align_session
    production_checks = {}
    native_paths = {side: native_root / '20260804/S5/S5091' / (side + '.npz') for side in ('left', 'right')}
    for name, targets, frameids, oracle in (('legacy', oldtargets, oldframes['frame_id'], legacy), ('new', newtargets, vf, new)):
        destination = output / (name + '_aligned.npz')
        observations = [{'camera': 3, 'visual_frame': int(frame), 'target_wall_time_s': float(target)} for frame, target in zip(frameids, targets)]
        align_session(native_paths, observations, destination, project_root=root)
        with np.load(destination, allow_pickle=False) as z:
            checks = {'valid': bool(np.array_equal(z['valid'], oracle['valid'])), 'fake': bool(np.array_equal(z['fake'], oracle['fake']))}
            for side in ('left', 'right'):
                for actualkey, expectedkey in ((side + '48', 'values'), (side + '_value_row0', 'value_idx'), (side + '_quality_row0', 'quality_idx'), (side + '_fake', 'fake'), (side + '_valid', 'valid')):
                    checks[actualkey] = bool(np.array_equal(z[actualkey], oracle[side][expectedkey]))
            production_checks[name] = checks
    replay = {}
    for side in ('left', 'right'):
        cast = legacy[side]['values'].astype(oldpressure[side + '48'].dtype)
        replay[side] = {'exact_after_declared_float32_cast': bool(np.array_equal(cast, oldpressure[side + '48'])), 'changed_cells': int(np.count_nonzero(cast != oldpressure[side + '48'])), 'max_absolute_difference': float(np.max(np.abs(cast - oldpressure[side + '48'])))}
    replay['valid_exact'] = bool(np.array_equal(legacy['valid'], oldpressure['valid']))
    replay['fake_exact'] = bool(np.array_equal(legacy['fake'], oldpressure['fake']))
    # Offset-only experiment fixes pressure targets and native, changes only MOCAP metadata.
    pressure_control = both(native, newtargets.copy(), epoch)
    invariants = {side: {k: bool(np.array_equal(new[side][k], pressure_control[side][k])) for k in new[side]} for side in ('left', 'right')}
    m_old_same_visual = visual - old_offset + old_shift
    m_new = visual - new_offset + new_shift
    controlled_outputs = []
    for label, mocap in (('old_offset', m_old_same_visual), ('new_offset', m_new)):
        observations = [{'camera': 3, 'visual_frame': int(frame), 'target_wall_time_s': float(target), 'visual_time_s': float(v), 'mocap_time_s': float(m)} for frame, target, v, m in zip(vf, newtargets, visual, mocap)]
        path = output / (label + '_fixed_targets.npz')
        align_session(native_paths, observations, path, project_root=root)
        with np.load(path, allow_pickle=False) as z:
            controlled_outputs.append({k: z[k] for k in z.files})
    controlled_npz_equal = {k: bool(np.array_equal(controlled_outputs[0][k], controlled_outputs[1][k], equal_nan=True) if controlled_outputs[0][k].dtype.kind in 'fc' else np.array_equal(controlled_outputs[0][k], controlled_outputs[1][k])) for k in controlled_outputs[0]}
    n = min(len(newtargets), len(oldtargets))
    csvrows = []
    for i in range(max(len(newtargets), len(oldtargets))):
        row = {'sample': i, 'date': '20260804', 'session': 'S5091', 'camera': 3, 'reference_source': str(FACTS / 'pressure_48.npz'), 'reference_sha256': sha(FACTS / 'pressure_48.npz'), 'old_frame_id': int(oldframes['frame_id'][i]) if i < len(oldtargets) else None, 'new_visual_frame': int(vf[i]) if i < len(newtargets) else None, 'old_visual_s': float(oldframes['visual_time_s'][i]) if i < len(oldtargets) else None, 'new_visual_s': float(visual[i]) if i < len(newtargets) else None, 'old_wall_target_s': float(oldtargets[i]) if i < len(oldtargets) else None, 'new_wall_target_s': float(newtargets[i]) if i < len(newtargets) else None, 'old_offset_s': old_offset, 'new_offset_s': new_offset, 'old_shift_s': old_shift, 'new_shift_s': new_shift, 'classification': 'sampling_grid+declared_time_policy'}
        for side in ('left', 'right'):
            for prefix, mapped in (('old', legacy), ('new', new)):
                for field in ('value_idx', 'quality_idx'):
                    row[f'{prefix}_{side}_{field}'] = int(mapped[side][field][i]) if i < len(mapped[side][field]) else None
            row[side + '_pressure_changed_cells'] = int(np.count_nonzero(new[side]['values'][i] != legacy[side]['values'][i])) if i < n else None
        row['mocap_delta_s'] = float(m_new[i] - oldframes['mocap_time_s'][i]) if i < n else None
        csvrows.append(row)
    with (output / 'grid_rows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(csvrows[0]))
        writer.writeheader()
        writer.writerows(csvrows)
    source_hashes.update({str(p): sha(p) for p in (FACTS / 'session.json', FACTS / 'artifact.json', FACTS / 'frames.npz', FACTS / 'pressure_48.npz', reviewed, first_image)})
    passed = all(replay[s]['exact_after_declared_float32_cast'] for s in ('left', 'right')) and replay['valid_exact'] and replay['fake_exact'] and all(all(v.values()) for v in invariants.values()) and all(all(v.values()) for v in production_checks.values()) and all(controlled_npz_equal.values())
    report = {'status': 'PASS' if passed else 'UNRESOLVED', 'source_hashes': source_hashes, 'production_offset_modules_imported': False, 'production_vs_independent_oracle': production_checks, 'legacy_targets': {'count': len(oldtargets), 'first': float(oldtargets[0]), 'last': float(oldtargets[-1])}, 'new_targets': {'count': len(newtargets), 'first': float(newtargets[0]), 'last': float(newtargets[-1])}, 'legacy_replay': replay, 'offset_only': {'invariants': invariants, 'offset_delta_s': old_offset - new_offset, 'shift_delta_s': new_shift - old_shift, 'expected_mocap_delta_s': (old_offset - new_offset) + (new_shift - old_shift), 'observed_mocap_delta_min_s': float(np.min(m_new - m_old_same_visual)), 'observed_mocap_delta_max_s': float(np.max(m_new - m_old_same_visual))}, 'sampling_grid': {side: {'paired_rows': n, 'changed_value_indices': int(np.count_nonzero(new[side]['value_idx'][:n] != legacy[side]['value_idx'][:n])), 'changed_quality_indices': int(np.count_nonzero(new[side]['quality_idx'][:n] != legacy[side]['quality_idx'][:n])), 'changed_pressure_cells': int(np.count_nonzero(new[side]['values'][:n] != legacy[side]['values'][:n]))} for side in ('left', 'right')}, 'limitations': ['Historical processed-CSV files are absent; array replay verifies the available frozen NPZ lineage, not missing CSV hashes.', 'Native offset independence follows API isolation plus exact raw-to-native regression; this script varies diagnostic MOCAP metadata only.']}
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    report['offset_only']['production_aligned_all_fields_exact'] = controlled_npz_equal
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--native-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    raise SystemExit(main(a.root, a.native_root, a.output))
