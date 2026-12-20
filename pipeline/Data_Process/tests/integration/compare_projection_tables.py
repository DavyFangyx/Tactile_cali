"""Independent numeric camera-projection comparison and strict status amendment."""
import argparse
import csv
import json
import shutil
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    indexed = {(int(r['camera']), int(r['visual_frame']), r['joint']): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('duplicate projection keys: ' + str(path))
    return indexed


def main(reference, candidate, comparison):
    reference, candidate, comparison = map(Path, (reference, candidate, comparison))
    reportfile = comparison / 'report.json'
    report = json.loads(reportfile.read_text())
    result = []
    for session in report['sessions']:
        sid = session['session']
        relative = Path('mocap_camera_alignment') / sid / 'from_bvh/training_data/projections_2d.csv'
        a, b = [read(root / relative) for root in (reference, candidate)]
        changed, examples = 0, []
        maximum = {k: 0. for k in ('visual_time_s', 'mocap_frame', 'u', 'v')}
        for key in sorted(set(a) & set(b)):
            for field in maximum:
                left, right = float(a[key][field]), float(b[key][field])
                maximum[field] = max(maximum[field], abs(left - right))
                if left != right:
                    changed += 1
                    if len(examples) < 16:
                        examples.append({'camera': key[0], 'visual_frame': key[1], 'joint': key[2], 'field': field, 'reference': left, 'candidate': right, 'difference': right - left})
        result.append({'session': sid, 'rows_reference': len(a), 'rows_candidate': len(b), 'keys_exact': set(a) == set(b), 'numeric_changed_components': changed, 'max_abs_difference': maximum, 'first_differences': examples})
    projections = {'status': 'EXACT' if all(r['keys_exact'] and r['numeric_changed_components'] == 0 for r in result) else 'DIFFERENT', 'sessions': result, 'classification': 'raw_calibration_refit' if report['comparison_kind'] == 'fresh_calibration' else 'fixed_context'}
    target = comparison / 'projection_comparison.json'
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(projections, indent=2) + '\n')
    # Retain the initial result. Early comparator launch did not yet include
    # calibration-only changes in its overall status; all per-field evidence
    # was already recorded. This amendment tightens that aggregate decision.
    backup = comparison / 'report_before_projection_and_calibration_aggregate.json'
    if backup.exists():
        raise FileExistsError(backup)
    shutil.copyfile(reportfile, backup)
    calibration_exact = all(f['exact'] for date in report['calibration_comparison'].values() for f in date['fields'].values())
    report['projection_comparison'] = projections
    report['calibration_exact'] = calibration_exact
    if not calibration_exact or projections['status'] != 'EXACT':
        report['status'] = 'DIFFERENT'
    report['aggregate_status_amendment'] = 'Explicitly includes calibration matrices and projection CSV numeric changes; initial decoded-image/label evidence preserved unchanged in sibling backup.'
    reportfile.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'calibration_exact': calibration_exact, 'projections': projections}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True)
    args = p.parse_args()
    main(args.reference_run, args.candidate_run, args.comparison)
