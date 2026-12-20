"""Attribute projection deltas to supplied camera matrices, without production imports."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def project(points, camera):
    xyz = points @ np.asarray(camera['R'], float).T + np.asarray(camera['t'], float)
    x, y = xyz[:, 0] / xyz[:, 2], xyz[:, 1] / xyz[:, 2]
    coefficients = np.asarray(camera['D'], float).ravel()
    if coefficients.size != 5:
        raise ValueError('independent attribution supports the observed five Brown-Conrady coefficients only')
    k1, k2, p1, p2, k3 = coefficients
    r2 = x*x + y*y
    radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    intrinsic = np.asarray(camera['K'], float)
    return np.stack((intrinsic[0, 0]*xd + intrinsic[0, 2], intrinsic[1, 1]*yd + intrinsic[1, 2]), axis=1)


def main(reference, candidate, output):
    reference, candidate, output = map(Path, (reference, candidate, output))
    state = json.loads((reference / 'RUN_MANIFEST.json').read_text())
    summaries = []
    for session in state['sessions']:
        relative = Path('mocap_camera_alignment') / session / 'from_bvh'
        date = json.loads((reference / relative / 'train_manifest.json').read_text())['date']
        calibrations = [json.loads((root / 'alignment_calibration' / date / (date + '.json')).read_text()) for root in (reference, candidate)]
        joints = {(int(r['visual_frame']), r['joint']): [float(r[f]) for f in ('x_world', 'y_world', 'z_world')] for r in rows(reference / relative / 'training_data/joints_3d_world.csv')}
        projections = [{(int(r['camera']), int(r['visual_frame']), r['joint']): r for r in rows(root / relative / 'training_data/projections_2d.csv')} for root in (reference, candidate)]
        for camera in (1, 2, 3, 4):
            keys = sorted(k for k in projections[0] if k[0] == camera)
            xyz = np.asarray([joints[k[1], k[2]] for k in keys])
            cameras = [c['cameras']['cam' + str(camera)] for c in calibrations]
            predicted = project(xyz, cameras[1]) - project(xyz, cameras[0])
            observed = np.asarray([[float(projections[1][k][f]) - float(projections[0][k][f]) for f in ('u', 'v')] for k in keys])
            residual = observed - predicted
            # Two independent .8f projection exports contribute <= 1e-8 px to
            # their difference. Rounded common world CSVs nearly cancel; retain
            # an explicit 1e-9 numerical allowance and report actual residual.
            bound = 1.1e-8
            summaries.append({'session': session, 'date': date, 'camera': camera, 'points': len(keys), 'max_abs_observed_delta_px': float(np.max(np.abs(observed))), 'max_abs_matrix_prediction_residual_px': float(np.max(np.abs(residual))), 'declared_export_roundoff_bound_px': bound, 'within_declared_export_roundoff_bound': bool(np.max(np.abs(residual)) <= bound)})
    report = {'classification': 'raw_calibration_refit', 'production_imports': False, 'method': 'Independent NumPy world->camera Brown-Conrady projection, comparing camera-matrix-induced delta with exported u/v delta. No GPU or source algorithm imports.', 'sessions_cameras': summaries, 'all_deltas_explained_at_export_precision': all(r['within_declared_export_roundoff_bound'] for r in summaries), 'acceptance_note': 'This explains the measured difference; it does not relabel unequal calibration/projection values as exact.'}
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'all_deltas_explained_at_export_precision': report['all_deltas_explained_at_export_precision'], 'max_residual_px': max(r['max_abs_matrix_prediction_residual_px'] for r in summaries)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    main(a.reference_run, a.candidate_run, a.output)
