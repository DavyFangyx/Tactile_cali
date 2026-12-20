"""Resolve alignment-board corner order against independent raw stereo captures.

Cam1 defines the checkerboard-world convention. Only the relative order of the
other cameras is selected here; the four Body_0 hypotheses remain a human review.
No accepted matrices, historical mappings or dataset files are consulted.
"""
from pathlib import Path

import cv2
import numpy as np

ORDERS = ('identity', 'r180', 'flip_rows', 'flip_cols')
SIGNS = ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1))


def corner_variants(points):
    grid = np.asarray(points).reshape(5, 8, 2)
    return (grid.reshape(-1, 2), grid[::-1, ::-1].reshape(-1, 2),
            grid[::-1].reshape(-1, 2), grid[:, ::-1].reshape(-1, 2))


def reorder_pose(rotation, translation, order):
    symmetry = np.diag(SIGNS[ORDERS.index(order)])
    centre = np.array([21., 12., 0.])  # centre of the 8x5, spacing-6 inner corners
    return rotation @ symmetry, translation + rotation @ (centre - symmetry @ centre)


def epipolar_error(a, b, rotation, translation, first, second):
    ka, da = first.matrix, first.distortion
    kb, db = second.matrix, second.distortion
    ua = cv2.undistortPoints(a.reshape(-1, 1, 2), ka, da, P=ka).reshape(-1, 2)
    ub = cv2.undistortPoints(b.reshape(-1, 1, 2), kb, db, P=kb).reshape(-1, 2)
    x, y, z = translation
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    fundamental = np.linalg.inv(kb).T @ skew @ rotation @ np.linalg.inv(ka)
    ha, hb = np.c_[ua, np.ones(len(ua))], np.c_[ub, np.ones(len(ub))]
    lb, la = ha @ fundamental.T, hb @ fundamental
    numerator = np.abs(np.sum(lb * hb, axis=1))
    return .5 * (numerator / np.maximum(np.linalg.norm(lb[:, :2], axis=1), 1e-12)
                 + numerator / np.maximum(np.linalg.norm(la[:, :2], axis=1), 1e-12))


def positive_depth_fraction(a, b, rotation, translation, first, second):
    ua = cv2.undistortPoints(a.reshape(-1, 1, 2), first.matrix, first.distortion).reshape(-1, 2)
    ub = cv2.undistortPoints(b.reshape(-1, 1, 2), second.matrix, second.distortion).reshape(-1, 2)
    h = cv2.triangulatePoints(np.c_[np.eye(3), np.zeros(3)], np.c_[rotation, translation], ua.T, ub.T)
    valid = np.abs(h[3]) > 1e-12
    xyz = h[:3, valid] / h[3, valid]
    positive = (xyz[2] > 0) & ((rotation @ xyz + translation[:, None])[2] > 0)
    return float(np.count_nonzero(positive) / h.shape[1])


def select_order(pairs, pose_a, pose_b, first, second):
    """Choose a uniquely supported order; fail rather than invent an orientation."""
    if len(pairs) < 3:
        raise ValueError('Camera order needs at least three independently detected synchronized board views')
    centres = np.array([a.mean(axis=0) for a, _ in pairs])
    if float(np.linalg.norm(np.std(centres, axis=0))) < 3.:
        raise ValueError('Multi-view boards lack image-position diversity for camera order review')
    ra, ta = pose_a
    scores = {}
    for order in ORDERS:
        rb, tb = reorder_pose(*pose_b, order)
        rotation = rb @ ra.T
        translation = tb - rotation @ ta
        if np.linalg.norm(translation) < 1e-6:
            raise ValueError('Degenerate stereo baseline')
        medians, depths = [], []
        for a, b in pairs:
            variants = corner_variants(b)
            errors = [float(np.median(epipolar_error(a, v, rotation, translation, first, second)))
                      for v in variants]
            idx = int(np.argmin(errors))
            medians.append(errors[idx])
            depths.append(positive_depth_fraction(a, variants[idx], rotation, translation, first, second))
        scores[order] = {'median_epipolar_px': float(np.median(medians)),
                         'pair_medians_px': medians, 'min_positive_depth_fraction': min(depths)}
    ranked = sorted(ORDERS, key=lambda key: scores[key]['median_epipolar_px'])
    winner, runner_up = ranked[:2]
    best = scores[winner]
    gap = scores[runner_up]['median_epipolar_px']
    # These are a conservative geometry gate, not an assertion of final human alignment.
    if (best['median_epipolar_px'] > 3. or max(best['pair_medians_px']) > 10.
            or best['min_positive_depth_fraction'] < .95
            or gap < max(best['median_epipolar_px'] * 2., best['median_epipolar_px'] + 1.)):
        raise ValueError(f'Unreliable/ambiguous multi-view camera order: {scores}')
    for held in range(len(pairs)):
        score = lambda key: float(np.median([v for i, v in enumerate(scores[key]['pair_medians_px']) if i != held]))
        if min(ORDERS, key=score) != winner:
            raise ValueError('Camera order changes when one view is withheld')
    return winner, {'selected_relative_order': winner, 'pairs': len(pairs), 'scores': scores,
                    'leave_one_out_order_stable': True}


def resolve_orders(project_root, date, intrinsics, detections, initial_orders):
    from .world_candidates import (detect_checkerboard_via_bright_quad, solve_pnp_candidates,
                                   select_candidate, all_points_in_front, checkerboard_object_points)
    obj = checkerboard_object_points()
    poses = {}
    for camera, detection in detections.items():
        corners = corner_variants(detection.corners)[ORDERS.index(initial_orders[f'cam{camera}'])]
        candidates = solve_pnp_candidates(intrinsics[camera], obj, corners)
        for candidate in candidates:
            candidate['all_points_in_front'] = all_points_in_front(candidate['pose'], obj)
        pose = select_candidate(candidates)['pose']
        poses[camera] = pose.rotation, pose.translation
    files, corners, sources = {}, {}, []
    for camera in range(1, 5):
        directory = Path(project_root) / '0_Calibration' / date / '2_multi' / f'cam{camera}'
        files[camera] = {}
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {'.tif', '.jpg', '.jpeg', '.png'} or not path.is_file():
                continue
            # Capture filenames share DATE_TIME across cameras; never zip unequal lists.
            key = path.stem.split('_', 1)[-1]
            if key in files[camera]:
                raise ValueError(f'Duplicate stereo capture timestamp: {path}')
            files[camera][key] = path
            sources.append(path)
            image = cv2.imread(str(path))
            detected = detect_checkerboard_via_bright_quad(image) if image is not None else None
            if detected is not None:
                corners[camera, key] = detected
        print(f'[multiview] date={date} cam{camera} detected={sum(c == camera for c, _ in corners)}/{len(files[camera])}', flush=True)
    orders, report = dict(initial_orders), {'reference_camera': 'cam1', 'cameras': {}}
    for camera in (2, 3, 4):
        keys = sorted(k for k in files[1] if (1, k) in corners and (camera, k) in corners)
        pairs = [(corners[1, k], corners[camera, k]) for k in keys]
        order, metrics = select_order(pairs, poses[1], poses[camera], intrinsics[1], intrinsics[camera])
        combined = np.array(SIGNS[ORDERS.index(initial_orders[f'cam{camera}'])]) * SIGNS[ORDERS.index(order)]
        orders[f'cam{camera}'] = ORDERS[SIGNS.index(tuple(combined))]
        metrics.update(capture_keys=keys, selected_corner_order=orders[f'cam{camera}'])
        report['cameras'][f'cam{camera}'] = metrics
        print(f'[multiview] date={date} cam{camera} order={orders[f"cam{camera}"]} pairs={len(pairs)} median={metrics["scores"][order]["median_epipolar_px"]:.4f}px', flush=True)
    report['status'] = 'CAMERA_ORDERS_CONSISTENT_REQUIRES_BODY0_REVIEW'
    return orders, report, sources
