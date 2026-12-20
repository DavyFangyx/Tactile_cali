"""Independent sparse RGB segmentation and date-level BVH orientation ranking."""
from pathlib import Path

import cv2
import numpy as np

from Data_Process.common.storage import validate_output_path

from Data_Process.common.sources import file_sha256

SCHEMA = 'tactile_alignment_auto/v1'


def score_pose(points, depths, mask, bbox, edges):
    """Score joints/bone samples against one independently selected person mask."""
    xy, z = np.asarray(points, float), np.asarray(depths, float)
    if not np.isfinite(xy).all() or not np.isfinite(z).all() or not np.any(mask):
        return {'score': 0., 'coverage': 0., 'positive_depth': 0., 'in_image': 0.}
    positive = float(np.mean(z > 0))
    if positive < 1.:
        return {'score': 0., 'coverage': 0., 'positive_depth': positive, 'in_image': 0.}
    # Fixed samples per bone avoid giving the long torso disproportionate weight.
    samples = np.concatenate([xy] + [np.linspace(xy[a], xy[b], 9) for a, b in edges])
    height, width = mask.shape
    inside = ((samples[:, 0] >= 0) & (samples[:, 0] < width) &
              (samples[:, 1] >= 0) & (samples[:, 1] < height))
    pixels = np.rint(np.clip(samples, [-1, -1], [width, height])).astype(np.int64)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width-1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height-1)
    box = np.asarray(bbox) * [width, height, width, height]
    span = np.maximum(box[2:] - box[:2], 1.)
    scale = float(np.linalg.norm(span))
    distance = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    d = distance[pixels[:, 1], pixels[:, 0]].astype(float)
    d[~inside] = scale  # Out-of-frame samples must not benefit from border clipping.
    coverage = float(np.mean((d == 0) & inside))
    proximity = float(np.mean(np.exp(-d / max(scale * .05, 1.))))
    skeleton_box = np.r_[xy.min(axis=0), xy.max(axis=0)]
    center_error = float(np.linalg.norm((skeleton_box[:2]+skeleton_box[2:]-box[:2]-box[2:])/2)/scale)
    extent = float(np.mean(np.minimum((skeleton_box[2:]-skeleton_box[:2])/span,
                                      span / np.maximum(skeleton_box[2:]-skeleton_box[:2], 1.))))
    score = (.50*coverage + .30*proximity + .10*np.exp(-center_error*4) + .10*extent) * np.mean(inside)
    return {'score': float(score), 'coverage': coverage, 'proximity': proximity,
            'center_error': center_error, 'extent_similarity': extent,
            'positive_depth': positive, 'in_image': float(np.mean(inside))}


def rank_candidates(scores):
    """Equal camera weights, with a held-out half of sparse frames for diagnostics."""
    if not scores or any(not rows for rows in scores.values()):
        raise ValueError('No valid observations for candidate scoring')
    ranking = []
    for name, rows in scores.items():
        per_camera = {str(cam): float(np.mean([r['score'] for r in rows if r['camera']==cam]))
                      for cam in (1, 2, 3, 4)}
        if not all(np.isfinite(list(per_camera.values()))):
            raise ValueError('Automatic selection requires valid observations in all four cameras')
        split = {str(half): float(np.mean([r['score'] for r in rows if r['sample_index'] % 2 == half]))
                 for half in (0, 1)}
        ranking.append({'candidate': name, 'score': float(np.mean(list(per_camera.values()))),
                        'per_camera': per_camera, 'split_scores': split})
    ranking.sort(key=lambda r: (-r['score'], r['candidate']))
    best = ranking[0]
    margin = best['score']-ranking[1]['score'] if len(ranking)>1 else 0.
    warnings = []
    if best['score'] < .55 or min(best['per_camera'].values()) < .35:
        warnings.append('weak_absolute_overlap')
    if margin < .08:
        warnings.append('small_candidate_margin')
    for half in ('0', '1'):
        if max(ranking, key=lambda r: r['split_scores'][half])['candidate'] != best['candidate']:
            warnings.append('split_frame_disagreement')
            break
    return {'candidate': best['candidate'], 'score': best['score'], 'margin': float(margin),
            'warnings': warnings, 'ranking': ranking}


def infer_selection(project_root, review_dir, *, gpu_ids='auto', sample_count=8,
                    model_dir=None, checkpoint=None):
    """Use full-interval sparse single-frame SAM sessions, never candidate-derived ROIs."""
    from Data_Process.vision.alignment_review import read, write_new, verify_hashes, verify_sources
    from Data_Process.vision.human_segmentation.sam31 import Sam31VideoTracker
    from Data_Process.vision.human_segmentation.mask_ops import choose_subject_detection, clean_mask
    from Data_Process.vision.human_segmentation.records import DetectionState
    from Data_Process.vision.human_segmentation.frames import select_frame_records
    from Data_Process.vision.mocap_camera_alignment.bvh_motion import load_bvh_motion, JOINT_ORDER, SKELETON_EDGES
    from Data_Process.vision.mocap_camera_alignment.calibration import load_fixed_alignment_cameras
    from Data_Process.vision.mocap_camera_alignment.spatial_transform import load_fixed_spatial_transform
    from Data_Process.vision.mocap_camera_alignment.sync import load_sync_marks
    from Data_Process.common.sources import resolve_compute_devices

    root, review = Path(project_root).resolve(), Path(review_dir).resolve()
    validate_output_path(review, root)
    if sample_count < 4:
        raise ValueError('At least four sparse samples per date are required')
    manifest_path = review/'REVIEW_MANIFEST.json'
    manifest = read(manifest_path)
    if manifest.get('status') != 'AWAITING_HUMAN_SELECTION' or not manifest.get('date_reviews'):
        raise ValueError('Complete date candidate previews are required before automatic selection')
    verify_sources(root, manifest['sources'])
    out = review/'auto_selection'
    if out.exists() or (review/'AUTO_SELECTION.json').exists():
        raise FileExistsError('Automatic selection output already exists; use a new review')
    proofs = {str(manifest_path): file_sha256(manifest_path)}
    date_jobs = []
    # Check every candidate before loading the GPU model.
    for date, entry in manifest['date_reviews'].items():
        path = Path(entry['manifest'])
        verify_hashes({str(path):entry['sha256']})
        proofs[str(path)] = entry['sha256']
        child = read(path)
        if child.get('status') != 'AWAITING_HUMAN_SELECTION':
            raise ValueError('Incomplete date candidates')
        candidates = child['candidates']
        if len(candidates) < 2:
            raise ValueError('Automatic comparison requires multiple candidates')
        for c in candidates.values():
            if c['status'] != 'COMPLETE':
                raise ValueError('Incomplete candidate')
            verify_hashes(c['assets']); verify_hashes(c['original_calibrations'])
            proofs.update(c['assets']); proofs.update(c['original_calibrations'])
        source = next(s for s in manifest['sources'] if s['session_id']==entry['representative_session'])
        date_jobs.append((date, source, candidates))
    device = resolve_compute_devices('cuda:0', gpu_ids, 1, 12., 20.)[0]
    model = Path(model_dir) if model_dir else root/'models/sam3.1'
    tracker = Sam31VideoTracker(model, Path(checkpoint) if checkpoint else None, device, 'person', .35)
    out.mkdir(parents=True)
    dates = {}
    edges = [(JOINT_ORDER.index(a), JOINT_ORDER.index(b)) for a,b in SKELETON_EDGES]
    for date, source, candidates in date_jobs:
        session = source['session_id']
        motion = load_bvh_motion(source['bvh_path'])
        sync = load_sync_marks(root, session, expected_date=date)
        valid_frames = [f for f in range(sync.visual_start_frame, sync.visual_end_frame+1)
                        if all(0 <= sync.mocap_frame_float_from_visual_frame(f, motion.frame_time, c['mocap_time_shift'])
                               <= len(motion.frames)-1 for c in candidates.values())]
        if len(valid_frames) < sample_count:
            raise ValueError(f'{date}: too few common RGB/BVH times for {sample_count} samples')
        frames = [valid_frames[i] for i in np.linspace(0,len(valid_frames)-1,sample_count).astype(int)]
        geometry = {}
        for name,c in candidates.items():
            cal = Path(c['calibration_root'])/date/f'{date}.json'
            geometry[name] = (load_fixed_alignment_cameras(root,date,calibration_json=cal),
                              load_fixed_spatial_transform(root,date,calibration_json=cal))
        scores = {name:[] for name in candidates}
        observations = []
        for index, frame in enumerate(frames):
            records = select_frame_records(root,date,session,out/date/'masks',1,frame,1)
            positions = {}
            for name,c in candidates.items():
                mocap_frame = sync.mocap_frame_float_from_visual_frame(frame,motion.frame_time,c['mocap_time_shift'])
                points = motion.frame_positions_interpolated(mocap_frame)
                positions[name] = geometry[name][1].apply(np.asarray([points[j] for j in JOINT_ORDER]))
            for record in records:
                im = cv2.imread(str(record.image_path))
                if im is None:
                    raise ValueError(f'Cannot read RGB {record.image_path}')
                # Each sparse timestamp starts a fresh SAM session. No tracking across temporal gaps.
                detections = tracker.track([record.image_path]).get(0, [])
                detected = choose_subject_detection(detections,im.shape[:2],DetectionState(),.001,.90)
                row = {'camera':record.camera_id,'visual_frame':frame,'sample_index':index,
                       'image_path':str(record.image_path),'detections':len(detections)}
                proofs[str(record.image_path)] = file_sha256(record.image_path)
                if detected is None:
                    observations.append({**row,'status':'missing_person'})
                    continue
                mask, confidence, bbox = detected
                mask = clean_mask(mask)
                if not mask.any():
                    observations.append({**row,'status':'empty_mask'})
                    continue
                if not np.isfinite(bbox).all() or not (0<=bbox[0]<bbox[2]<=1 and 0<=bbox[1]<bbox[3]<=1):
                    raise ValueError('Invalid SAM bbox')
                record.mask_path.parent.mkdir(parents=True,exist_ok=True)
                if not cv2.imwrite(str(record.mask_path),mask):
                    raise OSError(f'Cannot write {record.mask_path}')
                proofs[str(record.mask_path)] = file_sha256(record.mask_path)
                row.update(status='ok',mask_path=str(record.mask_path),confidence=float(confidence),bbox=list(bbox))
                observations.append(row)
                for name,(cameras,_) in geometry.items():
                    xy, depth = cameras.cameras[record.camera_id].project_with_depth(positions[name])
                    metric = score_pose(xy,depth,mask,bbox,edges)
                    scores[name].append({'camera':record.camera_id,'visual_frame':frame,'sample_index':index,**metric})
            print(f'[auto-choice] {date} {session}: masks {index+1}/{len(frames)} four-camera samples device={device}',flush=True)
        # Do not invent a result from missing people or one surviving camera/time split.
        for cam in (1,2,3,4):
            good = [r for r in observations if r['camera']==cam and r['status']=='ok']
            if len(good)<max(2,sample_count//2) or {r['sample_index']%2 for r in good}!={0,1}:
                raise ValueError(f'{date} cam{cam}: insufficient valid independent person observations')
        result = rank_candidates(scores)
        if any(r['status']!='ok' for r in observations):
            result['warnings'].append('some_missing_person_detections')
        result.update(session=session,visual_frames=frames,observations=observations,candidate_metrics=scores)
        dates[date] = result
        write_new(out/date/'scores.json', result)
        proofs[str(out/date/'scores.json')] = file_sha256(out/date/'scores.json')
        print(f'[auto-choice] date={date} choice={result["candidate"]} score={result["score"]:.4f} '
              f'margin={result["margin"]:.4f} warnings={result["warnings"]}',flush=True)
    choice = ','.join(f'{date}={result["candidate"]}' for date,result in sorted(dates.items()))
    # The run supports a shared extra time shift; date choices must satisfy that contract.
    from Data_Process.vision.alignment_dates import candidate_for_choice
    candidate_for_choice(manifest,choice)
    payload = {'schema':SCHEMA,'status':'AUTO_SELECTED','choice':choice,'review_manifest':str(manifest_path),
               'review_sha256':file_sha256(manifest_path),'assets':proofs,'dates':dates,
               'policy':'default unless explicit choice override; warnings do not assert human review',
               'method':'independent RGB person masks; equal-camera bone coverage/distance and bbox geometry',
               'sampling':'uniform over common synchronized interval; independent single-frame SAM sessions',
               'device':device,'model_checkpoint':str(tracker.checkpoint),'model_sha256':file_sha256(tracker.checkpoint)}
    write_new(review/'AUTO_SELECTION.json',payload)
    print(f'[auto-choice] DEFAULT {choice}',flush=True)
    return payload


def default_choice(project_root, review_dir):
    """Validate default provenance before a run may bind the automatic choice."""
    from Data_Process.vision.alignment_review import read, verify_hashes, verify_sources
    from Data_Process.vision.alignment_dates import candidate_for_choice
    path = Path(review_dir)/'AUTO_SELECTION.json'
    payload = read(path)
    manifest_path = Path(review_dir)/'REVIEW_MANIFEST.json'
    if payload.get('schema') != SCHEMA or payload.get('status') != 'AUTO_SELECTED':
        raise ValueError('Automatic choice is not complete; provide explicit --alignment-choice')
    if Path(payload['review_manifest']).resolve()!=manifest_path.resolve():
        raise ValueError('Automatic choice belongs to a different review')
    verify_hashes({str(manifest_path):payload['review_sha256']})
    verify_hashes(payload['assets'])
    manifest = read(manifest_path)
    verify_sources(Path(project_root),manifest['sources'])
    expected = ','.join(f'{date}={result["candidate"]}' for date,result in sorted(payload['dates'].items()))
    if payload['choice'] != expected:
        raise ValueError('Automatic choice differs from recorded scores')
    candidate_for_choice(manifest,payload['choice'])
    return payload['choice'], {str(path):file_sha256(path)}
