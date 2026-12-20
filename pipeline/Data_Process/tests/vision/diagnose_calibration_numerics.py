"""Read-only calibration investigation; emits only a new dedicated evidence directory."""
from __future__ import annotations
import argparse
import ast
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from Data_Process.vision.calibration.intrinsics import calibrate_single_camera

ROOT = Path(__file__).resolve().parents[3]
BUILDS = ROOT / '3_Result/processed/dataset_builds'
OLD = BUILDS / '20261025_human_process_S14_S12_v1/step02_fit_v2/fitting'
NEW = BUILDS / '20261027_multimodal_fresh_B_v1_artifacts/candidates_fit/fitting'
BASE = BUILDS / '20261025_human_process_S14_S12_v1/run'
MAIN = BUILDS / '20261027_multimodal_v1_artifacts'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, payload):
    with Path(path).open('x') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


class NormalizeImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None
    def visit_ImportFrom(self, node):
        return None


def functions(path):
    result = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = ast.dump(NormalizeImports().visit(copy.deepcopy(node)), include_attributes=False)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[node.name + '.' + member.name] = ast.dump(NormalizeImports().visit(copy.deepcopy(member)), include_attributes=False)
    return result


def project(camera, points):
    rotation, translation = np.asarray(camera['R']), np.asarray(camera['t'])
    vector, _ = cv2.Rodrigues(rotation)
    uv, _ = cv2.projectPoints(points, vector, translation, np.asarray(camera['K']), np.asarray(camera['D']))
    depth = ((rotation @ points.T).T + translation)[:, 2]
    return uv.reshape(-1, 2), depth


def stats(array):
    values = np.asarray(array)
    return {'count':int(values.size), 'min':float(values.min()), 'mean':float(values.mean()),
            'median':float(np.median(values)), 'p95':float(np.quantile(values,.95)), 'max':float(values.max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat-fit', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    allowed = MAIN / 'vision_unit/numerical'
    if output != allowed or output.exists():
        raise ValueError(f'Use a new dedicated numerical evidence directory: {allowed}')
    output.mkdir(parents=True)
    old_manifest, new_manifest = read(OLD/'RAW_FIT_MANIFEST.json'), read(NEW/'RAW_FIT_MANIFEST.json')
    a = {r['path']:r['sha256'] for r in old_manifest['inputs']}
    b = {r['path']:r['sha256'] for r in new_manifest['inputs']}
    provenance = {'manifest_input_count_old':len(a), 'manifest_input_count_new':len(b),
                  'path_sets_equal':a.keys()==b.keys(), 'per_path_sha256_equal':a==b,
                  'historical_manifest_sha256':sha(OLD/'RAW_FIT_MANIFEST.json'),
                  'new_manifest_sha256':sha(NEW/'RAW_FIT_MANIFEST.json'),
                  'current_raw_rehash_scope':'all 0810cam2 intrinsic used images only; complete raw manifests are compared as recorded',
                  'intrinsics':[],'world':[]}
    source_checks = []
    for module in ['calibration/intrinsics.py','calibration/raw_review.py','calibration/world_candidates.py',
                   'calibration/multiview.py','mocap_camera_alignment/calibration.py',
                   'mocap_camera_alignment/spatial_transform.py','mocap_camera_alignment/bvh_motion.py']:
        left = functions(ROOT/'RGB_Process'/module)
        right = functions(ROOT/'Data_Process/vision'/module)
        source_checks.append({'module':module,'source_sha256':sha(ROOT/'RGB_Process'/module),
                              'migrated_sha256':sha(ROOT/'Data_Process/vision'/module),
                              'method':'compare every top-level function and class method ast.dump after removing import nodes; preserve all remaining syntax and literals',
                              'old_function_count':len(left),'new_function_count':len(right),
                              'equal_functions':[k for k in left.keys()&right.keys() if left[k]==right[k]],
                              'different_functions':[k for k in left.keys()&right.keys() if left[k]!=right[k]],
                              'missing_functions':sorted(left.keys()-right.keys()),'added_functions':sorted(right.keys()-left.keys())})
    write(output/'source_ast_comparison.json',source_checks)
    for date in ['20260808','20260810']:
        old_summary = read(OLD/f'intrinsics/{date}/single_camera_calibration_summary.json')
        new_summary = read(NEW/f'intrinsics/{date}/single_camera_calibration_summary.json')
        for old_camera,new_camera in zip(old_summary['cameras'],new_summary['cameras'],strict=True):
            camera = old_camera['camera']
            provenance['intrinsics'].append({'date':date,'camera':camera,'input_count_old':old_camera['input_count'],
                    'input_count_new':new_camera['input_count'],'used_count_old':old_camera['used_count'],
                    'used_count_new':new_camera['used_count'],'used_names_and_order_equal':old_camera['used_images']==new_camera['used_images'],
                    'skipped_entries_equal':old_camera['skipped_images']==new_camera['skipped_images'],
                    'rms_old':old_camera['calibrate_camera_rms_px'],'rms_new':new_camera['calibrate_camera_rms_px'],
                    'rms_abs_delta':abs(old_camera['calibrate_camera_rms_px']-new_camera['calibrate_camera_rms_px']),
                    'per_view_error_max_abs_delta':float(np.max(np.abs(np.asarray(old_camera['per_view_reprojection_error_px'])-new_camera['per_view_reprojection_error_px'])))})
            old_corners,new_corners = OLD/f'world/{date}/corners_camera{camera}.csv',NEW/f'world/{date}/corners_camera{camera}.csv'
            old_pose,new_pose = read(OLD/f'world/{date}/camera{camera}_world_to_camera.json'),read(NEW/f'world/{date}/camera{camera}_world_to_camera.json')
            provenance['world'].append({'date':date,'camera':camera,'corner_csv_bytes_equal':old_corners.read_bytes()==new_corners.read_bytes(),
                    'corner_max_abs_delta':float(np.max(np.abs(np.loadtxt(old_corners,delimiter=',')-np.loadtxt(new_corners,delimiter=',')))),
                    'source_image_same':old_pose['image_path']==new_pose['image_path'],
                    'detection_method_same':old_pose['detection_method']==new_pose['detection_method'],
                    'selected_pnp_algorithm_same':old_pose['selected_candidate']==new_pose['selected_candidate'],
                    'pnp_rmse_old':old_pose['selected_rmse_px'],'pnp_rmse_new':new_pose['selected_rmse_px'],
                    'pnp_positive_depth_old':old_pose['selected_all_points_in_front'],
                    'pnp_positive_depth_new':new_pose['selected_all_points_in_front']})
        old_orders,new_orders=read(OLD/f'world/{date}/multiview_order_review.json'),read(NEW/f'world/{date}/multiview_order_review.json')
        provenance.setdefault('multiview',[]).append({'date':date,'cameras':[{ 'camera':cam,
               'old_order':old_orders['cameras'][cam]['selected_relative_order'],
               'new_order':new_orders['cameras'][cam]['selected_relative_order'],
               'old_pairs':old_orders['cameras'][cam]['pairs'],'new_pairs':new_orders['cameras'][cam]['pairs'],
               'selected_median_epipolar_old':old_orders['cameras'][cam]['scores'][old_orders['cameras'][cam]['selected_relative_order']]['median_epipolar_px'],
               'selected_median_epipolar_new':new_orders['cameras'][cam]['scores'][new_orders['cameras'][cam]['selected_relative_order']]['median_epipolar_px']}
                    for cam in old_orders['cameras']]})
    selected=read(MAIN/'fresh_B_calibration_comparison.json')['dates']
    projections=[]
    with (output/'projection_deltas.csv').open('x',newline='') as stream:
        columns=['date','session','camera','visual_frame','joint','old_u','old_v','new_u','new_v','delta_u_px','delta_v_px','delta_l2_px']
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for entry in selected:
            date=entry['date'];old_parameters,new_parameters=read(entry['reference']),read(entry['new'])
            sessions=['S12052'] if date=='20260808' else ['S14051','S14052']
            for session in sessions:
                csv_path=BASE/f'mocap_camera_alignment/{session}/from_bvh/training_data/joints_3d_world.csv'
                rows=list(csv.DictReader(csv_path.open()))
                points=np.asarray([[float(r[k]) for k in ['x_world','y_world','z_world']] for r in rows])
                for camera in (1,2,3,4):
                    old_uv,old_depth=project(old_parameters['cameras'][f'cam{camera}'],points)
                    new_uv,new_depth=project(new_parameters['cameras'][f'cam{camera}'],points)
                    delta=new_uv-old_uv;distances=np.linalg.norm(delta,axis=1)
                    projections.append({'date':date,'session':session,'camera':camera,'world_csv':str(csv_path),'world_csv_sha256':sha(csv_path),
                        'logical_frames':len(set(r['visual_frame'] for r in rows)),'point_count':len(points),
                        'all_numeric_exact':bool(np.array_equal(old_uv,new_uv)), 'euclidean_difference_px':stats(distances),
                        'max_component_abs_difference_px':float(np.abs(delta).max()),
                        'old_positive_depth_count':int((old_depth>0).sum()),'new_positive_depth_count':int((new_depth>0).sum()),
                        'integer_rounding_different_points':int(np.any(np.rint(old_uv)!=np.rint(new_uv),axis=1).sum())})
                    for row,ouv,nuv,d,l2 in zip(rows,old_uv,new_uv,delta,distances,strict=True):
                        writer.writerow({'date':date,'session':session,'camera':camera,'visual_frame':row['visual_frame'],'joint':row['joint'],
                            'old_u':repr(float(ouv[0])),'old_v':repr(float(ouv[1])),'new_u':repr(float(nuv[0])),'new_v':repr(float(nuv[1])),
                            'delta_u_px':repr(float(d[0])),'delta_v_px':repr(float(d[1])),'delta_l2_px':repr(float(l2))})
    write(output/'provenance_and_detection_comparison.json',provenance)
    write(output/'projection_comparison.json',{'method':'cv2.projectPoints(float64), same 1656 baseline BVH-derived world-joint points and historically selected directions; 24 frames/session, four cameras. Baseline world CSV rounding is at 1e-8 world units; used identically for both projections.',
          'rows':projections,'overall_max_l2_px':max(r['euclidean_difference_px']['max'] for r in projections),
          'comparison_is_exact':False,'tolerance_modified':False})
    if args.repeat_fit:
        date='20260810';camera=2
        old_summary=read(OLD/f'intrinsics/{date}/single_camera_calibration_summary.json')['cameras'][camera-1]
        raw=ROOT/f'0_Calibration/{date}/1_single/cam{camera}'
        raw_hashes=[{'path':str(raw/name),'actual_sha256':sha(raw/name),'manifest_sha256':a[str(raw/name)]} for name in old_summary['used_images']]
        result={'date':date,'camera':camera,'raw_used_hashes':raw_hashes,
                'current_raw_used_hashes_match_manifest':all(r['actual_sha256']==r['manifest_sha256'] for r in raw_hashes),
                'runs':[],'environment':{'python':platform.python_version(),'numpy':np.__version__,'opencv':cv2.__version__,
                'opencv_threads':cv2.getNumThreads(),'opencv_optimized':cv2.useOptimized(),'opencv_cpu_features':cv2.getCPUFeaturesLine()}}
        for run in range(2):
            start=time.monotonic()
            fitted=calibrate_single_camera(raw)
            compared={}
            for label,path in [('old',OLD),('new',NEW)]:
                matrix=np.loadtxt(path/f'intrinsics/{date}/mtx{camera}.txt',delimiter=',')
                distortion=np.loadtxt(path/f'intrinsics/{date}/dist{camera}.txt',delimiter=',')
                compared[label]={'K_max_abs_delta':float(np.abs(fitted.matrix-matrix).max()),
                                  'D_max_abs_delta':float(np.abs(fitted.distortion.reshape(-1)-distortion.reshape(-1)).max()),
                                  'K_exact':bool(np.array_equal(fitted.matrix,matrix)),'D_exact':bool(np.array_equal(fitted.distortion.reshape(-1),distortion.reshape(-1)))}
            result['runs'].append({'run':run,'elapsed_s':time.monotonic()-start,'K':fitted.matrix.tolist(),'D':fitted.distortion.tolist(),
                'rms':fitted.rms_px,'used_images_same':fitted.used_images==old_summary['used_images'],
                'comparison':compared})
            print('repeat',run,json.dumps(compared),flush=True)
        result['same_process_repeats']={'K_exact':np.array_equal(np.asarray(result['runs'][0]['K']),np.asarray(result['runs'][1]['K'])),
            'K_max_abs_delta':float(np.abs(np.asarray(result['runs'][0]['K'])-np.asarray(result['runs'][1]['K'])).max()),
            'D_exact':np.array_equal(np.asarray(result['runs'][0]['D']),np.asarray(result['runs'][1]['D'])),
            'D_max_abs_delta':float(np.abs(np.asarray(result['runs'][0]['D'])-np.asarray(result['runs'][1]['D'])).max())}
        write(output/'repeat_0810cam2.json',result)
    print('projection max L2 px',max(r['euclidean_difference_px']['max'] for r in projections),flush=True)
    print('source differing functions',[(r['module'],r['different_functions']) for r in source_checks],flush=True)


if __name__=='__main__':
    main()
