"""Separate detector repeatability from solver repeatability on one raw camera."""
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from Data_Process.tests.vision.diagnose_calibration_numerics import ROOT, MAIN, OLD, NEW, functions
from Data_Process.vision.calibration.intrinsics import detect_corners, checkerboard_object_points


def array_hash(arrays):
    digest=hashlib.sha256()
    for value in arrays:
        digest.update(value.tobytes())
    return digest.hexdigest()


def main():
    out=MAIN/'vision_unit/numerical'
    path=out/'detector_solver_thread_experiment.json'
    if path.exists():raise FileExistsError(path)
    summary=json.loads((OLD/'intrinsics/20260810/single_camera_calibration_summary.json').read_text())['cameras'][1]
    raw=ROOT/'0_Calibration/20260810/1_single/cam2'
    names=summary['used_images']
    original_threads=cv2.getNumThreads()
    images=[cv2.cvtColor(cv2.imread(str(raw/name)),cv2.COLOR_BGR2GRAY) for name in names]
    corners=[];detection_hashes=[]
    for repetition in range(2):
        values=[detect_corners(image,(8,5)) for image in images]
        if any(value is None for value in values):raise ValueError('Previously used image detection failed')
        corners.append(values);detection_hashes.append(array_hash(values))
    corner_delta=max(float(np.abs(a-b).max()) for a,b in zip(corners[0],corners[1],strict=True))
    points=[checkerboard_object_points((8,5),6.) for _ in corners[0]]
    object_hash=array_hash(points);image_hash=array_hash(corners[0])
    results=[]
    try:
        for threads in [original_threads,1,original_threads]:
            cv2.setNumThreads(threads)
            rows=[]
            for repeat in range(3):
                start=time.monotonic()
                rms,K,D,*_=cv2.calibrateCamera(points,corners[0],images[0].shape[::-1],None,None)
                rows.append({'K':K.tolist(),'D':D.tolist(),'rms':rms,'elapsed_s':time.monotonic()-start})
            pairwise=[float(np.abs(np.asarray(rows[a]['K'])-np.asarray(rows[b]['K'])).max()) for a,b in [(0,1),(0,2),(1,2)]]
            result={'threads':threads,'runs':rows,'K_max_abs_pairwise_delta':max(pairwise),'K_all_repeats_exact':all(v==0 for v in pairwise)}
            results.append(result)
            print('threads',threads,'max K pairwise',max(pairwise),flush=True)
    finally:
        cv2.setNumThreads(original_threads)
    payload={'scope':'0810cam2, 20 identical used images; current source function detect_corners, then fixed float32 corner arrays reused for every calibrateCamera call',
             'opencv':cv2.__version__,'original_opencv_threads':original_threads,'detector_repeats':2,
             'detector_array_sha256':detection_hashes,'detector_max_abs_delta':corner_delta,
             'object_array_sha256_before':object_hash,'object_array_sha256_after':array_hash(points),
             'image_array_sha256_before':image_hash,'image_array_sha256_after':array_hash(corners[0]),
             'calibrate_camera_repeats':results,
             'interpretation_boundary':'Changing threads is an isolated diagnostic intervention, not a production parameter change. No claim about the exact internal reduction implementation.'}
    with path.open('x') as stream:json.dump(payload,stream,indent=2);stream.write('\n')
    old=functions(ROOT/'RGB_Process/mocap_camera_alignment/spatial_transform.py')
    new=functions(ROOT/'Data_Process/vision/mocap_camera_alignment/spatial_transform.py')
    with (out/'post_fix_spatial_ast.json').open('x') as stream:
        json.dump({'module':'mocap_camera_alignment/spatial_transform.py','all_function_ast_equal_after_normalizing_imports':old==new,
                   'different_functions':[k for k in old if old[k]!=new[k]],'sha256':hashlib.sha256((ROOT/'Data_Process/vision/mocap_camera_alignment/spatial_transform.py').read_bytes()).hexdigest()},stream,indent=2)


if __name__=='__main__':main()
