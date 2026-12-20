"""Prepare reference-bound GPU contexts without running any model or stage.

Copies only selected date parameters and the selection manifest; pressure
materials are frozen separately. No masks, repair media or BVH products copied.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def setup(root, label):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    from Data_Process.common.storage import file_sha256, write_json_atomic
    from Data_Process.pipeline.prepare import source_inventory, freeze_pressure_inputs
    from Data_Process.vision.alignment_review import load_selection
    old_name = {'A': 'rgb_20261026_005414', 'B': '20261025_human_process_S14_S12_v1'}[label]
    source = root / '3_Result/processed/dataset_builds' / old_name / 'run'
    output = root / f'3_Result/processed/dataset_builds/20261027_multimodal_fixed_{label}_gpu_v1_artifacts'
    if output.exists():
        raise FileExistsError(output)
    run = output / 'run'
    run.mkdir(parents=True)
    selection = json.loads((source / 'alignment_selection.json').read_text())
    copied = []
    hashes = {}
    for original, expected in selection['calibration_hashes'].items():
        original = Path(original)
        if file_sha256(original) != expected:
            raise ValueError('reference calibration hash mismatch: ' + str(original))
        relative = original.relative_to(source)
        dest = run / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, dest)
        hashes[str(dest)] = file_sha256(dest)
        copied.append({'source': str(original), 'source_sha256': expected, 'copy': str(dest), 'copy_sha256': hashes[str(dest)]})
    selection.update(calibration_root=str(run / 'alignment_calibration'), calibration_hashes=hashes, reference_context_parameters=True)
    write_json_atomic(run / 'alignment_selection.json', selection)
    state = json.loads((source / 'RUN_MANIFEST.json').read_text())
    sessions = state['sessions']
    target = '+'.join(sessions)
    inventory = source_inventory(root, target, quality_root=root / 'tactile_pipeline/data/quality_rows', anchors_path=root / 'Data_Process/pressure/configs/calibration_anchors.json', raw_manifest_path=root / 'tactile_pipeline/inputs/raw_manifest.csv')
    freeze_pressure_inputs(output, inventory, requested_modalities='full')
    contexts = {}
    for session in sessions:
        maskfile = source / 'rgb_human_masks' / session / 'segmentation_manifest.json'
        removalfile = source / 'marker_removal/method_1_offset/deepfillv2' / session / 'manifest.json'
        trainfile = source / 'mocap_camera_alignment' / session / 'from_bvh/train_manifest.json'
        mask = json.loads(maskfile.read_text())
        removal = json.loads(removalfile.read_text())
        train = json.loads(trainfile.read_text())
        contexts[session] = {'source_manifests': {str(p): file_sha256(p) for p in (maskfile, removalfile, trainfile)}, 'mask_context': {k: mask[k] for k in ('model_dir', 'checkpoint', 'prompt', 'conf', 'clip_frame_count', 'clip_init_search', 'postprocess', 'min_area_ratio', 'max_area_ratio')}, 'mask_command_args': mask['command_args'], 'removal_execution': removal['execution'], 'removal_inpainting': removal['inpainting'], 'removal_method': removal['method'], 'frame_count': len(train['frame_pairs']), 'first_visual_frame': train['frame_pairs'][0]['visual_frame'], 'last_visual_frame': train['frame_pairs'][-1]['visual_frame'], 'mocap_time_shift_s': train['mocap_time_shift_s']}
    expected_batch = 8 if label == 'A' else 4
    params = state['stages']['removal']['parameters']
    if params['batch_size'] != expected_batch:
        raise ValueError('historical batch assumption changed')
    frame_args = ['--stride', '1'] if label == 'A' else ['--frame-count', '24', '--stride', '4']
    command = ['python', '-u', 'Data_Process/run_pipeline.py', target, 'process', '--artifacts-dir', str(output), *frame_args, '--time-shift', '.4', '--batch-size', str(expected_batch), '--gpu-ids', 'auto', '--max-gpus', '1']
    context = {'schema_version': 1, 'reference_context_parameters': True, 'fresh_raw_calibration': False, 'gpu_or_model_execution_during_setup': False, 'reference_run': str(source), 'reference_run_manifest_sha256': file_sha256(source / 'RUN_MANIFEST.json'), 'reference_selection_sha256': file_sha256(source / 'alignment_selection.json'), 'parameter_copies': copied, 'target': target, 'contexts': contexts, 'recommended_process_command': command, 'execution_note': 'One currently free GPU versus historical scheduling (A3/B2 GPUs); identical per-camera clips and tracking context, historical removal ROI batch retained. Run sequentially under main ownership. Historical SAM manifest identifies checkpoint by default directory, not an immutable historical hash; current checkpoint hash will be frozen by new runner.', 'ownership': 'Setup finished: main owns this artifacts root for real stages. No masks/repair/BVH outputs are present.'}
    write_json_atomic(output / 'REFERENCE_CONTEXT.json', context)
    load_selection(root, run, sessions=sessions, required=True)
    actual = [str(p.relative_to(run)) for p in run.rglob('*') if p.is_file()]
    if any(p.startswith(('mocap_camera_alignment/', 'rgb_human_masks/', 'marker_removal/')) for p in actual):
        raise AssertionError('setup copied derived vision products')
    print(json.dumps({'label': label, 'output': str(output), 'run_files': actual, 'command': command}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--label', choices=['A', 'B'], required=True)
    args = p.parse_args()
    setup(args.root, args.label)
