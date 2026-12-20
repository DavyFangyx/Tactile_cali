"""Migration boundary checks independent of the launch working directory."""
from pathlib import Path
import os
import queue
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from Data_Process.common import timeline
from Data_Process.common.storage import capture_output_scopes, output_scope
from Data_Process.vision.human_segmentation import cli as mask_cli
from Data_Process.vision.marker_removal import workers
from Data_Process.vision.mocap_camera_alignment import sync

ROOT = Path(__file__).resolve().parents[3]


class MigrationTests(unittest.TestCase):
    def test_historical_qc_retains_raw_calibration_filename(self):
        from Data_Process.vision.mocap_camera_alignment.spatial_transform import _calibration_trc_path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for date in ('20260804', '20260807', '20260808', '20260810'):
                path = root / '1_Data' / date / 'mocap_ori_trc/calibration.trc'
                path.parent.mkdir(parents=True)
                path.touch()
                self.assertEqual(_calibration_trc_path(root, date), path)

    def test_sync_adapter_shares_types_and_private_timestamp_parser(self):
        self.assertIs(sync.SyncMarks, timeline.SyncMarks)
        self.assertIs(sync._parse_hhmmss_timestamp_seconds, timeline._parse_hhmmss_timestamp_seconds)
        self.assertIs(sync.CameraImageTimeline, timeline.CameraImageTimeline)

    def test_cli_scripts_and_modules_work_outside_workspace_without_old_pythonpath(self):
        modules = [
            'alignment_review', 'calibration.intrinsics', 'calibration.world_candidates',
            'mocap_camera_alignment.cli', 'mocap_camera_alignment.marker_cli',
            'human_segmentation.cli', 'marker_removal.cli',
        ]
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        environment.pop('PYTHONPATH', None)
        with tempfile.TemporaryDirectory() as cwd:
            for module in modules:
                with self.subTest(module=module, mode='absolute script'):
                    script = ROOT / 'Data_Process/vision' / (module.replace('.', '/') + '.py')
                    result = subprocess.run([sys.executable, str(script), '--help'], cwd=cwd,
                                            env=environment, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('usage:', result.stdout)
                with self.subTest(module=module, mode='qualified module'):
                    module_environment = dict(environment, PYTHONPATH=str(ROOT))
                    result = subprocess.run([sys.executable, '-m', 'Data_Process.vision.' + module, '--help'],
                                            cwd=cwd, env=module_environment, capture_output=True,
                                            text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('usage:', result.stdout)

    def test_marker_worker_restores_only_the_serialized_parent_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / '4_Dataset/new_snapshot'
            with output_scope(root, [target]):
                scopes = capture_output_scopes()
            observed = []
            with patch.object(workers, 'worker_main', side_effect=lambda *args: observed.append(capture_output_scopes())):
                workers._scoped_worker_main(0, 'cpu', None, None, None, scopes)
            self.assertEqual(observed, [scopes])
            self.assertEqual(capture_output_scopes(), ())

    def test_mask_worker_restores_only_the_serialized_parent_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / '1_Data/new_derived'
            with output_scope(root, [target]):
                scopes = capture_output_scopes()
            observed = []
            with patch.object(mask_cli, '_mask_worker_main', side_effect=lambda *args: observed.append(capture_output_scopes())):
                mask_cli.mask_worker_main(0, 'cpu', {'output_scopes': scopes}, queue.Queue(), queue.Queue())
            self.assertEqual(observed, [scopes])
            self.assertEqual(capture_output_scopes(), ())


if __name__ == '__main__':
    unittest.main()
