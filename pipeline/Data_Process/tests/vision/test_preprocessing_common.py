from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Data_Process.common.sources import (
    resolve_compute_devices,
    resolve_session_identity,
    resolve_session_source,
    resolve_target_sessions,
    stage_output_root,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class PreprocessingCommonTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("TACTILE_INTEGRATION"), "set TACTILE_INTEGRATION=1 for local data")
    def test_current_layout_and_unique_skeletons(self) -> None:
        self.assertTrue(resolve_target_sessions(PROJECT_ROOT, "S1"))
        self.assertEqual(resolve_session_source(PROJECT_ROOT, "S1011").skeleton_id, "1")
        self.assertEqual(resolve_session_source(PROJECT_ROOT, "S3011").skeleton_id, "2")
        self.assertEqual(resolve_session_source(PROJECT_ROOT, "S4011").skeleton_id, "3")

    @unittest.skipUnless(os.environ.get("TACTILE_INTEGRATION"), "set TACTILE_INTEGRATION=1 for local data")
    def test_08xx_layout_uses_raw_bvh_without_mocap_csv(self) -> None:
        expected = {
            "S5051": ("20260804", "1"),
            "S8051": ("20260807", "0"),
            "S10051": ("20260808", "1"),
            "S13051": ("20260810", "0"),
        }
        for session, (date, skeleton_id) in expected.items():
            source = resolve_session_source(PROJECT_ROOT, session)
            self.assertEqual(source.date, date)
            self.assertEqual(source.skeleton_id, skeleton_id)
            self.assertEqual(source.bvh_path.name, f"{session}_Skeleton{skeleton_id}.bvh")
            self.assertTrue(source.bvh_path.is_file())

    @unittest.skipUnless(os.environ.get("TACTILE_INTEGRATION"), "set TACTILE_INTEGRATION=1 for local data")
    def test_joined_target_preserves_order_and_deduplicates(self) -> None:
        self.assertEqual(
            resolve_target_sessions(PROJECT_ROOT, "S3011+S1011+S3011"),
            ["S3011", "S1011"],
        )

    @unittest.skipUnless(os.environ.get("TACTILE_INTEGRATION"), "set TACTILE_INTEGRATION=1 for local data")
    def test_mask_identity_does_not_require_mocap_files(self) -> None:
        identity = resolve_session_identity(PROJECT_ROOT, "S1011")
        self.assertEqual(identity.session_id, "S1011")
        self.assertTrue(identity.align_path.is_file())

    def test_duplicate_skeleton_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = "S8011"
            date = "20990101"
            (root / "AlignReviews_csv").mkdir()
            (root / "AlignReviews_csv" / f"{session}.csv").touch()
            (root / "1_Data" / date / "S8" / "recording_S801_1").mkdir(parents=True)
            bvh_dir = root / "1_Data" / date / "mocap_ori_bvh" / session
            bvh_dir.mkdir(parents=True)
            (bvh_dir / f"{session}_Skeleton1.bvh").touch()
            (bvh_dir / f"{session}_Skeleton2.bvh").touch()
            with self.assertRaisesRegex(ValueError, "exactly one active Skeleton BVH"):
                resolve_session_source(root, session)

    def test_group_prefix_does_not_capture_future_s10(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "AlignReviews_csv").mkdir()
            (root / "AlignReviews_csv" / "S1011.csv").touch()
            (root / "AlignReviews_csv" / "S10011.csv").touch()
            self.assertEqual(resolve_target_sessions(root, "S1"), ["S1011"])
            self.assertEqual(resolve_target_sessions(root, "S10"), ["S10011"])

    def test_run_dir_and_gpu_normalization(self) -> None:
        run_dir = PROJECT_ROOT / "3_Result" / "processed" / "preprocessing_runs" / "unit"
        self.assertEqual(
            stage_output_root(PROJECT_ROOT, run_dir, "rgb_human_masks", "S1011"),
            run_dir / "rgb_human_masks" / "S1011",
        )
        devices = resolve_compute_devices("cuda:0", "2,cuda:2,1,3,0", 4, 0, 100)
        self.assertEqual(devices, ["cuda:2", "cuda:1", "cuda:3", "cuda:0"])

    @patch("Data_Process.common.runtime.find_idle_cuda_devices", return_value=["cuda:3", "cuda:1", "cuda:0"])
    def test_auto_gpu_is_capped(self, _mock_find) -> None:
        self.assertEqual(resolve_compute_devices("cuda", "auto", 2, 12, 20), ["cuda:3", "cuda:1"])


if __name__ == "__main__":
    unittest.main()
