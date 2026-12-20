from __future__ import annotations

import json
import tempfile
import unittest
import csv
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import Data_Process.pipeline.runner as run_preprocessing
from Data_Process.vision.mocap_camera_alignment.calibration import Camera
from Data_Process.common.sources import SessionIdentity, SessionSource


class RunPreprocessingTest(unittest.TestCase):
    def setUp(self):
        # This suite isolates stage bookkeeping; real review gates have their own suite.
        selection = patch("Data_Process.pipeline.runner.load_selection", return_value=None)
        selection.start()
        self.addCleanup(selection.stop)

    @staticmethod
    def source(root: Path) -> SessionSource:
        for name in ("align.csv", "source.bvh", "source.trc"):
            (root / name).touch(exist_ok=True)
        return SessionSource(
            session_id="S1011",
            group_id="S1",
            date="20260419",
            align_path=root / "align.csv",
            session_dir=root / "session",
            skeleton_id="1",
            bvh_path=root / "source.bvh",
            trc_path=root / "source.trc",
        )

    def test_all_stage_order(self) -> None:
        self.assertEqual(
            run_preprocessing.execution_stages("all", False),
            ["bvh", "masks", "removal"],
        )
        self.assertEqual(run_preprocessing.execution_stages("all", True)[-1], "validate")

    def test_camera_positive_depth_helper(self) -> None:
        camera = Camera(1, np.eye(3), np.zeros(5), np.eye(3), np.zeros(3))
        _uv, depth = camera.project_with_depth(np.asarray([[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]]))
        np.testing.assert_allclose(depth, [2.0, -2.0])

    def test_child_system_exit_becomes_failure(self) -> None:
        def child(_argv):
            raise SystemExit(2)

        with self.assertRaisesRegex(RuntimeError, "exit code 2"):
            run_preprocessing.call_cli(child, ["S1011", "masks"])

    def test_runner_records_failed_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "3_Result" / "processed").mkdir(parents=True)
            source = self.source(root)
            run_dir = root / "3_Result" / "processed" / "run"
            with (
                patch("Data_Process.pipeline.runner.preflight_sources", return_value=([source], {})),
                patch("Data_Process.pipeline.runner.preflight_calibration"),
                patch("Data_Process.pipeline.runner.invoke_stage", side_effect=RuntimeError("intentional")),
                self.assertRaisesRegex(RuntimeError, "intentional"),
            ):
                run_preprocessing.main(
                    ["S1011", "bvh", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(run_dir)]
                )
            payload = json.loads((run_dir / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "FAILED")
            self.assertEqual(payload["stages"]["bvh"]["status"], "FAILED")
            with (
                patch("Data_Process.pipeline.runner.preflight_sources", return_value=([source], {})),
                patch("Data_Process.pipeline.runner.preflight_calibration"),
                patch("Data_Process.pipeline.runner.invoke_stage"),
                self.assertRaisesRegex(RuntimeError, "resume parameters differ"),
            ):
                run_preprocessing.main(
                    [
                        "S1011",
                        "bvh",
                        "--modalities", "rgb", "--project-root",
                        str(root),
                        "--run-dir",
                        str(run_dir),
                        "--frame-count",
                        "2",
                        "--resume",
                    ]
                )
            with (
                patch("Data_Process.pipeline.runner.preflight_sources", return_value=([source], {})),
                patch("Data_Process.pipeline.runner.preflight_calibration"),
                patch("Data_Process.pipeline.runner.invoke_stage"),
                patch("Data_Process.pipeline.runner.validate_stage_outputs", return_value={}),
            ):
                run_preprocessing.main(
                    [
                        "S1011",
                        "bvh",
                        "--modalities", "rgb", "--project-root",
                        str(root),
                        "--run-dir",
                        str(run_dir),
                        "--resume",
                    ]
                )
            recovered = json.loads((run_dir / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(recovered["status"], "PARTIAL")
            self.assertNotIn("error", recovered)
            self.assertGreaterEqual(len(recovered["error_history"]), 1)

    def test_manifest_upgrades_identity_to_full_source_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.source(root)
            identity = SessionIdentity(
                session_id=source.session_id,
                group_id=source.group_id,
                date=source.date,
                align_path=source.align_path,
                session_dir=source.session_dir,
            )
            path = root / "RUN_MANIFEST.json"
            parser = run_preprocessing.build_parser()
            mask_args = parser.parse_args(
                ["S1011", "masks", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(root / "run")]
            )
            run_preprocessing.load_or_create_manifest(path, mask_args, [identity], {})
            bvh_args = parser.parse_args(
                ["S1011", "bvh", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(root / "run")]
            )
            upgraded = run_preprocessing.load_or_create_manifest(path, bvh_args, [source], {})
            self.assertEqual(upgraded["sources"][0]["skeleton_id"], "1")
            self.assertEqual(upgraded["sources"][0]["bvh_path"], str(source.bvh_path))
            self.assertEqual(len(upgraded["invocations"]), 2)

    def test_manifest_accepts_validation_source_subset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.source(root)
            second = SessionSource(
                session_id="S3011",
                group_id="S3",
                date="20260422",
                align_path=root / "S3011.csv",
                session_dir=root / "S3011",
                skeleton_id="2",
                bvh_path=root / "S3011.bvh",
                trc_path=root / "S3011.trc",
            )
            path = root / "RUN_MANIFEST.json"
            parser = run_preprocessing.build_parser()
            all_args = parser.parse_args(
                ["S1011+S3011", "all", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(root / "run")]
            )
            for source in (first, second):
                for file in (source.align_path, source.bvh_path, source.trc_path):
                    file.touch(exist_ok=True)
            run_preprocessing.load_or_create_manifest(path, all_args, [first, second], {})
            validate_args = parser.parse_args(
                ["S3011", "validate", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(root / "run")]
            )
            subset = run_preprocessing.load_or_create_manifest(path, validate_args, [second], {})
            self.assertEqual([item["session_id"] for item in subset["sources"]], ["S1011", "S3011"])

    def test_all_run_with_skips_is_not_coverage_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "3_Result" / "processed").mkdir(parents=True)
            source = self.source(root)
            run_dir = root / "3_Result" / "processed" / "run"
            with (
                patch(
                    "Data_Process.pipeline.runner.preflight_sources",
                    return_value=([source], {"S1021": "missing"}),
                ),
                patch("Data_Process.pipeline.runner.preflight_calibration"),
                patch("Data_Process.pipeline.runner.invoke_stage"),
                patch("Data_Process.pipeline.runner.validate_stage_outputs", return_value={}),
            ):
                run_preprocessing.main(
                    [
                        "S1",
                        "all",
                        "--modalities", "rgb", "--project-root",
                        str(root),
                        "--run-dir",
                        str(run_dir),
                        "--skip-incomplete",
                    ]
                )
            manifest = json.loads((run_dir / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "PARTIAL")
            self.assertFalse(manifest["coverage_complete"])

    def test_completed_stage_resume_rejects_parameter_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "3_Result" / "processed").mkdir(parents=True)
            source = self.source(root)
            run_dir = root / "3_Result" / "processed" / "run"
            run_dir.mkdir()
            parser = run_preprocessing.build_parser()
            old_args = parser.parse_args(
                ["S1011", "bvh", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(run_dir)]
            )
            payload = run_preprocessing.load_or_create_manifest(
                run_dir / "RUN_MANIFEST.json", old_args, [source], {}
            )
            payload["stages"]["bvh"] = {
                "status": "COMPLETE",
                "parameters": run_preprocessing.stage_parameters("bvh", old_args),
            }
            run_preprocessing.write_json_atomic(run_dir / "RUN_MANIFEST.json", payload)
            with (
                patch("Data_Process.pipeline.runner.preflight_sources", return_value=([source], {})),
                patch("Data_Process.pipeline.runner.preflight_calibration"),
                self.assertRaisesRegex(RuntimeError, "resume parameters differ"),
            ):
                run_preprocessing.main(
                    [
                        "S1011",
                        "bvh",
                        "--modalities", "rgb", "--project-root",
                        str(root),
                        "--run-dir",
                        str(run_dir),
                        "--frame-count",
                        "2",
                        "--resume",
                    ]
                )

    def test_bvh_validator_requires_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.source(root)
            frame_path = (
                root
                / "mocap_camera_alignment"
                / source.session_id
                / "from_bvh"
                / "training_data"
                / "frames.csv"
            )
            frame_path.parent.mkdir(parents=True)
            frame_path.write_text("frame\n1\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "train_manifest.json"):
                run_preprocessing.validate_stage_outputs("bvh", [source], root)

    def test_removal_validator_accepts_empty_mask_without_projected_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.source(root)
            output = root / "marker_removal" / "method_1_offset" / "deepfillv2" / source.session_id
            output.mkdir(parents=True)
            (output / "manifest.json").write_text(
                '{"session": "S1011", "date": "20260419", "frame_count": 1}',
                encoding="utf-8",
            )
            with (output / "qc_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "session", "camera", "visual_frame",
                        "qc_flag",
                        "valid_projected_marker_count",
                        "markers_inside_human_mask_count",
                    ],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"session": "S1011", "camera": 1, "visual_frame": 1, "qc_flag": "ok", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1},
                        {"session": "S1011", "camera": 2, "visual_frame": 1, "qc_flag": "empty_repair_mask", "valid_projected_marker_count": 0, "markers_inside_human_mask_count": 0},
                        {"session": "S1011", "camera": 3, "visual_frame": 1, "qc_flag": "ok", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1},
                        {"session": "S1011", "camera": 4, "visual_frame": 1, "qc_flag": "ok", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1},
                    ]
                )
            summary = run_preprocessing.validate_stage_outputs("removal", [source], root)
            self.assertEqual(summary[source.session_id]["empty_repair_mask_rows"], 1)

    def test_removal_validator_rejects_empty_mask_with_projected_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.source(root)
            output = root / "marker_removal" / "method_1_offset" / "deepfillv2" / source.session_id
            output.mkdir(parents=True)
            (output / "manifest.json").write_text(
                '{"session": "S1011", "date": "20260419", "frame_count": 1}',
                encoding="utf-8",
            )
            with (output / "qc_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "session", "camera", "visual_frame",
                        "qc_flag",
                        "valid_projected_marker_count",
                        "markers_inside_human_mask_count",
                    ],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"session": "S1011", "camera": 1, "visual_frame": 1, "qc_flag": "ok", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1},
                        {"session": "S1011", "camera": 2, "visual_frame": 1, "qc_flag": "empty_repair_mask", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 0},
                        {"session": "S1011", "camera": 3, "visual_frame": 1, "qc_flag": "ok", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1},
                        {"session": "S1011", "camera": 4, "visual_frame": 1, "qc_flag": "ok", "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1},
                    ]
                )
            with self.assertRaisesRegex(RuntimeError, "empty masks despite projected markers"):
                run_preprocessing.validate_stage_outputs("removal", [source], root)

    def test_validation_validator_checks_marker_video_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.source(root)
            for origin in ("from_bvh", "from_marker"):
                manifest = root / "mocap_camera_alignment" / source.session_id / origin / "validation_manifest.json"
                manifest.parent.mkdir(parents=True)
                manifest.write_text(
                    '{"session": "S1011", "date": "20260419", "frame_count": 1}',
                    encoding="utf-8",
                )

            removal_root = root / "marker_removal" / "method_1_offset" / "deepfillv2" / source.session_id
            video_path = removal_root / "dynamic" / "validation.mp4"
            preview_path = removal_root / "dynamic" / "comparison.jpg"
            video_path.parent.mkdir(parents=True)
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (16, 16)
            )
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
            writer.release()
            self.assertTrue(cv2.imwrite(str(preview_path), np.zeros((16, 16, 3), dtype=np.uint8)))
            (removal_root / "validation_manifest.json").write_text(
                json.dumps(
                    {
                        "session": "S1011",
                        "date": "20260419",
                        "frame_count": 1,
                        "outputs": {
                            "validation_video": "marker_removal/method_1_offset/deepfillv2/S1011/dynamic/validation.mp4",
                            "mask_overlay_vs_inpaint_preview": "marker_removal/method_1_offset/deepfillv2/S1011/dynamic/comparison.jpg",
                        },
                    }
                ),
                encoding="utf-8",
            )

            for origin in ("from_bvh", "from_marker"):
                manifest = root / "mocap_camera_alignment" / source.session_id / origin / "validation_manifest.json"
                manifest.write_text(json.dumps({"session": "S1011", "date": "20260419",
                    "frame_pairs": [{"visual_frame": 1}], "dynamic_output": str(video_path),
                    "static_output": str(preview_path)}))
            human = root / "rgb_human_masks" / source.session_id / "validation_manifest.json"
            human.parent.mkdir(parents=True)
            human.write_text(json.dumps({"session": "S1011", "date": "20260419", "frame_count": 1,
                                         "outputs": {"video": str(video_path)}}))
            summary = run_preprocessing.validate_stage_outputs(
                "validate", [source], root, project_root=root
            )
            self.assertIn(source.session_id, summary)

    def test_nondefault_shift_reaches_every_motion_consumer(self):
        args = run_preprocessing.build_parser().parse_args(["S1011", "all", "--mocap-time-shift", "0.17"])
        from unittest.mock import Mock
        for stage in ("bvh", "markers", "removal", "validate"):
            with patch("Data_Process.pipeline.runner.call_cli") as call:
                run_preprocessing.invoke_stage(stage, "S1011", Path("/project"), Path("/run"), args)
                for invocation in call.call_args_list:
                    entry, argv = invocation.args
                    if entry is run_preprocessing.human_main:
                        continue
                    self.assertEqual(argv[argv.index("--mocap-time-shift") + 1], "0.17")

    def test_duplicate_observations_do_not_pass_row_count(self):
        from Data_Process.pipeline.validation import _observation_keys
        rows = [{"session": "S1011", "camera": 1, "visual_frame": 1}] * 4
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            _observation_keys(rows, "S1011")

    def test_cross_stage_frame_mismatch_rejected(self):
        from Data_Process.pipeline.validation import _compare_bvh_keys
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "mocap_camera_alignment/S1011/from_bvh/training_data/frames.csv"
            path.parent.mkdir(parents=True)
            path.write_text("session,camera,visual_frame,image_path\n" +
                            "".join(f"S1011,{c},1,source.jpg\n" for c in range(1, 5)))
            with self.assertRaisesRegex(RuntimeError, "Cross-stage"):
                _compare_bvh_keys(root, "S1011", {(c, 2) for c in range(1, 5)})

    def test_completed_resume_corruption_marks_stage_and_coverage_failed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.source(root)
            run = root / "3_Result/processed/test"
            argv = ["S1011", "bvh", "--modalities", "rgb", "--project-root", str(root), "--run-dir", str(run)]
            with patch("Data_Process.pipeline.runner.preflight_sources", return_value=([source], {})), \
                 patch("Data_Process.pipeline.runner.preflight_calibration"), \
                 patch("Data_Process.pipeline.runner.invoke_stage"), \
                 patch("Data_Process.pipeline.runner.validate_stage_outputs", return_value={}):
                run_preprocessing.main(argv)
            path = run / "RUN_MANIFEST.json"
            payload = json.loads(path.read_text())
            payload["coverage_complete"] = True
            path.write_text(json.dumps(payload))
            with patch("Data_Process.pipeline.runner.preflight_sources", return_value=([source], {})), \
                 patch("Data_Process.pipeline.runner.preflight_calibration"), \
                 patch("Data_Process.pipeline.runner.validate_stage_outputs", side_effect=RuntimeError("missing artifact")), \
                 self.assertRaisesRegex(RuntimeError, "missing artifact"):
                run_preprocessing.main([*argv, "--resume"])
            payload = json.loads(path.read_text())
            self.assertEqual(payload["status"], "FAILED")
            self.assertEqual(payload["stages"]["bvh"]["status"], "FAILED")
            self.assertFalse(payload["coverage_complete"])


if __name__ == "__main__":
    unittest.main()
