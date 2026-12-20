"""CPU fixtures for marker repair safety and recovery; no model forward."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from Data_Process.vision.marker_removal import cli, pipeline, context as context_module
from Data_Process.vision.marker_removal.config import RemovalConfig, get_method, METHOD_1_ID
from Data_Process.vision.marker_removal.context import human_mask_root, selected_visual_frames, session_contract
from Data_Process.vision.marker_removal.pathing import file_sha256
from Data_Process.vision.mocap_camera_alignment.calibration import Camera
from Data_Process.vision.mocap_camera_alignment.marker_trc import MarkerTrcMotion


@dataclass
class IdentityTransform:
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points):
        return points @ self.rotation.T + self.translation


class MarkerRemovalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = RemovalConfig(
            project_root=self.root, run_dir=self.root / "run", method=get_method(METHOD_1_ID),
            command="remove", visual_frame=None, frame_count=None, stride=1, fps=1,
            checkpoint=self.root / "checkpoint.pth", device="cpu", batch_size=1, resume=False)
        self.config.checkpoint.write_bytes(b"fixture only; never loaded")
        self.rgb = self.root / "rgb.png"
        cv2.imwrite(str(self.rgb), np.full((81, 81, 3), 20, dtype=np.uint8))
        self.mask = human_mask_root(self.config) / "S5051/1/rgb.png"
        self.mask.parent.mkdir(parents=True)
        cv2.imwrite(str(self.mask), np.full((81, 81), 255, dtype=np.uint8))
        trc = self.root / "S5051.trc"
        trc.write_text("fixture markers", encoding="utf-8")
        sync = self.root / "sync.csv"
        sync.write_text("fixture sync", encoding="utf-8")
        self.context = SimpleNamespace(
            markers=MarkerTrcMotion(trc, "1", ("HEAD",), (0,),
                                   np.array([[[40., 40., 1.]]]), np.array([[True]]), 0.01),
            spatial_transform=IdentityTransform(np.eye(3), np.zeros(3)),
            camera_calibration=SimpleNamespace(cameras={1: Camera(1, np.eye(3), np.zeros(5),
                                                                    np.eye(3), np.zeros(3))}),
            sync_csv_path=sync, frame_pairs=[(1, 0., 0.)],
            image_timelines={1: SimpleNamespace(image_for_visual_time=lambda time: self.rgb)})
        self.addCleanup(patch.stopall)
        patch.object(pipeline, "load_session_context", return_value=self.context).start()
        self.inpainter = Mock()
        self.inpainter.repair.side_effect = lambda image, mask, human: image.copy()

    def prepare(self):
        return pipeline.prepare_remove_session("S5051", "20260804", self.config)

    def remove(self, config=None):
        return pipeline.run_camera_remove("S5051", "20260804", 1, config or self.config, self.inpainter)

    def test_missing_mask_fails_without_canonical_fallback(self):
        canonical = human_mask_root(replace(self.config, human_mask_source="canonical")) / "S5051/1/rgb.png"
        canonical.parent.mkdir(parents=True)
        canonical.write_bytes(self.mask.read_bytes())
        self.mask.unlink()
        output = self.prepare()
        with self.assertRaisesRegex(FileNotFoundError, "human mask"):
            self.remove()
        self.inpainter.repair.assert_not_called()
        self.assertEqual(list(output.rglob("*.jpg")), [])

    def test_independent_cli_propagates_missing_mask_failure(self):
        self.mask.unlink()
        checkpoint = self.root / cli.DEFAULT_CHECKPOINT
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"fixture checkpoint")
        source = SimpleNamespace(session_id="S5051", date="20260804")

        def run_cpu_fixture(jobs, devices, config):
            return [self.remove(config)]

        with patch.object(cli, "resolve_target_sources", return_value=[source]), \
                patch.object(cli, "load_selection", return_value={"calibration_root": str(self.root / "selected"),
                                                                 "mocap_time_shift": 0.4, "sessions": ["S5051"]}), \
                patch.object(cli, "resolve_devices", return_value=["cpu"]), \
                patch.object(cli, "run_camera_jobs_on_devices", side_effect=run_cpu_fixture):
            with self.assertRaisesRegex(FileNotFoundError, "human mask"):
                cli.main(["S5051", "remove", "--project-root", str(self.root),
                      "--run-dir", str(self.root / "new_run"),
                          "--run-dir", str(self.config.run_dir), "--device", "cpu"])
        self.inpainter.repair.assert_not_called()

    def test_human_mask_dimensions_must_match_rgb(self):
        self.prepare()
        cv2.imwrite(str(self.mask), np.full((40, 40), 255, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "does not match image shape"):
            self.remove()
        self.inpainter.repair.assert_not_called()

    def test_explicit_canonical_source_is_used_and_hashed(self):
        self.config = replace(self.config, human_mask_source="canonical")
        canonical = human_mask_root(self.config) / "S5051/1/rgb.png"
        canonical.parent.mkdir(parents=True)
        canonical.write_bytes(self.mask.read_bytes())
        self.mask.unlink()
        output = self.prepare()
        self.remove()
        receipt = json.loads((output / "camera_1/resume.json").read_text())["frame1_rgb"]
        self.assertEqual(receipt["inputs"]["human_mask"], str(canonical))
        self.assertEqual(receipt["inputs"]["human_mask_sha256"], file_sha256(canonical))

    def test_default_rerun_refuses_existing_outputs_without_deleting_them(self):
        output = self.prepare()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(sentinel.read_text(), "keep")

    def test_resume_reuses_verified_pair_and_preserves_128_mask(self):
        output = self.prepare()
        self.remove()
        self.inpainter.repair.reset_mock()
        resume = replace(self.config, resume=True)
        pipeline.prepare_remove_session("S5051", "20260804", resume)
        self.remove(resume)
        self.inpainter.repair.assert_not_called()
        mask = cv2.imread(str(output / "camera_1/masks/frame1_rgb.png"), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(set(np.unique(mask)), {0, 128})

    def test_resume_rejects_changed_shift_model_and_geometry(self):
        self.prepare()
        for key, value in (("mocap_time_shift_s", 0.12), ("roi_pad_px", 64)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "contract"):
                pipeline.prepare_remove_session("S5051", "20260804",
                                                replace(self.config, resume=True, **{key: value}))
        self.config.checkpoint.write_bytes(b"new checkpoint")
        with self.assertRaisesRegex(ValueError, "contract"):
            pipeline.prepare_remove_session("S5051", "20260804", replace(self.config, resume=True))

    def test_resume_rejects_changed_inputs_or_outputs(self):
        output = self.prepare()
        self.remove()
        for path in (self.mask, self.rgb, output / "camera_1/masks/frame1_rgb.png",
                     output / "camera_1/deepfillv2/frame1_rgb.jpg"):
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "mismatch"):
                self.remove(replace(self.config, resume=True))
            path.write_bytes(original)

    def test_resume_rejects_missing_member_of_verified_pair(self):
        output = self.prepare()
        self.remove()
        (output / "camera_1/masks/frame1_rgb.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "pair is incomplete"):
            self.remove(replace(self.config, resume=True))

    def test_uncommitted_partial_camera_recomputes_both_artifacts(self):
        output = self.prepare()
        self.remove()
        (output / "camera_1/resume.json").unlink()
        (output / "camera_1/masks/frame1_rgb.png").write_bytes(b"broken")
        self.inpainter.repair.reset_mock()
        self.remove(replace(self.config, resume=True))
        self.inpainter.repair.assert_called_once()
        mask = cv2.imread(str(output / "camera_1/masks/frame1_rgb.png"), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(mask[40, 40], 128)

    def test_empty_mask_with_projected_marker_fails(self):
        self.prepare()
        cv2.imwrite(str(self.mask), np.zeros((81, 81), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "Empty repair mask"):
            self.remove()
        self.inpainter.repair.assert_not_called()

    def test_no_valid_marker_is_auditable_empty_mask(self):
        self.context.markers.valid[:] = False
        output = self.prepare()
        result = self.remove()
        rows = pipeline.read_csv(Path(result["qc_csv"]))
        self.assertIn("empty_repair_mask", rows[0]["qc_flag"])
        self.assertTrue((output / "camera_1/deepfillv2/frame1_rgb.jpg").is_file())
        self.inpainter.repair.assert_not_called()

    def test_nonpositive_depth_marker_is_not_repaired(self):
        self.context.markers.positions[:, :, 2] = -1
        self.prepare()
        self.remove()
        self.inpainter.repair.assert_not_called()

    def test_source_root_and_frame_selection_are_explicit(self):
        self.assertEqual(human_mask_root(replace(self.config, human_mask_source="custom_masks")),
                         self.root / "custom_masks")
        sync = SimpleNamespace(visual_start_frame=10, visual_end_frame=14, session_id="S5051")
        self.assertEqual(selected_visual_frames(sync, replace(self.config, stride=2, frame_count=3)),
                         [10, 12, 14])
        with self.assertRaisesRegex(ValueError, "exceeds synchronized range"):
            selected_visual_frames(sync, replace(self.config, stride=2, frame_count=4))

    def test_loaded_context_rejects_trc_and_rgb_coverage_overflow(self):
        source = SimpleNamespace(date="20260804", trc_path=self.context.markers.source_path, skeleton_id="1")
        sync = SimpleNamespace(date="20260804", session_id="S5051", visual_start_frame=1,
                               visual_end_frame=1, visual_time_from_frame=lambda frame: 0.1,
                               mocap_frame_float_from_visual_frame=lambda frame, dt, shift: shift / dt)
        timeline = SimpleNamespace(relative_times_s=(0., 1.))
        functions = {"resolve_session_source": source, "load_sync_marks": sync,
                     "load_marker_trc": self.context.markers,
                     "load_fixed_spatial_transform": self.context.spatial_transform,
                     "load_fixed_alignment_cameras": self.context.camera_calibration,
                     "locate_session_dir": self.root, "build_camera_image_timelines": {1: timeline}}
        from contextlib import ExitStack
        with ExitStack() as stack:
            loaders = {}
            for name, result in functions.items():
                loaders[name] = stack.enter_context(patch.object(context_module, name, return_value=result))
            zero_shift = replace(self.config, mocap_time_shift_s=0.)
            loaded = context_module.load_session_context("S5051", "20260804", zero_shift)
            self.assertEqual(loaded.frame_pairs, [(1, 0., 0.1)])
            selected = replace(zero_shift, calibration_root=self.root / "selected")
            context_module.load_session_context("S5051", "20260804", selected)
            for name in ("load_fixed_spatial_transform", "load_fixed_alignment_cameras"):
                loaders[name].assert_called_with(self.root, "20260804",
                                                calibration_json=self.root / "selected/20260804/20260804.json")
            with self.assertRaisesRegex(ValueError, "outside motion coverage"):
                context_module.load_session_context("S5051", "20260804", self.config)
            timeline.relative_times_s = (0., 0.01)
            with self.assertRaisesRegex(ValueError, "timeline coverage"):
                context_module.load_session_context("S5051", "20260804", zero_shift)

    def test_contract_changes_when_geometry_changes(self):
        before = session_contract(self.context, self.config)
        self.assertNotEqual(before, session_contract(self.context, replace(self.config, calibration_root=self.root / "selected")))
        self.context.spatial_transform.translation[0] = 1
        self.assertNotEqual(before, session_contract(self.context, self.config))

    def test_validation_checks_mapping_but_does_not_require_inference_batch_size(self):
        output = self.prepare()
        render_config = replace(self.config, command="validation", batch_size=8, fps=12)
        pipeline.require_session_contract(output, session_contract(self.context, render_config), validation=True)
        with self.assertRaisesRegex(ValueError, "contract"):
            changed = replace(render_config, mocap_time_shift_s=0.18)
            pipeline.require_session_contract(output, session_contract(self.context, changed), validation=True)

    def test_cli_threads_nondefault_shift_and_mask_source_to_worker_config(self):
        source = SimpleNamespace(session_id="S5051", date="20260804")
        with patch.object(cli, "resolve_target_sources", return_value=[source]), \
                patch.object(cli, "load_selection", return_value={"calibration_root": str(self.root / "selected"),
                                                                 "mocap_time_shift": 0.17, "sessions": ["S5051"]}), \
                patch.object(cli, "run_remove") as run:
            cli.main(["S5051", "remove", "--project-root", str(self.root),
                      "--run-dir", str(self.root / "new_run"),
                      "--mocap-time-shift", "0.17", "--human-mask-source", "canonical"])
        config = run.call_args.args[2]
        self.assertEqual(config.mocap_time_shift_s, 0.17)
        self.assertEqual(config.human_mask_source, "canonical")
        self.assertEqual(config.calibration_root, self.root / "selected")

    def test_cli_requires_explicit_output_run(self):
        with self.assertRaisesRegex(SystemExit, "explicit --run-dir"):
            cli.main(["S5051", "remove", "--project-root", str(self.root)])


if __name__ == "__main__":
    unittest.main()
