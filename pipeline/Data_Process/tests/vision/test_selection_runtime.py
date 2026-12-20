"""Selection propagation at CLI boundaries; no model or GPU execution."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from Data_Process.vision.human_segmentation import cli as masks_cli
from Data_Process.vision.marker_removal import cli as removal_cli
from Data_Process.vision.mocap_camera_alignment import cli as bvh_cli, marker_cli


class SelectionRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "run"
        self.source = SimpleNamespace(session_id="S13051", date="20260810")
        self.selection = {"calibration_root": str(self.root / "selected"),
                          "mocap_time_shift": .17, "sessions": ["S13051"]}

    def motion_call(self, module, purpose, selection, options=(), sources=None):
        sources = sources or [self.source]
        with ExitStack() as stack:
            stack.enter_context(patch.object(module, "resolve_target_sources", return_value=sources))
            loaded = stack.enter_context(patch.object(module, "load_selection", return_value=selection))
            spatial = stack.enter_context(patch.object(module, "load_fixed_spatial_transform"))
            cameras = stack.enter_context(patch.object(module, "load_fixed_alignment_cameras"))
            operation = stack.enter_context(patch.object(
                module, "run_validation" if purpose == "validation" else "run_training_data"))
            module.main(["S13051", purpose, "--project-root", str(self.root),
                         "--run-dir", str(self.run), *options])
            return loaded, spatial, cameras, operation

    def test_motion_cli_uses_selected_parameters_and_shift_for_every_date(self):
        sources = [self.source, SimpleNamespace(session_id="S5051", date="20260804")]
        for module in (bvh_cli, marker_cli):
            for purpose in ("validation", "train-data"):
                with self.subTest(module=module.__name__, purpose=purpose):
                    loaded, spatial, cameras, operation = self.motion_call(
                        module, purpose, self.selection, sources=sources)
                    loaded.assert_called_once_with(self.root, self.run, sessions=["S13051", "S5051"])
                    for loader in (spatial, cameras):
                        paths = [call.kwargs["calibration_json"] for call in loader.call_args_list]
                        self.assertEqual(paths, [Path(self.selection["calibration_root"]) / s.date / f"{s.date}.json"
                                                 for s in sources])
                    self.assertEqual(operation.call_count, 2)
                    self.assertEqual(operation.call_args.args[1].mocap_time_shift, .17)

    def test_motion_preview_without_selection_keeps_explicit_parameters_and_legacy_default(self):
        for module in (bvh_cli, marker_cli):
            for purpose in ("validation", "train-data"):
                with self.subTest(module=module.__name__, purpose=purpose):
                    _, spatial, _, operation = self.motion_call(module, purpose, None)
                    self.assertIsNone(spatial.call_args.kwargs["calibration_json"])
                    self.assertEqual(operation.call_args.args[1].mocap_time_shift, .4)
            candidate = self.root / "candidate.json"
            _, spatial, _, operation = self.motion_call(
                module, "validation", None, ["--calibration-json", str(candidate), "--mocap-time-shift", ".23"])
            self.assertEqual(spatial.call_args.kwargs["calibration_json"], candidate)
            self.assertEqual(operation.call_args.args[1].mocap_time_shift, .23)

    def test_motion_explicit_conflicts_fail_before_loading_or_writing(self):
        for module in (bvh_cli, marker_cli):
            for options in (["--mocap-time-shift", ".4"], ["--calibration-json", str(self.root / "other.json")]):
                with self.subTest(module=module.__name__, options=options), \
                        patch.object(module, "resolve_target_sources", return_value=[self.source]), \
                        patch.object(module, "load_selection", return_value=self.selection), \
                        patch.object(module, "load_fixed_alignment_cameras") as cameras, \
                        patch.object(module, "run_training_data") as operation:
                    with self.assertRaisesRegex(ValueError, "conflicts with the alignment selection"):
                        module.main(["S13051", "train-data", "--project-root", str(self.root),
                                     "--run-dir", str(self.run), *options])
                    cameras.assert_not_called()
                    operation.assert_not_called()

    def test_motion_accepts_explicit_values_matching_selection(self):
        candidate = Path(self.selection["calibration_root"]) / "20260810/20260810.json"
        for module in (bvh_cli, marker_cli):
            self.motion_call(module, "validation", self.selection,
                             ["--mocap-time-shift", ".17", "--calibration-json", str(candidate)])

    def test_removal_requires_selection_and_uses_its_shift_and_root(self):
        for command in ("remove", "validation"):
            with self.subTest(command=command), \
                    patch.object(removal_cli, "resolve_target_sources", return_value=[self.source]), \
                    patch.object(removal_cli, "load_selection", return_value=self.selection) as loaded, \
                    patch.object(removal_cli, "run_remove") as remove, \
                    patch.object(removal_cli, "run_validation_session", return_value=self.run) as validate:
                removal_cli.main(["S13051", command, "--project-root", str(self.root), "--run-dir", str(self.run)])
                loaded.assert_called_once_with(self.root, self.run, sessions=["S13051"], required=True)
                config = (remove if command == "remove" else validate).call_args.args[2]
                self.assertEqual(config.mocap_time_shift_s, .17)
                self.assertEqual(config.calibration_root, Path(self.selection["calibration_root"]))
                with self.assertRaisesRegex(ValueError, "conflicts with the alignment selection"):
                    removal_cli.main(["S13051", command, "--project-root", str(self.root),
                                      "--run-dir", str(self.run), "--mocap-time-shift", ".4"])
                self.assertEqual((remove if command == "remove" else validate).call_count, 1)

    def test_removal_missing_selection_blocks_both_commands(self):
        for command in ("remove", "validation"):
            with self.subTest(command=command), \
                    patch.object(removal_cli, "resolve_target_sources", return_value=[self.source]), \
                    patch.object(removal_cli, "run_remove") as remove, \
                    patch.object(removal_cli, "run_validation_session") as validate:
                with self.assertRaises(ValueError):
                    removal_cli.main(["S13051", command, "--project-root", str(self.root), "--run-dir", str(self.run)])
                remove.assert_not_called()
                validate.assert_not_called()

    def test_masks_missing_selection_blocks_before_frame_selection_or_workers(self):
        args = masks_cli.build_parser().parse_args(["S13051", "masks", "--run-dir", str(self.run)])
        with patch.object(masks_cli, "select_frame_records") as frames, \
                patch.object(masks_cli, "resolve_mask_devices") as devices, \
                patch.object(masks_cli, "run_mask_jobs_on_devices") as workers:
            with self.assertRaises(ValueError):
                masks_cli.run_masks_for_sessions(self.root, [self.source], args)
            frames.assert_not_called()
            devices.assert_not_called()
            workers.assert_not_called()
        self.assertFalse(self.run.exists())

    def test_mask_validation_validates_selection_before_reading_frames(self):
        args = masks_cli.build_parser().parse_args(["S13051", "validation", "--run-dir", str(self.run)])
        with patch.object(masks_cli, "load_selection", side_effect=ValueError("changed selection")) as loaded, \
                patch.object(masks_cli, "select_frame_records") as frames:
            with self.assertRaisesRegex(ValueError, "changed selection"):
                masks_cli.run_validation(self.root, "20260810", "S13051", args)
            loaded.assert_called_once_with(self.root, args.run_dir, sessions=["S13051"])
            frames.assert_not_called()


if __name__ == "__main__":
    unittest.main()
