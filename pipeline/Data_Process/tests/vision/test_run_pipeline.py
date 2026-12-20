"""CPU-only coverage of the two-directory, one-step CLI contract."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import Data_Process.run_pipeline as pipeline
class RunPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.builds = self.root / "3_Result/processed/dataset_builds"
        self.artifacts = self.builds / "example"
        self.target = "S14051+S12052"
        # These inherited RGB tests isolate routing; multimodal source handling is
        # covered separately by pipeline integration tests.
        for target, value in (("Data_Process.pipeline.prepare.source_inventory", {}),
                              ("Data_Process.pipeline.prepare.freeze_pressure_inputs", {}),
                              ("Data_Process.common.storage.write_json_atomic", None)):
            stub = patch(target, return_value=value)
            stub.start()
            self.addCleanup(stub.stop)

    def argv(self, step, *options, artifacts=None):
        return [self.target, step, "--project-root", str(self.root), "--artifacts-dir",
                str(self.artifacts if artifacts is None else artifacts), "--modalities", "rgb", *options]

    def invoke(self, step, *options, artifacts=None, backend_result=None, backend_error=None):
        backend = Mock(return_value=backend_result, side_effect=backend_error)
        with (patch.object(pipeline, "import_module", return_value=SimpleNamespace(main=backend)) as importer,
              redirect_stdout(io.StringIO())):
            result = pipeline.main(self.argv(step, *options, artifacts=artifacts))
        return result, importer.call_args.args[0], backend.call_args.args[0]

    def reject(self, step, *options, artifacts=None):
        with (patch.object(pipeline, "import_module") as importer,
              redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught):
            pipeline.main(self.argv(step, *options, artifacts=artifacts))
        self.assertEqual(caught.exception.code, 2)
        importer.assert_not_called()

    def test_all_seven_steps_map_to_one_backend_and_fixed_paths(self):
        common = ["--project-root", str(self.root)]
        run = ["--run-dir", str(self.artifacts / "run")]
        for step in pipeline.STEPS:
            with self.subTest(step=step):
                result, module, argv = self.invoke(step)
                self.assertEqual(result, 0)
                if step in {"inspect", "prepare"}:
                    expected = [self.target, "--step", step, *common, "--review-dir",
                                str(self.artifacts / ("inputs" if step == "inspect" else "candidates"))]
                    if step == "prepare":
                        expected += ["--auto-select", "--frame-count", "24", "--stride", "4"]
                    self.assertEqual(module, "Data_Process.vision.alignment_review")
                    self.assertNotIn("--run-dir", argv)
                elif step in pipeline.PROCESSING:
                    expected = [self.target, "all" if step == "process" else step, *common, *run]
                    if step == "alignment":
                        expected += ["--alignment-review", str(self.artifacts / "candidates_evidence")]
                    expected += ["--modalities", "rgb"]
                    self.assertEqual(module, "Data_Process.pipeline.runner")
                else:
                    evidence = "publish_dryrun" if step == "preflight" else "publish_final"
                    expected = ["--target", self.target, *common, *run,
                                "--snapshot-dir", str(self.builds / "example_dataset"),
                                "--evidence-dir", str(self.artifacts / evidence), "--rgb", "repaired"]
                    expected += ["--modalities", "rgb"]
                    if step == "preflight":
                        expected += ["--dry-run"]
                    self.assertEqual(module, "Data_Process.pipeline.publish")
                self.assertEqual(argv, expected)
        self.assertFalse(self.builds.exists(), "CLI planning must not create outputs before backend validation")

    def test_prepare_sampling_gpu_and_date_inputs(self):
        options = ["--frame-count", "24", "--stride", "4", "--fps", "12.5", "--visual-frame", "0",
                   "--gpu-ids", "1,4", "--max-gpus", "2", "--time-shifts", "0.0", "0.4",
                   "--auto-sample-count", "12", "--sam-model-dir", "models/sam", "--sam-checkpoint", "models/sam.pt",
                   "--representative", "20260808=S12052", "--representative", "20260810=S14051",
                   "--date-config", "20260808=config.json"]
        _, _, argv = self.invoke("prepare", *options)
        self.assertEqual(argv.count("--auto-select"), 1)
        self.assertEqual(argv[argv.index("--time-shifts") + 1:], ["0.0", "0.4"])
        for name, value in (("frame-count", "24"), ("stride", "4"), ("fps", "12.5"),
                            ("visual-frame", "0"), ("gpu-ids", "1,4"), ("max-gpus", "2"),
                            ("auto-sample-count", "12"), ("sam-model-dir", "models/sam"),
                            ("sam-checkpoint", "models/sam.pt"),
                            ("date-config", "20260808=config.json")):
            self.assertEqual(argv[argv.index("--" + name) + 1], value)
        representatives = [argv[i + 1] for i, token in enumerate(argv) if token == "--representative"]
        self.assertEqual(representatives, ["20260808=S12052", "20260810=S14051"])

    def test_single_shift_aliases_map_to_the_correct_backend_option(self):
        for alias in ("--time-shift", "--mocap-time-shift"):
            for step in ("prepare", "alignment", "process", "validate"):
                with self.subTest(alias=alias, step=step):
                    _, _, argv = self.invoke(step, alias, "-0.25")
                    option = "--time-shifts" if step == "prepare" else "--mocap-time-shift"
                    self.assertEqual(argv[argv.index(option) + 1], "-0.25")

    def test_prepare_preview_defaults_do_not_limit_other_steps(self):
        for options, frame_count, stride in (([], "24", "4"), (["--frame-count", "8"], "8", "4"),
                                              (["--stride", "1"], "24", "1")):
            _, _, argv = self.invoke("prepare", *options)
            self.assertEqual(argv[argv.index("--frame-count") + 1], frame_count)
            self.assertEqual(argv[argv.index("--stride") + 1], stride)
            self.assertNotIn("--auto-sample-count", argv, "Scoring default remains owned by the backend")
        for step in ("alignment", "process", "validate"):
            _, _, argv = self.invoke(step)
            self.assertNotIn("--frame-count", argv)
            self.assertNotIn("--stride", argv)

    def test_alignment_defers_default_choice_and_forwards_explicit_override(self):
        _, _, default = self.invoke("alignment")
        self.assertIn("--alignment-review", default)
        self.assertNotIn("--alignment-choice", default)
        # The backend owns default choice loading, evidence checks and binding.
        choice = "20260808=body0_r180,20260810=body0_flip_cols"
        _, _, override = self.invoke("alignment", "--choice", choice)
        self.assertEqual(override[override.index("--alignment-choice") + 1], choice)
        self.assertEqual(override[override.index("--alignment-review") + 1],
                         str(self.artifacts / "candidates_evidence"))

    def test_bound_alignment_reuses_explicit_choice_on_resume(self):
        run = self.artifacts / "run"
        run.mkdir(parents=True)
        selection = run / "alignment_selection.json"
        selection.write_text('{"choice": "user_override"}')
        for options in ([], ["--resume"]):
            _, _, argv = self.invoke("alignment", *options)
            self.assertNotIn("--alignment-review", argv)
            self.assertNotIn("--alignment-choice", argv)
        _, _, argv = self.invoke("alignment", "--resume", "--choice", "user_override")
        self.assertIn("--alignment-review", argv)
        self.assertEqual(argv[argv.index("--alignment-choice") + 1], "user_override")
        self.assertEqual(selection.read_text(), '{"choice": "user_override"}')

    def test_process_forwards_models_and_resume_without_auto_validation(self):
        options = ["--gpu-ids", "1,4", "--max-gpus", "2", "--batch-size", "4", "--resume",
                   "--frame-count", "24", "--stride", "4", "--sam-model-dir", "models/sam",
                   "--sam-checkpoint", "models/sam.pt"]
        _, _, argv = self.invoke("process", *options)
        self.assertEqual(argv[:2], [self.target, "all"])
        for token in options:
            self.assertIn(token, argv)
        self.assertNotIn("--with-validation", argv)
        self.assertNotIn("--alignment-review", argv)
        for step in ("alignment", "validate"):
            _, _, forwarded = self.invoke(step, "--resume")
            self.assertIn("--resume", forwarded)

    def test_dataset_override_relative_paths_and_rgb(self):
        for step in ("preflight", "publish"):
            _, _, argv = self.invoke(step, "--dataset-dir", "snapshots/fresh", "--rgb", "raw",
                                     artifacts=Path("3_Result/processed/dataset_builds/example"))
            self.assertEqual(argv[argv.index("--snapshot-dir") + 1], str(self.root / "snapshots/fresh"))
            self.assertEqual(argv[argv.index("--rgb") + 1], "raw")

    def test_output_overlap_raw_and_workspace_boundaries_rejected_before_dispatch(self):
        for dataset in (self.artifacts, self.artifacts / "dataset", self.builds, self.root,
                        self.root / "1_Data", self.root / "0_Calibration/new",
                        self.root / "4_Dataset", self.root / "AlignReviews_csv/new",
                        self.root.parent / (self.root.name + "_outside")):
            with self.subTest(dataset=dataset):
                self.reject("publish", "--dataset-dir", str(dataset))
        for artifacts in (self.builds, self.root / "1_Data", self.root / "0_Calibration/new",
                          self.root / "4_Dataset", self.root / "RGB_Process/new"):
            with self.subTest(artifacts=artifacts):
                self.reject("inspect", artifacts=artifacts)
        self.assertFalse(self.builds.exists())

    def test_symlink_aliases_and_dangling_outputs_are_rejected(self):
        raw = self.root / "1_Data"
        raw.mkdir()
        self.builds.mkdir(parents=True)
        alias = self.builds / "raw_alias"
        alias.symlink_to(raw, target_is_directory=True)
        self.reject("inspect", artifacts=alias)
        self.artifacts.mkdir()
        (self.artifacts / "run").symlink_to(raw, target_is_directory=True)
        self.reject("alignment")
        (self.artifacts / "run").unlink()
        dataset_alias = self.root / "alias"
        dataset_alias.symlink_to(self.artifacts, target_is_directory=True)
        self.reject("preflight", "--dataset-dir", str(dataset_alias))
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "missing", target_is_directory=True)
        self.reject("publish", "--dataset-dir", str(dangling))

    def test_existing_outputs_never_overwritten(self):
        outputs = {"inspect": ["inputs"], "prepare": ["candidates", "candidates_fit", "candidates_evidence"],
                   "preflight": ["publish_dryrun"], "publish": ["publish_final"]}
        self.artifacts.mkdir(parents=True)
        for step, names in outputs.items():
            for name in names:
                with self.subTest(step=step, name=name):
                    directory = self.artifacts / name
                    directory.mkdir()
                    marker = directory / "keep.txt"
                    marker.write_text("unchanged")
                    self.reject(step)
                    self.assertEqual(marker.read_text(), "unchanged")
                    marker.unlink()
                    directory.rmdir()
        dataset = self.builds / "example_dataset"
        dataset.mkdir()
        for step in ("preflight", "publish"):
            self.reject(step)

    def test_existing_task_root_is_reused_across_steps(self):
        (self.artifacts / "inputs").mkdir(parents=True)
        (self.artifacts / "candidates_evidence").mkdir()
        (self.artifacts / "run").mkdir()
        self.invoke("alignment", "--resume")
        self.invoke("process")
        self.invoke("validate")
        self.invoke("preflight")

    def test_file_instead_of_directory_is_rejected(self):
        self.builds.mkdir(parents=True)
        self.artifacts.write_text("keep")
        self.reject("inspect")
        self.assertEqual(self.artifacts.read_text(), "keep")
        self.artifacts.unlink()
        self.artifacts.mkdir()
        (self.artifacts / "run").write_text("keep")
        self.reject("process")

    def test_irrelevant_or_invalid_options_are_not_silently_ignored(self):
        cases = [("inspect", "--dataset-dir", "new"), ("prepare", "--choice", "candidate"),
                 ("process", "--choice", "candidate"), ("process", "--time-shifts", "0", "0.4"),
                 ("alignment", "--gpu-ids", "1"), ("prepare", "--resume"),
                 ("publish", "--frame-count", "24"), ("validate", "--representative", "D=S"),
                 ("prepare", "--frame-count", "0"), ("process", "--stride", "-1"),
                 ("validate", "--fps", "nan"), ("prepare", "--time-shifts", "inf"),
                 ("alignment", "--time-shift", "nan"), ("process", "--batch-size", "0"),
                 ("prepare", "--max-gpus", "5"), ("alignment", "--choice", " "),
                 ("prepare", "--auto-sample-count", "3"), ("process", "--auto-sample-count", "8"),
                 ("prepare", "--visual-frame", "-1"),
                 ("prepare", "--time-shift", "0.4", "--time-shifts", "0.0", "0.4")]
        for step, *options in cases:
            with self.subTest(step=step, options=options):
                self.reject(step, *options)

    def test_required_output_and_explicit_step(self):
        for argv in ([self.target, "inspect"], [self.target, "--artifacts-dir", str(self.artifacts)],
                     self.argv("all"), self.argv("process", "--with-validation"),
                     self.argv("prepare", "--run-dir", "uncontrolled")):
            with (redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught):
                pipeline.main(argv)
            self.assertEqual(caught.exception.code, 2)

    def test_backend_exit_status_and_protection_errors_propagate(self):
        self.assertEqual(self.invoke("publish", backend_result=1)[0], 1)
        self.assertEqual(self.invoke("prepare", backend_result={"choice": "candidate"})[0], 0)
        with self.assertRaisesRegex(ValueError, "selection changed"):
            self.invoke("alignment", backend_error=ValueError("selection changed"))
        with self.assertRaises(SystemExit) as caught:
            self.invoke("process", backend_error=SystemExit(7))
        self.assertEqual(caught.exception.code, 7)


if __name__ == "__main__":
    unittest.main()
