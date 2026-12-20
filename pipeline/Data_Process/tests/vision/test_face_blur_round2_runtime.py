"""Second-pass partition, byte binding, and end-to-end commit regressions."""

from contextlib import closing, contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from Data_Process.dataset_maintenance.metadata import BBOX_COORDINATES, BBOX_SCHEMA, RECORDING_SCHEMA
from Data_Process.tests.vision.test_face_blur_runtime import KEY, MASK, METRICS, RECORDING, _image_bytes
from Data_Process.vision.face_blur.journal import DriftError, FrameSpec, Outcome, Publisher, read_input
from Data_Process.vision.face_blur.plan import PLAN_DB, dataset_lock, freeze_plan, open_plan, write_json
from Data_Process.vision.face_blur.round2_plan import ROUND2_PLAN_SCHEMA, freeze_round2_fixture, freeze_round2_plan
from Data_Process.vision.face_blur.runner import Parameters, _infer, _round2_summary, non_target_snapshot, run_attempt, verify_final

RETRY_KEY = f"{RECORDING}/1/1_000000.002.jpg"
RETRY_MASK = f"{RECORDING}/human_masks/1/1_000000.002.png"
SKIP_KEY = f"{RECORDING}/1/1_000000.003.jpg"
SKIP_MASK = f"{RECORDING}/human_masks/1/1_000000.003.png"


class SecondPassRuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset, self.parent, self.second = (self.root / name for name in ("dataset", "parent", "second"))
        recording = self.dataset / RECORDING
        for camera in range(1, 5):
            (recording / str(camera)).mkdir(parents=True)
            (recording / "human_masks" / str(camera)).mkdir(parents=True)
        for i, (key, mask) in enumerate(((KEY, MASK), (RETRY_KEY, RETRY_MASK), (SKIP_KEY, SKIP_MASK)), 1):
            (self.dataset / key).write_bytes(_image_bytes(i * 32))
            (self.dataset / mask).write_bytes(_image_bytes(255, png=True))
        date, group, rec_name = RECORDING.split("/")[1:]
        write_json(recording / "meta.json", {
            "schema": RECORDING_SCHEMA, "path_root": "dataset", "date": date, "group": group,
            "recording": rec_name, "session": "S1101", "rgb": "repaired", "repair_method": "method_1_offset",
            "bbox_path": f"{RECORDING}/bbox.json",
            "clock": {"cameras": {str(camera): {"origin_ms": 86399999, "day_offset": 0} for camera in range(1, 5)}},
        })
        write_json(recording / "bbox.json", {
            "schema": BBOX_SCHEMA, "coordinate_convention": BBOX_COORDINATES,
            "bbox_xyxy_normalized": {
                key.rsplit("/", 2)[-2] + "/" + Path(key).name: [0.2, 0.2, 0.6, 0.8]
                for key in (KEY, RETRY_KEY, SKIP_KEY)
            },
        })
        old_plan = freeze_plan(self.dataset, self.parent / "plan", expected_frames=3, expected_recordings=1)
        with closing(open_plan(self.parent / "plan" / PLAN_DB)) as plan, self.publisher(self.parent, old_plan) as publisher:
            items = [read_input(publisher.root_fd, self.spec(plan, key), 8192) for key in (KEY, RETRY_KEY, SKIP_KEY)]
            publisher.publish_batch([
                Outcome(items[0].spec, items[0].input_sha256, items[0].mask_sha256, METRICS, jpeg=_image_bytes(155)),
                Outcome(items[1].spec, items[1].input_sha256, items[1].mask_sha256, {}, skip_reason="no_face_detection"),
                Outcome(items[2].spec, items[2].input_sha256, items[2].mask_sha256, {}, skip_reason="detector_confidence_low"),
            ])
            marker = dict(publisher.marker_payload)
            publisher.finish_maintenance()
        self.parent_attempt = self.parent / "runtime" / "attempt03"
        self.parent_attempt.mkdir()
        (self.parent_attempt / "EXIT_CODE").write_text("0\n")
        (self.parent / "validation").mkdir()
        counts = {"eligible": 3, "blurred": 1, "skipped_no_reliable_face": 2, "error": 0, "pending": 0, "prepared": 0}
        write_json(self.parent_attempt / "TERMINAL.json", {
            **counts, "exit_code": 0, "state": "completed_with_skips", "plan_sha256": old_plan["plan_sha256"],
            "maintenance_marker": False,
            "verification": {"verified": True, "online_input_decode_and_candidate_checks": True,
                             "terminal_frame_bindings_verified": 3, "rgb_name_count": 3},
        })
        write_json(self.parent / "validation" / "P4_VERIFICATION.json", {
            "status": "pass", "counts": counts, "frozen_plan_sha256": old_plan["plan_sha256"],
            "transaction_id": marker["transaction_id"], "journal": marker["journal"], "maintenance_marker_present": False,
        })

    @contextmanager
    def publisher(self, run: Path, plan_receipt: dict):
        runtime = run / "runtime"
        runtime.mkdir(exist_ok=True)
        with dataset_lock(self.dataset, exclusive=True, same_device_as=runtime) as root_fd:
            s = os.fstat(root_fd)
            binding = {"dataset_root": [str(self.dataset), s.st_dev, s.st_ino], "plan_sha256": plan_receipt["plan_sha256"]}
            with Publisher(root_fd, runtime, binding, spool_limit=1 << 20, max_candidate_bytes=8192) as publisher:
                publisher.start_maintenance()
                yield publisher

    @staticmethod
    def spec(plan, key: str) -> FrameSpec:
        return FrameSpec.from_row(plan.execute("SELECT * FROM frames WHERE key=?", (key,)).fetchone())

    def freeze(self) -> dict:
        return freeze_round2_plan(self.dataset, self.second / "plan", self.parent, expected_frames=3, expected_skips=2)

    def test_excludes_parent_blur_and_requires_verified_terminal(self):
        old_exit = self.parent_attempt / "EXIT_CODE"
        old_exit.write_text("3\n")
        with self.assertRaisesRegex(ValueError, "Parent plan, successful terminal"):
            self.freeze()
        old_exit.write_text("0\n")
        result = self.freeze()
        self.assertEqual(result["schema"], ROUND2_PLAN_SCHEMA)
        self.assertEqual((result["counts"]["eligible"], result["full_rgb_count"], result["protected_parent_blur_count"]), (2, 3, 1))
        with closing(open_plan(self.second / "plan" / PLAN_DB)) as plan:
            self.assertEqual([row["key"] for row in plan.execute("SELECT key FROM frames ORDER BY id")], [RETRY_KEY, SKIP_KEY])
            self.assertEqual(plan.execute("SELECT key FROM protected_frames").fetchone()["key"], KEY)

    def test_jpeg_and_mask_hashes_are_required_even_if_file_identity_is_same(self):
        self.freeze()
        with closing(open_plan(self.second / "plan" / PLAN_DB)) as plan, dataset_lock(self.dataset, exclusive=False) as root_fd:
            spec = self.spec(plan, RETRY_KEY)
            item = read_input(root_fd, spec, 8192)
            for path, original in ((self.dataset / RETRY_KEY, item.jpeg), (self.dataset / RETRY_MASK, item.mask)):
                info = path.stat()
                edits = bytearray(original)
                edits[30] ^= 1
                path.write_bytes(edits)
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
                with self.assertRaisesRegex(DriftError, "Bound source or human-mask digest changed"):
                    read_input(root_fd, spec, 8192)
                path.write_bytes(original)
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

    def test_fixture_cannot_schedule_parent_blurred_file(self):
        receipt = self.freeze()
        copy = self.root / "copy"
        shutil.copytree(self.dataset, copy)
        with self.assertRaisesRegex(ValueError, "outside the second-pass scope"):
            freeze_round2_fixture(copy, self.root / "fixture-plan", self.second / "plan" / PLAN_DB,
                                  receipt, expected_frames=3, expected_recordings=1)

    def test_second_pass_plan_requires_explicit_second_pass_runtime_mode(self):
        receipt = self.freeze()
        attempt = self.second / "runtime" / "attempt01"
        attempt.mkdir(parents=True)
        self.assertEqual(run_attempt(self.dataset, self.second, attempt, self.root / "unused-config.json",
                                     Parameters(), expected_plan_sha256=receipt["plan_sha256"]), 1)
        terminal = json.loads((attempt / "TERMINAL.json").read_bytes())
        self.assertIn("must be used together", terminal["reason"])
        self.assertFalse((self.dataset / ".dataset-maintenance.json").exists())

    def test_uses_distinct_covered_regions_and_passes_parent_reason(self):
        self.freeze()
        with closing(open_plan(self.second / "plan" / PLAN_DB)) as plan, dataset_lock(self.dataset, exclusive=False) as root_fd:
            item = read_input(root_fd, self.spec(plan, RETRY_KEY), 8192)
        seen = []

        def process(_models, _jpeg, _mask, _bbox, _config, *, prior_skip_reason):
            seen.append(prior_skip_reason)
            return SimpleNamespace(jpeg_bytes=_image_bytes(190), skip_reason=None, metrics={
                **METRICS, "covered_feature_regions": ["nose", "mouth"], "partial_feature_coverage": True,
            })
        outcome = _infer(process, None, None, item, "second_pass")
        self.assertEqual(seen, ["no_face_detection"])
        self.assertEqual(outcome.metrics["prior_skip_reason"], "no_face_detection")

        def repeated(*args, **kwargs):
            result = process(*args, **kwargs)
            result.metrics["covered_feature_regions"] = ["nose", "nose"]
            return result
        with self.assertRaisesRegex(RuntimeError, "two distinct"):
            _infer(repeated, None, None, item, "second_pass")

    def test_publisher_checks_parent_binding_and_recovers_with_full_inventory(self):
        old_file = (self.dataset / KEY).read_bytes()
        result = self.freeze()
        with closing(open_plan(self.second / "plan" / PLAN_DB)) as plan, self.publisher(self.second, result) as publisher:
            item = read_input(publisher.root_fd, self.spec(plan, RETRY_KEY), 8192)
            metrics = {**METRICS, "prior_skip_reason": item.spec.prior_skip_reason,
                       "covered_feature_regions": ["nose", "mouth"], "partial_feature_coverage": True,
                       "admitted_by_feature_count": True, "detector_source": "person_multiscale",
                       "segmentation_source": "sapiens_lite_0_3b"}
            good = Outcome(item.spec, item.input_sha256, item.mask_sha256, metrics, jpeg=_image_bytes(211))
            with self.assertRaisesRegex(DriftError, "frozen parent skip"):
                publisher.publish_batch([replace(good, input_sha256="0" * 64)])
            with patch.object(publisher, "_commit_prepared", side_effect=OSError("interrupted after PREPARED")):
                with self.assertRaises(OSError):
                    publisher.publish_batch([good])
            self.assertEqual((self.dataset / RETRY_KEY).read_bytes(), item.jpeg)
            publisher.recover(plan)
            publisher.recover(plan)
            self.assertEqual((self.dataset / RETRY_KEY).read_bytes(), good.jpeg)
            self.assertEqual((self.dataset / KEY).read_bytes(), old_file)

            skipped = read_input(publisher.root_fd, self.spec(plan, SKIP_KEY), 8192)
            publisher.publish_batch([Outcome(skipped.spec, skipped.input_sha256, skipped.mask_sha256,
                                              {"prior_skip_reason": skipped.spec.prior_skip_reason},
                                              skip_reason="no_face_detection")])
            controls = non_target_snapshot(publisher.root_fd, ["20260419"])
            verified = verify_final(publisher, plan, self.dataset, result, controls)
            self.assertEqual((verified["rgb_name_count"], verified["terminal_frame_bindings_verified"],
                              verified["protected_parent_blur_identities_verified"]), (3, 2, 1))
            self.assertEqual(_round2_summary(publisher.database)["blurred_partial_visible_feature_coverage"], 1)
            (self.dataset / KEY).write_bytes(_image_bytes(74))
            with self.assertRaisesRegex(DriftError, "Already blurred first-pass image changed"):
                verify_final(publisher, plan, self.dataset, result, controls)


if __name__ == "__main__":
    unittest.main()
