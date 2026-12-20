"""Focused filesystem and recovery regressions for formal face-blur execution."""

from collections import Counter
from contextlib import closing, contextmanager
import errno
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from Data_Process.dataset_maintenance.metadata import BBOX_COORDINATES, BBOX_SCHEMA, RECORDING_SCHEMA
from Data_Process.dataset_maintenance.reader import RecordingReader
from Data_Process.vision.face_blur.journal import DriftError, FrameSpec, Outcome, Publisher, digest, read_input
from Data_Process.vision.face_blur.plan import PLAN_DB, dataset_lock, freeze_plan, open_plan
from Data_Process.vision.face_blur.runner import (
    Parameters, SpaceBudget, choose_gpus, GPU, non_target_snapshot, verify_final,
)

RECORDING = "rgb/20260419/S11/rec20260419_235959_Test_S110_1"
KEY = f"{RECORDING}/1/1_000000.001.jpg"
MASK = f"{RECORDING}/human_masks/1/1_000000.001.png"
METRICS = {
    "outside_mask_changed_before_encode": 0, "input_size": [16, 12], "output_size": [16, 12],
    "input_format": "JPEG", "output_format": "JPEG",
}


def _image_bytes(color: int, *, png: bool = False) -> bytes:
    output = io.BytesIO()
    Image.new("L" if png else "RGB", (16, 12), color if png else (color, 40, 80)).save(
        output, "PNG" if png else "JPEG",
    )
    return output.getvalue()


@contextmanager
def _locked(dataset: Path, runtime: Path):
    with dataset_lock(dataset, exclusive=True, same_device_as=runtime) as descriptor:
        with Publisher(descriptor, runtime, {"plan_hash": "fixed"},
                       spool_limit=1 << 20, max_candidate_bytes=1 << 16) as publisher:
            publisher.start_maintenance()
            yield publisher


def _outcome(publisher: Publisher, plan, *, skip: bool = False) -> Outcome:
    spec = FrameSpec.from_row(plan.execute("SELECT * FROM frames WHERE key = ?", (KEY,)).fetchone())
    item = read_input(publisher.root_fd, spec, 1 << 16)
    return Outcome(spec, item.input_sha256, item.mask_sha256, METRICS,
                   jpeg=None if skip else _image_bytes(140), skip_reason="no_detection" if skip else None)


def _crash_after_replace(dataset: Path, runtime: Path, plan_path: Path) -> None:
    with closing(open_plan(plan_path)) as plan, _locked(dataset, runtime) as publisher:
        with patch.object(Publisher, "_finish_prepared", side_effect=lambda *args: os._exit(79)):
            publisher.publish_batch([_outcome(publisher, plan)])


class AtomicBlurTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset, self.runtime = self.root / "dataset", self.root / "runtime"
        self.runtime.mkdir()
        recording = self.dataset / RECORDING
        for camera in range(1, 5):
            (recording / str(camera)).mkdir(parents=True)
            (recording / "human_masks" / str(camera)).mkdir(parents=True)
        self.target = self.dataset / KEY
        self.target.write_bytes(_image_bytes(84))
        self.mask = self.dataset / MASK
        self.mask.write_bytes(_image_bytes(255, png=True))
        self.original = self.target.read_bytes()
        self.catalog = self.root / "plan"
        self.write_annotations()

    def write_annotations(self):
        date, group, recording = RECORDING.split("/")[1:]
        meta = {
            "schema": RECORDING_SCHEMA, "path_root": "dataset", "date": date, "group": group,
            "recording": recording, "session": "S1101", "rgb": "repaired", "repair_method": "method_1_offset",
            "bbox_path": f"{RECORDING}/bbox.json",
            "clock": {"cameras": {str(camera): {"origin_ms": 86399999, "day_offset": 0} for camera in range(1, 5)}},
        }
        bbox = {
            "schema": BBOX_SCHEMA, "coordinate_convention": BBOX_COORDINATES,
            "bbox_xyxy_normalized": {"1/1_000000.001.jpg": [0.2, 0.2, 0.6, 0.8]},
        }
        (self.dataset / RECORDING / "meta.json").write_text(json.dumps(meta))
        (self.dataset / RECORDING / "bbox.json").write_text(json.dumps(bbox))

    def freeze(self):
        receipt = freeze_plan(self.dataset, self.catalog, expected_frames=1, expected_recordings=1)
        return receipt, self.catalog / PLAN_DB

    def test_freeze_preserves_path_and_reports_malformed_annotation(self):
        self.mask.unlink()
        receipt, path = self.freeze()
        self.assertEqual(receipt["status"], "fail")
        self.assertEqual(receipt["counts"]["rgb"], 1)
        self.assertEqual(receipt["counts"]["ineligible"], 1)
        self.assertEqual(receipt["counts"]["issue_missing_mask"], 1)
        with closing(open_plan(path)) as plan:
            row = plan.execute("SELECT key,visual_time_ms,eligible FROM frames").fetchone()
            self.assertEqual(tuple(row), (KEY, 2, 0))

    def test_failure_before_replace_preserves_input_and_recovers(self):
        _, path = self.freeze()
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            result = _outcome(publisher, plan)
            with patch("Data_Process.vision.face_blur.journal.os.replace", side_effect=OSError(errno.EIO, "replace failed")):
                with self.assertRaises(OSError):
                    publisher.publish_batch([result])
            self.assertEqual(self.target.read_bytes(), self.original)
            self.assertEqual(publisher.counts()["prepared"], 1)
            self.assertTrue((publisher.spool / "000000001.jpg").is_file())
            publisher.recover(plan)
            self.assertEqual(self.target.read_bytes(), result.jpeg)
            self.assertEqual(publisher.counts()["blurred"], 1)

    def test_crash_after_replace_recovers_once_and_keeps_external_hardlink(self):
        external = self.root / "original-outside-dataset.jpg"
        external.hardlink_to(self.target)
        old_inode = external.stat().st_ino
        receipt, path = self.freeze()
        self.assertEqual(receipt["counts"]["rgb_nlink_gt1"], 1)
        process = multiprocessing.get_context("spawn").Process(
            target=_crash_after_replace, args=(self.dataset, self.runtime, path),
        )
        process.start()
        process.join(timeout=20)
        if process.is_alive():
            process.kill()
            process.join()
            self.fail("Crash simulation timed out")
        self.assertEqual(process.exitcode, 79)
        self.assertTrue((self.dataset / ".dataset-maintenance.json").is_file())
        self.assertEqual(external.read_bytes(), self.original)
        self.assertEqual(external.stat().st_ino, old_inode)
        self.assertNotEqual(self.target.stat().st_ino, old_inode)
        candidate = self.target.read_bytes()
        output_inode = self.target.stat().st_ino
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            self.assertEqual(publisher.counts()["prepared"], 1)
            publisher.recover(plan)
            publisher.recover(plan)
            self.assertEqual(self.target.read_bytes(), candidate)
            self.assertEqual(self.target.stat().st_ino, output_inode)
            self.assertEqual(publisher.counts()["blurred"], 1)
            self.assertEqual(publisher.database.execute("SELECT reclaimed_allocated FROM results").fetchone()[0], 0)
            self.assertEqual(list(publisher.spool.iterdir()), [])
            controls = non_target_snapshot(publisher.root_fd, ["20260419"])
            self.assertTrue(verify_final(publisher, plan, self.dataset, receipt, controls)["verified"])
            publisher.finish_maintenance()
        self.assertFalse((self.dataset / ".dataset-maintenance.json").exists())

    def test_truncated_candidate_does_not_replace_original(self):
        _, path = self.freeze()
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            result = _outcome(publisher, plan)
            real_commit = publisher._commit_prepared

            def truncate(prepared):
                os.truncate(publisher.spool / "000000001.jpg", 1)
                return real_commit(prepared)

            with patch.object(publisher, "_commit_prepared", side_effect=truncate):
                with self.assertRaisesRegex(DriftError, "candidate identity or hash changed"):
                    publisher.publish_batch([result])
            self.assertEqual(self.target.read_bytes(), self.original)
            self.assertEqual(publisher.counts()["prepared"], 1)

    def test_enospc_before_prepare_leaves_only_a_cleanable_spool_orphan(self):
        _, path = self.freeze()
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            result = _outcome(publisher, plan)

            def full(_value, name):
                (publisher.spool / name).write_bytes(b"partial")
                raise OSError(errno.ENOSPC, "spool full")

            with patch.object(publisher, "_stage", side_effect=full):
                with self.assertRaises(OSError) as caught:
                    publisher.publish_batch([result])
            self.assertEqual(caught.exception.errno, errno.ENOSPC)
            self.assertEqual(self.target.read_bytes(), self.original)
            self.assertEqual(publisher.counts(), {"prepared": 0, "blurred": 0, "skipped_no_reliable_face": 0, "error": 0})
            publisher.recover(plan)
            self.assertFalse(any(publisher.spool.iterdir()))

    def test_pending_prepared_target_drift_fails_closed(self):
        _, path = self.freeze()
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            result = _outcome(publisher, plan)
            with patch.object(publisher, "_commit_prepared", side_effect=OSError(errno.EIO, "aborted")):
                with self.assertRaises(OSError):
                    publisher.publish_batch([result])
            modified = _image_bytes(131)
            self.target.write_bytes(modified)
            with self.assertRaisesRegex(DriftError, "does not equal"):
                publisher.recover(plan)
            self.assertEqual(self.target.read_bytes(), modified)

    def test_skip_is_unchanged_and_recovery_detects_in_place_changes(self):
        _, path = self.freeze()
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            result = _outcome(publisher, plan, skip=True)
            publisher.publish_batch([result])
            publisher.recover(plan)
            self.assertEqual(self.target.read_bytes(), self.original)
            self.assertEqual(publisher.counts()["skipped_no_reliable_face"], 1)
            self.target.write_bytes(_image_bytes(210))
            with self.assertRaisesRegex(DriftError, "Skipped source identity changed"):
                publisher.recover(plan)

    def test_error_retry_is_bounded_and_keeps_original_identity(self):
        _, path = self.freeze()
        with closing(open_plan(path)) as plan, _locked(self.dataset, self.runtime) as publisher:
            candidate = _outcome(publisher, plan)
            result = Outcome(candidate.spec, candidate.input_sha256, candidate.mask_sha256, {},
                             error_reason="retriable_read_error")
            publisher.publish_batch([result])
            self.assertEqual(publisher.retry_errors(plan)["rescheduled"], 1)
            self.assertEqual(publisher.counts()["error"], 0)
            saved = publisher.database.execute("SELECT * FROM error_retries").fetchone()
            self.assertEqual(saved["input_sha256"], digest(self.original))
            publisher.publish_batch([result])
            summary = publisher.retry_errors(plan)
            self.assertEqual(summary["rescheduled"], 0)
            self.assertEqual(summary["retry_limit_reached"], 1)
            self.assertEqual(publisher.counts()["error"], 1)
            self.assertEqual(self.target.read_bytes(), self.original)

    def test_existing_dataset_readers_observe_maintenance_marker(self):
        self.freeze()
        with _locked(self.dataset, self.runtime) as publisher:
            with self.assertRaisesRegex(RuntimeError, "maintenance is active"):
                RecordingReader(self.dataset, RECORDING)
            with self.assertRaisesRegex(RuntimeError, "lock is held"):
                with dataset_lock(self.dataset, exclusive=False):
                    self.fail("Overlapping maintenance lock was accepted")
            marker = json.loads((self.dataset / ".dataset-maintenance.json").read_text())
            self.assertEqual(marker["journal"], str(publisher.journal_path))

    def test_low_space_prediction_blocks_before_publish(self):
        receipt, _ = self.freeze()
        params = Parameters(min_free_bytes=1 << 80, space_wait_seconds=0)
        with dataset_lock(self.dataset, exclusive=False) as directory:
            budget = SpaceBudget(directory, receipt, params)
            with self.assertRaisesRegex(RuntimeError, "Filesystem budget exhausted"):
                budget.check(lambda *args, **kwargs: None)
        self.assertEqual(digest(self.target.read_bytes()), digest(self.original))

    def test_early_hardlinks_do_not_project_onto_unlinked_photos(self):
        receipt = {
            "counts": {"eligible": 729059},
            "by_date_camera": {
                "20260419/1": {"eligible": 14123, "rgb_nlink_gt1": 710},
                "20260422/1": {"eligible": 714936, "rgb_nlink_gt1": 0},
            },
        }
        with dataset_lock(self.dataset, exclusive=False) as directory:
            budget = SpaceBudget(directory, receipt, Parameters())
            budget.record(Counter({"20260419/1/1": 256}), {"20260419/1/1": 256 * 560000})
            snapshot = budget.snapshot()
        self.assertEqual(snapshot["committed_net_allocated_bytes"], 143360000)
        self.assertEqual(snapshot["rolling_remaining_growth_bytes"], 454 * 560000)
        self.assertEqual(snapshot["rolling_growth_bytes_by_date_camera_and_link_class"],
                         {"20260419/1/1": 454 * 560000})

    def test_gpu_auto_sorts_usable_cards_without_changing_physical_identity(self):
        gpus = [GPU(i, f"GPU-{i}", "GPU", 46068, 46068 - (i + 1) * 4500, (i + 1) * 4500,
                    100 if i == 6 else 5) for i in range(8)]
        with patch("Data_Process.vision.face_blur.runner.gpu_inventory", return_value=gpus):
            selected = choose_gpus(Parameters())
            self.assertEqual([(device.index, n) for device, n in selected], [(7, 1), (5, 1), (4, 1), (3, 1)])
            explicit = choose_gpus(Parameters(gpus="3,5", workers_per_gpu="3:2,5:1"))
            self.assertEqual([(device.index, device.uuid, n) for device, n in explicit],
                             [(3, "GPU-3", 2), (5, "GPU-5", 1)])


if __name__ == "__main__":
    unittest.main()
