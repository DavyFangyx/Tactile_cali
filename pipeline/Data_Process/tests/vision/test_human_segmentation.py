from __future__ import annotations

import json
from dataclasses import replace
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from Data_Process.vision.human_segmentation import cli
from Data_Process.vision.human_segmentation.outputs import write_csv, write_manifest
from Data_Process.vision.human_segmentation.records import FrameRecord, MaskCandidate
from Data_Process.vision.human_segmentation.rows import index_row, read_index, record_key
from Data_Process.vision.human_segmentation.sam31 import candidates_from_video_output
from Data_Process.vision.human_segmentation.segmentation import segment_camera_sequence


class FakeTracker:
    def __init__(self):
        self.calls = []
        self.mask = np.zeros((24, 32), dtype=np.uint8)
        self.mask[4:14, 5:15] = 255

    def track(self, image_paths, *, init_search_frames=0):
        self.calls.append(list(image_paths))
        candidate = MaskCandidate(self.mask, 0.9123456789012345, (0.123456789012345, 0.2, 0.6, 0.8))
        return {index: [candidate] for index in range(len(image_paths))}


class HumanSegmentationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="human_segmentation_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "run" / "rgb_human_masks" / "S13051"
        self.tracker = FakeTracker()

    def records(self, count=3, camera=1):
        records = []
        for frame in range(count):
            image_path = self.root / "images" / str(camera) / f"frame{frame}.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            self.assertTrue(cv2.imwrite(str(image_path), np.full((24, 32, 3), 64, dtype=np.uint8)))
            records.append(FrameRecord("S13051", "20260810", camera, frame, frame / 40,
                                       image_path, self.output / str(camera) / f"frame{frame}.png"))
        return records

    def save_row(self, record, mask=None):
        record.mask_path.parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(cv2.imwrite(str(record.mask_path), self.tracker.mask if mask is None else mask))
        row = index_row(record, "ok", conf=0.9, bbox=(0.1, 0.2, 0.8, 0.9), mask=self.tracker.mask)
        row.update(bbox_x1="0.123456789012345678901234567890", conf="0.91234567890123456789",
                   bbox_source="external_annotations", bbox_revision="20260928")
        return row

    def segment(self, records, **kwargs):
        return segment_camera_sequence(self.tracker, records, resume=True, postprocess="none",
                                       min_area_ratio=0.001, max_area_ratio=0.9,
                                       clip_frame_count=kwargs.pop("clip_frame_count", 4),
                                       clip_init_search=2, **kwargs)

    def resume_args(self):
        args = cli.build_parser().parse_args([
            "S13051", "masks", "--project-root", str(self.root), "--run-dir", str(self.root / "run"),
            "--model-dir", str(self.root / "model"), "--resume", "--device", "cpu",
        ])
        args.run_dir = self.root / "run"
        return args

    def selected_alignment(self):
        return patch.object(cli, "load_selection", return_value={
            "calibration_root": str(self.root / "selected"),
            "mocap_time_shift": 0.4, "sessions": ["S13051"],
        })

    def write_contract(self, args):
        self.output.mkdir(parents=True, exist_ok=True)
        write_manifest(self.output, self.root, "20260810", "S13051", args, [], [], [])

    def run_fake_jobs(self, jobs, devices, config):
        return [{"session": job["session"], "index_rows": self.segment(job["records"], existing_rows=job["existing_rows"])}
                for job in jobs]

    def test_repeated_rgb_reuses_first_mask_without_overwriting_index_area(self):
        first = self.records(1)[0]
        records = [first, replace(first, visual_frame=1, visual_time_s=0.025)]
        smaller = self.tracker.mask.copy()
        smaller[8:] = 0
        candidates = [MaskCandidate(mask, 0.9, (0.1, 0.2, 0.8, 0.9))
                      for mask in (self.tracker.mask, smaller)]
        with patch.object(self.tracker, "track", return_value={0: [candidates[0]], 1: [candidates[1]]}):
            rows = self.segment(records)
        saved = cv2.imread(str(first.mask_path), 0)
        self.assertEqual([row["visual_frame"] for row in rows], [0, 1])
        self.assertEqual([row["mask_area"] for row in rows], [int(np.count_nonzero(saved))]*2)
        np.testing.assert_array_equal(saved, self.tracker.mask)

    def test_resume_preserves_complete_row_and_png_bytes(self):
        records = self.records(1)
        old = self.save_row(records[0])
        before = records[0].mask_path.read_bytes()
        rows = self.segment(records, existing_rows={record_key(records[0]): old})
        self.assertEqual(rows, [old])
        self.assertEqual(self.tracker.calls, [])
        self.assertEqual(records[0].mask_path.read_bytes(), before)

    def test_partial_resume_replays_original_clip_boundaries(self):
        records = self.records(7)
        old = {record_key(record): self.save_row(record) for record in records if record.visual_frame in {0, 2, 4, 5}}
        rows = self.segment(records, existing_rows=old, clip_frame_count=3)
        self.assertEqual(self.tracker.calls, [
            [r.image_path for r in records[:3]], [r.image_path for r in records[3:6]], [records[6].image_path],
        ])
        for record, row in zip(records, rows, strict=True):
            if record_key(record) in old:
                self.assertEqual(row, old[record_key(record)])

    def test_saved_mask_restores_subject_continuity_across_resume_gap(self):
        records = self.records(3)
        left = np.zeros((24, 32), dtype=np.uint8)
        left[4:14, 1:9] = 255
        right = np.fliplr(left).copy()
        old = self.save_row(records[1], right)
        candidates = [MaskCandidate(mask, 0.9, (0.1, 0.2, 0.8, 0.9)) for mask in (left, right)]
        with patch.object(self.tracker, "track", return_value={0: candidates, 1: candidates, 2: candidates}):
            self.segment(records, existing_rows={record_key(records[1]): old})
        np.testing.assert_array_equal(cv2.imread(str(records[0].mask_path), 0), left)
        np.testing.assert_array_equal(cv2.imread(str(records[2].mask_path), 0), right)

    def test_missing_png_preserves_revised_bbox_conf_and_extra_fields(self):
        record = self.records(1)[0]
        old = self.save_row(record)
        record.mask_path.unlink()
        row = self.segment([record], existing_rows={record_key(record): old})[0]
        for field in ("bbox_x1", "conf", "bbox_source", "bbox_revision"):
            self.assertEqual(row[field], old[field])
        self.assertEqual(row["status"], "ok")
        self.assertTrue(record.mask_path.exists())

    def test_resume_refuses_orphan_mask_and_changed_source(self):
        record = self.records(1)[0]
        old = self.save_row(record)
        with self.assertRaisesRegex(ValueError, "lacks an indexed bbox"):
            self.segment([record])
        old["image_path"] = str(self.root / "different.jpg")
        with self.assertRaisesRegex(ValueError, "image_path differs"):
            self.segment([record], existing_rows={record_key(record): old})
        self.assertEqual(self.tracker.calls, [])

    def test_index_rejects_duplicate_keys(self):
        record = self.records(1)[0]
        row = self.save_row(record)
        path = self.output / "masks_index.csv"
        fields = list(row)
        write_csv(path, fields, [row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate frame key"):
            read_index(path)

    def test_subset_resume_preserves_unselected_rows_and_schema(self):
        records = self.records(3)
        old = [self.save_row(record) for record in records]
        write_csv(self.output / "masks_index.csv", list(old[0]), old)
        args = cli.build_parser().parse_args(["S13051", "masks", "--run-dir", str(self.root / "run"), "--resume", "--device", "cpu"])
        args.run_dir = self.root / "run"
        args.model_dir = str(self.root / "model")
        self.write_contract(args)
        source = SimpleNamespace(session_id="S13051", date="20260810")

        with self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=[records[1]]), patch.object(cli, "run_mask_jobs_on_devices", side_effect=self.run_fake_jobs):
            cli.run_masks_for_sessions(self.root, [source], args)
        rows = list(read_index(self.output / "masks_index.csv").values())
        for actual, expected in zip(rows, old, strict=True):
            self.assertEqual(actual, {key: str(value) for key, value in expected.items()})
        manifest = json.loads((self.output / "segmentation_manifest.json").read_text())
        self.assertEqual(manifest["frame_records"], 3)
        self.assertEqual(manifest["selected_frame_records"], 1)

    def test_cli_resume_rejects_changed_generation_parameters_before_workers(self):
        records = self.records(2)
        old = self.save_row(records[0])
        write_csv(self.output / "masks_index.csv", list(old), [old])
        args = self.resume_args()
        self.write_contract(args)
        paths = [self.output / "masks_index.csv", self.output / "segmentation_manifest.json", records[0].mask_path]
        before = [path.read_bytes() for path in paths]
        changes = {
            "clip_frame_count": 20, "clip_init_search": 0, "prompt": "human", "model_dir": str(self.root / "other_model"),
            "checkpoint": str(self.root / "other.pt"), "conf": 0.5, "postprocess": "none", "min_area_ratio": 0.002,
            "max_area_ratio": 0.8, "stride": 2, "visual_frame": 1, "frame_count": 1, "project_root": str(self.root / "other"),
        }
        for field, value in changes.items():
            with self.subTest(field=field), self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=records), patch.object(cli, "run_mask_jobs_on_devices") as workers, patch.object(cli, "resolve_mask_devices") as devices:
                changed = SimpleNamespace(**{**vars(args), field: value})
                with self.assertRaisesRegex(ValueError, f"Resume parameters differ: {field}"):
                    cli.run_masks_for_sessions(self.root, [SimpleNamespace(session_id="S13051", date="20260810")], changed)
                workers.assert_not_called()
                devices.assert_not_called()
                self.assertEqual([path.read_bytes() for path in paths], before)
                self.assertFalse(records[1].mask_path.exists())

    def test_cli_resume_requires_manifest_and_complete_command_args(self):
        records = self.records(1)
        old = self.save_row(records[0])
        write_csv(self.output / "masks_index.csv", list(old), [old])
        args = self.resume_args()
        source = SimpleNamespace(session_id="S13051", date="20260810")
        path = self.output / "segmentation_manifest.json"
        with self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=records), patch.object(cli, "run_mask_jobs_on_devices") as workers:
            for text in (None, "invalid json", json.dumps({"session": source.session_id, "date": source.date})):
                with self.subTest(manifest=text):
                    if text is not None:
                        path.write_text(text)
                    with self.assertRaises(ValueError):
                        cli.run_masks_for_sessions(self.root, [source], args)
            self.write_contract(args)
            complete = json.loads(path.read_text())
            for field in ("clip_frame_count", "clip_init_search", "prompt", "model_dir", "checkpoint", "conf",
                          "postprocess", "min_area_ratio", "max_area_ratio", "stride", "visual_frame", "frame_count", "project_root"):
                with self.subTest(missing=field):
                    payload = {**complete, "command_args": {key: value for key, value in complete["command_args"].items() if key != field}}
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "lacks required command_args"):
                        cli.run_masks_for_sessions(self.root, [source], args)
            workers.assert_not_called()

    def test_cli_resume_accepts_same_contract_and_equivalent_stride(self):
        records = self.records(2)
        old = self.save_row(records[0])
        write_csv(self.output / "masks_index.csv", list(old), [old])
        args = self.resume_args()
        self.write_contract(args)
        args.stride = 1  # The masks default None means the same stride.
        args.max_gpus = 1  # Worker scheduling is independent of mask parameters.
        with self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=records), patch.object(cli, "run_mask_jobs_on_devices", side_effect=self.run_fake_jobs):
            cli.run_masks_for_sessions(self.root, [SimpleNamespace(session_id="S13051", date="20260810")], args)
        self.assertEqual(read_index(self.output / "masks_index.csv")[record_key(records[0])]["bbox_x1"], old["bbox_x1"])
        self.assertTrue(records[1].mask_path.exists())

    def test_cli_resume_without_existing_outputs_can_start_fresh(self):
        records = self.records(1)
        args = self.resume_args()
        with self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=records), patch.object(cli, "run_mask_jobs_on_devices", side_effect=self.run_fake_jobs):
            cli.run_masks_for_sessions(self.root, [SimpleNamespace(session_id="S13051", date="20260810")], args)
        self.assertTrue(records[0].mask_path.exists())
        self.assertTrue((self.output / "segmentation_manifest.json").is_file())

    def test_cli_resume_rejects_missing_index_even_for_unselected_existing_png(self):
        records = self.records(2)
        self.save_row(records[0])
        args = self.resume_args()
        self.write_contract(args)
        with self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=[records[1]]), patch.object(cli, "run_mask_jobs_on_devices") as workers:
            with self.assertRaisesRegex(ValueError, "requires an existing mask index"):
                cli.run_masks_for_sessions(self.root, [SimpleNamespace(session_id="S13051", date="20260810")], args)
            workers.assert_not_called()

    def test_new_rows_keep_precision_and_video_xywh_conversion(self):
        output = {"out_binary_masks": self.tracker.mask[None], "out_boxes_xywh": [[0.1, 0.2, 0.3, 0.4]], "out_probs": [0.9]}
        candidate = candidates_from_video_output(output)[0]
        np.testing.assert_allclose(candidate.bbox, [0.1, 0.2, 0.4, 0.6])
        row = self.segment(self.records(1))[0]
        self.assertEqual(row["bbox_x1"], "0.123456789012345")
        self.assertEqual(row["conf"], "0.9123456789012345")
        self.assertEqual(row["bbox_source"], "sam31_video")

    def test_worker_reuses_one_tracker_for_multiple_camera_jobs(self):
        args = cli.build_parser().parse_args(["S13051", "masks", "--run-dir", str(self.root / "run")])
        args.model_dir = str(self.root / "model")
        jobs, results = queue.Queue(), queue.Queue()
        for camera in (1, 2):
            jobs.put({"session": "S13051", "camera_id": camera, "records": self.records(1, camera), "existing_rows": {}})
        jobs.put(None)
        with patch.object(cli, "Sam31VideoTracker", return_value=self.tracker) as factory:
            cli.mask_worker_main(0, "cpu", cli.mask_worker_config(args), jobs, results)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual([results.get_nowait()["type"] for _ in range(2)], ["job_result", "job_result"])
        self.assertEqual(len(self.tracker.calls), 2)

    def test_masks_requires_isolated_run_and_removed_options_are_rejected(self):
        parser = cli.build_parser()
        args = parser.parse_args(["S13051", "masks", "--project-root", str(self.root)])
        with self.assertRaisesRegex(SystemExit, "requires --run-dir"):
            cli.validate_args(args)
        for option in ("--imgsz", "--iou"):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(["S13051", "masks", option, "1"])

    def test_nonresume_refuses_existing_index_before_inference(self):
        record = self.records(1)[0]
        row = self.save_row(record)
        write_csv(self.output / "masks_index.csv", list(row), [row])
        before = (self.output / "masks_index.csv").read_bytes()
        args = cli.build_parser().parse_args(["S13051", "masks", "--run-dir", str(self.root / "run"), "--device", "cpu"])
        args.run_dir = self.root / "run"
        with self.selected_alignment(), patch.object(cli, "select_frame_records", return_value=[record]), patch.object(cli, "run_mask_jobs_on_devices") as run:
            with self.assertRaises(FileExistsError):
                cli.run_masks_for_sessions(self.root, [SimpleNamespace(session_id="S13051", date="20260810")], args)
        run.assert_not_called()
        self.assertEqual((self.output / "masks_index.csv").read_bytes(), before)

    def test_validation_manifest_and_decodable_video(self):
        records = [record for camera in (1, 2, 3, 4) for record in self.records(2, camera)]
        for record in records:
            self.save_row(record)
        args = cli.build_parser().parse_args(["S13051", "validation", "--run-dir", str(self.root / "run")])
        args.run_dir = self.root / "run"
        with patch.object(cli, "select_frame_records", return_value=records):
            cli.run_validation(self.root, "20260810", "S13051", args)
        manifest = json.loads((self.output / "validation_manifest.json").read_text())
        self.assertEqual(manifest["session"], "S13051")
        self.assertEqual(manifest["date"], "20260810")
        self.assertEqual(manifest["frame_count"], 2)
        capture = cv2.VideoCapture(manifest["outputs"]["video"])
        try:
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 2)
            self.assertTrue(capture.read()[0])
        finally:
            capture.release()


if __name__ == "__main__":
    unittest.main()
