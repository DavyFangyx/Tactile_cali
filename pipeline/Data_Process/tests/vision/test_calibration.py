from __future__ import annotations

import argparse
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import cv2

from Data_Process.common.storage import output_scope
from Data_Process.vision.calibration.date_config import BRIDGE_EQUATION, WORLD_EQUATION, candidate_directory, load_candidate_config, sha256, validate_date_payload
from Data_Process.vision.calibration.world_candidates import Detection, build_date, image_timestamp, publish_candidate, timestamp_distance
from Data_Process.vision.calibration.intrinsics import parse_args as intrinsic_args
from Data_Process.vision.mocap_camera_alignment import cli, marker_cli
from Data_Process.vision.mocap_camera_alignment.calibration import checkerboard_object_points, load_fixed_alignment_cameras
from Data_Process.vision.mocap_camera_alignment.spatial_transform import flipped180_marker_world_points, load_fixed_spatial_transform
from Data_Process.vision.mocap_camera_alignment.sync import SyncMarks, load_sync_marks, locate_session_dir


DATE = "20990101"


def payload():
    camera = {"K": [[1000., 0., 400.], [0., 1000., 300.], [0., 0., 1.]],
              "D": [0.] * 5, "R": np.eye(3).tolist(), "t": [0., 0., 100.]}
    return {"date": DATE, "checkerboard_inner_corners": [8, 5], "checkerboard_square_size": 6.0,
            "image_size_px": [800, 600], "pixel_coordinates": "raw_distorted", "world_to_camera": WORLD_EQUATION,
            "cameras": {f"cam{i}": copy.deepcopy(camera) for i in range(1, 5)},
            "mocap_raw_to_checkerboard_world": {"input_scale": .1, "equation": BRIDGE_EQUATION,
                                                  "R": np.eye(3).tolist(), "t": [1., 2., 3.]}}


class CalibrationTest(unittest.TestCase):
    def test_candidate_build_fits_explicit_body0_and_selected_corner_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trc = root / "1_Data" / DATE / "mocap_ori_trc/calibration.trc"
            trc.parent.mkdir(parents=True)
            mapping = list(reversed(range(12)))
            markers = (flipped180_marker_world_points()[mapping] + [30, 40, 50]) * 10
            header = ["Frame#", "Time"]
            for i in range(12):
                header.extend([f"Body_0_{i}", "", ""])
            trc.write_text("PathFileType\t4\nDataRate\tUnits\n120\tmm\n" + "\t".join(header)
                           + "\ncoordinates\n1\t0\t" + "\t".join(map(str, markers.reshape(-1))) + "\n")
            config = {"date": DATE, "calibration_trc": str(trc.relative_to(root)),
                      "marker_target_ids_by_source": mapping, "image_size_px": [800, 600],
                      "camera_corner_orders": dict(zip((f"cam{i}" for i in range(1, 5)),
                                                        ("identity", "r180", "flip_rows", "flip_cols")))}
            config_path = root / "date_config.json"
            config_path.write_text(json.dumps(config))
            intr = root / "3_Result" / DATE / "1_single_camera"
            intr.mkdir(parents=True)
            matrix = np.asarray(payload()["cameras"]["cam1"]["K"])
            detections = {}
            for i in range(1, 5):
                np.savetxt(intr / f"mtx{i}.txt", matrix, delimiter=",")
                np.savetxt(intr / f"dist{i}.txt", np.zeros(5), delimiter=",")
                image = root / "0_Calibration" / DATE / "3_alignment/camera" / str(i) / "1_120000.000.jpg"
                image.parent.mkdir(parents=True)
                image.write_text("synthetic detector fixture")
                corners = cv2.projectPoints(checkerboard_object_points(), np.zeros(3), np.array([0., 0., 120.]), matrix, np.zeros(5))[0].reshape(5, 8, 2)
                order = config["camera_corner_orders"][f"cam{i}"]
                if order in ("r180", "flip_rows"):
                    corners = corners[::-1]
                if order in ("r180", "flip_cols"):
                    corners = corners[:, ::-1]
                detections[i] = Detection(image, np.zeros((600, 800, 3), np.uint8), corners.reshape(-1, 2), 43200., "synthetic", (0, 0, 800, 600))
            candidate_root = root / "3_Result/processed/candidate_v1"
            with patch("Data_Process.vision.calibration.world_candidates.find_detection", side_effect=lambda root, date, camera, reference: detections[camera]):
                result = build_date(root, candidate_root, DATE, intr, config_path)
            candidate = json.loads(result.read_text())
            bridge = candidate["mocap_raw_to_checkerboard_world"]
            np.testing.assert_allclose(bridge["R"], np.eye(3), atol=1e-8)
            np.testing.assert_allclose(bridge["t"], [-30, -40, -50], atol=1e-8)
            for camera in candidate["cameras"].values():
                np.testing.assert_allclose(camera["t"], [0, 0, 120], atol=1e-3)
            self.assertFalse((root / "4_Dataset").exists())
            self.assertEqual(intrinsic_args(["--date", DATE, "--candidate-root", str(candidate_root)]).project_root,
                             Path(__file__).resolve().parents[3])

    def test_unknown_date_runtime_uses_only_published_json_without_raw_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                load_fixed_spatial_transform(root, DATE)
            path = root / "4_Dataset" / DATE / f"{DATE}.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload()))
            camera = load_fixed_alignment_cameras(root, DATE).cameras[1]
            transform = load_fixed_spatial_transform(root, DATE)
            # BVH native units / already-scaled TRC must not be scaled again.
            np.testing.assert_allclose(transform.apply([[10., 20., 30.]]), [[11., 22., 33.]])
            np.testing.assert_allclose(camera.project([[0., 0., 0.]]), [[400., 300.]])
            self.assertFalse((root / "1_Data").exists())
            invalid = payload()
            invalid["mocap_raw_to_checkerboard_world"]["R"][0][0] = -1
            with self.assertRaises(ValueError):
                validate_date_payload(invalid, DATE)

    def test_candidate_directory_rejects_production_overwrite_and_all_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in (root / "4_Dataset", root / "0_Calibration", root / "3_Result/processed/mocap_camera_alignment/camera_world_extrinsics"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    candidate_directory(root, path, DATE)
            candidate = root / "3_Result/processed/candidate_v1"
            candidate_directory(root, candidate, DATE)
            with self.assertRaises(FileExistsError):
                candidate_directory(root, candidate, DATE)
            with self.assertRaises(ValueError):
                candidate_directory(root, candidate, "all")

    def test_new_date_config_requires_explicit_mapping_and_camera_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trc = root / "1_Data" / DATE / "calibration.trc"
            trc.parent.mkdir(parents=True)
            trc.write_text("synthetic source")
            config = {"date": DATE, "calibration_trc": str(trc.relative_to(root)),
                      "marker_target_ids_by_source": list(range(12)),
                      "camera_corner_orders": {f"cam{i}": "identity" for i in range(1, 5)},
                      "image_size_px": [800, 600]}
            path = root / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_candidate_config(path, root, DATE)["calibration_trc"], str(trc))
            for field in ("marker_target_ids_by_source", "camera_corner_orders"):
                broken = copy.deepcopy(config)
                broken.pop(field)
                path.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    load_candidate_config(path, root, DATE)

    def test_human_acceptance_hash_evidence_and_existing_json_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_root = root / "3_Result/processed/candidate_v1"
            candidate = candidate_directory(root, candidate_root, DATE)
            path = candidate / f"{DATE}.json"
            path.write_text(json.dumps(payload()))
            evidence = candidate / "reviewed_overlay.txt"
            evidence.write_text("synthetic review evidence")
            source = candidate / "source.txt"
            source.write_text("unchanged input")
            manifest = {"date": DATE, "candidate_sha256": sha256(path),
                        "status": "candidate_requires_human_review",
                        "rows": [{"camera": i, "status": "ok", "selected_all_points_in_front": True} for i in range(1, 5)],
                        "sources": [{"path": str(source), "sha256": sha256(source)}]}
            (candidate / "manifest.json").write_text(json.dumps(manifest))
            review = {"date": DATE, "candidate_sha256": sha256(path), "reviewer": "unit-test-human",
                      "human_reviewed": True,
                      "camera_directions_confirmed": True, "body0_mapping_confirmed": False,
                      "four_camera_overlay_confirmed": True, "evidence": [str(evidence)]}
            review_path = candidate / "review.json"
            review_path.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, "body0_mapping_confirmed"):
                publish_candidate(root, candidate_root, DATE, review_path)
            self.assertFalse((root / "4_Dataset").exists())
            review["body0_mapping_confirmed"] = True
            review["human_reviewed"] = False
            review_path.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, "human_reviewed"):
                publish_candidate(root, candidate_root, DATE, review_path)
            review["human_reviewed"] = True
            review["candidate_sha256"] = "wrong"
            review_path.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                publish_candidate(root, candidate_root, DATE, review_path)
            review["candidate_sha256"] = sha256(path)
            review_path.write_text(json.dumps(review))
            source.write_text("changed input")
            with self.assertRaisesRegex(ValueError, "source changed"):
                publish_candidate(root, candidate_root, DATE, review_path)
            source.write_text("unchanged input")
            with self.assertRaisesRegex(ValueError, "Protected output"):
                publish_candidate(root, candidate_root, DATE, review_path)
            self.assertFalse((candidate / "acceptance.json").exists())
            with output_scope(root, [root / "4_Dataset" / DATE]):
                destination = publish_candidate(root, candidate_root, DATE, review_path)
            before = destination.read_bytes()
            with self.assertRaises(FileExistsError):
                publish_candidate(root, candidate_root, DATE, review_path)
            self.assertEqual(destination.read_bytes(), before)
            self.assertTrue((candidate / "acceptance.json").is_file())

    def test_builder_timestamp_is_seconds_across_minute_hour_and_midnight(self):
        self.assertAlmostEqual(image_timestamp(Path("1_120100.100.jpg")) - image_timestamp(Path("1_120059.900.jpg")), .2)
        self.assertAlmostEqual(image_timestamp(Path("1_130000.100.jpg")) - image_timestamp(Path("1_125959.900.jpg")), .2)
        self.assertAlmostEqual(timestamp_distance(image_timestamp(Path("1_000000.100.jpg")), image_timestamp(Path("1_235959.900.jpg"))), .2)
        with self.assertRaises(ValueError):
            image_timestamp(Path("1_126000.000.jpg"))


class AlignmentBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.sync = SyncMarks("S9991", DATE, .2, 10, 14, 1., 1.4, 0, 0)

    def test_validation_and_export_use_requested_shift_and_reject_out_of_range_before_writes(self):
        for module in (cli, marker_cli):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = SimpleNamespace(session_id="S9991", skeleton_id="0")
                args = argparse.Namespace(run_dir=root, visual_frame=10, frame_count=2, stride=1, fps=10, mocap_time_shift=.73)
                calibration = SimpleNamespace(cameras={})
                writer = "write_training_data" if module is cli else "write_marker_training_data"
                with patch.object(module, "load_session_context", return_value=(self.sync, SimpleNamespace(frame_time=.01), root)), \
                     patch.object(module, "save_spatial_calibration") as save, \
                     patch.object(module, "render_static_frame") as static, \
                     patch.object(module, "render_dynamic_video") as dynamic, \
                     patch.object(module, "_write_manifest"), \
                     patch.object(module, writer) as export:
                    module.run_validation(root, args, source, DATE, None, calibration)
                    self.assertAlmostEqual(dynamic.call_args.args[6][0][1], 153.)
                    self.assertAlmostEqual(static.call_args.args[8], 153.)
                    module.run_training_data(root, args, source, DATE, None, calibration)
                    self.assertAlmostEqual(export.call_args.args[6][0][1], 153.)
                    save.reset_mock()
                    args.frame_count = 6
                    for operation in (module.run_validation, module.run_training_data):
                        with self.assertRaisesRegex(ValueError, "beyond"):
                            operation(root, args, source, DATE, None, calibration)
                    save.assert_not_called()
                with self.assertRaisesRegex(ValueError, "--run-dir"):
                    module.output_root(root, "S9991")

    def test_reviewed_sync_never_guesses_date_or_shortened_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "AlignReviews_csv").mkdir()
            path = root / "AlignReviews_csv/S13051.csv"
            columns = ["标记", "cam1_路径", "偏移量(s)", "视觉帧", "视觉时间(s)", "动捕帧"]
            rows = [{"标记": mark, "cam1_路径": "", "偏移量(s)": "0.2", "视觉帧": frame,
                     "视觉时间(s)": time, "动捕帧": frame} for mark, frame, time in (("start", 10, 1), ("end", 14, 1.4))]
            def write():
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(rows)
            write()
            with self.assertRaisesRegex(ValueError, "Explicit expected_date"):
                load_sync_marks(root, "S13051")
            self.assertEqual(load_sync_marks(root, "S13051", DATE).date, DATE)
            (root / "1_Data" / DATE / "guessed_S130_1").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                locate_session_dir(root, DATE, "S13051")
            exact = root / "1_Data" / DATE / f"rec{DATE}_010000_person_S1305_1"
            exact.mkdir()
            for row in rows:
                row["cam1_路径"] = "D:\\old\\" + str(exact.relative_to(root)).replace("/", "\\") + "\\1"
            write()
            self.assertEqual(locate_session_dir(root, DATE, "S13051"), exact)
            with self.assertRaisesRegex(ValueError, "date"):
                load_sync_marks(root, "S13051", "20260419")
