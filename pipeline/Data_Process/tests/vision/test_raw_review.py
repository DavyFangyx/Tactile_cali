"""Fresh raw calibration fixtures; no historical parameters or model execution."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from Data_Process.vision.calibration import raw_review as raw
from Data_Process.vision.mocap_camera_alignment.calibration import checkerboard_object_points
from Data_Process.vision.mocap_camera_alignment.spatial_transform import flipped180_marker_world_points, rigid_fit


DATE = "20990101"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_trc(path, points_world):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["Frame#", "Time"]
    for marker in range(12):
        header.extend([f"Body_0_{marker}", "", ""])
    frames = [f"{i + 1}\t{i / 120}\t" + "\t".join(map(str, (points_world * 10).ravel())) for i in range(3)]
    path.write_text("PathFileType\t4\nDataRate\tUnits\n120\tmm\n" + "\t".join(header)
                    + "\ncoordinates\n" + "\n".join(frames) + "\n", encoding="utf-8")


class Body0InferenceTests(unittest.TestCase):
    def test_rotated_translated_arbitrary_ids_recover_grid_up_to_four_symmetries(self):
        world = flipped180_marker_world_points()
        centre = world.mean(axis=0)
        for seed in range(24):
            rng = np.random.default_rng(seed)
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            rotation[:, 0] *= np.linalg.det(rotation)
            permutation = rng.permutation(12)
            original = world[permutation]
            observed = original @ rotation.T + rng.uniform(-1000, 1000, size=3)
            result = raw.infer_body0_mapping(observed)
            mapping = result["marker_target_ids_by_source"]
            assigned = world[mapping]
            with self.subTest(seed=seed):
                self.assertEqual(set(mapping), set(range(12)))
                self.assertLess(result["max_error_world_units"], 1e-9)
                self.assertFalse(result["human_reviewed"])
                self.assertTrue(any(np.allclose(assigned, (original - centre) @ np.diag(signs) + centre)
                                    for signs in ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1))))
                np.testing.assert_allclose(np.linalg.norm(observed[:, None] - observed, axis=2),
                                           np.linalg.norm(assigned[:, None] - assigned, axis=2), atol=1e-9)

    def test_small_measurement_noise_is_allowed(self):
        rng = np.random.default_rng(19)
        points = flipped180_marker_world_points() + rng.normal(scale=.02, size=(12, 3))
        self.assertLess(raw.infer_body0_mapping(points)["rmse_world_units"], .1)

    def test_non_grid_shear_warp_and_wrong_scale_are_rejected(self):
        world = flipped180_marker_world_points()
        warped = world.copy()
        warped[3] += [0, 0, 4]
        sheared = world.copy()
        sheared[:, 0] += .5 * sheared[:, 1]
        for points in (warped, sheared, world * 1.4):
            with self.subTest(points=points.tolist()), self.assertRaisesRegex(ValueError, "not a rigid"):
                raw.infer_body0_mapping(points)

    def test_degenerate_or_nonfinite_input_is_rejected(self):
        for points in (np.ones((12, 3)), np.zeros((11, 3)), np.full((12, 3), np.nan)):
            with self.subTest(shape=points.shape), self.assertRaises(ValueError):
                raw.infer_body0_mapping(points)


class RawProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "3_Result/processed/fresh_fit"
        self.trc = self.root / "1_Data" / DATE / "mocap_ori_trc/Take_calication.trc"
        self.mapping = np.random.default_rng(12).permutation(12).tolist()
        self.points = flipped180_marker_world_points()[self.mapping] + [100, 80, 50]
        write_trc(self.trc, self.points)
        self.matrix = np.array([[100., 0, 40.], [0, 100., 30.], [0, 0, 1.]])
        self.images = []
        for camera in range(1, 5):
            for relative in (f"1_single/cam{camera}/board.jpg", f"3_alignment/camera/{camera}/1_120000.000.jpg", f"2_multi/cam{camera}/1_120000.000.jpg"):
                path = self.root / "0_Calibration" / DATE / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(cv2.imwrite(str(path), np.zeros((60, 80, 3), np.uint8)))
                self.images.append(path)
        # Existing files deliberately cannot be used as valid parameters.
        self.accepted = self.root / "4_Dataset" / DATE / f"{DATE}.json"
        self.accepted.parent.mkdir(parents=True)
        self.accepted.write_text("historical parameters must not be read")
        self.old_intrinsics = self.root / "3_Result" / DATE / "1_single_camera/mtx1.txt"
        self.old_intrinsics.parent.mkdir(parents=True)
        self.old_intrinsics.write_text("historical intrinsics must not be read")

    def fake_intrinsics(self, argv):
        args = raw.intrinsics.parse_args(argv)
        self.assertEqual(args.project_root, self.root)
        self.assertEqual(args.candidate_root, self.out / "intrinsics")
        self.assertTrue(args.save_corners)
        directory = args.candidate_root / args.date
        directory.mkdir(parents=True, exist_ok=False)
        for camera in range(1, 5):
            np.savetxt(directory / f"mtx{camera}.txt", self.matrix, delimiter=",")
            np.savetxt(directory / f"dist{camera}.txt", np.zeros(5), delimiter=",")
        write_json(directory / "single_camera_calibration_summary.json", {
            "date": args.date, "checkerboard_size": [8, 5], "checkerboard_square_size": 6.,
            "cameras": [{"camera": i, "image_size": [80, 60]} for i in range(1, 5)]})

    def detection(self, root, date, camera, reference):
        path = root / "0_Calibration" / date / f"3_alignment/camera/{camera}/1_120000.000.jpg"
        corners = cv2.projectPoints(checkerboard_object_points(), np.zeros(3), np.array([0., 0., 120.]),
                                    self.matrix, np.zeros(5))[0].reshape(-1, 2)
        return raw.world_candidates.Detection(path, np.zeros((60, 80, 3), np.uint8), corners,
                                              43200., "fixture_detection", (0, 0, 80, 60))

    def build(self, configs=None):
        # Exercise the real PnP/Body_0 builder, with synthetic detections/new K/D.
        with patch.object(raw.intrinsics, "main", side_effect=self.fake_intrinsics), \
                patch.object(raw.world_candidates, "find_detection", side_effect=self.detection), \
                patch("Data_Process.vision.calibration.multiview.resolve_orders", side_effect=lambda root,date,intr,det,orders: (orders, {"status":"fixture"}, [])), \
                patch("Data_Process.vision.mocap_camera_alignment.spatial_transform.marker_target_ids_for_date",
                      side_effect=AssertionError("historical mapping accessed")), \
                patch("Data_Process.vision.mocap_camera_alignment.spatial_transform.read_date_calibration",
                      side_effect=AssertionError("historical date parameters accessed")):
            return raw.build_raw_profiles(self.root, self.out, [DATE], configs)

    def test_fresh_profile_uses_new_intrinsics_and_records_all_raw_hashes(self):
        originals = {p: raw.file_sha256(p) for p in [self.trc, *self.images, self.accepted, self.old_intrinsics]}
        self.assertEqual(self.build(), {"fresh": self.out / "world"})
        payload = json.loads((self.out / "world" / DATE / f"{DATE}.json").read_text())
        for camera in payload["cameras"].values():
            np.testing.assert_allclose(camera["K"], self.matrix)
        manifest = json.loads((self.out / "RAW_FIT_MANIFEST.json").read_text())
        self.assertEqual(manifest["status"], "COMPLETE_REQUIRES_HUMAN_REVIEW")
        self.assertFalse(manifest["human_reviewed"])
        self.assertEqual(manifest["camera_geometry_method"], "independent_raw_multiview_corner_order")
        self.assertEqual({r["path"]: r["sha256"] for r in manifest["inputs"]},
                         {str(p): originals[p] for p in [self.trc, *self.images]})
        config = json.loads((self.out / "date_configs" / f"{DATE}.json").read_text())
        self.assertEqual(config["image_size_px"], [80, 60])
        self.assertEqual(set(config["camera_corner_orders"].values()), {"identity"})
        world = self.out / "world" / DATE
        self.assertTrue((world / "body0_qc/marker_fit_correspondences.csv").is_file())
        builder = json.loads((world / "manifest.json").read_text())
        for source in builder["sources"]:
            self.assertEqual(raw.file_sha256(Path(source["path"])), source["sha256"])
        self.assertEqual({p: raw.file_sha256(p) for p in originals}, originals)

    def test_explicit_config_uses_raw_trc_and_mapping_without_historical_defaults(self):
        extra = self.trc.with_name("Calibration2.trc")
        write_trc(extra, self.points)
        config_path = self.root / "explicit.json"
        write_json(config_path, {"date": DATE, "calibration_trc": str(extra.relative_to(self.root)),
                                "marker_target_ids_by_source": self.mapping,
                                "camera_corner_orders": {f"cam{i}": "r180" for i in range(1, 5)}})
        self.build([f"{DATE}={config_path}"])
        config = json.loads((self.out / "date_configs" / f"{DATE}.json").read_text())
        self.assertEqual(config["marker_target_ids_by_source"], self.mapping)
        self.assertEqual(config["calibration_trc"], str(extra))
        manifest = json.loads((self.out / "RAW_FIT_MANIFEST.json").read_text())
        self.assertIn(str(config_path), {r["path"] for r in manifest["inputs"]})
        bridge = json.loads((self.out / "world" / DATE / f"{DATE}.json").read_text())["mocap_raw_to_checkerboard_world"]
        np.testing.assert_allclose(bridge["R"], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(bridge["t"], [-100, -80, -50], atol=1e-9)

    def test_calibration_discovery_only_checks_calibration_named_headers(self):
        write_trc(self.trc.with_name("S0001.trc"), self.points)
        self.trc.with_name("Calibration_session_skeleton.trc").write_text("Frame#\tTime\th_Skeleton0_HEAD\n")
        self.assertEqual(raw.find_calibration_trc(self.root, DATE), self.trc)
        write_trc(self.trc.with_name("Calibration_extra.trc"), self.points)
        with self.assertRaisesRegex(ValueError, "exactly one.*found 2"):
            raw.find_calibration_trc(self.root, DATE)

    def test_missing_or_ambiguous_trc_never_starts_fitting(self):
        with patch.object(raw.intrinsics, "main") as fit:
            self.trc.rename(self.trc.with_name("S0001.trc"))
            with self.assertRaisesRegex(ValueError, "found 0"):
                raw.build_raw_profiles(self.root, self.out, [DATE])
            write_trc(self.trc, self.points)
            write_trc(self.trc.with_name("Calibration_other.trc"), self.points)
            with self.assertRaisesRegex(ValueError, "found 2"):
                raw.build_raw_profiles(self.root, self.out, [DATE])
            fit.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_bad_explicit_config_and_invalid_grid_do_not_fall_back(self):
        config = self.root / "invalid.json"
        write_json(config, {})
        with patch.object(raw.intrinsics, "main") as fit:
            with self.assertRaisesRegex(ValueError, "Explicit date config requires"):
                raw.build_raw_profiles(self.root, self.out, [DATE], [f"{DATE}={config}"])
            write_trc(self.trc, self.points * 2)
            with self.assertRaisesRegex(ValueError, "not a rigid"):
                raw.build_raw_profiles(self.root, self.out, [DATE])
            fit.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_failed_intrinsics_records_failure_and_never_reuses_old_results(self):
        with patch.object(raw.intrinsics, "main", side_effect=RuntimeError("raw board detection failed")), \
                patch.object(raw.world_candidates, "build_date") as builder:
            with self.assertRaisesRegex(RuntimeError, "raw board detection failed"):
                raw.build_raw_profiles(self.root, self.out, [DATE])
            builder.assert_not_called()
        manifest = json.loads((self.out / "RAW_FIT_MANIFEST.json").read_text())
        self.assertEqual(manifest["status"], "FAILED")
        self.assertFalse((self.out / "world").exists())

    def test_output_reuse_and_unknown_config_date_are_rejected_before_fitting(self):
        with patch.object(raw.intrinsics, "main") as fit:
            with self.assertRaisesRegex(ValueError, "DATE=path"):
                raw.build_raw_profiles(self.root, self.out, [DATE], ["20990102=x.json"])
            self.out.mkdir(parents=True)
            sentinel = self.out / "preserve"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                raw.build_raw_profiles(self.root, self.out, [DATE])
            self.assertEqual(sentinel.read_text(), "keep")
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
