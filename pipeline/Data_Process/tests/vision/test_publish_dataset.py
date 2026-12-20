"""Small, real files only: no historical dataset publishing or model execution."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from Data_Process.vision.mocap_camera_alignment.bvh_motion import JOINT_ORDER
import Data_Process.pipeline.publish as publisher
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), array)


class PublishDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "3_Result/processed/preprocessing_runs/fixture"
        self.date, self.session = "20260810", "S13051"
        self.recording = self.root / "1_Data/20260810/S13/rec20260810_120000_fixture_S1305_1"
        self.base = self.run / "mocap_camera_alignment/S13051/from_bvh"
        self.mask_root = self.run / "rgb_human_masks/S13051"
        self.repair = self.run / "marker_removal/method_1_offset/deepfillv2/S13051"
        self.frames_path = self.base / "training_data/frames.csv"
        self.joints_path = self.base / "training_data/joints_3d_world.csv"
        self.index_path = self.mask_root / "masks_index.csv"
        self.qc_path = self.repair / "qc_metrics.csv"
        self.parameter_path = self.root / "4_Dataset/20260810/20260810.json"
        unit = np.eye(3).tolist()
        self.parameters = {
            "checkerboard_inner_corners": [8, 5], "checkerboard_square_size": 6,
            "image_size_px": [8, 6], "pixel_coordinates": "raw_distorted",
            "world_to_camera": "X_camera = R @ X_checkerboard_world + t",
            "cameras": {f"cam{i}": {"K": unit, "D": [0]*5, "R": unit, "t": [0, 0, 10]} for i in range(1, 5)},
            "mocap_raw_to_checkerboard_world": {"input_scale": .1, "equation": "X_checkerboard_world = R @ (input_scale * X_mocap_raw) + t", "R": unit, "t": [0, 0, 0]},
            "provenance": {"source_path": "/external/should/not/publish"}}
        write_json(self.parameter_path, self.parameters)
        self.bvh = self.root / "1_Data/20260810/mocap_ori_bvh/S13051/S13051_Skeleton0.bvh"
        self.bvh.parent.mkdir(parents=True)
        tree = ["HIERARCHY"]
        for i, joint in enumerate(JOINT_ORDER):
            tree.extend([("ROOT " if i == 0 else "JOINT ") + joint, "{", "OFFSET 0 0 0",
                         "CHANNELS 3 Zrotation Xrotation Yrotation"])
        tree.extend(["}" for _ in JOINT_ORDER])
        tree.extend(["MOTION", "Frames: 2", "Frame Time: 1", " ".join(["0"]*69), " ".join(["0"]*69)])
        self.bvh.write_text("\n".join(tree))
        (self.root / "1_Data/20260810/mocap_ori_trc").mkdir(parents=True)
        (self.root / "1_Data/20260810/mocap_ori_trc/S13051.trc").write_text("fixture; publisher does not export TRC")
        sync = [{"标记": tag, "视觉帧": frame, "视觉时间(s)": frame-1,
                 "动捕帧": frame-1, "偏移量(s)": 0, "cam1_路径": str(self.recording / "1")}
                for tag, frame in (("start", 1), ("end", 2))]
        write_csv(self.root / "AlignReviews_csv/S13051.csv", sync)
        pairs = [{"visual_frame": f, "visual_time_s": f-1, "mocap_frame": f-1} for f in (1, 2)]
        identity = {"date": self.date, "session": self.session, "skeleton_id": "0", "frame_pairs": pairs}
        write_json(self.base / "train_manifest.json", {**identity, "pipeline": "flipped180_alignment_pnp",
            "mocap_time_shift_s": 0, "spatial_transform": {
                "rotation_mocap_raw_to_world": unit, "translation_mocap_raw_to_world": [0, 0, 0]}})
        write_json(self.repair / "manifest.json", {**identity, "frame_count": 2,
            "method": {"id": "method_1_offset"}, "alignment": {"mocap_time_shift_s": 0}})
        write_json(self.mask_root / "segmentation_manifest.json", {"date": self.date, "session": self.session,
            "failure_records": 0, "empty_masks": 0, "frame_records": 8, "ok_records": 8})
        frames, masks, qc, joints = [], [], [], []
        for frame in (1, 2):
            for joint in JOINT_ORDER:
                joints.append({"session": self.session, "visual_frame": frame, "visual_time_s": frame-1,
                    "mocap_frame": frame-1, "joint": joint, "x_world": 0, "y_world": 0, "z_world": 0})
            for camera in range(1, 5):
                # Both visual frames select the same source image: legitimate nearest many-to-one.
                original = self.recording / str(camera) / "120000.000.jpg"
                mask = self.mask_root / str(camera) / "120000.000.png"
                image(original, np.full((6, 8, 3), 80, np.uint8))
                image(mask, np.full((6, 8), 255, np.uint8))
                stem = f"frame{frame}_{original.stem}"
                repair_mask = self.repair / f"camera_{camera}/masks/{stem}.png"
                repaired = self.repair / f"camera_{camera}/deepfillv2/{stem}.jpg"
                values = np.zeros((6, 8), np.uint8)
                values[2, 3] = 128
                image(repair_mask, values)
                image(repaired, np.full((6, 8, 3), 100, np.uint8))
                frames.append({"session": self.session, "camera": camera, "visual_frame": frame,
                    "visual_time_s": frame-1, "mocap_frame": frame-1, "image_path": str(original)})
                masks.append({"session": self.session, "date": self.date, "camera": camera, "visual_frame": frame,
                    "visual_time_s": frame-1, "image_path": str(original), "mask_path": str(mask),
                    "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 1, "bbox_y2": 1, "mask_area": 48, "status": "ok"})
                qc.append({"session": self.session, "camera": camera, "visual_frame": frame, "mask_area_px": 1,
                    "valid_projected_marker_count": 1, "markers_inside_human_mask_count": 1, "qc_flag": "ok"})
        for path, rows in ((self.frames_path, frames), (self.joints_path, joints), (self.index_path, masks), (self.qc_path, qc)):
            write_csv(path, rows)
        projections = [{**row, "joint": joint, "u": 0, "v": 0} for row in frames for joint in JOINT_ORDER]
        write_csv(self.base / "training_data/projections_2d.csv", projections)
        self.args = argparse.Namespace(project_root=self.root, run_dir=self.run, target=self.session,
            calibration_root=None, rgb="repaired", dry_run=False, modalities="rgb",
            snapshot_dir=Path("3_Result/processed/dataset_builds/test/dataset"),
            evidence_dir=Path("3_Result/processed/dataset_builds/test/evidence"))

    def publish(self):
        return publisher.publish(self.args)

    def meta(self):
        snapshot = self.root / self.args.snapshot_dir
        meta_path = next(snapshot.glob("rgb/*/*/*/meta.json"))
        return snapshot, publisher.read_json(meta_path)

    def test_repaired_snapshot_self_contained_hash_verified_and_sources_preserved(self):
        before = {p: publisher.sha256(p) for root in (self.root / "1_Data", self.run, self.root / "4_Dataset")
                  for p in root.rglob("*") if p.is_file()}
        report = self.publish()
        self.assertEqual(report["status"], "COMPLETE")
        snapshot, meta = self.meta()
        self.assertEqual(set(p.name for p in snapshot.iterdir()), {"rgb", "bvh", "mocap", "config"})
        paths = [meta[k] for k in ("calibration_path", "bvh_path", "joints_3d_world_path")]
        paths += [r[k] for r in meta["frames"] for k in ("image_path", "human_mask_path")]
        self.assertTrue(all(not Path(p).is_absolute() and (snapshot / p).is_file() for p in paths))
        self.assertFalse(list(snapshot.rglob("repair_masks")))
        self.assertTrue(all("repair_mask_path" not in r for r in meta["frames"]))
        self.assertEqual(len(list(snapshot.rglob("*.jpg"))), 8)
        self.assertFalse(list(snapshot.rglob("frames.csv")))
        self.assertFalse(list(snapshot.rglob("qc*")))
        self.assertNotIn(str(self.root), json.dumps(meta))
        self.assertNotIn("provenance", publisher.read_json(snapshot / meta["calibration_path"]))
        self.assertEqual(before, {p: publisher.sha256(p) for p in before})
        records = [json.loads(line) for line in (self.root / self.args.evidence_dir / "files.jsonl").read_text().splitlines()]
        inputs = {record["source"] for record in records if record["kind"] == "input"}
        self.assertTrue(all(str(p) in inputs for p in self.repair.glob("camera_*/masks/*.png")))
        for record in records:
            if record["kind"] in ("copied", "metadata"):
                self.assertEqual(record["sha256"], publisher.sha256(snapshot / record["path"]))

    def test_raw_deduplicates_nearest_source_and_keeps_128_masks_in_artifacts(self):
        self.args.rgb = "raw"
        self.publish()
        snapshot, meta = self.meta()
        self.assertEqual(len(list(snapshot.rglob("*.jpg"))), 4)
        self.assertEqual(len(meta["frames"]), 8)
        self.assertFalse(list(snapshot.rglob("repair_masks")))
        self.assertTrue(all("repair_mask_path" not in r for r in meta["frames"]))
        mask = cv2.imread(str(self.repair / "camera_1/masks/frame1_120000.000.png"), cv2.IMREAD_GRAYSCALE)
        self.assertIn(128, np.unique(mask))

    def test_snapshot_works_after_relocation_without_sources(self):
        self.publish()
        snapshot, _ = self.meta()
        relocated = self.root / "relocated"
        shutil.copytree(snapshot, relocated)
        shutil.rmtree(self.root / "1_Data")
        shutil.rmtree(self.root / "3_Result")
        shutil.rmtree(self.root / "4_Dataset")
        meta = publisher.read_json(next(relocated.glob("rgb/*/*/*/meta.json")))
        for key in ("calibration_path", "bvh_path", "joints_3d_world_path"):
            self.assertTrue((relocated / meta[key]).is_file())
        for row in meta["frames"]:
            for key in ("image_path", "human_mask_path"):
                self.assertIsNotNone(cv2.imread(str(relocated / row[key])))

    def test_project_relative_input_paths(self):
        for path in (self.frames_path, self.index_path, self.base / "training_data/projections_2d.csv"):
            rows = publisher.read_csv(path)
            for row in rows:
                for key in ("image_path", "mask_path"):
                    if key in row:
                        row[key] = Path(row[key]).relative_to(self.root).as_posix()
            write_csv(path, rows)
        self.assertEqual(self.publish()["status"], "COMPLETE")

    def test_dry_run_writes_only_evidence(self):
        self.args.dry_run = True
        self.assertEqual(self.publish()["status"], "DRY_RUN")
        self.assertFalse((self.root / self.args.snapshot_dir).exists())
        self.assertTrue((self.root / self.args.evidence_dir / "files.jsonl").is_file())

    def test_cli_default_paths_dry_run_then_publish_without_overwriting(self):
        self.args = publisher.parse_args([
            "--project-root", str(self.root), "--run-dir", str(self.run.relative_to(self.root)), "--modalities", "rgb",
            "--target", self.session, "--rgb", "repaired", "--dry-run",
        ])
        build = self.root / "3_Result/processed/dataset_builds/fixture"
        dry_report = self.publish()
        self.assertEqual(dry_report["status"], "DRY_RUN")
        self.assertEqual(dry_report["snapshot"], str(build / "dataset"))
        self.assertEqual(dry_report["evidence"], str(build / "publish_dryrun"))
        self.assertFalse((build / "dataset").exists())
        dry_hash = publisher.sha256(build / "publish_dryrun/report.json")
        with self.assertRaisesRegex(ValueError, "Evidence already exists"):
            self.publish()
        self.args.dry_run = False
        report = self.publish()
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(report["evidence"], str(build / "publish_final"))
        self.assertEqual(len(list((build / "dataset").rglob("*.jpg"))), 8)
        self.assertEqual(dry_hash, publisher.sha256(build / "publish_dryrun/report.json"))
        final_hash = publisher.sha256(build / "publish_final/report.json")
        with self.assertRaisesRegex(ValueError, "Snapshot already exists"):
            self.publish()
        self.assertEqual(final_hash, publisher.sha256(build / "publish_final/report.json"))

    def test_defaults_avoid_run_inside_dataset_builds(self):
        self.args.snapshot_dir = self.args.evidence_dir = None
        self.args.run_dir = Path("3_Result/processed/dataset_builds/test001")
        for dry_run, name in ((True, "publish_dryrun"), (False, "publish_final")):
            with self.subTest(dry_run=dry_run):
                self.args.dry_run = dry_run
                root, run, snapshot, evidence = publisher.resolve_publish_paths(self.args)
                build = self.root / "3_Result/processed/dataset_builds/test001_publish"
                self.assertEqual(root, self.root)
                self.assertEqual(run, self.root / self.args.run_dir)
                self.assertEqual(snapshot, build / "dataset")
                self.assertEqual(evidence, build / name)
                self.assertFalse(publisher.within(snapshot, run))
                self.assertFalse(publisher.within(evidence, run))
                self.assertFalse(build.exists())

    def test_independent_explicit_path_overrides(self):
        build = self.root / "3_Result/processed/dataset_builds/fixture"
        self.args.evidence_dir = None
        report = self.publish()
        self.assertEqual(report["snapshot"], str(self.root / self.args.snapshot_dir))
        self.assertEqual(report["evidence"], str(build / "publish_final"))
        self.args.snapshot_dir = None
        self.args.evidence_dir = Path("3_Result/processed/dataset_builds/custom/evidence")
        report = self.publish()
        self.assertEqual(report["snapshot"], str(build / "dataset"))
        self.assertEqual(report["evidence"], str(self.root / self.args.evidence_dir))

    def test_automatic_paths_keep_input_overlap_guards(self):
        self.args.evidence_dir = None
        self.args.snapshot_dir = self.run / "dataset"
        with patch.object(publisher, "build_plan") as plan:
            with self.assertRaisesRegex(ValueError, "Snapshot overlaps input"):
                self.publish()
            plan.assert_not_called()
        self.args.snapshot_dir = None
        self.args.run_dir = self.root / "3_Result/processed/dataset_builds"
        with patch.object(publisher, "build_plan") as plan:
            with self.assertRaisesRegex(ValueError, "Snapshot overlaps input"):
                self.publish()
            plan.assert_not_called()

    def assert_rejected(self):
        with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
            self.publish()
        self.assertFalse((self.root / self.args.snapshot_dir).exists())

    def test_duplicate_frames_rejected_before_copy(self):
        rows = publisher.read_csv(self.frames_path)
        rows[-1] = rows[0]
        write_csv(self.frames_path, rows)
        self.assert_rejected()

    def test_missing_joint_rejected(self):
        rows = publisher.read_csv(self.joints_path)
        write_csv(self.joints_path, rows[:-1])
        self.assert_rejected()

    def test_invalid_mask_bbox_rejected(self):
        rows = publisher.read_csv(self.index_path)
        rows[0]["bbox_x2"] = 0
        write_csv(self.index_path, rows)
        self.assert_rejected()

    def test_missing_repair_fails_even_for_raw(self):
        self.args.rgb = "raw"
        next(self.repair.glob("camera_1/deepfillv2/*.jpg")).unlink()
        self.assert_rejected()

    def test_repair_qc_area_must_match_file(self):
        rows = publisher.read_csv(self.qc_path)
        rows[0]["mask_area_px"] = 2
        write_csv(self.qc_path, rows)
        self.assert_rejected()

    def test_valid_empty_repair_allowed(self):
        rows = publisher.read_csv(self.qc_path)
        rows[0].update(mask_area_px=0, valid_projected_marker_count=0,
                       markers_inside_human_mask_count=0, qc_flag="empty_repair_mask")
        write_csv(self.qc_path, rows)
        image(self.repair / "camera_1/masks/frame1_120000.000.png", np.zeros((6, 8), np.uint8))
        self.assertEqual(self.publish()["status"], "COMPLETE")

    def test_empty_repair_with_projected_markers_rejected(self):
        rows = publisher.read_csv(self.qc_path)
        rows[0].update(mask_area_px=0, qc_flag="empty_repair_mask")
        write_csv(self.qc_path, rows)
        image(self.repair / "camera_1/masks/frame1_120000.000.png", np.zeros((6, 8), np.uint8))
        self.assert_rejected()

    def test_time_shift_rejected(self):
        path = self.repair / "manifest.json"
        manifest = publisher.read_json(path)
        manifest["alignment"]["mocap_time_shift_s"] = .4
        write_json(path, manifest)
        self.assert_rejected()

    def selected_alignment(self, shift=0):
        selected_root = self.run / "selected_calibration"
        selected_path = selected_root / self.date / f"{self.date}.json"
        write_json(selected_path, self.parameters)
        selection = {"calibration_root": str(selected_root), "mocap_time_shift": shift,
                     "sessions": [self.session]}
        write_json(self.run / "alignment_selection.json", selection)
        return selection, selected_path

    def test_selection_publishes_selected_parameters_without_dataset_fallback(self):
        selection, selected_path = self.selected_alignment()
        self.parameter_path.unlink()
        with patch.object(publisher, "load_selection", return_value=selection) as loaded:
            self.assertEqual(self.publish()["status"], "COMPLETE")
        self.assertEqual(loaded.call_args.kwargs["sessions"], [self.session])
        records = [json.loads(line) for line in (self.root / self.args.evidence_dir / "files.jsonl").read_text().splitlines()]
        inputs = {row["source"] for row in records if row["kind"] == "input"}
        self.assertIn(str(selected_path), inputs)
        self.assertIn(str(self.run / "alignment_selection.json"), inputs)
        snapshot, meta = self.meta()
        self.assertEqual(publisher.read_json(snapshot / meta["calibration_path"]),
                         publisher.calibration_payload(selected_path, self.date))

    def test_selection_rejects_conflicting_explicit_calibration_before_publication(self):
        selection, _ = self.selected_alignment()
        self.args.calibration_root = self.root / "4_Dataset"
        with patch.object(publisher, "load_selection", return_value=selection), \
                self.assertRaisesRegex(ValueError, "calibration-root conflicts"):
            self.publish()
        self.assertFalse((self.root / self.args.evidence_dir).exists())
        with patch.object(publisher, "load_selection", return_value=selection), \
                self.assertRaisesRegex(ValueError, "calibration-root conflicts"):
            publisher.build_plan(self.root, self.run, self.session, "repaired", self.args.calibration_root)

    def test_missing_selected_calibration_never_falls_back_to_existing_dataset(self):
        selection, selected_path = self.selected_alignment()
        selected_path.unlink()
        self.assertTrue(self.parameter_path.is_file())
        with patch.object(publisher, "load_selection", return_value=selection), \
                self.assertRaises(FileNotFoundError) as raised:
            publisher.build_plan(self.root, self.run, self.session, "repaired")
        self.assertEqual(raised.exception.filename, str(selected_path))

    def test_selection_rejects_consistent_manifests_with_different_shift(self):
        selection, _ = self.selected_alignment(shift=.17)
        with patch.object(publisher, "load_selection", return_value=selection), \
                self.assertRaisesRegex(ValueError, "time shift conflicts with alignment selection"):
            publisher.build_plan(self.root, self.run, self.session, "repaired")

    def test_selection_accepts_matching_explicit_calibration_root(self):
        selection, _ = self.selected_alignment()
        self.args.calibration_root = Path(selection["calibration_root"])
        with patch.object(publisher, "load_selection", return_value=selection):
            self.assertEqual(self.publish()["status"], "COMPLETE")

    def test_selection_calibration_root_is_protected_from_output_overlap(self):
        selection, _ = self.selected_alignment()
        selection["calibration_root"] = str(self.root / "3_Result/processed/calibration_candidates/selected")
        write_json(Path(selection["calibration_root"]) / self.date / f"{self.date}.json", self.parameters)
        self.args.snapshot_dir = Path(selection["calibration_root"]) / "snapshot"
        with patch.object(publisher, "load_selection", return_value=selection), \
                self.assertRaisesRegex(ValueError, "Snapshot overlaps input"):
            self.publish()

    def test_parameter_transform_mismatch_rejected(self):
        self.parameters["mocap_raw_to_checkerboard_world"]["t"] = [1, 0, 0]
        write_json(self.parameter_path, self.parameters)
        self.assert_rejected()

    def test_nonfinite_labels_rejected(self):
        rows = publisher.read_csv(self.joints_path)
        rows[0]["x_world"] = "nan"
        write_csv(self.joints_path, rows)
        self.assert_rejected()

    def test_wrong_method_rejected(self):
        path = self.repair / "manifest.json"
        payload = publisher.read_json(path)
        payload["method"]["id"] = "method_2_projection"
        write_json(path, payload)
        self.assert_rejected()

    def test_wrong_camera_parameters_rejected_by_projections(self):
        self.parameters["cameras"]["cam2"]["t"][0] = 3
        write_json(self.parameter_path, self.parameters)
        self.assert_rejected()

    def test_image_calibration_size_mismatch_rejected(self):
        self.parameters["image_size_px"] = [8, 8]
        write_json(self.parameter_path, self.parameters)
        self.assert_rejected()

    def test_existing_destination_and_inputs_protected(self):
        for protected in ("1_Data", "4_Dataset"):
            self.args.snapshot_dir = Path(protected)
            destination = self.root / protected
            before = {str(p.relative_to(destination)): publisher.sha256(p)
                      for p in destination.rglob("*") if p.is_file()}
            with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
                self.publish()
            after = {str(p.relative_to(destination)): publisher.sha256(p)
                     for p in destination.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

    def test_existing_snapshot_never_modified(self):
        self.publish()
        snapshot, _ = self.meta()
        before = {p: publisher.sha256(p) for p in snapshot.rglob("*") if p.is_file()}
        self.args.evidence_dir = self.args.evidence_dir.with_name("evidence2")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.publish()
        self.assertEqual(before, {p: publisher.sha256(p) for p in before})

    def test_copy_hash_mismatch_reports_failed(self):
        original_hash = publisher.sha256
        calls = 0
        def bad_hash(path):
            nonlocal calls
            calls += 1
            if publisher.within(path, self.root / self.args.snapshot_dir):
                return "bad hash"
            return original_hash(path)
        with patch.object(publisher, "sha256", side_effect=bad_hash):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                self.publish()
        report = publisher.read_json(self.root / self.args.evidence_dir / "report.json")
        self.assertEqual(report["status"], "FAILED")
        self.assertGreater(calls, 0)


if __name__ == "__main__":
    unittest.main()
