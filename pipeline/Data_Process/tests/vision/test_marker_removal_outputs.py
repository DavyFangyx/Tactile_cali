"""Tests for marker-removal output paths, manifests, and visual review outputs."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from Data_Process.vision.marker_removal.config import DEFAULT_METHOD_ID, METHOD_1_ID, get_method
from Data_Process.vision.marker_removal.context import output_root
from Data_Process.vision.marker_removal.outputs import ValidationVideoStream, make_mask_inpaint_comparison_frame, write_manifest
from Data_Process.vision.marker_removal.pipeline import run_validation_from_removed_images


class MarkerRemovalOutputTests(unittest.TestCase):
    def test_method_specific_output_roots_and_default_selection(self) -> None:
        project_root = Path("/tmp/tactile-project")
        self.assertEqual(
            output_root(project_root, "S5051"),
            project_root / "3_Result/processed/marker_removal/method_1_offset/deepfillv2/S5051",
        )
        self.assertEqual(DEFAULT_METHOD_ID, METHOD_1_ID)
        with self.assertRaisesRegex(ValueError, "Unsupported marker-removal method"):
            output_root(project_root, "S5051", method_id="unsupported_method")

    def test_manifest_records_the_fixed_method_contract_and_relative_outputs(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            output_dir = project_root / "3_Result/processed/marker_removal/method_1_offset/deepfillv2/S5051"
            output_dir.mkdir(parents=True)
            context = SimpleNamespace(
                markers=SimpleNamespace(skeleton_id="1"),
                sync_csv_path=project_root / "AlignReviews_csv/S5051.csv",
                frame_pairs=[(25, 47.0082, 0.625833)],
            )
            config = SimpleNamespace(
                project_root=project_root,
                run_dir=None,
                human_mask_source="run",
                command="remove",
                method=get_method(METHOD_1_ID),
                bright_threshold=180,
                high_residual_threshold=0.05,
                edge_distance_px=8,
                mocap_time_shift_s=0.4,
                fps=10.0,
                checkpoint=project_root / "models/deepfillv2/checkpoint.pth",
                device="cuda",
                batch_size=8,
                resume=False,
                roi_pad_px=128,
                roi_min_size_px=256,
                roi_max_size_px=512,
                roi_merge_distance_px=32,
                blend_feather_px=0,
            )
            video_path = output_dir / "dynamic/marker_removed.mp4"
            preview_path = output_dir / "dynamic/comparison.jpg"

            write_manifest(output_dir, "S5051", "20260804", context, config, video_path, comparison_preview=preview_path)
            payload = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(payload["time_alignment"]["csv_path"], str(project_root / "AlignReviews_csv/S5051.csv"))
        self.assertEqual(payload["method"]["id"], METHOD_1_ID)
        self.assertEqual(payload["method"]["projection_radius_px"], 5)
        self.assertEqual(payload["method"]["offset_component_search_radius_px"], 25)
        self.assertEqual(payload["method"]["offset_component_expand_px"], 5)
        self.assertEqual(payload["inpainting"]["backend"], "deepfillv2")
        self.assertEqual(payload["inpainting"]["checkpoint"], str(project_root / "models/deepfillv2/checkpoint.pth"))
        self.assertEqual(payload["alignment"]["mocap_time_shift_s"], 0.4)
        self.assertNotIn("parameters", payload)
        self.assertEqual(
            payload["outputs"]["root"],
            "3_Result/processed/marker_removal/method_1_offset/deepfillv2/S5051",
        )
        self.assertEqual(
            payload["outputs"]["validation_video"],
            "3_Result/processed/marker_removal/method_1_offset/deepfillv2/S5051/dynamic/marker_removed.mp4",
        )
        self.assertNotIn(str(project_root), json.dumps(payload["outputs"]))

    def test_comparison_cell_has_mask_overlay_left_and_inpaint_right(self) -> None:
        originals = {camera_id: np.zeros((60, 80, 3), dtype=np.uint8) for camera_id in range(1, 5)}
        masks = {camera_id: np.zeros((60, 80), dtype=np.uint8) for camera_id in range(1, 5)}
        removed = {
            camera_id: np.full((60, 80, 3), (10, 20, 30), dtype=np.uint8)
            for camera_id in range(1, 5)
        }
        masks[1][50, 20] = 255

        comparison = make_mask_inpaint_comparison_frame(originals, masks, removed)

        self.assertEqual(comparison.shape, (120, 320, 3))
        self.assertTrue(np.array_equal(comparison[50, 20], np.array((0, 0, 147), dtype=np.uint8)))
        self.assertTrue(np.array_equal(comparison[50, 100], np.array((10, 20, 30), dtype=np.uint8)))

    def test_validation_video_stream_writes_without_frame_list(self) -> None:
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        with TemporaryDirectory() as temporary_dir:
            stream = ValidationVideoStream(
                Path(temporary_dir),
                "S5051",
                [(25, 0.0, 0.0)],
                frame,
                fps=1.0,
            )
            stream.write(frame)
            video_path = stream.close()
            self.assertEqual(stream.frame_count, 1)
            self.assertTrue(video_path.is_file())
            self.assertGreater(video_path.stat().st_size, 0)

    def test_validation_fails_closed_when_one_camera_frame_is_missing(self) -> None:
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            output_dir = root / "marker_removal"
            image_root = root / "images"
            for camera_id in range(1, 5):
                (output_dir / f"camera_{camera_id}" / "masks").mkdir(parents=True)
                (output_dir / f"camera_{camera_id}" / "deepfillv2").mkdir(parents=True)
                for visual_frame in (1, 2):
                    image_path = image_root / f"camera_{camera_id}" / f"rgb_{visual_frame}.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image = np.full((24, 32, 3), camera_id * 20, dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(image_path), image))
                    stem = f"frame{visual_frame}_{image_path.stem}"
                    mask = np.zeros((24, 32), dtype=np.uint8)
                    mask[4, 5] = 255
                    self.assertTrue(
                        cv2.imwrite(str(output_dir / f"camera_{camera_id}" / "masks" / f"{stem}.png"), mask)
                    )
                    if not (camera_id == 4 and visual_frame == 2):
                        self.assertTrue(
                            cv2.imwrite(
                                str(output_dir / f"camera_{camera_id}" / "deepfillv2" / f"{stem}.jpg"),
                                image,
                            )
                        )
                    else:
                        # A stale image for the same visual frame must never
                        # substitute for the selected source timestamp.
                        self.assertTrue(cv2.imwrite(str(output_dir / "camera_4/deepfillv2/frame2_old_timestamp.jpg"), image))

            class Timeline:
                def __init__(self, camera_id: int) -> None:
                    self.camera_id = camera_id

                def image_for_visual_time(self, visual_time: float) -> Path:
                    return image_root / f"camera_{self.camera_id}" / f"rgb_{int(visual_time)}.jpg"

            context = SimpleNamespace(
                frame_pairs=[(1, 0.0, 1.0), (2, 0.0, 2.0)],
                camera_calibration=SimpleNamespace(cameras={camera_id: object() for camera_id in range(1, 5)}),
                image_timelines={camera_id: Timeline(camera_id) for camera_id in range(1, 5)},
            )
            config = SimpleNamespace(fps=1.0)

            with self.assertRaisesRegex(FileNotFoundError, "coverage is incomplete"):
                run_validation_from_removed_images("S5051", "20260804", config, context, output_dir)
            self.assertEqual(list((output_dir / "dynamic").glob("*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
