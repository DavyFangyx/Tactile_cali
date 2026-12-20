"""Projection geometry and accepted date JSON camera loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from Data_Process.vision.calibration.date_config import read_date_calibration


CHECKERBOARD_SIZE = (8, 5)
CHECKERBOARD_SQUARE_SIZE = 6.0


@dataclass(frozen=True)
class Camera:
    camera_id: int
    matrix: np.ndarray
    distortion: np.ndarray
    rotation_world_to_camera: np.ndarray
    translation_world_to_camera: np.ndarray

    def world_to_camera(self, points_world: np.ndarray) -> np.ndarray:
        points = np.asarray(points_world, dtype=float).reshape(-1, 3)
        return (self.rotation_world_to_camera @ points.T).T + self.translation_world_to_camera.reshape(1, 3)

    def project_with_depth(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points_world, dtype=float).reshape(-1, 3)
        projected = self.project(points)
        return projected, self.world_to_camera(points)[:, 2]

    def project(self, points_world: np.ndarray) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(self.rotation_world_to_camera)
        projected, _ = cv2.projectPoints(
            np.asarray(points_world, dtype=float),
            rvec,
            self.translation_world_to_camera.reshape(3, 1),
            self.matrix,
            self.distortion.reshape(-1),
        )
        return projected.reshape(-1, 2)


@dataclass(frozen=True)
class CameraCalibration:
    cameras: dict[int, Camera]
    debug: list[dict[str, object]]
    alignment_image_path: Path | None

    def manifest_payload(self) -> dict[str, object]:
        return {
            "mode": "date_json",
            "checkerboard_size": list(CHECKERBOARD_SIZE),
            "checkerboard_square_size": CHECKERBOARD_SQUARE_SIZE,
            "alignment_image_path": str(self.alignment_image_path) if self.alignment_image_path else None,
            "debug": self.debug,
        }


def checkerboard_object_points() -> np.ndarray:
    cols, rows = CHECKERBOARD_SIZE
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= CHECKERBOARD_SQUARE_SIZE
    return objp


def load_fixed_alignment_cameras(project_root: Path, date: str, camera_ids=(1, 2, 3, 4), *,
                                 calibration_json: Path | None = None) -> CameraCalibration:
    path, payload = read_date_calibration(project_root, date, calibration_json)
    cameras = {}
    for camera_id in camera_ids:
        camera = payload["cameras"][f"cam{camera_id}"]
        cameras[camera_id] = Camera(
            camera_id=camera_id,
            matrix=np.asarray(camera["K"], dtype=float),
            distortion=np.asarray(camera["D"], dtype=float),
            rotation_world_to_camera=np.asarray(camera["R"], dtype=float),
            translation_world_to_camera=np.asarray(camera["t"], dtype=float),
        )
    return CameraCalibration(cameras=cameras,
                             debug=[{"source": str(path), "date": date,
                                     "mode": "accepted_dataset_json" if calibration_json is None else "explicit_candidate_for_review"}],
                             alignment_image_path=None)
