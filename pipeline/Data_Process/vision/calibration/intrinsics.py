"""Four-camera intrinsic fitting into an isolated single-date candidate directory."""

from __future__ import annotations

# Allow absolute script execution without relying on the caller's working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))
    __package__ = "Data_Process.vision.calibration"

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from Data_Process.common.sources import DEFAULT_PROJECT_ROOT

import cv2
import numpy as np

from .date_config import candidate_directory, validate_date


CAMERA_IDS = (1, 2, 3, 4)
DEFAULT_CHECKERBOARD_SIZE = (8, 5)
DEFAULT_SQUARE_SIZE = 6.0


@dataclass
class CalibrationResult:
    matrix: np.ndarray
    distortion: np.ndarray
    rms_px: float
    image_size: tuple[int, int]
    input_count: int
    used_images: list[str]
    skipped_images: list[dict[str, str]]
    per_view_error_px: list[float]

    def summary(self, camera_id: int) -> dict[str, object]:
        return {
            "camera": camera_id,
            "input_count": self.input_count,
            "used_count": len(self.used_images),
            "used_images": self.used_images,
            "skipped_images": self.skipped_images,
            "image_size": list(self.image_size),
            "calibrate_camera_rms_px": self.rms_px,
            "per_view_reprojection_error_px": self.per_view_error_px,
            "mean_reprojection_error_px": float(np.mean(self.per_view_error_px)),
            "max_reprojection_error_px": float(np.max(self.per_view_error_px)),
        }


def checkerboard_object_points(checkerboard_size: tuple[int, int], square_size: float) -> np.ndarray:
    cols, rows = checkerboard_size
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return points * square_size


def detect_corners(gray: np.ndarray, checkerboard_size: tuple[int, int]) -> np.ndarray | None:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FILTER_QUADS
    found, corners = cv2.findChessboardCorners(gray, checkerboard_size, flags)
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, checkerboard_size, None)
    if not found:
        return None
    return cv2.cornerSubPix(
        gray,
        corners.astype(np.float32),
        winSize=(11, 11),
        zeroZone=(-1, -1),
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001),
    )


def calibrate_single_camera(
    image_dir: Path,
    checkerboard_size: tuple[int, int] = DEFAULT_CHECKERBOARD_SIZE,
    square_size: float = DEFAULT_SQUARE_SIZE,
    corner_output_dir: Path | None = None,
) -> CalibrationResult:
    """Estimate K and OpenCV distortion from one camera's checkerboard images."""
    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".tif", ".jpg", ".jpeg", ".png"})
    if not image_paths:
        raise RuntimeError(f"No calibration images found under {image_dir}")

    object_template = checkerboard_object_points(checkerboard_size, square_size)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    used_images: list[str] = []
    skipped_images: list[dict[str, str]] = []
    image_size: tuple[int, int] | None = None

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            skipped_images.append({"image": image_path.name, "reason": "unreadable"})
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = gray.shape[::-1]
        if image_size is None:
            image_size = current_size
        if current_size != image_size:
            skipped_images.append({"image": image_path.name, "reason": "resolution_mismatch"})
            continue
        corners = detect_corners(gray, checkerboard_size)
        if corners is None:
            skipped_images.append({"image": image_path.name, "reason": "checkerboard_not_found"})
            continue
        object_points.append(object_template)
        image_points.append(corners)
        used_images.append(image_path.name)
        if corner_output_dir is not None:
            corner_output_dir.mkdir(parents=True, exist_ok=True)
            canvas = image.copy()
            cv2.drawChessboardCorners(canvas, checkerboard_size, corners, True)
            cv2.imwrite(str(corner_output_dir / f"{image_path.stem}_corners.png"), canvas)

    if image_size is None or not object_points:
        raise RuntimeError(f"No valid {checkerboard_size[0]}x{checkerboard_size[1]} checkerboards found under {image_dir}")

    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    errors = []
    for object_set, image_set, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(object_set, rvec, tvec, matrix, distortion)
        errors.append(float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_set.reshape(-1, 2), axis=1))))
    return CalibrationResult(matrix, distortion, float(rms), image_size, len(image_paths), used_images, skipped_images, errors)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate four RGB camera intrinsics for one capture date")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--date", required=True, help="Capture date YYYYMMDD")
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--save-corners", action="store_true", help="Save detected-corner overlays beside intrinsic outputs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    input_root = args.project_root / "0_Calibration" / args.date / "1_single"
    validate_date(args.date)
    output_root = candidate_directory(args.project_root, args.candidate_root, args.date)

    results: dict[int, CalibrationResult] = {}
    for camera_id in CAMERA_IDS:
        image_dir = input_root / f"cam{camera_id}"
        print(f"[intrinsics] date={args.date} camera={camera_id} input={image_dir}")
        results[camera_id] = calibrate_single_camera(
            image_dir,
            square_size=DEFAULT_SQUARE_SIZE,
            corner_output_dir=(output_root / f"calibrated_cam{camera_id}") if args.save_corners else None,
        )
        result = results[camera_id]
        print(f"[intrinsics] camera={camera_id} used={len(result.used_images)}/{result.input_count} rms={result.rms_px:.6f}px")

    output_root.mkdir(parents=True, exist_ok=True)
    cameras = []
    for camera_id, result in results.items():
        matrix_path = output_root / f"mtx{camera_id}.txt"
        distortion_path = output_root / f"dist{camera_id}.txt"
        np.savetxt(matrix_path, result.matrix, delimiter=",")
        np.savetxt(distortion_path, result.distortion, delimiter=",")
        payload = result.summary(camera_id)
        payload["matrix_path"] = str(matrix_path)
        payload["distortion_path"] = str(distortion_path)
        cameras.append(payload)
    (output_root / "single_camera_calibration_summary.json").write_text(
        json.dumps(
            {
                "date": args.date,
                "method": "cv2.findChessboardCorners/findChessboardCornersSB + cornerSubPix + calibrateCamera",
                "checkerboard_size": list(DEFAULT_CHECKERBOARD_SIZE),
                "checkerboard_square_size": DEFAULT_SQUARE_SIZE,
                "input_root": str(input_root),
                "cameras": cameras,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(output_root)


if __name__ == "__main__":
    main()
