"""Date-level diagnostics for cached checkerboard world-to-camera extrinsics."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import CHECKERBOARD_SIZE, CameraCalibration, checkerboard_object_points


def write_camera_world_diagnostics(
    output_root: Path,
    project_root: Path,
    date: str,
    camera_calibration: CameraCalibration,
    source_dir: Path | None = None,
) -> Path:
    output_dir = output_root / date
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = source_dir or project_root / "3_Result" / "processed" / "mocap_camera_alignment" / "camera_world_extrinsics" / date
    cache_rows = _load_cache_summary(cache_dir)
    object_points = checkerboard_object_points()
    rows = []

    for camera_id in sorted(camera_calibration.cameras):
        camera = camera_calibration.cameras[camera_id]
        cache_row = cache_rows.get(camera_id)
        corners_path = cache_dir / f"corners_camera{camera_id}.csv"
        metadata_path = cache_dir / f"camera{camera_id}_world_to_camera.json"
        if cache_row is None or not corners_path.exists() or not metadata_path.exists():
            rows.append({"date": date, "camera": camera_id, "status": "cache_missing"})
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        corners = np.loadtxt(corners_path, delimiter=",").reshape(-1, 2)
        projected = camera.project(object_points)
        metrics = _projection_metrics(projected, corners)
        image_path = Path(metadata["image_path"])
        overlay_path = output_dir / f"camera{camera_id}_cached_pipeline_reprojection.png"
        _draw_overlay(image_path, overlay_path, camera_id, projected, corners, metrics)
        row = {
            "date": date,
            "camera": camera_id,
            "status": "ok",
            "image_path": str(image_path),
            "corner_count": len(corners),
            "detection_method": metadata.get("detection_method", cache_row.get("detection_method", "")),
            "cached_pipeline_rmse_px": f"{metrics['rmse_px']:.8f}",
            "cached_pipeline_mean_px": f"{metrics['mean_px']:.8f}",
            "cached_pipeline_max_px": f"{metrics['max_px']:.8f}",
            "selected_candidate": metadata.get("selected_candidate", ""),
            "selected_rmse_px_from_cache_build": cache_row.get("selected_rmse_px", ""),
            "selected_all_points_in_front": metadata.get("selected_all_points_in_front", cache_row.get("selected_all_points_in_front", "")),
            "overlay_path": str(overlay_path),
            "cache_dir": str(cache_dir),
        }
        rows.append(row)

    _write_csv(output_dir / "world_camera_reprojection_summary.csv", rows)
    _write_manifest(output_dir / "camera_world_diagnostics_manifest.json", date, camera_calibration, rows)
    _write_global_summary(output_root)
    return output_dir


def _projection_metrics(projected: np.ndarray, corners: np.ndarray) -> dict[str, float]:
    errors = np.linalg.norm(projected - corners, axis=1)
    return {
        "rmse_px": float(math.sqrt(np.mean(errors**2))),
        "mean_px": float(np.mean(errors)),
        "max_px": float(np.max(errors)),
    }


def _draw_overlay(image_path: Path, output_path: Path, camera_id: int, projected: np.ndarray, corners: np.ndarray, metrics: dict[str, float]) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Camera-world QC source image cannot be read: {image_path}")
    for idx, (proj, corner) in enumerate(zip(projected, corners)):
        proj_pt = _point(proj)
        corner_pt = _point(corner)
        cv2.line(image, proj_pt, corner_pt, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(image, corner_pt, 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(image, proj_pt, 3, (0, 0, 255), -1, cv2.LINE_AA)
        if idx in {0, 7, 32, 39}:
            cv2.putText(image, str(idx), (corner_pt[0] + 4, corner_pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(
        image,
        f"cam{camera_id} cached pipeline red / detected green rmse={metrics['rmse_px']:.3f}px",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), image)


def _load_cache_summary(cache_dir: Path) -> dict[int, dict[str, str]]:
    path = cache_dir / "world_camera_extrinsics_summary.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {int(row["camera"]): row for row in csv.DictReader(handle) if row.get("status") == "ok"}


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_manifest(path: Path, date: str, camera_calibration: CameraCalibration, rows: list[dict[str, object]]) -> None:
    payload = {
        "date": date,
        "method": "Project cached pipeline world->camera extrinsics to cached Method-A checkerboard corners.",
        "checkerboard_size": list(CHECKERBOARD_SIZE),
        "camera_calibration": camera_calibration.manifest_payload(),
        "rows": rows,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_global_summary(output_root: Path) -> None:
    rows = []
    for summary_path in sorted(output_root.glob("*/world_camera_reprojection_summary.csv")):
        with summary_path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    if rows:
        _write_csv(output_root / "world_camera_reprojection_summary_all.csv", rows)


def _point(value: np.ndarray) -> tuple[int, int]:
    return int(round(float(value[0]))), int(round(float(value[1])))
