"""Coordinate-system diagnostics for MOCAP-camera alignment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import CameraCalibration
from .spatial_transform import SpatialTransform, load_body0_marker_means_trc, TRC_MM_TO_WORLD
from .sync import build_camera_image_timelines, locate_session_dir
from .visualize import make_grid


AXIS_LENGTH = 12.0


def write_alignment_diagnostics(
    output_dir: Path,
    project_root: Path,
    date: str,
    session: str,
    camera_calibration: CameraCalibration,
    spatial_transform: SpatialTransform,
    visual_frame: int,
    visual_time: float,
    mocap_frame: float,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    session_dir = locate_session_dir(project_root, date, session)
    image_timelines = build_camera_image_timelines(session_dir, tuple(sorted(camera_calibration.cameras)))

    world_axes = _axis_points_world()
    mocap_axes_raw = _axis_points_world()
    mocap_axes_world = spatial_transform.apply(mocap_axes_raw)
    target_markers_world = spatial_transform.target_marker_world_points
    mocap_markers_raw = load_body0_marker_means_trc(spatial_transform.source_path) * TRC_MM_TO_WORLD
    mocap_markers_world = spatial_transform.apply(mocap_markers_raw)

    axis_panels = []
    marker_panels = []
    axis_rows = []
    marker_rows = []
    summary_rows = []

    marker_errors_3d = np.linalg.norm(mocap_markers_world - target_markers_world, axis=1)

    for camera_id in sorted(camera_calibration.cameras):
        camera = camera_calibration.cameras[camera_id]
        image_path = image_timelines[camera_id].image_for_visual_time(visual_time)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        world_axes_uv = camera.project(world_axes)
        mocap_axes_uv = camera.project(mocap_axes_world)
        target_markers_uv = camera.project(target_markers_world)
        mocap_markers_uv = camera.project(mocap_markers_world)

        axis_panels.append(
            _draw_axes_panel(
                image,
                camera_id,
                visual_frame,
                world_axes_uv,
                mocap_axes_uv,
            )
        )
        marker_panels.append(
            _draw_marker_panel(
                image,
                camera_id,
                visual_frame,
                target_markers_uv,
                mocap_markers_uv,
            )
        )

        axis_rows.extend(
            _axis_metric_rows(
                session,
                camera_id,
                image_path,
                visual_frame,
                visual_time,
                mocap_frame,
                world_axes,
                mocap_axes_world,
                world_axes_uv,
                mocap_axes_uv,
            )
        )
        camera_marker_rows = _marker_metric_rows(
            session,
            camera_id,
            image_path,
            visual_frame,
            visual_time,
            mocap_frame,
            target_markers_world,
            mocap_markers_world,
            target_markers_uv,
            mocap_markers_uv,
        )
        marker_rows.extend(camera_marker_rows)
        marker_errors_px = np.asarray([row["error_px"] for row in camera_marker_rows], dtype=float)
        summary_rows.append(
            {
                "session": session,
                "camera": camera_id,
                "visual_frame": visual_frame,
                "visual_time_s": f"{visual_time:.8f}",
                "mocap_frame": f"{mocap_frame:.8f}",
                "marker_3d_rmse_world": f"{float(np.sqrt(np.mean(marker_errors_3d**2))):.8f}",
                "marker_3d_mean_world": f"{float(np.mean(marker_errors_3d)):.8f}",
                "marker_3d_max_world": f"{float(np.max(marker_errors_3d)):.8f}",
                "marker_2d_rmse_px": f"{float(np.sqrt(np.mean(marker_errors_px**2))):.8f}",
                "marker_2d_mean_px": f"{float(np.mean(marker_errors_px)):.8f}",
                "marker_2d_max_px": f"{float(np.max(marker_errors_px)):.8f}",
            }
        )

    axes_image = output_dir / f"coordinate_axes_frame{visual_frame}_mocap{_frame_label(mocap_frame)}.png"
    markers_image = output_dir / f"chessboard_points_frame{visual_frame}_mocap{_frame_label(mocap_frame)}.png"
    cv2.imwrite(str(axes_image), make_grid(axis_panels))
    cv2.imwrite(str(markers_image), make_grid(marker_panels))

    _write_csv(output_dir / "coordinate_axes_metrics.csv", axis_rows)
    _write_csv(output_dir / "chessboard_point_errors.csv", marker_rows)
    _write_csv(output_dir / "chessboard_error_summary.csv", summary_rows)
    _write_manifest(
        output_dir / "diagnostics_manifest.json",
        date,
        session,
        visual_frame,
        visual_time,
        mocap_frame,
        axes_image,
        markers_image,
        spatial_transform,
        camera_calibration,
    )
    return output_dir


def _axis_points_world() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0, 0.0],
            [AXIS_LENGTH, 0.0, 0.0],
            [0.0, AXIS_LENGTH, 0.0],
            [0.0, 0.0, AXIS_LENGTH],
        ],
        dtype=float,
    )


def _draw_axes_panel(image: np.ndarray, camera_id: int, visual_frame: int, world_uv: np.ndarray, mocap_uv: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    _draw_axes(canvas, world_uv, "world", ((0, 0, 255), (0, 255, 0), (255, 0, 0)))
    _draw_axes(canvas, mocap_uv, "mocap", ((0, 255, 255), (255, 0, 255), (255, 255, 0)))
    cv2.putText(canvas, f"cam{camera_id} visual={visual_frame} axes: world solid / mocap bright", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
    return canvas


def _draw_axes(canvas: np.ndarray, points: np.ndarray, prefix: str, colors: tuple[tuple[int, int, int], ...]) -> None:
    origin = _point(points[0])
    cv2.circle(canvas, origin, 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"{prefix}_O", (origin[0] + 6, origin[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    for label, idx, color in (("X", 1, colors[0]), ("Y", 2, colors[1]), ("Z", 3, colors[2])):
        end = _point(points[idx])
        cv2.line(canvas, origin, end, color, 3, cv2.LINE_AA)
        cv2.circle(canvas, end, 5, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{prefix}_{label}", (end[0] + 6, end[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def _draw_marker_panel(image: np.ndarray, camera_id: int, visual_frame: int, target_uv: np.ndarray, mocap_uv: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    for marker_id, (target, mocap) in enumerate(zip(target_uv, mocap_uv)):
        target_pt = _point(target)
        mocap_pt = _point(mocap)
        cv2.line(canvas, target_pt, mocap_pt, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, target_pt, 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, mocap_pt, 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, str(marker_id), (target_pt[0] + 5, target_pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"cam{camera_id} visual={visual_frame} markers: world green / mocap red", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
    return canvas


def _axis_metric_rows(
    session: str,
    camera_id: int,
    image_path: Path,
    visual_frame: int,
    visual_time: float,
    mocap_frame: float,
    world_xyz: np.ndarray,
    mocap_xyz: np.ndarray,
    world_uv: np.ndarray,
    mocap_uv: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for point_name, idx in (("origin", 0), ("x_axis_end", 1), ("y_axis_end", 2), ("z_axis_end", 3)):
        delta_3d = mocap_xyz[idx] - world_xyz[idx]
        delta_2d = mocap_uv[idx] - world_uv[idx]
        rows.append(
            {
                "session": session,
                "camera": camera_id,
                "visual_frame": visual_frame,
                "visual_time_s": f"{visual_time:.8f}",
                "mocap_frame": f"{mocap_frame:.8f}",
                "image_path": str(image_path),
                "point": point_name,
                "world_x": f"{world_xyz[idx, 0]:.8f}",
                "world_y": f"{world_xyz[idx, 1]:.8f}",
                "world_z": f"{world_xyz[idx, 2]:.8f}",
                "mocap_as_world_x": f"{mocap_xyz[idx, 0]:.8f}",
                "mocap_as_world_y": f"{mocap_xyz[idx, 1]:.8f}",
                "mocap_as_world_z": f"{mocap_xyz[idx, 2]:.8f}",
                "delta_3d": f"{float(np.linalg.norm(delta_3d)):.8f}",
                "world_u": f"{world_uv[idx, 0]:.8f}",
                "world_v": f"{world_uv[idx, 1]:.8f}",
                "mocap_u": f"{mocap_uv[idx, 0]:.8f}",
                "mocap_v": f"{mocap_uv[idx, 1]:.8f}",
                "delta_px": f"{float(np.linalg.norm(delta_2d)):.8f}",
            }
        )
    return rows


def _marker_metric_rows(
    session: str,
    camera_id: int,
    image_path: Path,
    visual_frame: int,
    visual_time: float,
    mocap_frame: float,
    target_xyz: np.ndarray,
    mocap_xyz: np.ndarray,
    target_uv: np.ndarray,
    mocap_uv: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for marker_id in range(target_xyz.shape[0]):
        delta_3d = mocap_xyz[marker_id] - target_xyz[marker_id]
        delta_2d = mocap_uv[marker_id] - target_uv[marker_id]
        rows.append(
            {
                "session": session,
                "camera": camera_id,
                "visual_frame": visual_frame,
                "visual_time_s": f"{visual_time:.8f}",
                "mocap_frame": f"{mocap_frame:.8f}",
                "image_path": str(image_path),
                "marker_id": marker_id,
                "target_world_x": f"{target_xyz[marker_id, 0]:.8f}",
                "target_world_y": f"{target_xyz[marker_id, 1]:.8f}",
                "target_world_z": f"{target_xyz[marker_id, 2]:.8f}",
                "mocap_world_x": f"{mocap_xyz[marker_id, 0]:.8f}",
                "mocap_world_y": f"{mocap_xyz[marker_id, 1]:.8f}",
                "mocap_world_z": f"{mocap_xyz[marker_id, 2]:.8f}",
                "error_3d": float(np.linalg.norm(delta_3d)),
                "target_u": f"{target_uv[marker_id, 0]:.8f}",
                "target_v": f"{target_uv[marker_id, 1]:.8f}",
                "mocap_u": f"{mocap_uv[marker_id, 0]:.8f}",
                "mocap_v": f"{mocap_uv[marker_id, 1]:.8f}",
                "error_px": float(np.linalg.norm(delta_2d)),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_manifest(
    path: Path,
    date: str,
    session: str,
    visual_frame: int,
    visual_time: float,
    mocap_frame: float,
    axes_image: Path,
    markers_image: Path,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
) -> None:
    payload = {
        "date": date,
        "session": session,
        "visual_frame": visual_frame,
        "visual_time_s": visual_time,
        "mocap_frame": mocap_frame,
        "axis_length_world_units": AXIS_LENGTH,
        "outputs": {
            "coordinate_axes_image": str(axes_image),
            "chessboard_points_image": str(markers_image),
            "coordinate_axes_metrics": str(path.parent / "coordinate_axes_metrics.csv"),
            "chessboard_point_errors": str(path.parent / "chessboard_point_errors.csv"),
            "chessboard_error_summary": str(path.parent / "chessboard_error_summary.csv"),
        },
        "spatial_transform": spatial_transform.manifest_payload(),
        "camera_calibration": camera_calibration.manifest_payload(),
        "notes": [
            "World axes are checkerboard-world axes.",
            "MOCAP axes are raw MOCAP axes transformed into checkerboard world by the fixed TRC Body_0 transform.",
            "Chessboard target points use the date-specific Body_0 marker-id layout.",
            "MOCAP chessboard points are TRC Body_0 marker means transformed into checkerboard world.",
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _point(value: np.ndarray) -> tuple[int, int]:
    return int(round(value[0])), int(round(value[1]))


def _frame_label(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", "p")
