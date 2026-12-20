"""Render static and dynamic validation overlays for the fixed pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .calibration import Camera
from .bvh_motion import SKELETON_EDGES, SkeletonMotion
from .spatial_transform import SpatialTransform
from .sync import build_camera_image_timelines, locate_session_dir


def render_static_frame(
    output_dir: Path,
    project_root: Path,
    date: str,
    session: str,
    mocap: SkeletonMotion,
    cameras: dict[int, Camera],
    visual_frame: int,
    visual_time: float,
    mocap_frame: float,
    spatial_transform: SpatialTransform,
    edges: tuple[tuple[str, str], ...] | list[tuple[str, str]] = SKELETON_EDGES,
    point_kind: str = "joint",
    labeled_points: set[str] | None = None,
    write_debug: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    session_dir = locate_session_dir(project_root, date, session)
    image_timelines = build_camera_image_timelines(session_dir, tuple(sorted(cameras)))
    panels = []
    debug_rows = []
    for camera_id in sorted(cameras):
        image_path = image_timelines[camera_id].image_for_visual_time(visual_time)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        panel, debug = _draw_projected_skeleton(
            image,
            cameras[camera_id],
            mocap,
            mocap_frame,
            camera_id,
            visual_frame,
            visual_time,
            spatial_transform,
            image_path,
            edges=edges,
            point_kind=point_kind,
            labeled_points=labeled_points,
            return_debug=True,
        )
        panels.append(panel)
        debug_rows.append(debug)
    sheet = make_grid(panels)
    output_path = output_dir / f"static_frame{visual_frame}_mocap{_frame_label(mocap_frame)}.png"
    cv2.imwrite(str(output_path), sheet)
    if write_debug:
        _write_projection_debug(output_dir / f"static_frame{visual_frame}_mocap{_frame_label(mocap_frame)}_projection_debug.csv", debug_rows)
    return output_path


def render_dynamic_video(
    output_dir: Path,
    project_root: Path,
    date: str,
    session: str,
    mocap: SkeletonMotion,
    cameras: dict[int, Camera],
    frame_pairs: list[tuple[int, float, float]],
    spatial_transform: SpatialTransform,
    fps: float = 10.0,
    edges: tuple[tuple[str, str], ...] | list[tuple[str, str]] = SKELETON_EDGES,
    point_kind: str = "joint",
    labeled_points: set[str] | None = None,
) -> Path:
    if not frame_pairs:
        raise ValueError("No frame pairs were selected for dynamic rendering")
    output_dir.mkdir(parents=True, exist_ok=True)
    session_dir = locate_session_dir(project_root, date, session)
    image_timelines = build_camera_image_timelines(session_dir, tuple(sorted(cameras)))
    output_path = output_dir / f"dynamic_{session}_{frame_pairs[0][0]}_{frame_pairs[-1][0]}.mp4"
    writer = None
    try:
        for visual_frame, mocap_frame, visual_time in frame_pairs:
            panels = []
            for camera_id in sorted(cameras):
                image_path = image_timelines[camera_id].image_for_visual_time(visual_time)
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(f"Could not read image: {image_path}")
                panels.append(
                    _draw_projected_skeleton(
                        image,
                        cameras[camera_id],
                        mocap,
                        mocap_frame,
                        camera_id,
                        visual_frame,
                        visual_time,
                        spatial_transform,
                        image_path,
                        edges=edges,
                        point_kind=point_kind,
                        labeled_points=labeled_points,
                    )
                )
            sheet = make_grid(panels)
            if writer is None:
                h, w = sheet.shape[:2]
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(sheet)
    finally:
        if writer is not None:
            writer.release()
    return output_path


def make_grid(images: list[np.ndarray], tile_width: int = 640) -> np.ndarray:
    resized = [_resize_to_width(image, tile_width) for image in images]
    max_h = max(image.shape[0] for image in resized)
    padded = [_pad_to_height(image, max_h) for image in resized]
    if len(padded) != 4:
        raise ValueError("Expected exactly four camera panels")
    return np.vstack([np.hstack(padded[:2]), np.hstack(padded[2:])])


def _draw_projected_skeleton(
    image: np.ndarray,
    camera: Camera,
    mocap: SkeletonMotion,
    mocap_frame: float,
    camera_id: int,
    visual_frame: int,
    visual_time: float,
    spatial_transform: SpatialTransform,
    image_path: Path,
    edges: tuple[tuple[str, str], ...] | list[tuple[str, str]] = SKELETON_EDGES,
    point_kind: str = "joint",
    labeled_points: set[str] | None = None,
    return_debug: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, object]]:
    canvas = image.copy()
    positions = mocap.frame_positions_interpolated(mocap_frame)
    joint_names = list(positions.keys())
    points_raw = np.asarray([positions[name] for name in joint_names], dtype=float)
    points_world = spatial_transform.apply(points_raw)
    valid_mask = np.all(np.isfinite(points_world), axis=1)
    projected = np.full((len(points_world), 2), np.nan, dtype=float)
    if np.any(valid_mask):
        projected[valid_mask] = camera.project(points_world[valid_mask])
    name_to_index = {name: idx for idx, name in enumerate(joint_names)}
    inside_count = 0

    for a, b in edges:
        if a not in name_to_index or b not in name_to_index:
            continue
        pa = projected[name_to_index[a]]
        pb = projected[name_to_index[b]]
        if not (_is_finite_point(pa) and _is_finite_point(pb)):
            continue
        if _inside_or_near(canvas, pa) or _inside_or_near(canvas, pb):
            cv2.line(canvas, _point(pa), _point(pb), (0, 255, 0), 2, cv2.LINE_AA)

    if labeled_points is None:
        labeled_points = {"Head", "Neck", "Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"}
    for name, idx in name_to_index.items():
        point = projected[idx]
        if _is_finite_point(point) and _inside_or_near(canvas, point):
            inside_count += 1
            cv2.circle(canvas, _point(point), 4, (0, 0, 255), -1, cv2.LINE_AA)
            if name in labeled_points:
                cv2.putText(canvas, name, (_point(point)[0] + 5, _point(point)[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"cam{camera_id} {point_kind} visual={visual_frame} t={visual_time:.3f}s mocap={mocap_frame:.3f}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not return_debug:
        return canvas
    finite_world = points_world[valid_mask]
    finite_projected = projected[np.all(np.isfinite(projected), axis=1)]
    debug = {
        "camera": camera_id,
        "visual_frame": visual_frame,
        "visual_time_s": f"{visual_time:.8f}",
        "mocap_frame": f"{mocap_frame:.8f}",
        "image_path": str(image_path),
        "world_x_min": _safe_min(finite_world[:, 0]),
        "world_x_max": _safe_max(finite_world[:, 0]),
        "world_y_min": _safe_min(finite_world[:, 1]),
        "world_y_max": _safe_max(finite_world[:, 1]),
        "world_z_min": _safe_min(finite_world[:, 2]),
        "world_z_max": _safe_max(finite_world[:, 2]),
        "u_min": _safe_min(finite_projected[:, 0]),
        "u_max": _safe_max(finite_projected[:, 0]),
        "v_min": _safe_min(finite_projected[:, 1]),
        "v_max": _safe_max(finite_projected[:, 1]),
        "inside_or_near_count": inside_count,
        "valid_point_count": int(np.sum(valid_mask)),
        "image_width": canvas.shape[1],
        "image_height": canvas.shape[0],
    }
    return canvas, debug


def _write_projection_debug(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    scale = width / image.shape[1]
    return cv2.resize(image, (width, int(round(image.shape[0] * scale))))


def _pad_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    pad = np.zeros((height - image.shape[0], image.shape[1], image.shape[2]), dtype=image.dtype)
    return np.vstack([image, pad])


def _point(value: np.ndarray) -> tuple[int, int]:
    return int(round(value[0])), int(round(value[1]))


def _inside_or_near(image: np.ndarray, point: np.ndarray, margin: int = 150) -> bool:
    h, w = image.shape[:2]
    return -margin <= point[0] <= w + margin and -margin <= point[1] <= h + margin


def _is_finite_point(point: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(point)))


def _safe_min(values: np.ndarray) -> float | None:
    return float(np.min(values)) if values.size else None


def _safe_max(values: np.ndarray) -> float | None:
    return float(np.max(values)) if values.size else None


def _frame_label(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", "p")
