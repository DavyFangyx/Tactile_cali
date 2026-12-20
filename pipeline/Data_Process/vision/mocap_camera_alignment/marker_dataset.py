"""Training CSV export for the marker-to-camera alignment pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .calibration import CameraCalibration
from .marker_trc import MarkerTrcMotion
from .spatial_transform import SpatialTransform
from .sync import build_camera_image_timelines, locate_session_dir


PIPELINE_NAME = "marker_flipped180_alignment_pnp"


def write_marker_training_data(
    output_dir: Path,
    project_root: Path,
    date: str,
    session: str,
    markers: MarkerTrcMotion,
    camera_calibration: CameraCalibration,
    frame_pairs: list[tuple[int, float, float]],
    spatial_transform: SpatialTransform,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = camera_calibration.cameras
    session_dir = locate_session_dir(project_root, date, session)
    image_timelines = build_camera_image_timelines(session_dir, tuple(sorted(cameras)))
    markers_path = output_dir / "markers_3d_world.csv"
    projections_path = output_dir / "projections_2d.csv"
    frames_path = output_dir / "frames.csv"

    with markers_path.open("w", encoding="utf-8", newline="") as markers_handle, projections_path.open(
        "w", encoding="utf-8", newline=""
    ) as projections_handle, frames_path.open("w", encoding="utf-8", newline="") as frames_handle:
        markers_writer = csv.DictWriter(
            markers_handle,
            fieldnames=[
                "session",
                "visual_frame",
                "visual_time_s",
                "mocap_frame",
                "marker_id",
                "marker",
                "valid",
                "x_world",
                "y_world",
                "z_world",
            ],
        )
        projections_writer = csv.DictWriter(
            projections_handle,
            fieldnames=[
                "session",
                "camera",
                "visual_frame",
                "visual_time_s",
                "mocap_frame",
                "marker_id",
                "marker",
                "valid",
                "u",
                "v",
                "image_path",
            ],
        )
        frames_writer = csv.DictWriter(
            frames_handle,
            fieldnames=["session", "visual_frame", "visual_time_s", "mocap_frame", "camera", "image_path"],
        )
        markers_writer.writeheader()
        projections_writer.writeheader()
        frames_writer.writeheader()

        for visual_frame, mocap_frame, visual_time in frame_pairs:
            points_raw, valid = markers.frame_values_interpolated(mocap_frame)
            points_world = np.full_like(points_raw, np.nan, dtype=float)
            if np.any(valid):
                points_world[valid] = spatial_transform.apply(points_raw[valid])

            for marker_id, marker, point, is_valid in zip(markers.marker_ids, markers.marker_names, points_world, valid):
                markers_writer.writerow(
                    {
                        "session": session,
                        "visual_frame": visual_frame,
                        "visual_time_s": f"{visual_time:.8f}",
                        "mocap_frame": f"{mocap_frame:.8f}",
                        "marker_id": marker_id,
                        "marker": marker,
                        "valid": int(bool(is_valid)),
                        "x_world": _fmt(point[0]) if is_valid else "",
                        "y_world": _fmt(point[1]) if is_valid else "",
                        "z_world": _fmt(point[2]) if is_valid else "",
                    }
                )

            for camera_id in sorted(cameras):
                image_path = image_timelines[camera_id].image_for_visual_time(visual_time)
                frames_writer.writerow(
                    {
                        "session": session,
                        "visual_frame": visual_frame,
                        "visual_time_s": f"{visual_time:.8f}",
                        "mocap_frame": f"{mocap_frame:.8f}",
                        "camera": camera_id,
                        "image_path": str(image_path),
                    }
                )
                projected = np.full((len(markers.marker_names), 2), np.nan, dtype=float)
                if np.any(valid):
                    projected[valid] = cameras[camera_id].project(points_world[valid])
                for marker_id, marker, point, is_valid in zip(markers.marker_ids, markers.marker_names, projected, valid):
                    projections_writer.writerow(
                        {
                            "session": session,
                            "camera": camera_id,
                            "visual_frame": visual_frame,
                            "visual_time_s": f"{visual_time:.8f}",
                            "mocap_frame": f"{mocap_frame:.8f}",
                            "marker_id": marker_id,
                            "marker": marker,
                            "valid": int(bool(is_valid)),
                            "u": _fmt(point[0]) if is_valid else "",
                            "v": _fmt(point[1]) if is_valid else "",
                            "image_path": str(image_path),
                        }
                    )

    manifest = {
        "date": date,
        "session": session,
        "frame_count": len(frame_pairs),
        "pipeline": PIPELINE_NAME,
        "source_trc": str(markers.source_path),
        "skeleton_id": markers.skeleton_id,
        "marker_count": len(markers.marker_names),
        "outputs": {
            "markers_3d_world": str(markers_path),
            "projections_2d": str(projections_path),
            "frames": str(frames_path),
        },
        "spatial_transform": spatial_transform.manifest_payload(),
        "camera_calibration": camera_calibration.manifest_payload(),
        "notes": [
            "3D labels are true skeleton marker trajectories from session TRC columns h_Skeleton<skeleton_id>_*0..52.",
            "TRC marker coordinates are converted from mm by multiplying 0.1 before applying the raw MOCAP/TRC to checkerboard-world transform.",
            "Invalid or all-zero marker samples are preserved as valid=0 with blank coordinate/projection fields.",
            "Checkerboard world is projected through cached independent per-camera PnP extrinsics.",
            "No RGB images are copied; image_path points to the source frame.",
        ],
    }
    (output_dir / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir


def _fmt(value: float) -> str:
    return f"{float(value):.8f}"
