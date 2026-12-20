"""Training CSV export for the fixed MOCAP-camera alignment pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .calibration import CameraCalibration
from .bvh_motion import SkeletonMotion
from .spatial_transform import SpatialTransform
from .sync import build_camera_image_timelines, locate_session_dir


def write_training_data(
    output_dir: Path,
    project_root: Path,
    date: str,
    session: str,
    mocap: SkeletonMotion,
    camera_calibration: CameraCalibration,
    frame_pairs: list[tuple[int, float, float]],
    spatial_transform: SpatialTransform,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = camera_calibration.cameras
    session_dir = locate_session_dir(project_root, date, session)
    image_timelines = build_camera_image_timelines(session_dir, tuple(sorted(cameras)))
    joints_path = output_dir / "joints_3d_world.csv"
    projections_path = output_dir / "projections_2d.csv"
    frames_path = output_dir / "frames.csv"

    with joints_path.open("w", encoding="utf-8", newline="") as joints_handle, projections_path.open(
        "w", encoding="utf-8", newline=""
    ) as projections_handle, frames_path.open("w", encoding="utf-8", newline="") as frames_handle:
        joints_writer = csv.DictWriter(
            joints_handle,
            fieldnames=["session", "visual_frame", "visual_time_s", "mocap_frame", "joint", "x_world", "y_world", "z_world"],
        )
        projections_writer = csv.DictWriter(
            projections_handle,
            fieldnames=["session", "camera", "visual_frame", "visual_time_s", "mocap_frame", "joint", "u", "v", "image_path"],
        )
        frames_writer = csv.DictWriter(
            frames_handle,
            fieldnames=["session", "visual_frame", "visual_time_s", "mocap_frame", "camera", "image_path"],
        )
        joints_writer.writeheader()
        projections_writer.writeheader()
        frames_writer.writeheader()

        for visual_frame, mocap_frame, visual_time in frame_pairs:
            positions = mocap.frame_positions_interpolated(mocap_frame)
            joint_names = list(positions.keys())
            points_raw = np.asarray([positions[name] for name in joint_names], dtype=float)
            points_world = spatial_transform.apply(points_raw)

            for joint, point in zip(joint_names, points_world):
                joints_writer.writerow(
                    {
                        "session": session,
                        "visual_frame": visual_frame,
                        "visual_time_s": f"{visual_time:.8f}",
                        "mocap_frame": f"{mocap_frame:.8f}",
                        "joint": joint,
                        "x_world": f"{point[0]:.8f}",
                        "y_world": f"{point[1]:.8f}",
                        "z_world": f"{point[2]:.8f}",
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
                projected = cameras[camera_id].project(points_world)
                for joint, point in zip(joint_names, projected):
                    projections_writer.writerow(
                        {
                            "session": session,
                            "camera": camera_id,
                            "visual_frame": visual_frame,
                            "visual_time_s": f"{visual_time:.8f}",
                            "mocap_frame": f"{mocap_frame:.8f}",
                            "joint": joint,
                            "u": f"{point[0]:.8f}",
                            "v": f"{point[1]:.8f}",
                            "image_path": str(image_path),
                        }
                    )

    manifest = {
        "date": date,
        "session": session,
        "frame_count": len(frame_pairs),
        "pipeline": "flipped180_alignment_pnp",
        "outputs": {
            "joints_3d_world": str(joints_path),
            "projections_2d": str(projections_path),
            "frames": str(frames_path),
        },
        "spatial_transform": spatial_transform.manifest_payload(),
        "camera_calibration": camera_calibration.manifest_payload(),
        "notes": [
            "3D joints are reconstructed directly from the session's unique raw SkeletonN.bvh.",
            "Raw MOCAP/BVH axes are used; no BVH Y-up to Z-up conversion is applied.",
            "MOCAP raw coordinates are mapped to checkerboard world by TRC Body_0 flipped180 marker calibration.",
            "Checkerboard world is projected through cached independent per-camera PnP extrinsics.",
            "No RGB images are copied; image_path points to the source frame.",
        ],
    }
    (output_dir / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir
