"""Session loading and frame selection for marker removal."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
from Data_Process.common.sources import resolve_session_source, stage_output_root

from Data_Process.vision.mocap_camera_alignment.calibration import CameraCalibration, load_fixed_alignment_cameras
from Data_Process.vision.mocap_camera_alignment.marker_trc import MarkerTrcMotion, load_marker_trc
from Data_Process.vision.mocap_camera_alignment.spatial_transform import SpatialTransform, load_fixed_spatial_transform
from Data_Process.vision.mocap_camera_alignment.sync import (
    SYNC_CSV_DIRECTORY_NAME,
    build_camera_image_timelines,
    load_sync_marks,
    locate_session_dir,
)

from .config import DEFAULT_METHOD_ID, INPAINTING_BACKEND, RemovalConfig, get_method
from .pathing import asset_sha256


@dataclass(frozen=True)
class SessionContext:
    date: str
    session: str
    markers: MarkerTrcMotion
    spatial_transform: SpatialTransform
    camera_calibration: CameraCalibration
    sync_csv_path: Path
    frame_pairs: list[tuple[int, float, float]]
    image_timelines: object


def load_session_context(session: str, date: str, config: RemovalConfig) -> SessionContext:
    source = resolve_session_source(config.project_root, session)
    if source.date != date:
        raise ValueError(f"Resolved raw date for {session} is {source.date}, but date={date} was requested")
    sync = load_sync_marks(config.project_root, session, expected_date=date)
    if sync.date != date:
        raise ValueError(f"Reviewed alignment CSV date for {session} is {sync.date}, but date={date} was requested")
    markers = load_marker_trc(source.trc_path, source.skeleton_id)
    calibration_json = config.calibration_root / date / f"{date}.json" if config.calibration_root is not None else None
    spatial_transform = load_fixed_spatial_transform(config.project_root, date, calibration_json=calibration_json)
    camera_calibration = load_fixed_alignment_cameras(config.project_root, date, calibration_json=calibration_json)
    session_dir = locate_session_dir(config.project_root, date, session)
    image_timelines = build_camera_image_timelines(session_dir, tuple(sorted(camera_calibration.cameras)))
    visual_frames = selected_visual_frames(sync, config)
    frame_pairs = [
        (
            frame,
            sync.mocap_frame_float_from_visual_frame(frame, markers.frame_time, config.mocap_time_shift_s),
            sync.visual_time_from_frame(frame),
        )
        for frame in visual_frames
    ]
    if not frame_pairs:
        raise ValueError(f"No frames selected for {session}")
    for frame, mocap_frame, visual_time in frame_pairs:
        if not np.isfinite(mocap_frame) or not 0 <= mocap_frame <= len(markers.positions) - 1:
            raise ValueError(f"TRC frame {mocap_frame} for visual frame {frame} is outside motion coverage")
        for camera_id, timeline in image_timelines.items():
            if not timeline.relative_times_s[0] - 0.05 <= visual_time <= timeline.relative_times_s[-1] + 0.05:
                raise ValueError(f"Visual frame {frame} is outside camera {camera_id} timeline coverage")
    return SessionContext(
        date,
        session,
        markers,
        spatial_transform,
        camera_calibration,
        config.project_root / SYNC_CSV_DIRECTORY_NAME / f"{session}.csv",
        frame_pairs,
        image_timelines,
    )


def selected_visual_frames(sync, config: RemovalConfig) -> list[int]:
    if config.stride <= 0 or (config.frame_count is not None and config.frame_count <= 0):
        raise ValueError("stride and frame-count must be positive")
    start = config.visual_frame if config.visual_frame is not None else sync.visual_start_frame
    if start < sync.visual_start_frame or start > sync.visual_end_frame:
        raise ValueError(
            f"visual_frame={start} is outside synchronized range "
            f"[{sync.visual_start_frame}, {sync.visual_end_frame}] for {sync.session_id}"
        )
    if config.frame_count is None:
        return list(range(start, sync.visual_end_frame + 1, config.stride))
    frames = [start + index * config.stride for index in range(config.frame_count)]
    if not frames or frames[-1] > sync.visual_end_frame:
        raise ValueError(f"Requested frame-count exceeds synchronized range for {sync.session_id}")
    return frames


def marker_points_world(
    markers: MarkerTrcMotion,
    spatial_transform: SpatialTransform,
    mocap_frame: float,
) -> tuple[np.ndarray, np.ndarray]:
    points_raw, valid = markers.frame_values_interpolated(mocap_frame)
    points_world = np.full_like(points_raw, np.nan, dtype=float)
    if np.any(valid):
        points_world[valid] = spatial_transform.apply(points_raw[valid])
    return points_world, valid


def output_root(
    project_root: Path,
    session: str,
    run_dir: Path | None = None,
    method_id: str = DEFAULT_METHOD_ID,
) -> Path:
    """Return the method-specific marker-removal output directory."""

    method = get_method(method_id)
    return stage_output_root(project_root, run_dir, "marker_removal", method.method_id, INPAINTING_BACKEND, session)


def human_mask_path_for_image(
    project_root: Path,
    session: str,
    camera_id: int,
    image_path: Path,
    run_dir: Path | None = None,
) -> Path:
    return stage_output_root(project_root, run_dir, "rgb_human_masks", session, str(camera_id), f"{image_path.stem}.png")


def human_mask_root(config: RemovalConfig) -> Path:
    """Resolve one explicit source; no per-frame fallback is permitted."""
    if config.human_mask_source == "run":
        return stage_output_root(config.project_root, config.run_dir, "rgb_human_masks")
    if config.human_mask_source == "canonical":
        return stage_output_root(config.project_root, None, "rgb_human_masks")
    return (config.project_root / config.human_mask_source).resolve()


def session_contract(context: SessionContext, config: RemovalConfig) -> dict:
    """Bind resume to the effective geometry, mapping, model and implementation."""
    settings = asdict(config)
    for key in ("resume", "command", "device", "fps"):
        settings.pop(key)
    code_root = Path(__file__).resolve().parents[2]
    code_files = sorted(Path(__file__).parent.rglob("*.py"))
    code_files += sorted((code_root / "vision" / "mocap_camera_alignment").glob("*.py"))
    code_files += [code_root / "common" / name for name in ("sources.py", "timeline.py", "runtime.py", "storage.py")]
    payload = {
        "schema": 1,
        "settings": settings,
        "human_mask_root": str(human_mask_root(config)),
        "frame_pairs": context.frame_pairs,
        "inputs": {str(path): asset_sha256(path) for path in
                   (context.markers.source_path, context.sync_csv_path, config.checkpoint)},
        "geometry": {"spatial": asdict(context.spatial_transform),
                     "cameras": {str(key): asdict(value) for key, value in
                                 context.camera_calibration.cameras.items()}},
        "code": {str(path.relative_to(code_root)): asset_sha256(path) for path in code_files},
    }
    return json.loads(json.dumps(payload, default=lambda value:
                                str(value) if isinstance(value, Path) else value.tolist()))
