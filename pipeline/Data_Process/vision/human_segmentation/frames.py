"""Frame selection for RGB human segmentation."""

from __future__ import annotations

from pathlib import Path

from Data_Process.common.sources import stage_output_root

from Data_Process.vision.mocap_camera_alignment.sync import (
    CameraImageTimeline,
    build_camera_image_timelines,
    load_sync_marks,
    locate_session_dir,
)

from .constants import CAMERA_IDS
from .records import FrameRecord


def select_frame_records(
    project_root: Path,
    date: str,
    session: str,
    output_dir: Path,
    stride: int,
    visual_frame: int | None,
    frame_count: int | None,
) -> list[FrameRecord]:
    sync = load_sync_marks(project_root, session, expected_date=date)
    if sync.date != date:
        raise ValueError(f"Reviewed alignment CSV date for {session} is {sync.date}, but date={date} was requested")

    session_dir = locate_session_dir(project_root, date, session)
    timelines = build_camera_image_timelines(session_dir, CAMERA_IDS)
    start = visual_frame if visual_frame is not None else sync.visual_start_frame
    if start < sync.visual_start_frame or start > sync.visual_end_frame:
        raise ValueError(
            f"visual_frame={start} is outside synchronized range "
            f"[{sync.visual_start_frame}, {sync.visual_end_frame}] for {session}"
        )
    if frame_count is None:
        visual_frames = list(range(start, sync.visual_end_frame + 1, stride))
    else:
        last_frame = start + (frame_count - 1) * stride
        if last_frame > sync.visual_end_frame:
            raise ValueError(
                f"Requested frame range ends at {last_frame}, beyond synchronized end "
                f"{sync.visual_end_frame} for {session}"
            )
        visual_frames = [start + index * stride for index in range(frame_count)]
    if not visual_frames:
        return []

    records: list[FrameRecord] = []
    for frame in visual_frames:
        visual_time = sync.visual_time_from_frame(frame)
        _validate_visual_time(timelines, visual_time, session, frame)
        for camera_id in CAMERA_IDS:
            image_path = timelines[camera_id].image_for_visual_time(visual_time)
            mask_path = output_dir / str(camera_id) / f"{image_path.stem}.png"
            records.append(
                FrameRecord(
                    session=session,
                    date=date,
                    camera_id=camera_id,
                    visual_frame=frame,
                    visual_time_s=visual_time,
                    image_path=image_path,
                    mask_path=mask_path,
                )
            )
    return records


def output_root(project_root: Path, session: str, run_dir: Path | None = None) -> Path:
    return stage_output_root(project_root, run_dir, "rgb_human_masks", session)


def _validate_visual_time(
    timelines: dict[int, CameraImageTimeline],
    visual_time: float,
    session: str,
    visual_frame: int,
    tolerance_s: float = 0.05,
) -> None:
    for camera_id, timeline in timelines.items():
        if not timeline.relative_times_s:
            raise ValueError(f"No RGB timeline entries for {session} camera {camera_id}")
        start = timeline.relative_times_s[0]
        end = timeline.relative_times_s[-1]
        if visual_time < start - tolerance_s or visual_time > end + tolerance_s:
            raise ValueError(
                f"visual_frame={visual_frame} time={visual_time:.6f}s is outside "
                f"camera {camera_id} image timeline [{start:.6f}, {end:.6f}] for {session}"
            )
