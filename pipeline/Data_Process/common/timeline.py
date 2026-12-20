"""Session lookup and RGB-to-MOCAP time synchronization from reviewed CSVs."""

from __future__ import annotations

import bisect
import csv
import re
import math

from datetime import datetime

def validate_date(date: str) -> str:
    if len(date) != 8 or not date.isdigit():
        raise ValueError(f"Invalid date: {date}")
    datetime.strptime(date, "%Y%m%d")
    return date
from dataclasses import dataclass
from pathlib import Path


SYNC_CSV_DIRECTORY_NAME = "AlignReviews_csv"


@dataclass
class SyncMarks:
    session_id: str
    date: str
    offset_s: float
    visual_start_frame: int
    visual_end_frame: int
    visual_start_time_s: float
    visual_end_time_s: float
    mocap_start_frame: int
    mocap_end_frame: int

    def visual_time_from_frame(self, visual_frame: int) -> float:
        if self.visual_end_frame == self.visual_start_frame:
            return self.visual_start_time_s
        ratio = (visual_frame - self.visual_start_frame) / (self.visual_end_frame - self.visual_start_frame)
        return self.visual_start_time_s + ratio * (self.visual_end_time_s - self.visual_start_time_s)

    def mocap_time_from_visual_frame(self, visual_frame: int, mocap_time_shift_s: float = 0.0) -> float:
        return self.visual_time_from_frame(visual_frame) - self.offset_s + mocap_time_shift_s

    def mocap_frame_float_from_visual_frame(
        self,
        visual_frame: int,
        mocap_frame_time: float,
        mocap_time_shift_s: float = 0.0,
    ) -> float:
        return self.mocap_time_from_visual_frame(visual_frame, mocap_time_shift_s) / mocap_frame_time


def load_sync_marks(project_root: Path, session: str, expected_date: str | None = None) -> SyncMarks:
    path = project_root / SYNC_CSV_DIRECTORY_NAME / f"{session}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing reviewed alignment CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    starts = [row for row in rows if row["标记"] == "start"]
    ends = [row for row in rows if row["标记"] == "end"]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(f"Reviewed CSV requires exactly one start and end: {path}")
    start, end = starts[0], ends[0]
    recorded_date = _date_from_camera_path(start.get("cam1_路径", ""))
    if recorded_date is not None and expected_date is not None and recorded_date != expected_date:
        raise ValueError(
            f"Reviewed alignment CSV date for {session} is {recorded_date}, but resolved raw date is {expected_date}"
        )
    date = recorded_date or expected_date
    if date is None:
        raise ValueError("Explicit expected_date or dated reviewed camera path is required; session IDs do not encode dates")
    validate_date(date)
    end_date = _date_from_camera_path(end.get("cam1_路径", ""))
    if end_date is not None and end_date != date:
        raise ValueError("Reviewed CSV start/end dates disagree")
    marks = SyncMarks(
        session_id=session,
        date=date,
        offset_s=float(start["偏移量(s)"]),
        visual_start_frame=int(float(start["视觉帧"])),
        visual_end_frame=int(float(end["视觉帧"])),
        visual_start_time_s=float(start["视觉时间(s)"]),
        visual_end_time_s=float(end["视觉时间(s)"]),
        mocap_start_frame=int(float(start["动捕帧"])),
        mocap_end_frame=int(float(end["动捕帧"])),
    )


    if (not all(math.isfinite(x) for x in (marks.offset_s, marks.visual_start_time_s, marks.visual_end_time_s))
            or marks.visual_start_frame < 0 or marks.visual_end_frame < marks.visual_start_frame
            or marks.visual_end_time_s < marks.visual_start_time_s):
        raise ValueError(f"Invalid reviewed synchronization interval: {path}")
    return marks


def locate_session_dir(project_root: Path, date: str, session: str) -> Path:
    validate_date(date)
    reviewed_alignment_dir = _session_dir_from_reviewed_alignment(project_root, date, session)
    if reviewed_alignment_dir is None:
        raise FileNotFoundError(f"No exact reviewed cam1 path for {date} {session}; directory guessing is disabled")
    return reviewed_alignment_dir


def selected_visual_frames(sync: SyncMarks, start: int, stride: int, frame_count: int | None) -> list[int]:
    if stride <= 0 or (frame_count is not None and frame_count <= 0):
        raise ValueError("stride and frame_count must be positive")
    if not sync.visual_start_frame <= start <= sync.visual_end_frame:
        raise ValueError(f"visual_frame={start} is outside synchronized range [{sync.visual_start_frame}, {sync.visual_end_frame}]")
    if frame_count is None:
        return list(range(start, sync.visual_end_frame + 1, stride))
    last = start + (frame_count - 1) * stride
    if last > sync.visual_end_frame:
        raise ValueError(f"Requested frame range ends at {last}, beyond {sync.visual_end_frame} for {sync.session_id}")
    return [start + i * stride for i in range(frame_count)]


def frame_pairs(sync: SyncMarks, mocap_frame_time: float, visual_frames: list[int],
                mocap_time_shift_s: float) -> list[tuple[int, float, float]]:
    if not math.isfinite(mocap_time_shift_s) or not math.isfinite(mocap_frame_time) or mocap_frame_time <= 0:
        raise ValueError("Finite shift and positive mocap_frame_time required")
    return [(frame, sync.mocap_frame_float_from_visual_frame(frame, mocap_frame_time, mocap_time_shift_s),
             sync.visual_time_from_frame(frame)) for frame in visual_frames]


def list_camera_images(session_dir: Path, camera_id: int) -> list[Path]:
    folder = session_dir / str(camera_id)
    images = sorted([*folder.glob("*.jpg"), *folder.glob("*.tif"), *folder.glob("*.png")], key=_frame_sort_key)
    if not images:
        raise FileNotFoundError(f"No images found in {folder}")
    return images


@dataclass(frozen=True)
class CameraImageTimeline:
    camera_id: int
    images: tuple[Path, ...]
    relative_times_s: tuple[float, ...]

    def image_for_visual_time(self, visual_time_s: float) -> Path:
        target = max(0.0, float(visual_time_s))
        index = bisect.bisect_left(self.relative_times_s, target)
        if index <= 0:
            return self.images[0]
        if index >= len(self.images):
            return self.images[-1]
        before = self.relative_times_s[index - 1]
        after = self.relative_times_s[index]
        return self.images[index - 1] if abs(target - before) <= abs(after - target) else self.images[index]


def build_camera_image_timelines(session_dir: Path, camera_ids: tuple[int, ...]) -> dict[int, CameraImageTimeline]:
    return {camera_id: _build_camera_image_timeline(session_dir, camera_id) for camera_id in camera_ids}


def _build_camera_image_timeline(session_dir: Path, camera_id: int) -> CameraImageTimeline:
    images = list_camera_images(session_dir, camera_id)
    absolute_times: list[float] = []
    day_offset = 0.0
    previous: float | None = None
    for image in images:
        parsed = _parse_hhmmss_timestamp_seconds(image)
        if parsed is None:
            raise ValueError(f"Could not parse HHMMSS timestamp from image filename: {image}")
        if previous is not None and parsed + day_offset < previous:
            day_offset += 24.0 * 3600.0
        current = parsed + day_offset
        absolute_times.append(current)
        previous = current
    start_time = absolute_times[0]
    return CameraImageTimeline(camera_id, tuple(images), tuple(value - start_time for value in absolute_times))


def _date_from_camera_path(path: str) -> str | None:
    for token in path.replace("\\", "/").split("/"):
        if token.startswith("rec") and len(token) >= 11 and token[3:11].isdigit():
            return token[3:11]
    return None


def _session_dir_from_reviewed_alignment(project_root: Path, date: str, session: str) -> Path | None:
    path = project_root / SYNC_CSV_DIRECTORY_NAME / f"{session}.csv"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    start = next((row for row in rows if row.get("标记") == "start"), None)
    if start is None:
        return None
    camera_path = start.get("cam1_路径", "")
    if not camera_path:
        return None
    return _local_data_path_from_recorded_camera_path(project_root, date, camera_path)


def _local_data_path_from_recorded_camera_path(project_root: Path, date: str, camera_path: str) -> Path | None:
    normalized = camera_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    try:
        data_index = parts.index("1_Data")
    except ValueError:
        return None
    relative = parts[data_index + 1 :]
    if not relative:
        return None
    if relative[0] != date:
        return None
    if relative[-1] in {"1", "2", "3", "4"}:
        relative = relative[:-1]
    candidate = (project_root / "1_Data" / Path(*relative)).resolve()
    if candidate.is_relative_to((project_root / "1_Data" / date).resolve()) and candidate.is_dir():
        return candidate
    return None


def _frame_sort_key(frame_path: Path) -> tuple[int, tuple[int, ...] | str]:
    matches = re.findall(r"(\d+)", frame_path.stem)
    if matches:
        return (0, tuple(int(value) for value in matches))
    return (1, frame_path.name)


def _parse_hhmmss_timestamp_seconds(frame_path: Path) -> float | None:
    matches = re.findall(r"(?<!\d)(\d{6})[._-](\d{1,6})(?!\d)", frame_path.stem)
    if not matches:
        return None
    hhmmss, fraction = matches[-1]
    hour = int(hhmmss[:2])
    minute = int(hhmmss[2:4])
    second = int(hhmmss[4:6])
    if hour > 23 or minute > 59 or second > 59:
        return None
    return float(hour * 3600 + minute * 60 + second + int(fraction) / (10 ** len(fraction)))


def build_sampling_plan(project_root, sources, *, visual_frame=None, frame_count=None,
                        stride=1, bound_bvh_shift=0.40):
    """Freeze reviewed observation keys and each camera's existing wall-clock origin."""
    from Data_Process.common.storage import file_sha256
    sessions = []
    for source in sources:
        sync = load_sync_marks(Path(project_root), source.session_id, source.date)
        frames = selected_visual_frames(sync, sync.visual_start_frame if visual_frame is None else visual_frame,
                                        stride, frame_count)
        frame_time = None
        with source.bvh_path.open() as stream:
            for line in stream:
                if line.strip().startswith('Frame Time:'):
                    frame_time = float(line.split(':', 1)[1])
                    break
        if frame_time is None or frame_time <= 0:
            raise ValueError(f'Missing BVH frame time: {source.bvh_path}')
        observations = []
        image_hashes = {}
        origins = {}
        for camera, timeline in build_camera_image_timelines(source.session_dir, (1, 2, 3, 4)).items():
            origin = _parse_hhmmss_timestamp_seconds(timeline.images[0])
            origins[str(camera)] = {'wall_time_s': origin, 'image_path': str(timeline.images[0]),
                                    'date_source': source.session_dir.name,
                                    'unwrap': 'add_86400_on_filename_clock_decrease'}
            image_times = dict(zip(timeline.images, timeline.relative_times_s))
            for frame, mocap_frame, visual_time in frame_pairs(sync, frame_time, frames, bound_bvh_shift):
                image = timeline.image_for_visual_time(visual_time)
                if image not in image_hashes:
                    image_hashes[image] = file_sha256(image)
                target = origin + visual_time
                actual = origin + image_times[image]
                observations.append(dict(camera=camera, visual_frame=frame, visual_time_s=visual_time,
                    mocap_time_s=visual_time-sync.offset_s+bound_bvh_shift,
                    bvh_frame_float0=mocap_frame, target_wall_time_s=target,
                    image_path=str(image), image_sha256=image_hashes[image], image_wall_time_s=actual, image_delta_s=actual-target,
                    camera_wall_origin_s=origin))
        sessions.append(dict(date=source.date, group_id=source.group_id, session_id=source.session_id,
            recording=source.session_dir.name, reviewed_sha256=file_sha256(source.align_path),
            reviewed_offset_s=sync.offset_s, bound_bvh_shift=bound_bvh_shift,
            camera_origins=origins, observations=observations))
    return {'schema_version': 1, 'time_contract': 'reviewed_per_camera_origin/v1', 'sessions': sessions}
