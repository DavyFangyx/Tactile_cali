"""Convert existing physical-window metadata to recording resources and actual boxes."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


CAMERAS = (1, 2, 3, 4)
DAY_MS = 86_400_000
CLOCK_FLOAT_TOLERANCE_MS = 0.0001
RECORDING_SCHEMA = "tactile_recording_assets/v1"
BBOX_SCHEMA = "tactile_bbox_annotations/v1"
OLD_SCHEMA = "tactile_physical_rgb_snapshot/v1"
BVH23_SCHEMA = "physical_bvh23/v1"
BBOX_COORDINATES = "xyxy in raw_distorted RGB, x divided by width and y divided by height"
CAPTURE_NAME = re.compile(r"([1-4])_(\d{2})(\d{2})(\d{2})\.(\d{3})\.jpg", re.ASCII)


def dataset_path(root: Path, value: Path | str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts or "\\" in str(value):
        raise ValueError(f"Invalid dataset-relative path: {value}")
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Dataset path escapes root: {value}")
    return path


def dataset_file(root: Path, value: Path | str) -> Path:
    path = dataset_path(root, value)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def recording_parts(root: Path, recording_rel: Path | str) -> tuple[str, str, str]:
    parts = dataset_path(root, recording_rel).relative_to(root).parts
    if len(parts) != 4 or parts[0] != "rgb":
        raise ValueError(f"Expected rgb/<date>/<group>/<recording>: {recording_rel}")
    return parts[1], parts[2], parts[3]


def load_json(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def parse_capture_name(filename: str, camera: int) -> int:
    """Return local time-of-day as an exact integer number of milliseconds."""
    match = CAPTURE_NAME.fullmatch(filename)
    if not match or int(match[1]) != camera:
        raise ValueError(f"Invalid capture filename for camera {camera}: {filename}")
    hour, minute, second, millisecond = map(int, match.groups()[1:])
    if hour >= 24 or minute >= 60 or second >= 60:
        raise ValueError(f"Invalid capture clock: {filename}")
    return ((hour * 60 + minute) * 60 + second) * 1000 + millisecond


@dataclass(frozen=True)
class CameraClock:
    camera: int
    origin_ms: int

    def visual_time_ms(self, filename: str) -> int:
        """Unwrap one local midnight using the actual camera origin."""
        return (parse_capture_name(filename, self.camera) - self.origin_ms) % DAY_MS


def _nearest_recording_day(origin_time_of_day_ms: int, recording_time_of_day_ms: int) -> int:
    """Place the first-camera image on the local day nearest the recording start."""
    offset = (origin_time_of_day_ms - recording_time_of_day_ms) % DAY_MS
    if offset == DAY_MS // 2:
        raise ValueError("Camera origin is 12 hours from the recording start")
    if offset > DAY_MS // 2:
        offset -= DAY_MS
    return recording_time_of_day_ms + offset


def _integer_elapsed_ms(value: float, frame: str) -> int:
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value < DAY_MS / 1000:
        raise ValueError(f"Invalid camera-relative seconds: {frame}: {value}")
    elapsed_ms = value * 1000
    nearest_ms = round(elapsed_ms)
    if nearest_ms >= DAY_MS or abs(elapsed_ms - nearest_ms) > CLOCK_FLOAT_TOLERANCE_MS:
        raise ValueError(f"Elapsed time does not resolve to milliseconds: {frame}: {value}")
    return nearest_ms


def check_bbox(box: object, key: str) -> None:
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(value) not in (float, int) or not 0 <= value <= 1 for value in box)
        or box[0] >= box[2]
        or box[1] >= box[3]
    ):
        raise ValueError(f"Invalid normalized bbox: {key}: {box}")


def _reviewed_path(root: Path, date: str, session: str, sync: dict) -> str:
    flat = f"config/time_alignment/{session}.csv"
    dated = f"config/time_alignment/{date}/{session}.csv"
    if (
        sync.get("reviewed_path") != flat
        or sync.get("time_contract") != "per_camera_actual_source_time/v1"
        or sync.get("mocap_time_shift_s") != 0.4
    ):
        raise ValueError(f"Unexpected sync contract: {date}/{session}")
    dated_bytes = dataset_file(root, dated).read_bytes()
    if dataset_file(root, flat).read_bytes() != dated_bytes:
        raise ValueError(f"Flat/dated sync copies differ: {date}/{session}")
    if hashlib.sha256(dated_bytes).hexdigest() != sync.get("reviewed_sha256"):
        raise ValueError(f"Sync bytes differ from old metadata receipt: {date}/{session}")
    return dated


def _resources(root: Path, old: dict, date: str, session: str) -> dict[str, str]:
    calibration = f"config/calibration/{date}.json"
    label_path = f"mocap/{date}/{session}/physical_joints_3d_world.json"
    if old["calibration_path"] != calibration or old["joints_3d_world_path"] != label_path:
        raise ValueError(f"Unexpected calibration or BVH23 path for {date}/{session}")
    bvh_path = Path(old["bvh_path"])
    bvh_parent = Path("bvh") / date / "mocap_ori_bvh" / session
    if bvh_path.parent != bvh_parent or not re.fullmatch(fr"{session}_Skeleton\d+\.bvh", bvh_path.name):
        raise ValueError(f"Unexpected native BVH path for {date}/{session}: {bvh_path}")
    paths = {
        "calibration_path": calibration,
        "bvh_path": bvh_path.as_posix(),
        "joints_3d_world_path": label_path,
    }
    for path in paths.values():
        dataset_file(root, path)
    return paths


def prepare_recording(
    root: Path | str, recording_rel: Path | str,
) -> tuple[dict, dict | None, dict[int, CameraClock]]:
    """Read the audited old recording and return new metadata, boxes and camera clocks."""
    from Data_Process.vision.mocap_camera_alignment.bvh_motion import JOINT_ORDER

    root = Path(root).resolve(strict=True)
    recording_rel = Path(recording_rel)
    date, group, recording = recording_parts(root, recording_rel)
    old = load_json(dataset_file(root, recording_rel / "meta.json"))
    if (
        old.get("schema") != OLD_SCHEMA
        or old.get("path_root") != "snapshot"
        or old.get("date") != date
        or old.get("rgb") != "repaired"
        or old.get("repair_method") != "method_1_offset"
    ):
        raise ValueError(f"Unexpected old metadata schema or identity: {recording_rel}")
    session = old["session"]
    if not re.fullmatch(r"S\d+", session, re.ASCII):
        raise ValueError(f"Invalid session ID: {session}")
    match = re.match(fr"rec{date}_(\d{{6}})_", recording, re.ASCII)
    if not match:
        raise ValueError(f"Missing recording local date/time: {recording}")
    recording_start = datetime.strptime(date + match[1], "%Y%m%d%H%M%S")
    local_midnight = recording_start.replace(hour=0, minute=0, second=0)
    recording_time_ms = (recording_start - local_midnight).seconds * 1000
    assets = _resources(root, old, date, session)
    reviewed = _reviewed_path(root, date, session, old["sync"])

    origins: dict[int, int] = {}
    seen: set[str] = set()
    boxes: dict[str, list[float]] = {}
    for frame in old["frames"]:
        camera = frame["camera"]
        if type(camera) is not int or camera not in CAMERAS:
            raise ValueError(f"Invalid camera in {recording_rel}: {camera}")
        source = frame["source_frame_key"]
        filename = Path(source).name
        wall_ms = parse_capture_name(filename, camera)
        key = f"{camera}/{filename}"
        if source != f"{date}/{group}/{recording}/{key}" or key in seen:
            raise ValueError(f"Wrong or duplicate frame source: {source}")
        seen.add(key)
        if frame["image_path"] != (recording_rel / key).as_posix():
            raise ValueError(f"RGB source reference disagrees: {source}")
        mask = recording_rel / "human_masks" / str(camera) / Path(filename).with_suffix(".png")
        if frame.get("human_mask_path") not in (None, mask.as_posix()):
            raise ValueError(f"Mask source reference disagrees: {source}")
        elapsed_ms = _integer_elapsed_ms(frame["visual_time_s"], source)
        inferred = (wall_ms - elapsed_ms) % DAY_MS
        if origins.setdefault(camera, inferred) != inferred:
            raise ValueError(f"Inconsistent camera origin in {source}: {inferred} != {origins[camera]} ms")
        box = frame.get("bbox_xyxy_normalized")
        if box is not None:
            check_bbox(box, source)
            boxes[key] = box
    if set(origins) != set(CAMERAS):
        raise ValueError(f"Cannot derive origins for all four cameras: {recording_rel}")

    clocks = {
        camera: CameraClock(camera, _nearest_recording_day(origins[camera], recording_time_ms))
        for camera in CAMERAS
    }
    meta = {
        "schema": RECORDING_SCHEMA,
        "date": date,
        "group": group,
        "session": session,
        "recording": recording,
        "path_root": "dataset",
        "rgb": "repaired",
        "repair_method": "method_1_offset",
        **assets,
        "sync": {
            "reviewed_path": reviewed,
            "mocap_time_shift_s": old["sync"]["mocap_time_shift_s"],
            "raw_bvh_frame_formula": "(visual_time_s - reviewed_offset_s + mocap_time_shift_s) / raw_bvh_frame_time_s",
        },
        "clock": {
            "clock_format": "HHMMSS.mmm",
            "date_reference": "recording date at local midnight (no UTC offset declared)",
            "unwrap": "local time-of-day minus that camera's first raw image, modulo one day",
            "cameras": {
                str(camera): {
                    "origin_ms": clock.origin_ms,
                    "origin_local": (local_midnight + timedelta(milliseconds=clock.origin_ms)).isoformat(
                        timespec="milliseconds"
                    ),
                    "day_offset": clock.origin_ms // DAY_MS,
                }
                for camera, clock in clocks.items()
            },
        },
        "label_semantics": {
            "coverage": "Existing annotations only. Enumerate RGB camera directories for all images.",
            "mask_rule": "human_masks/<camera>/<RGB stem>.png relative to the recording",
            "bbox_coordinates": BBOX_COORDINATES,
            "bvh23": {
                "schema": BVH23_SCHEMA,
                "joint_order": JOINT_ORDER,
                "coordinate_frame": "checkerboard_world",
                "length_unit": "project checkerboard-world unit (checkerboard square = 6.0 units)",
                "native_bvh_to_world": "R @ X_BVH_native + t",
                "trc_input_scale": "Calibration bridge input_scale applies to TRC mm before R/t.",
                "world_xyz": "Stored joints already have the native BVH to checkerboard-world transform.",
            },
        },
    }
    bbox = None
    if boxes:
        meta["bbox_path"] = (recording_rel / "bbox.json").as_posix()
        bbox = {
            "schema": BBOX_SCHEMA,
            "coordinate_convention": BBOX_COORDINATES,
            "bbox_xyxy_normalized": boxes,
        }
    return meta, bbox, clocks
