"""Freeze formal RGB and annotation identities without decoding media."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import time

from Data_Process.dataset_maintenance.metadata import (
    BBOX_COORDINATES, BBOX_SCHEMA, CAMERAS, DAY_MS, RECORDING_SCHEMA,
    CameraClock, check_bbox,
)
from Data_Process.dataset_maintenance.transaction import FileIdentity, MAINTENANCE_MARKER

PLAN_SCHEMA = "tactile_face_blur_plan/v1"
PLAN_DB = "PLAN.sqlite3"
PLAN_SUMMARY = "SUMMARY.json"
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
DATE_PATTERN = re.compile(r"[0-9]{8}")
GROUP_PATTERN = re.compile(r"S[0-9]+")
SESSION_PATTERN = re.compile(r"S[0-9]+")
RECORDING_PATTERN = re.compile(r"rec([0-9]{8})_[0-9]{6}_.+")

SCHEMA = """
CREATE TABLE settings (id INTEGER PRIMARY KEY CHECK(id = 1), payload TEXT NOT NULL);
CREATE TABLE recordings (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    session TEXT,
    meta_sha256 TEXT,
    bbox_sha256 TEXT
);
CREATE TABLE frames (
    id INTEGER PRIMARY KEY,
    recording_id INTEGER NOT NULL REFERENCES recordings(id),
    key TEXT NOT NULL UNIQUE,
    camera INTEGER NOT NULL,
    visual_time_ms INTEGER,
    mask_key TEXT NOT NULL,
    bbox_json TEXT,
    rgb_dev INTEGER, rgb_ino INTEGER, rgb_size INTEGER, rgb_mtime_ns INTEGER,
    rgb_allocated INTEGER, rgb_nlink INTEGER,
    mask_dev INTEGER, mask_ino INTEGER, mask_size INTEGER, mask_mtime_ns INTEGER,
    eligible INTEGER NOT NULL CHECK(eligible IN (0,1))
);
CREATE INDEX frames_recording ON frames(recording_id);
CREATE TABLE issues (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL,
    reason TEXT NOT NULL,
    detail TEXT
);
"""


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, DIR_FLAGS)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path: Path, value: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)


def canonical_directory(path: Path) -> Path:
    path = path.absolute()
    if path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError(f"Expected canonical directory: {path}")
    return path


def check_separate(dataset_root: Path, run_root: Path) -> None:
    if dataset_root.is_relative_to(run_root) or run_root.is_relative_to(dataset_root):
        raise ValueError("Dataset and run roots must be disjoint")


@contextmanager
def dataset_lock(root: Path, *, exclusive: bool, same_device_as: Path | None = None):
    descriptor = os.open(root, DIR_FLAGS)
    try:
        if same_device_as is not None and os.fstat(descriptor).st_dev != same_device_as.stat().st_dev:
            raise ValueError("Dataset and run root must be on the same filesystem")
        try:
            operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(descriptor, operation | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Dataset maintenance lock is held: {root}") from error
        yield descriptor
    finally:
        os.close(descriptor)


def read_regular_at(directory_fd: int, filename: str, expected: FileIdentity | None = None,
                    *, max_bytes: int = 64 << 20) -> tuple[bytes, os.stat_result]:
    file_fd = os.open(filename, FILE_FLAGS, dir_fd=directory_fd)
    with os.fdopen(file_fd, "rb") as handle:
        info = os.fstat(file_fd)
        identity = FileIdentity.from_stat(info)
        if not stat.S_ISREG(info.st_mode) or (expected is not None and identity != expected):
            raise ValueError(f"Unexpected file identity: {filename}")
        if info.st_size <= 0 or info.st_size > max_bytes:
            raise ValueError(f"File size is outside the read limit: {filename}: {info.st_size}")
        data = handle.read(info.st_size + 1)
        if len(data) != info.st_size or FileIdentity.from_stat(os.fstat(file_fd)) != identity:
            raise ValueError(f"File changed during read: {filename}")
        return data, info


def strict_json(data: bytes) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Repeated JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(data, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def recording_meta(data: dict, recording_key: str) -> tuple[str, dict[int, CameraClock]]:
    _, date, group, recording = recording_key.split("/")
    session = data["session"]
    if (
        data["schema"] != RECORDING_SCHEMA
        or data["path_root"] != "dataset"
        or "frames" in data
        or (data["date"], data["group"], data["recording"]) != (date, group, recording)
        or not isinstance(session, str)
        or not SESSION_PATTERN.fullmatch(session)
        or data["rgb"] != "repaired"
        or data["repair_method"] != "method_1_offset"
        or data["bbox_path"] != f"{recording_key}/bbox.json"
    ):
        raise ValueError("Invalid recording metadata identity or image/box contract")
    origins = data["clock"]["cameras"]
    clocks = {}
    for camera in CAMERAS:
        clock = origins[str(camera)]
        origin = clock["origin_ms"]
        if type(origin) is not int or type(clock["day_offset"]) is not int or clock["day_offset"] != origin // DAY_MS:
            raise ValueError(f"Invalid camera clock origin: {camera}")
        clocks[camera] = CameraClock(camera, origin)
    return session, clocks


def recording_keys(root: Path):
    for date_dir in sorted((root / "rgb").iterdir()):
        if not DATE_PATTERN.fullmatch(date_dir.name):
            continue
        if not date_dir.is_dir() or date_dir.is_symlink():
            raise ValueError(f"Invalid formal RGB date directory: {date_dir}")
        for group_dir in sorted(date_dir.iterdir()):
            if not GROUP_PATTERN.fullmatch(group_dir.name):
                continue
            if not group_dir.is_dir() or group_dir.is_symlink():
                raise ValueError(f"Invalid formal RGB group directory: {group_dir}")
            for rec_dir in sorted(group_dir.iterdir()):
                match = RECORDING_PATTERN.fullmatch(rec_dir.name)
                if not match:
                    continue
                if match[1] != date_dir.name or not rec_dir.is_dir() or rec_dir.is_symlink():
                    raise ValueError(f"Invalid formal recording directory: {rec_dir}")
                yield rec_dir.relative_to(root).as_posix()


def media_inventory(directory: Path, suffix: str) -> dict[str, os.stat_result]:
    with os.scandir(directory) as entries:
        return {
            entry.name: entry.stat(follow_symlinks=False)
            for entry in entries
            if entry.name.lower().endswith(suffix)
        }


def frame_identity(info: os.stat_result | None) -> tuple:
    if info is None or not stat.S_ISREG(info.st_mode):
        return (None,) * 4
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _scan_recording(connection: sqlite3.Connection, root: Path, recording_key: str,
                    stats: Counter, by_date_camera: dict[str, Counter], device: int) -> None:
    rec_path = root / recording_key

    def issue(key: str, reason: str, error: object = None) -> None:
        text = str(error)[:1000] if error is not None else None
        connection.execute("INSERT INTO issues(key, reason, detail) VALUES (?, ?, ?)", (key, reason, text))
        stats[f"issue_{reason}"] += 1

    metadata_digests = {}
    metadata = {}
    descriptor = os.open(rec_path, DIR_FLAGS)
    try:
        for filename in ("meta.json", "bbox.json"):
            try:
                data, _ = read_regular_at(descriptor, filename)
                metadata_digests[filename] = hashlib.sha256(data).hexdigest()
                metadata[filename] = strict_json(data)
            except (OSError, ValueError) as error:
                issue(f"{recording_key}/{filename}", "invalid_metadata_file", error)
    finally:
        os.close(descriptor)

    session, clocks = None, {}
    if "meta.json" in metadata:
        try:
            session, clocks = recording_meta(metadata["meta.json"], recording_key)
        except (TypeError, ValueError, KeyError) as error:
            issue(f"{recording_key}/meta.json", "invalid_recording_meta", error)
    boxes = {}
    if "bbox.json" in metadata:
        box_data = metadata["bbox.json"]
        if (box_data.get("schema") != BBOX_SCHEMA
                or box_data.get("coordinate_convention") != BBOX_COORDINATES
                or not isinstance(box_data.get("bbox_xyxy_normalized"), dict)):
            issue(f"{recording_key}/bbox.json", "invalid_bbox_schema")
        else:
            boxes = box_data["bbox_xyxy_normalized"]

    rec_id = connection.execute(
        "INSERT INTO recordings(key, session, meta_sha256, bbox_sha256) VALUES (?, ?, ?, ?)",
        (recording_key, session, metadata_digests.get("meta.json"), metadata_digests.get("bbox.json")),
    ).lastrowid
    stats["recordings"] += 1
    matched_boxes = set()
    for camera in CAMERAS:
        camera_key = f"{recording_key}/{camera}"
        mask_camera_key = f"{recording_key}/human_masks/{camera}"
        rgb_path, mask_path = root / camera_key, root / mask_camera_key
        rgb_files, mask_files = {}, {}
        try:
            if rgb_path.is_symlink():
                raise ValueError("Invalid symbolic link for camera directory")
            rgb_files = media_inventory(rgb_path, (".jpg", ".jpeg"))
        except (OSError, ValueError) as error:
            issue(camera_key, "unreadable_rgb_camera", error)
        try:
            if mask_path.is_symlink() or mask_path.parent.is_symlink():
                raise ValueError("Invalid symbolic link in mask directory")
            mask_files = media_inventory(mask_path, ".png")
        except (OSError, ValueError) as error:
            issue(mask_camera_key, "unreadable_mask_camera", error)

        rows = []
        matched_masks = set()
        camera_stats = by_date_camera.setdefault(f"{rec_path.parts[-3]}/{camera}", Counter())
        for filename, rgb_info in rgb_files.items():
            key = f"{camera_key}/{filename}"
            annotation_key = f"{camera}/{filename}"
            mask_name = filename.rsplit(".", 1)[0] + ".png"
            mask_info = mask_files.get(mask_name)
            mask_key = f"{mask_camera_key}/{mask_name}"
            eligible = bool(clocks)
            if rgb_info.st_dev != device or not stat.S_ISREG(rgb_info.st_mode) or not rgb_info.st_size:
                issue(key, "invalid_rgb_file")
                eligible = False
            try:
                elapsed = clocks[camera].visual_time_ms(filename) if clocks else None
            except ValueError as error:
                issue(key, "invalid_capture_name", error)
                elapsed = None
                eligible = False
            box = boxes.get(annotation_key)
            if annotation_key in boxes:
                matched_boxes.add(annotation_key)
                try:
                    check_bbox(box, key)
                    stats["bbox"] += 1
                except ValueError as error:
                    issue(key, "invalid_bbox", error)
                    eligible = False
                    box = None
            else:
                issue(key, "missing_bbox")
                eligible = False
            if mask_info is None:
                issue(key, "missing_mask")
                eligible = False
            else:
                matched_masks.add(mask_name)
                if mask_info.st_dev != device or not stat.S_ISREG(mask_info.st_mode) or not mask_info.st_size:
                    issue(mask_key, "invalid_mask_file")
                    eligible = False
                else:
                    stats["human_masks"] += 1

            allocated = rgb_info.st_blocks * 512
            stats["rgb"] += 1
            stats["rgb_logical_bytes"] += rgb_info.st_size
            stats["rgb_allocated_bytes"] += allocated
            if rgb_info.st_nlink > 1:
                stats["rgb_nlink_gt1"] += 1
                stats["rgb_nlink_gt1_allocated_bytes"] += allocated
            else:
                stats["rgb_reclaimable_allocated_bytes"] += allocated
            counter = "eligible" if eligible else "ineligible"
            stats[counter] += 1
            camera_stats["rgb"] += 1
            camera_stats[counter] += 1
            camera_stats["rgb_allocated_bytes"] += allocated
            camera_stats["rgb_nlink_gt1"] += int(rgb_info.st_nlink > 1)
            rows.append((
                rec_id, key, camera, elapsed, mask_key, json.dumps(box) if box is not None else None,
                *frame_identity(rgb_info), allocated, rgb_info.st_nlink, *frame_identity(mask_info), int(eligible),
            ))
        for name in sorted(mask_files.keys() - matched_masks):
            issue(f"{mask_camera_key}/{name}", "orphan_mask")
        rows.sort(key=lambda row: (row[3] is None, row[3], row[1]))
        connection.executemany(
            "INSERT INTO frames(recording_id, key, camera, visual_time_ms, mask_key, bbox_json, "
            "rgb_dev, rgb_ino, rgb_size, rgb_mtime_ns, rgb_allocated, rgb_nlink, "
            "mask_dev, mask_ino, mask_size, mask_mtime_ns, eligible) VALUES (" + ", ".join(["?"] * 17) + ")",
            rows,
        )
    for key in sorted(boxes.keys() - matched_boxes):
        issue(f"{recording_key}/{key}", "orphan_bbox")


def freeze_plan(dataset_root: Path, plan_dir: Path, *, expected_frames: int | None = None,
                expected_recordings: int | None = None) -> dict:
    started = time.monotonic()
    dataset_root = canonical_directory(dataset_root)
    plan_dir = plan_dir.absolute()
    check_separate(dataset_root, plan_dir)
    plan_dir.parent.mkdir(parents=True, exist_ok=True)
    canonical_directory(plan_dir.parent)
    plan_dir.mkdir(exist_ok=True)
    canonical_directory(plan_dir)
    lock_fd = os.open(plan_dir, DIR_FLAGS)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(os.path.lexists(plan_dir / name) for name in (PLAN_DB, PLAN_SUMMARY)):
            raise ValueError(f"Plan already exists or requires inspection: {plan_dir}")
        fd, temporary = tempfile.mkstemp(prefix=".plan-", suffix=".sqlite3", dir=plan_dir)
        os.close(fd)
        temp_path = Path(temporary)
        try:
            with dataset_lock(dataset_root, exclusive=False) as root_fd:
                marker = dataset_root / MAINTENANCE_MARKER
                if os.path.lexists(marker):
                    raise RuntimeError(f"Dataset maintenance is active: {marker}")
                if (dataset_root / "rgb").is_symlink():
                    raise ValueError("Invalid symbolic link for formal RGB root")
                info = os.fstat(root_fd)
                stats = Counter(dict.fromkeys((
                    "recordings", "rgb", "bbox", "human_masks", "eligible", "ineligible",
                    "rgb_logical_bytes", "rgb_allocated_bytes", "rgb_nlink_gt1",
                    "rgb_nlink_gt1_allocated_bytes", "rgb_reclaimable_allocated_bytes",
                ), 0))
                by_date_camera = {}
                with closing(sqlite3.connect(temp_path)) as connection:
                    connection.execute("PRAGMA synchronous=FULL")
                    connection.execute("PRAGMA foreign_keys=ON")
                    connection.executescript(SCHEMA)
                    with connection:
                        for recording in recording_keys(dataset_root):
                            _scan_recording(connection, dataset_root, recording, stats, by_date_camera, info.st_dev)
                        for name, expected in (("recordings", expected_recordings), ("rgb", expected_frames)):
                            if expected is not None and stats[name] != expected:
                                connection.execute(
                                    "INSERT INTO issues(key, reason, detail) VALUES ('rgb', 'baseline_mismatch', ?)",
                                    (f"{name}: expected {expected}, found {stats[name]}",),
                                )
                                stats["issue_baseline_mismatch"] += 1
                        issue_count = sum(count for key, count in stats.items() if key.startswith("issue_"))
                        payload = {
                            "schema": PLAN_SCHEMA,
                            "dataset_root": str(dataset_root),
                            "dataset_device": info.st_dev,
                            "dataset_inode": info.st_ino,
                            "dataset_free_bytes_after_enumeration": os.statvfs(dataset_root).f_bavail * os.statvfs(dataset_root).f_frsize,
                            "counts": dict(stats), "by_date_camera": by_date_camera,
                            "issue_count": issue_count,
                            "status": "pass" if not issue_count and not stats["ineligible"] and stats["rgb"] else "fail",
                            "expected_frames": expected_frames,
                            "expected_recordings": expected_recordings,
                            "elapsed_seconds": round(time.monotonic() - started, 3),
                        }
                        connection.execute("INSERT INTO settings VALUES (1, ?)", (json.dumps(payload),))
                with temp_path.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.link(temp_path, plan_dir / PLAN_DB)
                temp_path.unlink()
                sync_directory(plan_dir)
                receipt = dict(payload, plan_sha256=sha256_file(plan_dir / PLAN_DB))
                write_json(plan_dir / PLAN_SUMMARY, receipt)
                return receipt
        finally:
            temp_path.unlink(missing_ok=True)
    finally:
        os.close(lock_fd)


def open_plan(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"{path.resolve(strict=True).as_uri()}?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--expected-recordings", type=int)
    args = parser.parse_args()
    result = freeze_plan(args.dataset, args.plan_dir, expected_frames=args.expected_frames,
                         expected_recordings=args.expected_recordings)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
