"""Plan the one-time physical-source migration of existing method1 RGB files."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Mapping

from .metadata import CAMERAS, DAY_MS, CameraClock, parse_capture_name


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
LEGACY_NAME = re.compile(r"frame([0-9]+)_(.+)")
TIME_QUANTUM_S = Decimal("0.000000000001")
# The historical serializer writes round(float(visual_time_s), 8).
MANIFEST_TOLERANCE_S = Decimal("0.000000005") + TIME_QUANTUM_S
STAT_FIELDS = ("size", "mtime_ns", "dev", "ino")


def read_boundary_sources(path: Path) -> frozenset[str]:
    """Read the previously audited physical sources outside common support."""
    sources = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["source_valid"] not in {"True", "False"}:
                raise ValueError(f"Invalid source support flag in {path}: {row}")
            if row["source_valid"] == "False":
                source_key = row["source_key"]
                parts = PurePosixPath(source_key).parts
                if len(parts) != 5 or parts[-2] not in {"1", "2", "3", "4"} or ".." in parts:
                    raise ValueError(f"Invalid boundary source identity in {path}: {source_key}")
                parse_capture_name(parts[-1], int(parts[-2]))
                sources.add(source_key)
    return frozenset(sources)


def _legacy_targets(
    manifest_path: Path, dataset_root: Path, recording: PurePosixPath
) -> tuple[str, dict[int, Decimal], dict[str, object]]:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes, parse_float=Decimal)
    _, date, group, recording_name = recording.parts
    session = manifest["session"]
    source = manifest["time_alignment"]
    method = manifest["method"]
    if isinstance(method, dict):
        method_id = method.get("id")
    elif method == "deepfillv2":
        parameters = manifest["parameters"]
        method_id = parameters.get("output_variant")
        # The earliest method1 manifests predate an explicit variant tag.
        method1_parameters = {
            "radius_px": 5,
            "bright_expand_px": 5,
            "experimental_offset_bright_search_radius_px": 25,
            "experimental_offset_bright_expand_px": 5,
            "experimental_head_projection_radius_px": None,
        }
        if (
            "output_variant" not in parameters
            and method1_parameters.items() <= parameters.items()
            and Path(manifest["outputs"]["root"]).parts[-3:] == ("method_1_offset", "deepfillv2", session)
        ):
            method_id = "method_1_offset"
    else:
        method_id = None
    if (not re.fullmatch(r"S[0-9]+", session)
            or manifest["date"] != date
            or manifest["pipeline"] != "deepfillv2_marker_removal"
            or manifest["command"] != "remove"
            or method_id != "method_1_offset"
            or source["source"] != "AlignReviews_csv"
            or Path(source["csv_path"]).name != f"{session}.csv"):
        raise ValueError(f"Historical method1 manifest identity mismatch: {recording}, {manifest_path}")

    sync_rel = f"config/time_alignment/{date}/{session}.csv"
    sync_bytes = (dataset_root / sync_rel).read_bytes()
    rows = csv.DictReader(io.StringIO(sync_bytes.decode("utf-8-sig"), newline=""))
    anchors = {}
    for row in rows:
        mark = row["标记"]
        if mark not in {"start", "end"}:
            continue
        if mark in anchors or row["会话编号"] != session:
            raise ValueError(f"Invalid reviewed synchronization anchor in {sync_rel}: {mark}")
        for camera in CAMERAS:
            camera_path = row[f"cam{camera}_路径"].replace("\\", "/").rstrip("/")
            if camera_path.split("/")[-4:] != [date, group, recording_name, str(camera)]:
                raise ValueError(f"Reviewed source identity mismatch in {sync_rel}: {camera_path}")
        frame, time_s = Decimal(row["视觉帧"]), Decimal(row["视觉时间(s)"])
        if not frame.is_finite() or frame != frame.to_integral_value() or not time_s.is_finite():
            raise ValueError(f"Invalid reviewed synchronization time in {sync_rel}: {mark}")
        anchors[mark] = (int(frame), time_s)
    if anchors.keys() != {"start", "end"}:
        raise ValueError(f"Missing start or end synchronization anchor in {sync_rel}")

    start_frame, start_time = anchors["start"]
    end_frame, end_time = anchors["end"]
    pairs = manifest["frame_pairs"]
    frame_count = end_frame - start_frame + 1
    if frame_count <= 0 or end_time < start_time or len(pairs) != frame_count or manifest["frame_count"] != frame_count:
        raise ValueError(f"Historical frame range mismatch: {manifest_path}, {sync_rel}")

    targets = {}
    discrepancies = []
    with localcontext() as context:
        context.prec = 40
        for frame, pair in enumerate(pairs, start=start_frame):
            if type(pair["visual_frame"]) is not int or pair["visual_frame"] != frame:
                raise ValueError(f"Unexpected frame in {manifest_path}: {pair['visual_frame']!r}, expected {frame}")
            # Recreate SyncMarks.visual_time_from_frame from the reviewed decimal anchor text.
            target = start_time
            if end_frame != start_frame:
                target += (end_time - start_time) * (frame - start_frame) / (end_frame - start_frame)
            recorded_time = Decimal(pair["visual_time_s"])
            if not recorded_time.is_finite() or abs(target - recorded_time) > MANIFEST_TOLERANCE_S:
                raise ValueError(
                    f"Reviewed target disagrees with actual method1 manifest for {session} frame {frame}: "
                    f"{target} versus {recorded_time}"
                )
            discrepancies.append(abs(target - recorded_time))
            targets[frame] = target.quantize(TIME_QUANTUM_S, rounding=ROUND_HALF_EVEN)

    return session, targets, {
        "legacy_manifest_path": str(manifest_path),
        "legacy_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "reviewed_sync_path": sync_rel,
        "reviewed_sync_sha256": hashlib.sha256(sync_bytes).hexdigest(),
        "legacy_first_frame": start_frame,
        "legacy_last_frame": end_frame,
        "max_manifest_time_difference_s": str(max(discrepancies)),
        "time_quantum_s": format(TIME_QUANTUM_S, "f"),
        "rounding": "ROUND_HALF_EVEN",
        "selection_order": ["absolute_error_s", "legacy_frame", "old_path"],
    }


def _camera_images(dataset_root: Path, recording: PurePosixPath):
    """Enumerate fixture or sample RGB files when no frozen inventory is supplied."""
    prefix = dataset_root
    for part in recording.parts:
        prefix /= part
        if not stat.S_ISDIR(prefix.lstat().st_mode):
            raise ValueError(f"Expected recording directory: {prefix}")
    for camera in CAMERAS:
        directory = prefix / str(camera)
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError(f"Expected camera directory: {directory}")
        with os.scandir(directory) as entries:
            for entry in entries:
                if Path(entry.name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                info = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"Expected regular RGB file: {entry.path}")
                yield (recording / str(camera) / entry.name).as_posix(), {
                    "size": info.st_size, "mtime_ns": info.st_mtime_ns,
                    "dev": info.st_dev, "ino": info.st_ino,
                }


def plan_recording(
    dataset_root: Path,
    recording_rel: Path | str,
    clocks: Mapping[int, CameraClock],
    manifest_path: Path,
    *,
    inventory: Mapping[str, Mapping[str, int]] | None = None,
    boundary_sources: frozenset[str] = frozenset(),
) -> dict:
    """Freeze all old paths and a reversible action for each RGB observation.

    Inventory paths are Dataset-relative and cover the recording, including
    assets outside camera directories. The frozen inventory must represent the
    current tree. This function reads no image bytes.
    """
    recording = PurePosixPath(recording_rel)
    if len(recording.parts) != 4 or recording.parts[0] != "rgb" or ".." in recording.parts:
        raise ValueError(f"Invalid Dataset recording path: {recording_rel}")
    if set(clocks) != set(CAMERAS):
        raise ValueError(f"Expected four verified original camera clock origins: {recording}")
    session, targets, evidence = _legacy_targets(manifest_path, dataset_root, recording)
    entries = _camera_images(dataset_root, recording) if inventory is None else inventory.items()

    observations = []
    by_source = defaultdict(list)
    frames_by_camera = {camera: {} for camera in CAMERAS}
    counts = dict.fromkeys(("legacy", "new", "selected", "removed", "boundary", "renamed"), 0)
    for old_path, info in sorted(entries):
        path = PurePosixPath(old_path)
        if (path.parts[:4] != recording.parts or len(path.parts) != 6
                or path.parts[4] not in {"1", "2", "3", "4"}
                or path.suffix.lower() not in IMAGE_SUFFIXES):
            continue
        camera = int(path.parts[4])
        legacy = LEGACY_NAME.fullmatch(path.name)
        legacy_frame = int(legacy[1]) if legacy else None
        basename = legacy[2] if legacy else path.name
        try:
            actual_ms = clocks[camera].visual_time_ms(basename)
        except ValueError as exc:
            raise ValueError(f"RGB filename cannot be mapped without loss: {old_path}") from exc
        if type(actual_ms) is not int or not 0 <= actual_ms < DAY_MS:
            raise ValueError(f"Invalid capture time relative to camera origin: {old_path}")
        actual = (Decimal(actual_ms) / 1000).quantize(TIME_QUANTUM_S)
        target = None
        error = None
        if legacy_frame is None:
            counts["new"] += 1
        else:
            if legacy_frame not in targets:
                raise ValueError(f"No historical target time for {old_path}")
            existing = frames_by_camera[camera].setdefault(legacy_frame, basename)
            if existing != basename:
                raise ValueError(f"Multiple physical sources for old logical frame {legacy_frame}: {old_path}")
            target = targets[legacy_frame]
            error = abs(target - actual)
            counts["legacy"] += 1
        new_path = path.with_name(basename).as_posix()
        source_key = new_path.removeprefix("rgb/")
        identity = {field: info[field] for field in STAT_FIELDS}
        if identity["size"] <= 0:
            raise ValueError(f"Empty RGB observation: {old_path}")
        row = {
            "old_path": old_path,
            "new_path": new_path,
            "source_key": source_key,
            "camera": camera,
            "legacy_frame": legacy_frame,
            "actual_time_s": format(actual, "f"),
            "target_time_s": format(target, "f") if target is not None else None,
            "error_s": format(error, "f") if error is not None else None,
            "boundary": source_key in boundary_sources,
            **identity,
        }
        by_source[source_key].append((error, legacy_frame, old_path, row))
        observations.append(row)

    for camera, frames in frames_by_camera.items():
        missing = targets.keys() - frames.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} historical observations in {recording}/{camera}, first frame {min(missing)}")

    for source_key, candidates in by_source.items():
        if len(candidates) > 1 and any(frame is None for _, frame, _, _ in candidates):
            raise ValueError(f"New and old RGB results map to the same physical destination: {source_key}")
        # Each tuple ends with its unique old path before the row payload.
        chosen = min(candidates)[3] if len(candidates) > 1 else candidates[0][3]
        chosen["action"] = "keep" if chosen["new_path"] == chosen["old_path"] else "rename"
        for _, _, path, row in candidates:
            if path != chosen["old_path"]:
                row["action"] = "archive"

    actions = Counter(row["action"] for row in observations)
    counts.update(
        selected=actions["keep"] + actions["rename"],
        renamed=actions["rename"],
        removed=actions["archive"],
        boundary=len(by_source.keys() & boundary_sources),
    )
    if counts["selected"] != len(by_source) or actions["keep"] != counts["new"]:
        raise RuntimeError(f"Source conservation failed in {recording}")
    return {
        "recording": recording.as_posix(), "session": session,
        "evidence": evidence, "counts": counts, "observations": observations,
    }
