"""CSV row builders for RGB human segmentation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .constants import INDEX_FIELDS
from .records import FrameRecord


def index_key(row: dict[str, Any]) -> tuple[str, str, int, int]:
    return str(row["date"]), str(row["session"]), int(row["camera"]), int(row["visual_frame"])


def record_key(record: FrameRecord) -> tuple[str, str, int, int]:
    return record.date, record.session, record.camera_id, record.visual_frame


def read_index(path: Path) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(INDEX_FIELDS) - {"bbox_source"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Incomplete mask index schema in {path}")
        for row in reader:
            if None in row or any(row[field] is None for field in required):
                raise ValueError(f"Malformed mask index row in {path}")
            key = index_key(row)
            if key in rows:
                raise ValueError(f"Duplicate frame key {key} in {path}")
            rows[key] = row
    return rows


def index_row(
    record: FrameRecord,
    status: str,
    conf: float | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    if bbox is None:
        bbox = (0.0, 0.0, 0.0, 0.0)
    area = 0 if mask is None else int(np.count_nonzero(mask))
    return {
        "session": record.session,
        "date": record.date,
        "camera": record.camera_id,
        "visual_frame": record.visual_frame,
        "visual_time_s": f"{record.visual_time_s:.8f}",
        "image_path": str(record.image_path),
        "mask_path": str(record.mask_path),
        "conf": "" if conf is None else repr(float(conf)),
        "bbox_x1": repr(float(bbox[0])),
        "bbox_y1": repr(float(bbox[1])),
        "bbox_x2": repr(float(bbox[2])),
        "bbox_y2": repr(float(bbox[3])),
        "mask_area": area,
        "status": status,
        "bbox_source": "sam31_video" if conf is not None else "no_detection",
    }


def failure_row(record: FrameRecord, reason: str) -> dict[str, Any]:
    return {
        "session": record.session,
        "date": record.date,
        "camera": record.camera_id,
        "visual_frame": record.visual_frame,
        "visual_time_s": f"{record.visual_time_s:.8f}",
        "image_path": str(record.image_path),
        "reason": reason,
    }
