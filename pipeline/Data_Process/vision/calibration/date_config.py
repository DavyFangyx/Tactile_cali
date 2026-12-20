"""Small shared contracts for isolated candidates and published date JSONs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from Data_Process.common.storage import validate_output_path

import numpy as np


WORLD_EQUATION = "X_camera = R @ X_checkerboard_world + t"
BRIDGE_EQUATION = "X_checkerboard_world = R @ (input_scale * X_mocap_raw) + t"
CORNER_ORDERS = ("identity", "r180", "flip_rows", "flip_cols")


def validate_date(date: str) -> str:
    if len(date) != 8 or not date.isdigit():
        raise ValueError("A single capture date YYYYMMDD is required")
    datetime.strptime(date, "%Y%m%d")
    return date


def date_json_path(project_root: Path, date: str) -> Path:
    return Path(project_root) / "4_Dataset" / validate_date(date) / f"{date}.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_rotation(value, label: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)):
        raise ValueError(f"{label} must be a finite proper rotation")
    return matrix


def _vector(value, label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} must be a finite length-3 vector")
    return vector


def validate_date_payload(payload: dict, date: str) -> dict:
    validate_date(date)
    if payload.get("date", date) != date:
        raise ValueError("Calibration date mismatch")
    if (payload.get("checkerboard_inner_corners") != [8, 5]
            or payload.get("checkerboard_square_size") != 6.0
            or payload.get("pixel_coordinates") != "raw_distorted"
            or payload.get("world_to_camera") != WORLD_EQUATION):
        raise ValueError("Unsupported checkerboard, units or coordinate convention")
    size = payload.get("image_size_px", [])
    if len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
        raise ValueError("image_size_px must contain positive integer width and height")
    cameras = payload.get("cameras", {})
    if set(cameras) != {f"cam{i}" for i in range(1, 5)}:
        raise ValueError("Exactly cam1..cam4 calibration is required")
    for name, camera in cameras.items():
        matrix = np.asarray(camera["K"], dtype=float)
        distortion = np.asarray(camera["D"], dtype=float)
        if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or not np.allclose(matrix[2], [0, 0, 1])):
            raise ValueError(f"Invalid {name}.K")
        if distortion.ndim != 1 or len(distortion) not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(distortion)):
            raise ValueError(f"Invalid {name}.D")
        validate_rotation(camera["R"], f"{name}.R")
        _vector(camera["t"], f"{name}.t")
    bridge = payload["mocap_raw_to_checkerboard_world"]
    if bridge.get("input_scale") != 0.1 or bridge.get("equation") != BRIDGE_EQUATION:
        raise ValueError("Expected TRC mm scale 0.1 and the published bridge equation")
    validate_rotation(bridge["R"], "bridge.R")
    _vector(bridge["t"], "bridge.t")
    return payload


def read_date_calibration(project_root: Path, date: str, calibration_json: Path | None = None) -> tuple[Path, dict]:
    """Normal runtime reads only 4_Dataset; an explicit path enables candidate QC."""
    path = Path(calibration_json) if calibration_json else date_json_path(project_root, date)
    # Candidate JSONs carry a date; legacy accepted JSONs use their date directory.
    if path.name != f"{date}.json":
        raise ValueError(f"Expected date-named calibration JSON: {date}.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return path, validate_date_payload(payload, date)


def load_candidate_config(path: Path, project_root: Path, date: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("date") != validate_date(date):
        raise ValueError("Candidate config date mismatch")
    mapping = config.get("marker_target_ids_by_source", [])
    if len(mapping) != 12 or any(type(x) is not int for x in mapping) or set(mapping) != set(range(12)):
        raise ValueError("Explicit Body_0 marker_target_ids_by_source must be a permutation of 0..11")
    orders = config.get("camera_corner_orders", {})
    if set(orders) != {f"cam{i}" for i in range(1, 5)} or any(x not in CORNER_ORDERS for x in orders.values()):
        raise ValueError(f"Explicit cam1..cam4 camera_corner_orders required: {CORNER_ORDERS}")
    size = config.get("image_size_px", [])
    if len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
        raise ValueError("Explicit positive image_size_px required")
    trc = Path(config["calibration_trc"])
    if not trc.is_absolute():
        trc = Path(project_root) / trc
    trc = trc.resolve()
    raw_date = (Path(project_root) / "1_Data" / date).resolve()
    if not trc.is_relative_to(raw_date) or not trc.is_file():
        raise ValueError(f"calibration_trc must be an existing file under {raw_date}")
    config["calibration_trc"] = str(trc)
    return config


def candidate_directory(project_root: Path, candidate_root: Path, date: str, *, create: bool = True) -> Path:
    """Candidates stay under processed, outside accepted caches and raw/dataset roots."""
    root = Path(project_root).resolve()
    path = Path(candidate_root).resolve() / validate_date(date)
    processed = root / "3_Result" / "processed"
    production = processed / "mocap_camera_alignment" / "camera_world_extrinsics"
    validate_output_path(path, root)
    if path.is_relative_to(production) or production.is_relative_to(path):
        raise ValueError("Candidate root must remain outside production camera_world_extrinsics")
    if create:
        path.mkdir(parents=True, exist_ok=False)
    return path
