"""Load true skeleton marker trajectories from session TRC files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TRC_MM_TO_WORLD = 0.1


@dataclass(frozen=True)
class MarkerTrcMotion:
    source_path: Path
    skeleton_id: str
    marker_names: tuple[str, ...]
    marker_ids: tuple[int, ...]
    positions: np.ndarray
    valid: np.ndarray
    frame_time: float

    @property
    def joint_names(self) -> list[str]:
        return list(self.marker_names)

    def frame_positions_interpolated(self, frame_position: float) -> dict[str, np.ndarray]:
        values, _ = self.frame_values_interpolated(frame_position)
        return {name: values[idx] for idx, name in enumerate(self.marker_names)}

    def frame_validity_interpolated(self, frame_position: float) -> dict[str, bool]:
        _, valid = self.frame_values_interpolated(frame_position)
        return {name: bool(valid[idx]) for idx, name in enumerate(self.marker_names)}

    def frame_values_interpolated(self, frame_position: float) -> tuple[np.ndarray, np.ndarray]:
        if frame_position <= 0:
            return self._frame_values(0)
        last_index = self.positions.shape[0] - 1
        if frame_position >= last_index:
            return self._frame_values(last_index)

        before_index = int(np.floor(frame_position))
        after_index = before_index + 1
        weight = float(frame_position - before_index)
        before_values, before_valid = self._frame_values(before_index)
        after_values, after_valid = self._frame_values(after_index)
        valid = before_valid & after_valid
        values = np.full_like(before_values, np.nan, dtype=float)
        values[valid] = (1.0 - weight) * before_values[valid] + weight * after_values[valid]
        return values, valid

    def _frame_values(self, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        frame_index = min(max(frame_index, 0), self.positions.shape[0] - 1)
        return self.positions[frame_index].copy(), self.valid[frame_index].copy()


def locate_marker_trc(project_root: Path, date: str, session: str) -> Path:
    path = project_root / "1_Data" / date / "mocap_ori_trc" / f"{session}.trc"
    if not path.exists():
        raise FileNotFoundError(f"Could not locate marker TRC for {date} {session}: {path}")
    return path


def load_marker_trc(path: str | Path, skeleton_id: str = "1") -> MarkerTrcMotion:
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if len(lines) < 6:
        raise ValueError(f"TRC file is too short: {path}")

    metadata_keys = lines[1].split("\t")
    metadata_values = lines[2].split("\t")
    metadata = dict(zip(metadata_keys, metadata_values))
    try:
        data_rate = float(metadata.get("DataRate", "120"))
    except ValueError:
        data_rate = 120.0
    frame_time = 1.0 / data_rate if data_rate > 0 else 1.0 / 120.0

    marker_header_index = next(i for i, line in enumerate(lines) if line.startswith("Frame#\tTime\t"))
    marker_header = lines[marker_header_index].split("\t")
    prefix = f"h_Skeleton{skeleton_id}_"
    marker_columns = []
    for column_index, name in enumerate(marker_header):
        if not name.startswith(prefix):
            continue
        marker_id = _marker_id_from_name(name)
        marker_columns.append((marker_id, name, column_index))
    marker_columns.sort(key=lambda item: item[0])
    if not marker_columns:
        raise ValueError(f"{path} has no marker columns for h_Skeleton{skeleton_id}_")

    marker_ids = tuple(marker_id for marker_id, _, _ in marker_columns)
    expected = tuple(range(marker_ids[0], marker_ids[-1] + 1))
    if marker_ids != expected:
        raise ValueError(f"{path} has non-contiguous marker ids for h_Skeleton{skeleton_id}_: {marker_ids}")

    rows = []
    valid_rows = []
    for line in lines[marker_header_index + 2 :]:
        if not line.strip():
            continue
        cells = line.split("\t")
        frame_points = np.full((len(marker_columns), 3), np.nan, dtype=float)
        frame_valid = np.zeros(len(marker_columns), dtype=bool)
        for marker_index, (_, _, column_index) in enumerate(marker_columns):
            try:
                point_mm = np.asarray(
                    [float(cells[column_index]), float(cells[column_index + 1]), float(cells[column_index + 2])],
                    dtype=float,
                )
            except (IndexError, ValueError):
                continue
            if np.all(np.isfinite(point_mm)) and np.linalg.norm(point_mm) > 1e-9:
                frame_points[marker_index] = point_mm * TRC_MM_TO_WORLD
                frame_valid[marker_index] = True
        rows.append(frame_points)
        valid_rows.append(frame_valid)
    if not rows:
        raise ValueError(f"{path} contains no marker data rows")

    return MarkerTrcMotion(
        source_path=path,
        skeleton_id=str(skeleton_id),
        marker_names=tuple(name for _, name, _ in marker_columns),
        marker_ids=marker_ids,
        positions=np.stack(rows, axis=0),
        valid=np.stack(valid_rows, axis=0),
        frame_time=frame_time,
    )


def _marker_id_from_name(name: str) -> int:
    match = re.search(r"(\d+)$", name)
    if match is None:
        raise ValueError(f"Could not parse marker id from TRC marker name: {name}")
    return int(match.group(1))
