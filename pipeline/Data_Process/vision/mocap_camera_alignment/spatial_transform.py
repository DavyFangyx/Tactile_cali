"""TRC Body_0 marker calibration for the fixed spatial transform."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from Data_Process.vision.calibration.date_config import read_date_calibration, load_candidate_config


CHECKERBOARD_SQUARE_SIZE = 6.0
TRC_MM_TO_WORLD = 0.1
BODY0_MARKER_IDS = tuple(range(12))

# Image-space layout confirmed from the Body_0 marker order plot for 20260419.
# The selected valid pipeline uses the 180-degree flipped mapping: marker 11 is
# at checkerboard world row 4, col 6 in 1-based human terms, i.e. (30, 18, 0).
MARKER_LAYOUT_ROWS = (
    (11, 7, 5, 4),
    (10, 8, 1, 3),
    (9, 2, 6, 0),
)

# 20260422 uses the same physical 12 checkerboard points, but the TRC Body_0
# marker ids do not match the 20260419 marker-id layout. This date-specific
# permutation was inferred from diagnostics and verified by refitting
# Calibration1.trc: RMSE drops from 7.205744 to 0.107180 world units.
# The four 202608 dates were selected from all four planar-grid symmetries by
# reviewing a synchronized BVH 23-joint overlay in all four RGB cameras. The
# user accepted the representative overlays on 2026-08-14 before full-session
# validation was started.
MARKER_TARGET_IDS_BY_SOURCE_BY_DATE = {
    "20260419": BODY0_MARKER_IDS,
    "20260422": (6, 4, 9, 3, 1, 8, 0, 7, 11, 10, 2, 5),
    "20260804": (10, 11, 9, 8, 7, 4, 1, 2, 6, 0, 5, 3),
    "20260807": (3, 4, 0, 1, 5, 11, 8, 6, 2, 9, 7, 10),
    "20260808": (10, 9, 11, 8, 2, 0, 1, 7, 5, 4, 6, 3),
    "20260810": (11, 9, 5, 8, 0, 3, 4, 6, 1, 2, 10, 7),
}


@dataclass(frozen=True)
class SpatialTransform:
    rotation: np.ndarray
    translation: np.ndarray
    name: str
    source_path: Path
    source_coordinate: str
    target_coordinate: str
    rmse_world_units: float | None
    max_error_world_units: float | None
    marker_correspondences: list[dict[str, float]]
    marker_layout_name: str
    marker_target_ids_by_source: tuple[int, ...]
    target_marker_world_points: np.ndarray
    calibration_json_path: Path | None = None

    def apply(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        return values @ self.rotation.T + self.translation

    def manifest_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "source_path": str(self.source_path),
            "calibration_json_path": str(self.calibration_json_path) if self.calibration_json_path else None,
            "source_coordinate": self.source_coordinate,
            "target_coordinate": self.target_coordinate,
            "rotation_mocap_raw_to_world": self.rotation.tolist(),
            "translation_mocap_raw_to_world": self.translation.tolist(),
            "rmse_world_units": self.rmse_world_units,
            "max_error_world_units": self.max_error_world_units,
            "marker_layout": self.marker_layout_name,
            "marker_layout_rows_image_order": [list(row) for row in MARKER_LAYOUT_ROWS],
            "marker_target_ids_by_source": list(self.marker_target_ids_by_source),
            "scale": "TRC mm multiplied by 0.1 to match checkerboard square size 6.0",
        }


def load_fixed_spatial_transform(project_root: Path, date: str, *,
                                 calibration_json: Path | None = None,
                                 for_qc: bool = False, date_config: Path | None = None) -> SpatialTransform:
    path, payload = read_date_calibration(project_root, date, calibration_json)
    bridge = payload["mocap_raw_to_checkerboard_world"]
    transform = SpatialTransform(
        rotation=np.asarray(bridge["R"], dtype=float),
        translation=np.asarray(bridge["t"], dtype=float),
        name="accepted_date_json_mocap_raw_to_checkerboard_world" if calibration_json is None else "explicit_candidate_json_for_review",
        source_path=path,
        source_coordinate="BVH native units / session TRC already multiplied by input_scale=0.1",
        target_coordinate="checkerboard world, 8x5 inner corners, square size 6.0",
        rmse_world_units=None, max_error_world_units=None,
        marker_correspondences=[], marker_layout_name="published_bridge",
        marker_target_ids_by_source=(), target_marker_world_points=np.empty((0, 3)),
        calibration_json_path=path,
    )
    if not for_qc:
        return transform
    config = load_candidate_config(date_config, project_root, date) if date_config else None
    raw_qc = fit_body0_transform(project_root, date, config=config)
    # Evaluate the LOADED bridge against raw observations; never replace it with a fresh fit.
    predicted = transform.apply(np.array([[row[f"src_{axis}"] for axis in "xyz"] for row in raw_qc.marker_correspondences]))
    errors = np.linalg.norm(predicted - raw_qc.target_marker_world_points, axis=1)
    rows = [dict(row, **{f"pred_{axis}": float(predicted[i, j]) for j, axis in enumerate("xyz")},
                 error=float(errors[i])) for i, row in enumerate(raw_qc.marker_correspondences)]
    return replace(transform, source_path=raw_qc.source_path,
                   source_coordinate=raw_qc.source_coordinate,
                   marker_layout_name=raw_qc.marker_layout_name,
                   marker_target_ids_by_source=raw_qc.marker_target_ids_by_source,
                   target_marker_world_points=raw_qc.target_marker_world_points,
                   marker_correspondences=rows,
                   rmse_world_units=float(np.sqrt(np.mean(errors**2))),
                   max_error_world_units=float(np.max(errors)))


def fit_body0_transform(project_root: Path, date: str, *, config: dict | None = None) -> SpatialTransform:
    """Candidate/QC fitting only; new dates require an explicit TRC and permutation."""
    trc_path = Path(config["calibration_trc"]) if config else _calibration_trc_path(project_root, date)
    marker_target_ids_by_source = tuple(config["marker_target_ids_by_source"]) if config else marker_target_ids_for_date(date)
    if len(marker_target_ids_by_source) != 12 or set(marker_target_ids_by_source) != set(BODY0_MARKER_IDS):
        raise ValueError("Body_0 mapping must be a permutation of 0..11")
    marker_points = load_body0_marker_means_trc(trc_path) * TRC_MM_TO_WORLD
    world_points = flipped180_marker_world_points()[list(marker_target_ids_by_source)]
    rotation, translation, predicted, errors = rigid_fit(marker_points, world_points)
    layout_name = f"flipped180_{date}_explicit_mapping" if config else marker_layout_name_for_date(date)
    correspondences = []
    for marker_id in BODY0_MARKER_IDS:
        src = marker_points[marker_id]
        dst = world_points[marker_id]
        pred = predicted[marker_id]
        correspondences.append(
            {
                "marker_id": int(marker_id),
                "target_marker_id": int(marker_target_ids_by_source[marker_id]),
                "src_x": float(src[0]),
                "src_y": float(src[1]),
                "src_z": float(src[2]),
                "world_x": float(dst[0]),
                "world_y": float(dst[1]),
                "world_z": float(dst[2]),
                "pred_x": float(pred[0]),
                "pred_y": float(pred[1]),
                "pred_z": float(pred[2]),
                "error": float(errors[marker_id]),
            }
        )
    return SpatialTransform(
        rotation=rotation,
        translation=translation,
        name=f"trc_body0_{layout_name}_to_checkerboard_world_raw_axis",
        source_path=trc_path,
        source_coordinate="TRC Body_0 marker global coordinates averaged over valid frames, mm converted to project world units by multiplying 0.1",
        target_coordinate=f"checkerboard world coordinates with 8x5 inner corners, square size 6.0, {layout_name} 12-marker layout",
        rmse_world_units=float(np.sqrt(np.mean(errors**2))),
        max_error_world_units=float(np.max(errors)),
        marker_correspondences=correspondences,
        marker_layout_name=layout_name,
        marker_target_ids_by_source=marker_target_ids_by_source,
        target_marker_world_points=world_points,
    )


def save_spatial_calibration(output_dir: Path, spatial_transform: SpatialTransform) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "transform_raw_trc_to_world.json").write_text(
        json.dumps(spatial_transform.manifest_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    import csv

    if not spatial_transform.marker_correspondences:
        return
    with (output_dir / "marker_fit_correspondences.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(spatial_transform.marker_correspondences[0].keys()))
        writer.writeheader()
        writer.writerows(spatial_transform.marker_correspondences)


def flipped180_marker_world_points() -> np.ndarray:
    world = np.zeros((12, 3), dtype=float)
    for row_index, row in enumerate(MARKER_LAYOUT_ROWS):
        for col_index, marker_id in enumerate(row):
            checker_col = 5 - col_index
            checker_row = 3 - row_index
            world[marker_id] = (
                checker_col * CHECKERBOARD_SQUARE_SIZE,
                checker_row * CHECKERBOARD_SQUARE_SIZE,
                0.0,
            )
    return world


def marker_target_ids_for_date(date: str) -> tuple[int, ...]:
    try:
        return MARKER_TARGET_IDS_BY_SOURCE_BY_DATE[date]
    except KeyError as exc:
        raise ValueError(
            f"No validated Body_0 marker mapping is configured for date={date}. "
            "Validate the new calibration date before running preprocessing."
        ) from exc


def marker_layout_name_for_date(date: str) -> str:
    marker_target_ids = marker_target_ids_for_date(date)
    if marker_target_ids != BODY0_MARKER_IDS:
        return f"flipped180_{date}_marker_id_permuted"
    return "flipped180"


def marker_world_points_for_date(date: str) -> np.ndarray:
    base_world_points = flipped180_marker_world_points()
    target_ids_by_source = marker_target_ids_for_date(date)
    world = np.zeros_like(base_world_points)
    for source_marker_id, target_marker_id in enumerate(target_ids_by_source):
        world[source_marker_id] = base_world_points[target_marker_id]
    return world


def load_body0_marker_means_trc(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    metadata = dict(zip(lines[1].split("\t"), lines[2].split("\t")))
    if metadata.get("Units", "").strip().lower() != "mm":
        raise ValueError(f"Body_0 TRC Units must be mm: {path}")
    marker_header_index = next(i for i, line in enumerate(lines) if line.startswith("Frame#\tTime\t"))
    marker_header = lines[marker_header_index].split("\t")
    marker_columns = {name: idx for idx, name in enumerate(marker_header) if name.startswith("Body_0_")}
    missing = [f"Body_0_{idx}" for idx in BODY0_MARKER_IDS if f"Body_0_{idx}" not in marker_columns]
    if missing:
        raise ValueError(f"{path} is missing Body_0 marker columns: {missing}")

    sums = np.zeros((12, 3), dtype=float)
    counts = np.zeros(12, dtype=int)
    for line in lines[marker_header_index + 2 :]:
        if not line.strip():
            continue
        cells = line.split("\t")
        for marker_id in BODY0_MARKER_IDS:
            start = marker_columns[f"Body_0_{marker_id}"]
            try:
                point = np.asarray([float(cells[start]), float(cells[start + 1]), float(cells[start + 2])], dtype=float)
            except (IndexError, ValueError):
                continue
            if np.all(np.isfinite(point)) and np.linalg.norm(point) > 1e-9:
                sums[marker_id] += point
                counts[marker_id] += 1
    if np.any(counts == 0):
        missing_ids = [int(idx) for idx in np.where(counts == 0)[0]]
        raise ValueError(f"{path} has no valid global coordinates for Body_0 markers {missing_ids}")
    return sums / counts[:, None]


def rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.ndim != 2 or source.shape != target.shape or source.shape[1] != 3 or len(source) < 3:
        raise ValueError(f"Expected matching Nx3 source/target arrays, got {source.shape} and {target.shape}")
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("Rigid fit requires finite coordinates")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    if min(np.linalg.matrix_rank(source_centered), np.linalg.matrix_rank(target_centered)) < 2:
        raise ValueError("Rigid fit requires non-collinear points")
    u, _, vt = np.linalg.svd(source_centered.T @ target_centered)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = target_mean - source_mean @ rotation.T
    predicted = source @ rotation.T + translation
    errors = np.linalg.norm(predicted - target, axis=1)
    return rotation, translation, predicted, errors


def _calibration_trc_path(project_root: Path, date: str) -> Path:
    # Historical QC sources are explicit. New dates never select a wildcard match.
    names = {
        "20260419": "Take_calication.trc", "20260422": "Calibration1.trc",
        "20260804": "calibration.trc", "20260807": "calibration.trc",
        "20260808": "calibration.trc", "20260810": "calibration.trc",
    }
    if date not in names:
        raise ValueError(f"No explicit calibration TRC for date={date}; provide --date-config")
    path = project_root / "1_Data" / date / "mocap_ori_trc" / names[date]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
