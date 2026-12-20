"""Fit fresh review profiles from raw captures; never load accepted parameters.

PCA supplies one rectangular Body_0 correspondence hypothesis. Its four planar
symmetries and the camera corner orders still require explicit visual review.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import intrinsics, world_candidates
from .date_config import candidate_directory, load_candidate_config, validate_date
from Data_Process.vision.mocap_camera_alignment.spatial_transform import (
    flipped180_marker_world_points, load_body0_marker_means_trc, rigid_fit,
)
from Data_Process.common.sources import file_sha256


SCHEMA = "tactile_raw_calibration_profiles/v1"
# Five/ten percent of the known six-world-unit marker spacing (3/6 mm).
MAX_GRID_RMSE = 0.30
MAX_GRID_ERROR = 0.60
IMAGE_SUFFIXES = {".tif", ".jpg", ".jpeg", ".png"}


def _write(path: Path, payload: dict, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _resolve(root: Path, path: str | Path) -> Path:
    return (root / path).resolve()


def _fit_mapping(points: np.ndarray, mapping: list[int]) -> dict:
    if len(mapping) != 12 or any(type(i) is not int for i in mapping) or set(mapping) != set(range(12)):
        raise ValueError("Body_0 mapping must be a permutation of source/target ids 0..11")
    rotation, translation, _, errors = rigid_fit(points, flipped180_marker_world_points()[mapping])
    rmse, maximum = float(np.sqrt(np.mean(errors ** 2))), float(np.max(errors))
    if rmse > MAX_GRID_RMSE or maximum > MAX_GRID_ERROR:
        raise ValueError(f"Body_0 is not a rigid 4-column/3-row grid: rmse={rmse:.6f}, max={maximum:.6f} "
                         f"world units; limits={MAX_GRID_RMSE}/{MAX_GRID_ERROR}; no historical fallback")
    return {"marker_target_ids_by_source": mapping, "marker_means_world_units": points.tolist(),
            "rotation_raw_to_world": rotation.tolist(), "translation_raw_to_world": translation.tolist(),
            "rmse_world_units": rmse, "max_error_world_units": maximum,
            "rmse_limit_world_units": MAX_GRID_RMSE, "max_error_limit_world_units": MAX_GRID_ERROR,
            "human_reviewed": False}


def infer_body0_mapping(points_world: np.ndarray) -> dict:
    """Sort three short-axis rows of four long-axis points, retaining sign ambiguity."""
    points = np.asarray(points_world, dtype=float)
    if points.shape != (12, 3) or not np.all(np.isfinite(points)):
        raise ValueError("Expected finite 12x3 Body_0 mean coordinates in world units")
    centred = points - points.mean(axis=0)
    _, singular, axes = np.linalg.svd(centred, full_matrices=False)
    if singular[1] <= 1e-9:
        raise ValueError("Body_0 must span a planar 4-column/3-row grid")
    projected = centred @ axes[:2].T
    ordered = np.concatenate([
        row[np.argsort(projected[row, 0], kind="stable")]
        for row in np.argsort(projected[:, 1], kind="stable").reshape(3, 4)
    ])
    target = flipped180_marker_world_points()
    target_order = np.lexsort((target[:, 0], target[:, 1]))
    mapping = np.empty(12, dtype=int)
    mapping[ordered] = target_order
    result = _fit_mapping(points, mapping.tolist())
    result.update(method="raw_mean_PCA_long_short_axes_sorted_3x4",
                  principal_axes=axes.tolist(), singular_values=singular.tolist(),
                  direction_ambiguity=["current", "body0_r180", "body0_flip_rows", "body0_flip_cols"])
    return result


def _has_body0_header(path: Path) -> bool:
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for index, line in enumerate(stream):
            if index >= 32:
                break
            if line.startswith("Frame#\tTime\t"):
                fields = line.rstrip("\r\n").split("\t")
                return all(fields.count(f"Body_0_{i}") == 1 for i in range(12))
    return False


def find_calibration_trc(project_root: Path, date: str) -> Path:
    directory = project_root / "1_Data" / date / "mocap_ori_trc"
    candidates = [path.resolve() for path in sorted(directory.glob("*"))
                  if path.is_file() and path.suffix.lower() == ".trc"
                  and "cal" in path.stem.lower() and _has_body0_header(path)]
    if len(candidates) != 1:
        raise ValueError(f"{date}: expected exactly one calibration-named TRC with Body_0_0..11 under "
                         f"{directory}, found {len(candidates)}: {[p.name for p in candidates]}; "
                         "provide an explicit DATE=path date config; no historical fallback")
    if not candidates[0].is_relative_to(directory.resolve()):
        raise ValueError(f"Calibration TRC must remain under raw {directory}")
    return candidates[0]


def _config_paths(root: Path, dates: list[str], values: list[str] | None) -> dict[str, Path]:
    result = {}
    for value in values or []:
        date, separator, path = value.partition("=")
        if not separator or not path or validate_date(date) not in dates or date in result:
            raise ValueError(f"Expected one DATE=path config per requested date, got {value!r}")
        result[date] = _resolve(root, path)
    return result


def _image_inputs(root: Path, date: str) -> list[Path]:
    raw = root / "0_Calibration" / date
    paths = []
    for directory in [*(raw / "1_single" / f"cam{i}" for i in range(1, 5)),
                      *(raw / "3_alignment/camera" / str(i) for i in range(1, 5)),
                      *(raw / "2_multi" / f"cam{i}" for i in range(1, 5))]:
        images = sorted(path.resolve() for path in directory.glob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not images or any(not path.is_relative_to(raw.resolve()) for path in images):
            raise ValueError(f"Missing or external raw calibration images: {directory}; no historical fallback")
        paths.extend(images)
    return paths


def _image_size(summary_path: Path, date: str) -> list[int]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cameras = summary.get("cameras", [])
    if (summary.get("date") != date or len(cameras) != 4
            or {row["camera"] for row in cameras} != {1, 2, 3, 4}):
        raise ValueError(f"Incomplete fresh intrinsics summary: {summary_path}")
    size = cameras[0]["image_size"]
    if (len(size) != 2 or any(type(value) is not int or value <= 0 for value in size)
            or any(row["image_size"] != size for row in cameras)):
        raise ValueError(f"Fresh intrinsics require one consistent four-camera image size: {summary_path}")
    return size


def build_raw_profiles(project_root: Path, output_root: Path, dates: list[str],
                       date_configs: list[str] | None = None) -> dict[str, Path]:
    """Build world/<date>/<date>.json from new raw K/D, PnP and Body_0 fits only."""
    root = Path(project_root).resolve()
    out = _resolve(root, output_root)
    if not dates or len(dates) != len(set(dates)):
        raise ValueError("Provide nonempty, unique raw capture dates")
    for date in dates:
        candidate_directory(root, out / "world", validate_date(date), create=False)
    if out == root / "3_Result/processed" or out.exists() or out.is_symlink():
        raise FileExistsError(f"Fresh raw fitting requires a new isolated output root: {out}")
    explicit = _config_paths(root, dates, date_configs)
    configs, mappings, inputs = {}, {}, set()
    # Validate all Body_0 hypotheses before starting any image fitting.
    for date in dates:
        config = json.loads(explicit[date].read_text(encoding="utf-8")) if date in explicit else {}
        if date in explicit and (not isinstance(config, dict) or config.get("date") != date
                                 or not {"calibration_trc", "marker_target_ids_by_source"}.issubset(config)):
            raise ValueError(f"Explicit date config requires matching date, calibration_trc and mapping: {explicit[date]}")
        trc = _resolve(root, config["calibration_trc"]) if date in explicit else find_calibration_trc(root, date)
        if not trc.is_file() or not trc.is_relative_to(root / "1_Data" / date):
            raise ValueError(f"{date}: Body_0 TRC must be an existing raw date file: {trc}")
        points = load_body0_marker_means_trc(trc) * 0.1
        proof = (_fit_mapping(points, config["marker_target_ids_by_source"]) if date in explicit
                 else infer_body0_mapping(points))
        if date in explicit:
            inputs.add(explicit[date])
            proof.update(method="explicit_raw_date_config", source_config=str(explicit[date]))
        configs[date] = {**config, "date": date, "calibration_trc": str(trc),
                         "marker_target_ids_by_source": proof["marker_target_ids_by_source"],
                         "camera_corner_orders": config.get("camera_corner_orders", {f"cam{i}": "identity" for i in range(1, 5)})}
        mappings[date] = {**proof, "calibration_trc": str(trc)}
        inputs.update([trc, *_image_inputs(root, date)])
    manifest = {"schema": SCHEMA, "status": "FITTING", "human_reviewed": False, "dates": list(dates),
                "profiles": {"fresh": str(out / "world")}, "body0_candidates": mappings,
                "camera_corner_order_basis": "cam1 anchor; other camera orders resolved from independent raw 2_multi views",
                "inputs": [{"path": str(path), "sha256": file_sha256(path)} for path in sorted(inputs)],
                "date_outputs": {}}
    out.mkdir(parents=True, exist_ok=False)
    manifest_path = out / "RAW_FIT_MANIFEST.json"
    _write(manifest_path, manifest, exclusive=True)
    try:
        for date in dates:
            intrinsics.main(["--project-root", str(root), "--date", date,
                             "--candidate-root", str(out / "intrinsics"), "--save-corners"])
            intrinsics_dir = out / "intrinsics" / date
            summary = intrinsics_dir / "single_camera_calibration_summary.json"
            size = _image_size(summary, date)
            if "image_size_px" in configs[date] and configs[date]["image_size_px"] != size:
                raise ValueError(f"{date}: explicit image size differs from newly fitted intrinsics")
            config_path = out / "date_configs" / f"{date}.json"
            _write(config_path, {**configs[date], "image_size_px": size}, exclusive=True)
            load_candidate_config(config_path, root, date)
            result = world_candidates.build_date(root, out / "world", date, intrinsics_dir, config_path, verify_multiview=True)
            manifest["date_outputs"][date] = {"intrinsics_summary": str(summary), "date_config": str(config_path),
                                              "world_candidate": str(result),
                                              "builder_manifest": str(result.parent / "manifest.json")}
            _write(manifest_path, manifest)
        for source in manifest["inputs"]:
            if file_sha256(Path(source["path"])) != source["sha256"]:
                raise ValueError(f"Raw fitting input changed during fitting: {source['path']}")
        manifest["camera_geometry_method"] = "independent_raw_multiview_corner_order"
        manifest["status"] = "COMPLETE_REQUIRES_HUMAN_REVIEW"
    except Exception as error:
        manifest.update(status="FAILED", error=str(error))
        raise
    finally:
        _write(manifest_path, manifest)
    return {"fresh": out / "world"}
