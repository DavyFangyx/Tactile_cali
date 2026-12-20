"""Generate isolated single-image PnP candidates, then publish after human review.

The raw pipeline requires independent multi-view corner-order verification.
This builder does not load or reproduce historical promoted BA matrices.
"""

from __future__ import annotations

# Allow absolute script execution without relying on the caller's working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))
    __package__ = "Data_Process.vision.calibration"

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from Data_Process.common.sources import DEFAULT_PROJECT_ROOT
from Data_Process.common.storage import validate_output_path

import cv2
import numpy as np

from .date_config import (
    BRIDGE_EQUATION, WORLD_EQUATION, candidate_directory, date_json_path,
    load_candidate_config, sha256, validate_date, validate_date_payload,
)
from Data_Process.vision.mocap_camera_alignment.calibration import checkerboard_object_points
from Data_Process.vision.mocap_camera_alignment.spatial_transform import fit_body0_transform, save_spatial_calibration
from Data_Process.vision.mocap_camera_alignment.sync import _parse_hhmmss_timestamp_seconds


CHECKERBOARD_SIZE = (8, 5)
CHECKERBOARD_SQUARE_SIZE = 6.0
CAMERA_IDS = (1, 2, 3, 4)


@dataclass(frozen=True)
class Intrinsics:
    matrix: np.ndarray
    distortion: np.ndarray


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray
    translation: np.ndarray


@dataclass(frozen=True)
class Detection:
    image_path: Path
    image: np.ndarray
    corners: np.ndarray
    timestamp: float
    method: str
    roi: tuple[int, int, int, int]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Single-date calibration candidates and human-reviewed publication")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Generate isolated candidates; never changes accepted calibration")
    build.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    build.add_argument("--date", required=True)
    build.add_argument("--candidate-root", type=Path, required=True)
    build.add_argument("--date-config", type=Path, required=True)
    build.add_argument("--intrinsics-dir", type=Path, help="Defaults to 3_Result/<date>/1_single_camera")
    publish = sub.add_parser("publish", help="Publish a reviewed candidate to a NEW dataset date JSON")
    publish.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    publish.add_argument("--date", required=True)
    publish.add_argument("--candidate-root", type=Path, required=True)
    publish.add_argument("--review", type=Path, required=True)
    args = parser.parse_args(argv)
    validate_date(args.date)
    if args.command == "build":
        intrinsics_dir = args.intrinsics_dir or args.project_root / "3_Result" / args.date / "1_single_camera"
        print(build_date(args.project_root, args.candidate_root, args.date, intrinsics_dir, args.date_config))
    else:
        print(publish_candidate(args.project_root, args.candidate_root, args.date, args.review))


def build_date(project_root: Path, output_root: Path, date: str,
               intrinsics_dir: Path, config_path: Path, *, verify_multiview: bool = False) -> Path:
    # Re-read the explicit config so programmatic calls cannot bypass its contract.
    candidate_directory(project_root, output_root, date, create=False)
    config = load_candidate_config(config_path, project_root, date)
    summary_path = intrinsics_dir / "single_camera_calibration_summary.json"
    canonical_intrinsics = project_root / "3_Result" / date / "1_single_camera"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary.get("date") != date or summary.get("checkerboard_size") != [8, 5]
                or summary.get("checkerboard_square_size") != 6.0
                or {row["camera"] for row in summary["cameras"]} != set(CAMERA_IDS)
                or any(row["image_size"] != config["image_size_px"] for row in summary["cameras"])):
            raise ValueError("Intrinsics date, checkerboard or image size differs from date config")
    elif intrinsics_dir.resolve() != canonical_intrinsics.resolve():
        raise ValueError("Candidate intrinsics require a date-level calibration summary")
    intrinsics = load_intrinsics(intrinsics_dir)
    spatial = fit_body0_transform(project_root, date, config=config)
    output_dir = candidate_directory(project_root, output_root, date)
    object_points = checkerboard_object_points()
    cam1_detection = find_detection(project_root, date, 1, None)
    if cam1_detection is None:
        raise RuntimeError(f"No checkerboard detected for {date} camera 1")
    reference_timestamp = cam1_detection.timestamp

    detections = {1: cam1_detection}
    for camera_id in (2, 3, 4):
        detection = find_detection(project_root, date, camera_id, reference_timestamp)
        if detection is None:
            raise RuntimeError(f'No checkerboard detected for {date} camera {camera_id}')
        detections[camera_id] = detection
    multi_sources = []
    if verify_multiview:
        from .multiview import resolve_orders
        orders, report, multi_sources = resolve_orders(project_root, date, intrinsics, detections,
                                                       config['camera_corner_orders'])
        config = {**config, 'camera_corner_orders': orders}
        (output_dir / 'multiview_order_review.json').write_text(json.dumps(report, indent=2) + '\n')
    rows = []
    for camera_id in CAMERA_IDS:
        detection = detections[camera_id]
        if detection is None:
            rows.append({"date": date, "camera": camera_id, "status": "checkerboard_not_found"})
            continue
        if list(detection.image.shape[1::-1]) != config["image_size_px"]:
            raise ValueError(f"Alignment camera {camera_id} image resolution differs from date config")
        order = config["camera_corner_orders"][f"cam{camera_id}"]
        grid = detection.corners.reshape(5, 8, 2)
        if order in {"r180", "flip_rows"}:
            grid = grid[::-1]
        if order in {"r180", "flip_cols"}:
            grid = grid[:, ::-1]
        detection = replace(detection, corners=grid.reshape(-1, 2).copy())
        candidates = solve_pnp_candidates(intrinsics[camera_id], object_points, detection.corners)
        for candidate in candidates:
            candidate["all_points_in_front"] = all_points_in_front(candidate["pose"], object_points)
        selected = select_candidate(candidates)

        save_camera_files(output_dir, camera_id, date, intrinsics[camera_id], selected, detection)
        overlay_selected = output_dir / f"camera{camera_id}_selected_reprojection.png"
        draw_selected_overlay(detection.image, overlay_selected, camera_id, selected, intrinsics[camera_id], object_points, detection)

        row = {
            "date": date,
            "camera": camera_id,
            "status": "ok",
            "image_path": str(detection.image_path),
            "corner_count": len(detection.corners),
            "detection_method": detection.method,
            "roi_x0": detection.roi[0],
            "roi_y0": detection.roi[1],
            "roi_x1": detection.roi[2],
            "roi_y1": detection.roi[3],
            "corner_order": order,
            "time_delta_from_cam1_s": f"{timestamp_distance(detection.timestamp, reference_timestamp):.6f}",
            "selected_candidate": selected["name"],
            "selected_rmse_px": f"{selected['rmse_px']:.8f}",
            "selected_mean_px": f"{selected['mean_px']:.8f}",
            "selected_max_px": f"{selected['max_px']:.8f}",
            "selected_all_points_in_front": selected["all_points_in_front"],
            "selected_overlay_path": str(overlay_selected),
            "R_path": str(output_dir / f"R{camera_id}.txt"),
            "T_path": str(output_dir / f"T{camera_id}.txt"),
            "RT_path": str(output_dir / f"RT{camera_id}.txt"),
        }
        rows.append(row)
    write_csv(output_dir / "world_camera_extrinsics_summary.csv", rows)
    save_spatial_calibration(output_dir / "body0_qc", spatial)
    candidate = {
        "date": date,
        "checkerboard_inner_corners": list(CHECKERBOARD_SIZE),
        "checkerboard_square_size": CHECKERBOARD_SQUARE_SIZE,
        "image_size_px": config["image_size_px"],
        "pixel_coordinates": "raw_distorted",
        "world_to_camera": WORLD_EQUATION,
        "cameras": {},
        "mocap_raw_to_checkerboard_world": {
            "input_scale": 0.1, "equation": BRIDGE_EQUATION,
            "R": spatial.rotation.tolist(), "t": spatial.translation.tolist(),
        },
    }
    if any(row["status"] != "ok" for row in rows):
        raise RuntimeError("Incomplete four-camera candidate; inspect isolated outputs and use a new candidate root")
    for camera_id in CAMERA_IDS:
        meta = json.loads((output_dir / f"camera{camera_id}_world_to_camera.json").read_text())
        if not meta["selected_all_points_in_front"]:
            raise ValueError(f"Camera {camera_id} checkerboard is not entirely in front")
        candidate["cameras"][f"cam{camera_id}"] = {
            "K": meta["intrinsic_matrix"], "D": meta["distortion"],
            "R": meta["rotation_world_to_camera"], "t": meta["translation_world_to_camera"],
        }
    validate_date_payload(candidate, date)
    candidate_path = output_dir / f"{date}.json"
    candidate_path.write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    sources = [*multi_sources, Path(config["calibration_trc"]), config_path,
               *[intrinsics_dir / f"{prefix}{i}.txt" for i in CAMERA_IDS for prefix in ("mtx", "dist")],
               *[Path(row["image_path"]) for row in rows]]
    if verify_multiview:
        sources.append(output_dir / "multiview_order_review.json")
    if summary_path.is_file():
        sources.append(summary_path)
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "date": date,
                "status": "candidate_requires_human_review",
                "candidate_sha256": sha256(candidate_path),
                "date_config": config,
                "sources": [{"path": str(p.resolve()), "sha256": sha256(p)} for p in sources],
                "checkerboard_size": list(CHECKERBOARD_SIZE),
                "checkerboard_square_size": CHECKERBOARD_SQUARE_SIZE,
                "selection_rule": "Choose the lowest-reprojection PnP candidate among solutions with all checkerboard points in front of the camera; if none satisfy that, choose the lowest-reprojection candidate.",
                "rows": rows,
                "multiview_order_review": str(output_dir / "multiview_order_review.json") if verify_multiview else None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return candidate_path


def select_candidate(candidates: list[dict[str, object]]) -> dict[str, object]:
    in_front = [item for item in candidates if item["all_points_in_front"]]
    pool = in_front if in_front else candidates
    return min(pool, key=lambda item: item["rmse_px"])


def load_intrinsics(intr_dir: Path) -> dict[int, Intrinsics]:
    values = {}
    for camera_id in CAMERA_IDS:
        values[camera_id] = Intrinsics(
            matrix=np.loadtxt(intr_dir / f"mtx{camera_id}.txt", delimiter=","),
            distortion=np.loadtxt(intr_dir / f"dist{camera_id}.txt", delimiter=",").reshape(-1),
        )
    return values


def find_detection(project_root: Path, date: str, camera_id: int, reference_timestamp: float | None) -> Detection | None:
    image_dir = project_root / "0_Calibration" / date / "3_alignment" / "camera" / str(camera_id)
    image_paths = sorted([*image_dir.glob("*.tif"), *image_dir.glob("*.jpg"), *image_dir.glob("*.png")])
    if reference_timestamp is not None:
        image_paths = sorted(image_paths, key=lambda path: timestamp_distance(image_timestamp(path), reference_timestamp))
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        candidates = roi_candidates(image)
        # In the alignment frames the board is normally the largest bright
        # floor component.  Searching those compact regions first prevents an
        # unbounded high-resolution full-frame failure on cluttered scenes.
        for roi, label in candidates[:4]:
            x0, y0, x1, y1 = roi
            roi_image = image[y0:y1, x0:x1]
            roi_corners = detect_checkerboard_method_a(roi_image, scales=(1, 2))
            if roi_corners is not None:
                return Detection(
                    image_path,
                    image,
                    roi_corners + np.asarray([x0, y0], dtype=np.float32),
                    image_timestamp(image_path),
                    f"method_a_roi_{label}",
                    roi,
                )
        corners = detect_checkerboard_via_bright_quad(image)
        if corners is not None:
            h, w = image.shape[:2]
            return Detection(image_path, image, corners, image_timestamp(image_path), "method_a_bright_quad", (0, 0, w, h))
        # Retain the historic full-frame and larger-ROI fallbacks only after
        # the bounded paths above.  They are useful for unusual frames but are
        # no longer attempted for every ordinary alignment image.
        corners = detect_checkerboard_method_a(image, scales=(1, 2))
        if corners is not None:
            h, w = image.shape[:2]
            return Detection(image_path, image, corners, image_timestamp(image_path), "method_a_full", (0, 0, w, h))
        for roi, label in candidates[4:12]:
            x0, y0, x1, y1 = roi
            roi_image = image[y0:y1, x0:x1]
            roi_corners = detect_checkerboard_method_a(roi_image, scales=(1, 2, 3, 4))
            if roi_corners is not None:
                return Detection(
                    image_path,
                    image,
                    roi_corners + np.asarray([x0, y0], dtype=np.float32),
                    image_timestamp(image_path),
                    f"method_a_roi_{label}",
                    roi,
                )
    return None


def detect_checkerboard_method_a(image: np.ndarray, scales: tuple[int, ...] = (1, 2, 3, 4, 6)) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants = [
        ("gray", gray),
        ("clahe", clahe.apply(gray)),
        ("equalize", cv2.equalizeHist(gray)),
    ]
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FILTER_QUADS
    for _, variant in variants:
        for scale in scales:
            work = cv2.resize(variant, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else variant
            found, corners = cv2.findChessboardCorners(work, CHECKERBOARD_SIZE, flags)
            if not found and hasattr(cv2, "findChessboardCornersSB"):
                found, corners = cv2.findChessboardCornersSB(work, CHECKERBOARD_SIZE, None)
            if not found:
                continue
            if corners.ndim == 2:
                corners = corners.reshape(-1, 1, 2)
            if scale != 1:
                corners = corners / scale
            corners = cv2.cornerSubPix(
                gray,
                corners.astype(np.float32),
                (5, 5),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 0.001),
            )
            return corners.reshape(-1, 2)
    return None


def detect_checkerboard_via_bright_quad(image: np.ndarray) -> np.ndarray | None:
    """Detect a small floor checkerboard after rectifying its bright outer frame.

    Alignment frames commonly contain a white-backed checkerboard.  At oblique
    camera angles its rows are only a few pixels apart, so OpenCV's full-frame
    checkerboard search can be both slow and unreliable.  This fallback finds a
    compact bright quadrilateral, warps it to a fronto-parallel view, and maps
    the 8x5 corners back to the original image.  It does not alter the existing
    checkerboard dimensions or PnP coordinate convention.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    quads: list[tuple[float, np.ndarray]] = []
    seen = set()
    for threshold in (170, 190, 210, 230):
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300 or area > w * h * 0.03:
                continue
            quad = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            x, y, bw, bh = cv2.boundingRect(quad)
            if bw / max(1, bh) < 0.6 or bw / max(1, bh) > 3.5:
                continue
            key = (round(x / 8), round(y / 8), round(bw / 8), round(bh / 8))
            if key in seen:
                continue
            seen.add(key)
            quads.append((area, quad.reshape(4, 2).astype(np.float32)))

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FILTER_QUADS
    # A board outer frame is normally the largest compact bright quadrilateral.
    # Cap candidates so unrelated bright screens cannot create a long search.
    for _, quad in sorted(quads, key=lambda item: item[0], reverse=True)[:4]:
        source = order_quad_for_rectification(quad)
        width, height = 800, 400
        destination = np.asarray(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
        )
        homography = cv2.getPerspectiveTransform(source, destination)
        rectified = cv2.warpPerspective(image, homography, (width, height))
        rectified_gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
        variants = [
            rectified_gray,
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(rectified_gray),
            cv2.equalizeHist(rectified_gray),
        ]
        for variant in variants:
            found, corners = cv2.findChessboardCorners(variant, CHECKERBOARD_SIZE, flags)
            if not found and hasattr(cv2, "findChessboardCornersSB"):
                found, corners = cv2.findChessboardCornersSB(
                    variant,
                    CHECKERBOARD_SIZE,
                    cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY + cv2.CALIB_CB_NORMALIZE_IMAGE,
                )
            if not found:
                continue
            inverse_homography = cv2.getPerspectiveTransform(destination, source)
            corners = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), inverse_homography)
            corners = cv2.cornerSubPix(
                gray,
                corners.astype(np.float32),
                (5, 5),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 0.001),
            )
            # Rectification starts at the visually highest board corner.  The
            # established full-frame detector scans this floor board in the
            # opposite direction; reverse all indices to retain its PnP object
            # point convention (checked against the existing 20260422 cache).
            return corners.reshape(-1, 2)[::-1]
    return None


def order_quad_for_rectification(quad: np.ndarray) -> np.ndarray:
    """Return a cyclic quadrilateral starting at its visually highest corner."""
    start = int(np.argmin(quad[:, 1]))
    forward = np.asarray([quad[(start + index) % 4] for index in range(4)], dtype=np.float32)
    reverse = np.asarray([quad[(start - index) % 4] for index in range(4)], dtype=np.float32)
    # The board's long edge is its first edge in the rectified destination.
    first = forward if np.linalg.norm(forward[1] - forward[0]) >= np.linalg.norm(reverse[1] - reverse[0]) else reverse
    return first


def roi_candidates(image: np.ndarray) -> list[tuple[tuple[int, int, int, int], str]]:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    candidates = []
    for threshold in (150, 170, 190, 210):
        _, mask = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 150 or area > w * h * 0.2:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            aspect = bw / max(1, bh)
            if aspect < 0.6 or aspect > 3.0:
                continue
            score = area * (0.1 if y < h * 0.25 else 1.0)
            pad = int(max(bw, bh) * 0.8)
            candidates.append((score, (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)), f"thr{threshold}"))
    for label, rect in (
        ("middle_wide", (int(w * 0.25), int(h * 0.30), int(w * 0.75), int(h * 0.80))),
        ("middle", (int(w * 0.30), int(h * 0.35), int(w * 0.70), int(h * 0.75))),
        ("board_floor", (int(w * 0.35), int(h * 0.40), int(w * 0.65), int(h * 0.72))),
    ):
        candidates.append((1.0, rect, label))
    seen = set()
    out = []
    for _, rect, label in sorted(candidates, key=lambda item: item[0], reverse=True):
        key = tuple(round(value / 10) for value in rect)
        if key in seen:
            continue
        seen.add(key)
        out.append((rect, label))
    return out[:80]


def solve_pnp_candidates(intr: Intrinsics, object_points: np.ndarray, corners: np.ndarray) -> list[dict[str, object]]:
    image_points = corners.reshape(-1, 1, 2)
    candidates = []

    def add(name: str, rvec: np.ndarray, tvec: np.ndarray) -> None:
        rotation, _ = cv2.Rodrigues(rvec)
        pose = Pose(rotation, tvec.reshape(3))
        metrics = reprojection_metrics(pose, intr, object_points, corners)
        candidates.append({"name": name, "pose": pose, **metrics})

    for flag_name in ("SOLVEPNP_IPPE", "SOLVEPNP_ITERATIVE", "SOLVEPNP_SQPNP", "SOLVEPNP_EPNP"):
        if not hasattr(cv2, flag_name):
            continue
        flag = getattr(cv2, flag_name)
        try:
            if flag_name == "SOLVEPNP_IPPE":
                result = cv2.solvePnPGeneric(object_points, image_points, intr.matrix, intr.distortion, flags=flag)
                for idx, (rvec, tvec) in enumerate(zip(result[1], result[2])):
                    add(f"{flag_name}_{idx}", rvec, tvec)
            else:
                ok, rvec, tvec = cv2.solvePnP(object_points, image_points, intr.matrix, intr.distortion, flags=flag)
                if ok:
                    add(flag_name, rvec, tvec)
        except cv2.error:
            continue
    if not candidates:
        raise RuntimeError("No solvePnP candidate")
    return candidates


def all_points_in_front(pose: Pose, object_points: np.ndarray) -> bool:
    points_camera = object_points @ pose.rotation.T + pose.translation
    return bool(np.all(points_camera[:, 2] > 0.0))


def reprojection_metrics(pose: Pose, intr: Intrinsics, object_points: np.ndarray, corners: np.ndarray) -> dict[str, float]:
    rvec, _ = cv2.Rodrigues(pose.rotation)
    projected, _ = cv2.projectPoints(object_points, rvec, pose.translation.reshape(3, 1), intr.matrix, intr.distortion)
    errors = np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)
    return {
        "rmse_px": float(math.sqrt(np.mean(errors**2))),
        "mean_px": float(np.mean(errors)),
        "max_px": float(np.max(errors)),
    }


def save_camera_files(
    output_dir: Path,
    camera_id: int,
    date: str,
    intr: Intrinsics,
    selected: dict[str, object],
    detection: Detection,
) -> None:
    pose: Pose = selected["pose"]
    rt = np.eye(4, dtype=float)
    rt[:3, :3] = pose.rotation
    rt[:3, 3] = pose.translation
    np.savetxt(output_dir / f"R{camera_id}.txt", pose.rotation, fmt="%.12f")
    np.savetxt(output_dir / f"T{camera_id}.txt", pose.translation.reshape(1, 3), fmt="%.12f")
    np.savetxt(output_dir / f"RT{camera_id}.txt", rt, fmt="%.12f")
    np.savetxt(output_dir / f"corners_camera{camera_id}.csv", detection.corners, delimiter=",", fmt="%.8f")
    payload = {
        "date": date,
        "camera": camera_id,
        "image_path": str(detection.image_path),
        "detection_method": detection.method,
        "roi": list(detection.roi),
        "selected_candidate": selected["name"],
        "selected_rmse_px": selected["rmse_px"],
        "selected_mean_px": selected["mean_px"],
        "selected_max_px": selected["max_px"],
        "selected_all_points_in_front": selected["all_points_in_front"],
        "rotation_world_to_camera": pose.rotation.tolist(),
        "translation_world_to_camera": pose.translation.tolist(),
        "intrinsic_matrix": intr.matrix.tolist(),
        "distortion": intr.distortion.tolist(),
    }
    (output_dir / f"camera{camera_id}_world_to_camera.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def draw_selected_overlay(image, output_path: Path, camera_id: int, selected, intr: Intrinsics, object_points, detection: Detection) -> None:
    canvas = image.copy()
    projected = project(selected["pose"], intr, object_points)
    for idx, (proj, corner) in enumerate(zip(projected, detection.corners)):
        cv2.line(canvas, point(proj), point(corner), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, point(corner), 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, point(proj), 3, (0, 0, 255), -1, cv2.LINE_AA)
        if idx in {0, 7, 32, 39}:
            cv2.putText(canvas, str(idx), (point(corner)[0] + 4, point(corner)[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(canvas, f"cam{camera_id} selected PnP red / detected green rmse={selected['rmse_px']:.3f}px", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.putText(canvas, detection.image_path.name, (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 1)
    cv2.imwrite(str(output_path), canvas)


def project(pose: Pose, intr: Intrinsics, object_points: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(pose.rotation)
    projected, _ = cv2.projectPoints(object_points, rvec, pose.translation.reshape(3, 1), intr.matrix, intr.distortion)
    return projected.reshape(-1, 2)


def image_timestamp(path: Path) -> float:
    value = _parse_hhmmss_timestamp_seconds(path)
    if value is None:
        raise ValueError(f"Invalid HHMMSS timestamp: {path}")
    return value


def timestamp_distance(left: float, right: float) -> float:
    difference = abs(left - right)
    return min(difference, 86400.0 - difference)


def publish_candidate(project_root: Path, candidate_root: Path, date: str, review_path: Path) -> Path:
    output_dir = candidate_directory(project_root, candidate_root, date, create=False)
    candidate_path = output_dir / f"{date}.json"
    candidate = validate_date_payload(json.loads(candidate_path.read_text(encoding="utf-8")), date)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    digest = sha256(candidate_path)
    if manifest.get("date") != date or manifest.get("candidate_sha256") != digest:
        raise ValueError("Candidate no longer matches its build manifest")
    rows = manifest.get("rows", [])
    if (manifest.get("status") != "candidate_requires_human_review"
            or len(rows) != 4 or {row.get("camera") for row in rows} != set(CAMERA_IDS)
            or any(row.get("status") != "ok" or row.get("selected_all_points_in_front") is not True for row in rows)
            or not manifest.get("sources")):
        raise ValueError("Complete four-camera candidate build proof is required")
    object_points = checkerboard_object_points()
    for camera in candidate["cameras"].values():
        if not all_points_in_front(Pose(np.asarray(camera["R"]), np.asarray(camera["t"])), object_points):
            raise ValueError("Candidate checkerboard must be entirely in front of all four cameras")
    if review.get("date") != date or review.get("candidate_sha256") != digest:
        raise ValueError("Review must identify this exact date and candidate SHA-256")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("Human reviewer is required")
    for field in ("human_reviewed", "camera_directions_confirmed", "body0_mapping_confirmed", "four_camera_overlay_confirmed"):
        if review.get(field) is not True:
            raise ValueError(f"Human confirmation required: {field}")
    if not review.get("evidence"):
        raise ValueError("Review evidence paths are required")
    evidence = []
    for value in review["evidence"]:
        path = Path(value)
        if not path.is_absolute():
            path = project_root / path
        evidence.append({"path": str(path.resolve()), "sha256": sha256(path)})
    for source in manifest["sources"]:
        if sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Candidate source changed: {source['path']}")
    destination = date_json_path(project_root, date)
    if destination.exists():
        raise FileExistsError(f"Accepted date JSON already exists; publication never overwrites: {destination}")
    validate_output_path(destination, project_root)
    # Evidence remains in processed; dataset receives only runtime parameters.
    with (output_dir / "acceptance.json").open("x", encoding="utf-8") as handle:
        json.dump({"review": review, "evidence": evidence, "candidate_sha256": digest}, handle, indent=2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(candidate, handle, indent=2)
    return destination


def point(value: np.ndarray) -> tuple[int, int]:
    return int(round(float(value[0]))), int(round(float(value[1])))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
