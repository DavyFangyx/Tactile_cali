"""Repair mask generation for projected markers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import MarkerRemovalMethod, RemovalConfig


@dataclass(frozen=True)
class LocalMarkerThresholds:
    """Brightness/color thresholds for one camera's projected-marker neighbourhoods."""

    seed_gray_threshold: int
    seed_hsv_value_threshold: int
    support_gray_threshold: int
    support_hsv_value_threshold: int
    max_chroma: int


def build_repair_mask(
    session: str,
    camera_id: int,
    visual_frame: int,
    mocap_frame: float,
    image_path: Path,
    image: np.ndarray,
    image_shape: tuple[int, int],
    marker_ids: tuple[int, ...],
    marker_names: tuple[str, ...],
    valid: np.ndarray,
    camera_depth: np.ndarray,
    projected: np.ndarray,
    human_mask: np.ndarray | None,
    config: RemovalConfig,
) -> tuple[np.ndarray, dict[str, object], list[dict[str, object]]]:
    height, width = image_shape
    raw_mask = np.zeros((height, width), dtype=np.uint8)
    dark_head_shoulder_raw_mask = np.zeros((height, width), dtype=np.uint8)
    human_limit = ((human_mask > 0).astype(np.uint8) * 255 if human_mask is not None
                   else np.zeros((height, width), dtype=np.uint8))

    marker_thresholds = method_local_marker_thresholds(config.method)

    rows: list[dict[str, object]] = []
    valid_projected = 0
    inside_human = 0
    edge_projected = 0
    any_projected_outside = False
    distance_to_human = None
    if human_mask is not None:
        distance_to_human = cv2.distanceTransform((human_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)

    for marker_id, marker, is_valid, depth, point in zip(
        marker_ids,
        marker_names,
        valid,
        camera_depth,
        projected,
        strict=True,
    ):
        finite = bool(is_valid and np.all(np.isfinite(point)))
        u = float(point[0]) if finite else np.nan
        v = float(point[1]) if finite else np.nan
        in_image = finite and 0 <= u < width and 0 <= v < height
        marker_inside_human = False
        human_distance = np.nan
        edge_marker = False
        if finite and not in_image:
            any_projected_outside = True
        if in_image:
            valid_projected += 1
            ui = min(max(int(round(u)), 0), width - 1)
            vi = min(max(int(round(v)), 0), height - 1)
            marker_inside_human = bool(human_limit[vi, ui] > 0) if human_mask is not None else False
            if distance_to_human is not None:
                human_distance = float(distance_to_human[vi, ui]) if human_mask[vi, ui] > 0 else -1.0
                edge_marker = human_distance < 0 or human_distance <= config.edge_distance_px
            if edge_marker:
                edge_projected += 1
            if marker_inside_human:
                inside_human += 1
            marker_uses_dark_prior = is_dark_head_shoulder_marker(marker)
            marker_limit = human_limit
            marker_seed = np.zeros_like(raw_mask)
            projection_radius = config.method.projection_radius_px
            cv2.circle(marker_seed, (ui, vi), projection_radius, 255, thickness=-1)
            marker_seed = cv2.bitwise_and(marker_seed, marker_limit)
            target_mask = raw_mask
            target_mask = cv2.bitwise_or(target_mask, marker_seed)
            if marker_uses_dark_prior:
                dark_head_shoulder_raw_mask = cv2.bitwise_or(dark_head_shoulder_raw_mask, marker_seed)
            bright_component = local_bright_marker_mask(
                image,
                marker_limit,
                ui,
                vi,
                config,
                thresholds=marker_thresholds,
            )
            if bright_component is not None:
                target_mask = cv2.bitwise_or(target_mask, bright_component)
                if marker_uses_dark_prior:
                    dark_head_shoulder_raw_mask = cv2.bitwise_or(dark_head_shoulder_raw_mask, bright_component)
            # Method 1 may append at most one nearest, neutral-bright component
            # from the fixed 25 px offset neighbourhood.
            offset_component, offset_distance = nearest_offset_bright_component_mask(
                image,
                marker_limit,
                ui,
                vi,
                config,
                marker_thresholds,
            )
            if offset_component is not None:
                target_mask = cv2.bitwise_or(target_mask, offset_component)
                if marker_uses_dark_prior:
                    dark_head_shoulder_raw_mask = cv2.bitwise_or(
                        dark_head_shoulder_raw_mask,
                        offset_component,
                    )
            raw_mask = target_mask
        else:
            offset_component = None
            offset_distance = np.nan
        rows.append(
            {
                "session": session,
                "camera": camera_id,
                "visual_frame": visual_frame,
                "mocap_frame": f"{mocap_frame:.8f}",
                "marker_id": marker_id,
                "marker": marker,
                "valid": int(bool(is_valid)),
                "camera_depth": _fmt(depth) if np.isfinite(depth) else "",
                "positive_depth": int(bool(np.isfinite(depth) and depth > 0)),
                "u": _fmt(u) if finite else "",
                "v": _fmt(v) if finite else "",
                "image_path": str(image_path),
                "in_image": int(bool(in_image)),
                "inside_human_mask": int(marker_inside_human),
                "human_mask_distance_px": _fmt(human_distance) if np.isfinite(human_distance) else "",
                "edge_marker": int(edge_marker),
                "offset_component_selected": int(offset_component is not None),
                "offset_component_min_distance_px": (
                    _fmt(offset_distance) if np.isfinite(offset_distance) else ""
                ),
            }
        )

    repair_mask = cv2.bitwise_and(raw_mask, human_limit)
    dark = cv2.bitwise_and(dark_head_shoulder_raw_mask, human_limit)
    repair_mask[dark > 0] = 128

    flags = []
    if any_projected_outside:
        flags.append("projection_outside_image")

    return (
        repair_mask,
        {
            "valid_projected_marker_count": valid_projected,
            "markers_inside_human_mask_count": inside_human,
            "edge_projected_marker_count": edge_projected,
            "flags": flags,
        },
        rows,
    )


def local_bright_marker_mask(
    image: np.ndarray,
    human_limit: np.ndarray,
    center_x: int,
    center_y: int,
    config: RemovalConfig,
    thresholds: LocalMarkerThresholds | None = None,
) -> np.ndarray | None:
    method = config.method
    if method.local_bright_expand_px <= 0:
        return None

    height, width = image.shape[:2]
    search_radius = max(
        method.projection_radius_px + method.local_bright_expand_px,
        method.projection_radius_px * 3,
    )
    x1 = max(0, center_x - search_radius)
    x2 = min(width, center_x + search_radius + 1)
    y1 = max(0, center_y - search_radius)
    y2 = min(height, center_y + search_radius + 1)
    if x1 >= x2 or y1 >= y2:
        return None

    crop = image[y1:y2, x1:x2]
    thresholds = thresholds or method_local_marker_thresholds(method)
    crop_limit = human_limit[y1:y2, x1:x2] > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv_value = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
    chroma = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    distance_ok = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= search_radius**2
    seed = np.logical_and.reduce((
        gray >= thresholds.seed_gray_threshold,
        hsv_value >= thresholds.seed_hsv_value_threshold,
        chroma <= thresholds.max_chroma,
        crop_limit,
        distance_ok,
    ))
    support = np.logical_and.reduce((
        gray >= thresholds.support_gray_threshold,
        hsv_value >= thresholds.support_hsv_value_threshold,
        chroma <= thresholds.max_chroma,
        crop_limit,
        distance_ok,
    ))
    if not np.any(seed):
        return None

    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(support, dtype=np.uint8)
    core_radius = method.projection_radius_px + method.local_bright_expand_px
    core_ok = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= core_radius**2
    max_area = max(8, int((search_radius * 2 + 1) ** 2 * 0.35))
    for label in range(1, labels_count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area > max_area:
            continue
        if np.any(np.logical_and(component, seed)) and np.any(np.logical_and(component, core_ok)):
            keep[component] = 255
    if not np.any(keep):
        return None

    keep = cv2.dilate(keep, ellipse_kernel(method.local_bright_expand_px), iterations=1)
    full = np.zeros((height, width), dtype=np.uint8)
    full[y1:y2, x1:x2] = keep
    return full


def nearest_offset_bright_component_mask(
    image: np.ndarray,
    human_limit: np.ndarray,
    center_x: int,
    center_y: int,
    config: RemovalConfig,
    thresholds: LocalMarkerThresholds,
) -> tuple[np.ndarray | None, float]:
    """Return at most one formal method-1 offset component for a marker.

    Candidates must contain an appearance-prior seed, intersect the configured
    offset search disk, and remain inside ``human_limit``. Selecting the nearest
    eligible connected component enforces the one-component cap per projected
    session-TRC skeleton marker.
    """

    search_radius = config.method.offset_component_search_radius_px
    if search_radius <= 0:
        return None, np.nan

    height, width = image.shape[:2]
    x1 = max(0, center_x - search_radius)
    x2 = min(width, center_x + search_radius + 1)
    y1 = max(0, center_y - search_radius)
    y2 = min(height, center_y + search_radius + 1)
    if x1 >= x2 or y1 >= y2:
        return None, np.nan

    crop = image[y1:y2, x1:x2]
    crop_limit = human_limit[y1:y2, x1:x2] > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv_value = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
    chroma = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    distance_sq = (xx - center_x) ** 2 + (yy - center_y) ** 2
    search_disk = distance_sq <= search_radius**2
    seed = np.logical_and.reduce((
        gray >= thresholds.seed_gray_threshold,
        hsv_value >= thresholds.seed_hsv_value_threshold,
        chroma <= thresholds.max_chroma,
        crop_limit,
        search_disk,
    ))
    support = np.logical_and.reduce((
        gray >= thresholds.support_gray_threshold,
        hsv_value >= thresholds.support_hsv_value_threshold,
        chroma <= thresholds.max_chroma,
        crop_limit,
        search_disk,
    ))
    if not np.any(seed):
        return None, np.nan

    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    max_area = max(8, int((search_radius * 2 + 1) ** 2 * 0.35))
    candidates: list[tuple[float, int, np.ndarray]] = []
    for label in range(1, labels_count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area > max_area or not np.any(component & seed):
            continue
        minimum_distance = float(np.sqrt(np.min(distance_sq[component])))
        candidates.append((minimum_distance, area, component))
    if not candidates:
        return None, np.nan

    minimum_distance, _area, component = min(candidates, key=lambda item: (item[0], item[1]))
    selected = component.astype(np.uint8) * 255
    if config.method.offset_component_expand_px > 0:
        selected = cv2.dilate(
            selected,
            ellipse_kernel(config.method.offset_component_expand_px),
            iterations=1,
        )
    selected = cv2.bitwise_and(selected, human_limit[y1:y2, x1:x2])
    if not np.any(selected):
        return None, np.nan

    full = np.zeros((height, width), dtype=np.uint8)
    full[y1:y2, x1:x2] = selected
    return full, minimum_distance


def method_local_marker_thresholds(method: MarkerRemovalMethod) -> LocalMarkerThresholds:
    """Return the fixed, distribution-derived local brightness prior for a method."""

    return LocalMarkerThresholds(
        seed_gray_threshold=method.marker_seed_gray_threshold,
        seed_hsv_value_threshold=method.marker_seed_hsv_value_threshold,
        support_gray_threshold=method.marker_support_gray_threshold,
        support_hsv_value_threshold=method.marker_support_hsv_value_threshold,
        max_chroma=method.marker_max_chroma,
    )


def is_dark_head_shoulder_marker(marker: str) -> bool:
    marker_upper = marker.upper()
    if "SHOULD" in marker_upper:
        return True
    if "HEAD" not in marker_upper:
        return False
    return "FHEAD" not in marker_upper


def ellipse_kernel(radius: int) -> np.ndarray:
    size = max(1, int(radius) * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _fmt(value: float) -> str:
    return f"{float(value):.8f}"
