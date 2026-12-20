"""Quality-control metric rows for marker removal."""

from __future__ import annotations

import cv2
import numpy as np

from .config import RemovalConfig


def qc_row(
    session: str,
    camera_id: int,
    visual_frame: int,
    image: np.ndarray,
    repair_mask: np.ndarray,
    removed: np.ndarray,
    projection_stats: dict[str, object],
    flags: set[str],
    config: RemovalConfig,
) -> dict[str, object]:
    mask_area = int(np.count_nonzero(repair_mask))
    before_ratio = bright_ratio(image, repair_mask, config.bright_threshold)
    bright_after = bright_ratio(removed, repair_mask, config.bright_threshold) if mask_area else 0.0
    residual = residual_score(before_ratio, bright_after)
    if mask_area and bright_after >= config.high_residual_threshold:
        flags.add("high_residual")

    return {
        "session": session,
        "camera": camera_id,
        "visual_frame": visual_frame,
        "mask_area_px": mask_area,
        "valid_projected_marker_count": int(projection_stats["valid_projected_marker_count"]),
        "markers_inside_human_mask_count": int(projection_stats["markers_inside_human_mask_count"]),
        "edge_projected_marker_count": int(projection_stats["edge_projected_marker_count"]),
        "bright_ratio_after": f"{bright_after:.8f}",
        "residual_score": f"{residual:.8f}",
        "qc_flag": ";".join(sorted(flags)) if flags else "ok",
    }


def bright_ratio(image: np.ndarray, mask: np.ndarray, threshold: int) -> float:
    area = int(np.count_nonzero(mask))
    if area == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bright = gray >= int(threshold)
    return float(np.count_nonzero(np.logical_and(bright, mask > 0)) / area)


def residual_score(before: float, after: float) -> float:
    if before <= 1e-9:
        return float(after)
    return float(after / before)
