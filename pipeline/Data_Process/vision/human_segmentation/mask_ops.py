"""Mask normalization, selection, and post-processing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .records import DetectionState, MaskCandidate


def choose_subject_detection(
    candidates: list[MaskCandidate],
    image_shape: tuple[int, int],
    state: DetectionState,
    min_area_ratio: float,
    max_area_ratio: float,
) -> tuple[np.ndarray, float, tuple[float, float, float, float]] | None:
    height, width = image_shape
    min_area = int(height * width * min_area_ratio)
    max_area = int(height * width * max_area_ratio)
    scored_candidates = []
    for candidate in candidates:
        mask = normalize_mask(candidate.mask, image_shape)
        area = int(np.count_nonzero(mask))
        if area <= min_area or area >= max_area:
            continue
        continuity = continuity_score(mask, state.previous_mask, state.previous_centroid)
        score = area + continuity + candidate.conf * mask.size * 0.25
        scored_candidates.append((score, mask, candidate.conf, candidate.bbox))
    if not scored_candidates:
        return None
    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    _, mask, conf, bbox = scored_candidates[0]
    return mask, conf, bbox


def normalize_mask(raw_mask: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    mask = np.asarray(raw_mask, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    return (mask > 0.5).astype(np.uint8) * 255


def continuity_score(
    mask: np.ndarray,
    previous_mask: np.ndarray | None,
    previous_centroid: tuple[float, float] | None,
) -> float:
    score = 0.0
    if previous_mask is not None and previous_mask.shape == mask.shape:
        intersection = np.logical_and(mask > 0, previous_mask > 0).sum()
        union = np.logical_or(mask > 0, previous_mask > 0).sum()
        if union:
            score += float(intersection / union) * mask.size
    if previous_centroid is not None:
        centroid = mask_centroid(mask)
        if centroid is not None:
            distance = np.hypot(centroid[0] - previous_centroid[0], centroid[1] - previous_centroid[1])
            score += max(0.0, min(mask.shape) - float(distance))
    return score


def mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    moments = cv2.moments((mask > 0).astype(np.uint8))
    if moments["m00"] == 0:
        return None
    return float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])


def clean_mask(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return mask
    kernel = np.ones((5, 5), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = keep_largest_component(binary)
    binary = fill_holes(binary)
    return binary.astype(np.uint8) * 255


def keep_largest_component(binary: np.ndarray) -> np.ndarray:
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if labels_count <= 1:
        return binary
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest_label).astype(np.uint8)


def fill_holes(binary: np.ndarray) -> np.ndarray:
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    flood = padded.copy()
    mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 1)
    holes = flood == 0
    filled = np.logical_or(padded > 0, holes)
    return filled[1:-1, 1:-1].astype(np.uint8)


def write_empty_mask(path: Path, shape: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = shape
    if not cv2.imwrite(str(path), np.zeros((height, width), dtype=np.uint8)):
        raise OSError(f"Could not write empty mask: {path}")
