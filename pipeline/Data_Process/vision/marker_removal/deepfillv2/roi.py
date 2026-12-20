"""ROI extraction and compositing helpers for local DeepFillv2 inference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RepairROI:
    x1: int
    y1: int
    x2: int
    y2: int
    target_size: int


def repair_rois(mask: np.ndarray, *, pad: int, min_size: int, max_size: int, merge_distance: int) -> list[RepairROI]:
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return []
    labels_count, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    height, width = binary.shape[:2]
    for label in range(1, labels_count):
        if int(stats[label, cv2.CC_STAT_AREA]) <= 0:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        boxes.append((max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)))
    boxes = merge_boxes(boxes, merge_distance, width, height)
    rois: list[RepairROI] = []
    for x1, y1, x2, y2 in boxes:
        side = max(x2 - x1, y2 - y1, min_size)
        side = min(max_size, round_up(side, 8))
        rois.append(RepairROI(x1, y1, x2, y2, side))
    return rois


def merge_boxes(boxes: list[tuple[int, int, int, int]], distance: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    changed = True
    boxes = list(boxes)
    while changed:
        changed = False
        merged: list[tuple[int, int, int, int]] = []
        used = [False] * len(boxes)
        for i, box in enumerate(boxes):
            if used[i]:
                continue
            current = box
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                if boxes_touch(current, boxes[j], distance):
                    current = (
                        max(0, min(current[0], boxes[j][0])),
                        max(0, min(current[1], boxes[j][1])),
                        min(width, max(current[2], boxes[j][2])),
                        min(height, max(current[3], boxes[j][3])),
                    )
                    used[j] = True
                    changed = True
            merged.append(current)
        boxes = merged
    return boxes


def boxes_touch(a: tuple[int, int, int, int], b: tuple[int, int, int, int], distance: int) -> bool:
    return not (
        a[2] + distance < b[0]
        or b[2] + distance < a[0]
        or a[3] + distance < b[1]
        or b[3] + distance < a[1]
    )


def round_up(value: int, multiple: int) -> int:
    return int(((int(value) + multiple - 1) // multiple) * multiple)


def crop_to_square(image: np.ndarray, mask: np.ndarray, roi: RepairROI):
    crop_image = image[roi.y1 : roi.y2, roi.x1 : roi.x2]
    crop_mask = mask[roi.y1 : roi.y2, roi.x1 : roi.x2]
    h, w = crop_image.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    border_mode = cv2.BORDER_REFLECT_101 if h > 1 and w > 1 else cv2.BORDER_REPLICATE
    square_image = cv2.copyMakeBorder(crop_image, top, bottom, left, right, border_mode)
    square_mask = cv2.copyMakeBorder(crop_mask, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    resized_image = cv2.resize(square_image, (roi.target_size, roi.target_size), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(square_mask, (roi.target_size, roi.target_size), interpolation=cv2.INTER_NEAREST)
    return resized_image, resized_mask, (top, bottom, left, right), (h, w, side)


def uncrop_from_square(repaired_square: np.ndarray, pads: tuple[int, int, int, int], shape_info: tuple[int, int, int]) -> np.ndarray:
    h, w, side = shape_info
    resized = cv2.resize(repaired_square, (side, side), interpolation=cv2.INTER_LINEAR)
    top, _bottom, left, _right = pads
    cropped = resized[top : top + h, left : left + w]
    if cropped.shape[:2] != (h, w):
        cropped = cv2.resize(resized, (w, h), interpolation=cv2.INTER_LINEAR)
    return cropped


def blend_roi(
    original: np.ndarray,
    repaired: np.ndarray,
    mask: np.ndarray,
    feather_px: int,
    human_mask: np.ndarray | None = None,
) -> np.ndarray:
    if repaired.size == 0:
        repaired = original.copy()
    if repaired.shape[:2] != original.shape[:2]:
        repaired = cv2.resize(repaired, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
    repaired = harmonize_repaired_components(original, repaired, mask, human_mask)
    alpha = compositing_alpha(original, mask, human_mask)
    if feather_px > 0 and np.any(alpha):
        kernel = max(3, int(feather_px) * 2 + 1)
        if kernel % 2 == 0:
            kernel += 1
        alpha = cv2.GaussianBlur(alpha, (kernel, kernel), 0)
        alpha = np.clip(alpha, 0.0, 1.0)
    alpha = alpha[..., None]
    blended = repaired.astype(np.float32) * alpha + original.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def compositing_alpha(original: np.ndarray, mask: np.ndarray, human_mask: np.ndarray | None) -> np.ndarray:
    alpha = mask > 0
    if human_mask is None:
        return alpha.astype(np.float32)

    human = human_mask > 0
    if human.shape[:2] != alpha.shape[:2]:
        human = cv2.resize(
            human.astype(np.uint8),
            (alpha.shape[1], alpha.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    outside_human_marker = (~human) & (gray >= 90)
    gated = alpha & (human | outside_human_marker)
    return gated.astype(np.float32)


def harmonize_repaired_components(
    original: np.ndarray,
    repaired: np.ndarray,
    mask: np.ndarray,
    human_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Constrain each tiny marker fill to nearby unmasked image color.

    DeepFillv2 is useful for plausible structure, but on small reflective
    markers it can hallucinate colorful high-frequency texture. The marker
    removal target is usually local color continuity, so each connected mask
    component is color-matched to a robust median sampled from its surrounding
    unmasked ring.
    """

    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return repaired

    output = repaired.copy()
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    occupied = binary.astype(bool)
    sample_preference = None
    if human_mask is not None:
        sample_preference = human_mask > 0
        if sample_preference.shape[:2] != binary.shape[:2]:
            sample_preference = cv2.resize(
                sample_preference.astype(np.uint8),
                (binary.shape[1], binary.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

    for label in range(1, labels_count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue

        ring = surrounding_ring(component.astype(np.uint8), occupied, sample_preference)
        if not np.any(ring):
            continue

        samples = original[ring]
        samples = reject_bright_outliers(samples)
        if len(samples) == 0:
            continue

        local_gray = (
            0.114 * samples[:, 0].astype(np.float32)
            + 0.587 * samples[:, 1].astype(np.float32)
            + 0.299 * samples[:, 2].astype(np.float32)
        )
        is_head_shoulder = bool(np.any(mask[component] == 128))
        if is_head_shoulder:
            dark_cutoff = float(np.percentile(local_gray, 40))
            dark_samples = samples[local_gray <= dark_cutoff]
            if len(dark_samples) >= 8:
                samples = dark_samples
                local_gray = (
                    0.114 * samples[:, 0].astype(np.float32)
                    + 0.587 * samples[:, 1].astype(np.float32)
                    + 0.299 * samples[:, 2].astype(np.float32)
                )
        fill_color = np.median(samples.astype(np.float32), axis=0)
        texture = repaired[component].astype(np.float32)
        texture_gray = 0.114 * texture[:, 0] + 0.587 * texture[:, 1] + 0.299 * texture[:, 2]
        if is_head_shoulder:
            detail_limit = min(3.0, max(1.0, float(np.std(local_gray)) * 0.25))
        else:
            detail_limit = min(10.0, max(2.0, float(np.std(local_gray))))
        gray_detail = np.clip(texture_gray - float(np.mean(texture_gray)), -detail_limit, detail_limit)
        corrected = fill_color[None, :] + gray_detail[:, None]
        output[component] = np.clip(corrected, 0, 255).astype(np.uint8)

    return output


def surrounding_ring(
    component: np.ndarray,
    occupied: np.ndarray,
    sample_preference: np.ndarray | None = None,
) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    current = component.copy()
    for iterations in (4, 8, 12, 20, 32):
        dilated = cv2.dilate(component, kernel, iterations=iterations).astype(bool)
        inner = cv2.dilate(component, kernel, iterations=max(1, iterations // 2)).astype(bool)
        ring = dilated & ~inner & ~occupied
        if sample_preference is not None:
            preferred = ring & sample_preference
            if int(np.count_nonzero(preferred)) >= 16:
                return preferred
        if int(np.count_nonzero(ring)) >= 24:
            return ring
        current = dilated.astype(np.uint8)
    return current.astype(bool) & ~occupied


def reject_bright_outliers(samples: np.ndarray) -> np.ndarray:
    if len(samples) == 0:
        return samples
    gray = (
        0.114 * samples[:, 0].astype(np.float32)
        + 0.587 * samples[:, 1].astype(np.float32)
        + 0.299 * samples[:, 2].astype(np.float32)
    )
    median = float(np.median(gray))
    mad = float(np.median(np.abs(gray - median)))
    threshold = max(30.0, 3.0 * mad)
    keep = gray <= median + threshold
    if int(np.count_nonzero(keep)) < max(8, len(samples) // 5):
        return samples
    return samples[keep]
