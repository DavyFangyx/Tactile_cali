"""Process one physical RGB frame using only its current image and person annotations."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from Data_Process.dataset_maintenance.metadata import check_bbox

from .image_ops import compose_blur, decode_jpeg, decode_person_mask, encode_jpeg, jpeg_outside_metrics, pixel_box
from .models import FACE_PART_IDS, Detection, FaceModels


Box = tuple[int, int, int, int]
# Apparel, hair, hands, upper/lower arms, and upper clothing in Goliath.
_OCCLUDING_PARTS = (1, 3, 5, 6, 10, 14, 15, 19, 22)


@dataclass(frozen=True)
class InferenceConfig:
    segmentation_model: str
    detector_model: str
    segmentation_precision: str = "tf32"
    segmentation_resize: str = "letterbox"
    detector_input_size: int = 640
    detector_threshold: float = 0.23
    confirmation_threshold: float = 0.55
    detector_retry_top_fraction: float = 0.55
    person_margin: float = 0.12
    face_side_margin: float = 0.06
    face_top_margin: float = 0.07
    chin_mouth_extension: float = 0.30
    min_face_side_px: int = 12
    min_person_fraction: float = 0.45
    min_face_fraction: float = 0.26
    max_face_person_fraction: float = 0.22
    min_candidate_lead: float = 0.10
    blur_sigma_fraction: float = 0.24
    feather_fraction: float = 0.045
    jpeg_mode: str = "preserve"
    jpeg_quality: int = 95
    jpeg_optimize: bool = True

    def __post_init__(self):
        if self.segmentation_precision not in ("float32", "tf32", "bf16"):
            raise ValueError("Unsupported Sapiens precision")
        if self.segmentation_resize not in ("stretch", "letterbox"):
            raise ValueError("Unsupported Sapiens resize")
        if self.detector_input_size < 128 or self.detector_input_size % 32:
            raise ValueError("SCRFD input size must be a multiple of 32 and at least 128")
        thresholds = (
            self.detector_threshold, self.detector_retry_top_fraction, self.min_person_fraction,
            self.min_face_fraction, self.max_face_person_fraction, self.min_candidate_lead,
        )
        if any(not 0 < value < 1 for value in thresholds):
            raise ValueError("Expected fractions and scores strictly between 0 and 1")
        if not self.detector_threshold <= self.confirmation_threshold < 1:
            raise ValueError("Confirmation must be at least as strict as detector proposals")
        margins = (self.person_margin, self.face_top_margin, self.face_side_margin)
        if any(not 0 <= margin < 1 for margin in margins) or self.min_face_side_px < 1:
            raise ValueError("Invalid face or person geometry configuration")
        if not 0 < self.chin_mouth_extension < 1 or not 0 < self.blur_sigma_fraction < 1 or not 0 < self.feather_fraction < 1:
            raise ValueError("Invalid chin, Gaussian or feather configuration")
        if self.jpeg_mode not in ("preserve", "quality") or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("Invalid JPEG encoding configuration")


@dataclass(frozen=True)
class FrameDiagnostics:
    person_box: Box
    detections: list[Detection]
    labels: np.ndarray | None
    mask_box: Box | None = None
    final_mask: np.ndarray | None = None
    preencode_rgb: np.ndarray | None = None


@dataclass(frozen=True)
class FrameResult:
    jpeg_bytes: bytes | None
    skip_reason: str | None
    metrics: dict
    diagnostics: FrameDiagnostics | None = None


@dataclass(frozen=True)
class _Candidate:
    box: Box
    support: np.ndarray
    rank: float
    metrics: dict


@dataclass(frozen=True)
class _FaceGeometry:
    box: Box
    person_fraction: float
    above_chin: np.ndarray


def _person_box(bbox, width: int, height: int, margin: float) -> Box:
    coords = list(bbox)
    check_bbox(coords, "face-blur frame")
    x1, y1, x2, y2 = coords
    pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
    return pixel_box(
        ((x1 - pad_x) * width, (y1 - pad_y) * height, (x2 + pad_x) * width, (y2 + pad_y) * height),
        width, height,
    )


def _chin_constraint(detection: Detection, box: Box, extension: float) -> np.ndarray | None:
    """Use valid facial geometry to keep pixels above a mouth-relative boundary."""
    points = detection.landmarks
    if points is None or points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    x1, y1, x2, y2 = detection.box
    box_height, box_width = y2 - y1, x2 - x1
    eyes = points[:2].mean(axis=0)
    nose = points[2]
    mouth = points[3:].mean(axis=0)
    direction = mouth - eyes
    length = float(np.linalg.norm(direction))
    points_within_box = (
        x1 - 0.07 * box_width <= eyes[0] <= x2 + 0.07 * box_width and y1 <= eyes[1] <= y2
        and x1 <= nose[0] <= x2 and y1 <= nose[1] <= y2
        and x1 <= mouth[0] <= x2 and y1 <= mouth[1] <= y2
    )
    if not points_within_box or length < 0.18 * box_height or direction[1] < 0.67 * length:
        return None
    unit = direction / length
    if not -0.02 <= float((nose - eyes) @ unit) / length <= 1.02:
        return None
    left, top, right, bottom = box
    yy, xx = np.ogrid[top:bottom, left:right]
    projection = (xx + 0.5 - mouth[0]) * unit[0] + (yy + 0.5 - mouth[1]) * unit[1]
    return projection <= extension * box_height


def _covered_features(
    detection: Detection,
    box: Box,
    support: np.ndarray,
    labels: np.ndarray,
    person: np.ndarray,
    *,
    include_mouth_parts: bool = False,
) -> tuple[bool, dict]:
    """Reject a partial mask that misses clearly exposed landmark regions."""
    points = detection.landmarks
    x1, y1, x2, y2 = detection.box
    radius = max(2.0, min(8.0, 0.10 * min(x2 - x1, y2 - y1)))
    samples = np.vstack((points[:3], points[3:].mean(axis=0)))
    left, top = box[:2]
    audit = {}
    for name, (x, y) in zip(("left_eye", "right_eye", "nose", "mouth"), samples, strict=True):
        x, y = x - left, y - top
        xlo, ylo, xhi, yhi = pixel_box(
            (x - radius, y - radius, x + radius, y + radius), support.shape[1], support.shape[0],
        )
        yy, xx = np.ogrid[ylo:yhi, xlo:xhi]
        disk = (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= radius ** 2
        if not disk.any():
            continue
        patch = (slice(ylo, yhi), slice(xlo, xhi))
        inside_person = person[patch][disk] != 0
        occluded = np.isin(labels[patch][disk], _OCCLUDING_PARTS)
        audit[name] = {
            "exposed": bool(inside_person.mean() >= 0.70 and occluded.mean() < 0.50),
            "coverage": float(support[patch][disk].mean()),
        }
        if include_mouth_parts and name == "mouth":
            label_values = labels[patch][disk]
            supported_parts = (label_values >= 23) & (label_values <= 27) & support[patch][disk]
            audit[name]["mouth_part_pixels"] = int(np.count_nonzero(supported_parts))
            audit[name]["mouth_part_coverage"] = float(supported_parts.mean())
    eyes = [audit[name]["coverage"] for name in ("left_eye", "right_eye") if audit.get(name, {}).get("exposed")]
    eye_span = float(np.linalg.norm(points[1] - points[0])) / (x2 - x1)
    eye_coverage = (min(eyes) if eye_span >= 0.32 else max(eyes)) if eyes else 1.0
    nose_or_mouth_uncovered = any(
        audit[name]["exposed"] and audit[name]["coverage"] < 0.24
        for name in ("nose", "mouth") if name in audit
    )
    return eye_coverage >= 0.30 and not nose_or_mouth_uncovered, audit


def _face_geometry(
    detection: Detection, person_mask: np.ndarray, config: InferenceConfig,
) -> tuple[_FaceGeometry | None, str | None]:
    height, width = person_mask.shape
    x1, y1, x2, y2 = detection.box
    face_width, face_height = x2 - x1, y2 - y1
    if min(face_width, face_height) < config.min_face_side_px:
        return None, "face_too_small"
    tight = pixel_box(detection.box, width, height)
    tx1, ty1, tx2, ty2 = tight
    if tx2 - tx1 < config.min_face_side_px or ty2 - ty1 < config.min_face_side_px:
        return None, "face_box_clipped"
    if (tx2 - tx1) * (ty2 - ty1) < 0.72 * face_width * face_height:
        return None, "face_box_clipped"
    owner = cv2.countNonZero(person_mask[ty1:ty2, tx1:tx2]) / ((tx2 - tx1) * (ty2 - ty1))
    if owner < config.min_person_fraction:
        return None, "face_outside_person"
    box = pixel_box(
        (
            x1 - config.face_side_margin * face_width, y1 - config.face_top_margin * face_height,
            x2 + config.face_side_margin * face_width, y2,
        ),
        width, height,
    )
    above_chin = _chin_constraint(detection, box, config.chin_mouth_extension)
    if above_chin is None:
        return None, "face_landmarks_unreliable"
    return _FaceGeometry(box, owner, above_chin), None


def _candidate(
    detection: Detection, face_parts: np.ndarray, person_mask: np.ndarray, labels: np.ndarray,
    total_person_pixels: int, config: InferenceConfig, feature_audit: dict | None,
    *,
    geometry: _FaceGeometry | None = None,
    feature_policy: Callable[[Detection, dict], tuple[bool, dict]] | None = None,
) -> tuple[_Candidate | None, str | None]:
    if geometry is None:
        geometry, reason = _face_geometry(detection, person_mask, config)
        if geometry is None:
            return None, reason
    box, owner = geometry.box, geometry.person_fraction
    left, top, right, bottom = box
    support = face_parts[top:bottom, left:right] & (person_mask[top:bottom, left:right] != 0)
    before_chin = int(np.count_nonzero(support))
    support &= geometry.above_chin
    pixels = int(np.count_nonzero(support))
    parsed_fraction = pixels / support.size
    if parsed_fraction < config.min_face_fraction or pixels < 24:
        return None, "face_parts_overlap_low"
    if pixels > total_person_pixels * config.max_face_person_fraction:
        return None, "face_area_abnormal"

    # Disconnected islands cannot fill gaps from hands, hair, apparel, or objects.
    _, components, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    core_size = int(stats[largest, cv2.CC_STAT_AREA])
    if core_size < 0.78 * pixels:
        return None, "face_parts_fragmented"
    support = components == largest
    covered, features = _covered_features(
        detection, box, support, labels[top:bottom, left:right], person_mask[top:bottom, left:right],
        include_mouth_parts=feature_policy is not None,
    )
    if feature_audit is not None:
        feature_audit.update(features)
    policy_metrics = {}
    if feature_policy is not None:
        strict_coverage = covered
        covered, policy_metrics = feature_policy(detection, features)
        policy_metrics["admitted_by_feature_count"] = covered and not strict_coverage
        if feature_audit is not None:
            feature_audit["round2_feature_policy"] = {
                key: value for key, value in policy_metrics.items() if key != "feature_region_evidence"
            }
    if not covered:
        return None, policy_metrics.get("feature_reject_reason", "exposed_face_features_not_covered")
    rank = 0.48 * detection.score + 0.37 * parsed_fraction + 0.15 * owner
    return _Candidate(box, support, rank, {
        "detector_score": detection.score,
        "person_in_tight_box_fraction": owner,
        "face_in_expanded_box_fraction": parsed_fraction,
        "face_mask_pixels": core_size,
        "chin_pixels_removed": before_chin - pixels,
        "chin_rule": "mouth_landmarks",
        "detector_box_in_person_roi": list(detection.box),
        **policy_metrics,
    }), None


def process_frame(
    models: FaceModels,
    jpeg_bytes: bytes,
    mask_bytes: bytes,
    bbox_xyxy_normalized,
    config: InferenceConfig,
    *,
    diagnostics: bool = False,
) -> FrameResult:
    """Return a validated replacement or a reliable skip; invalid media raises."""
    started = perf_counter()
    image, source_encoding = decode_jpeg(jpeg_bytes)
    height, width = image.shape[:2]
    person = decode_person_mask(mask_bytes, (height, width))
    person_box = _person_box(bbox_xyxy_normalized, width, height, config.person_margin)
    x1, y1, x2, y2 = person_box
    person_crop = image[y1:y2, x1:x2]
    person_mask = person[y1:y2, x1:x2]
    decoded_at = perf_counter()

    detections = models.detect(person_crop, config.detector_threshold)
    retry = not detections
    if retry:
        retry_height = math.ceil(config.detector_retry_top_fraction * person_crop.shape[0])
        if 0 < retry_height < person_crop.shape[0]:
            detections = models.detect(person_crop[:retry_height], config.detector_threshold)
    detected_at = perf_counter()
    metrics = {
        "input_format": "JPEG",
        "input_size": [width, height],
        "input_bytes": len(jpeg_bytes),
        "input_jpeg_subsampling": source_encoding.subsampling,
        "person_crop_xyxy": list(person_box),
        "detection_count": len(detections),
        "detector_top_crop_retry": retry,
        "detector_scores": [detection.score for detection in detections],
        "decode_seconds": decoded_at - started,
        "detector_seconds": detected_at - decoded_at,
    }
    if not detections:
        detail = FrameDiagnostics(person_box, detections, None) if diagnostics else None
        return FrameResult(None, "no_face_detection", metrics, detail)
    reliable_detections = [detection for detection in detections if detection.score >= config.confirmation_threshold]
    if not reliable_detections:
        detail = FrameDiagnostics(person_box, detections, None) if diagnostics else None
        return FrameResult(None, "detector_confidence_low", metrics, detail)

    labels = models.segment(person_crop)
    if labels.shape != person_mask.shape or labels.dtype != np.uint8:
        raise RuntimeError(f"Sapiens labels do not map to the person crop: {labels.shape} {labels.dtype}")
    face_parts = np.isin(labels, FACE_PART_IDS)
    total_person_pixels = cv2.countNonZero(person_mask)
    accepted, rejected = [], []
    feature_checks = []
    for detection in reliable_detections:
        features = {} if diagnostics else None
        candidate, reason = _candidate(detection, face_parts, person_mask, labels, total_person_pixels, config, features)
        if diagnostics:
            feature_checks.append({"score": detection.score, "reason": reason, "features": features})
        if candidate is None:
            rejected.append(reason)
        else:
            accepted.append(candidate)
    metrics["candidate_rejections"] = rejected
    metrics["segmentation_seconds"] = perf_counter() - detected_at
    if diagnostics:
        metrics["detector_landmark_feature_checks"] = feature_checks
        histograms = []
        for detection in detections:
            tx1, ty1, tx2, ty2 = pixel_box(detection.box, person_mask.shape[1], person_mask.shape[0])
            values, counts = np.unique(labels[ty1:ty2, tx1:tx2], return_counts=True)
            histograms.append({int(value): int(count) for value, count in zip(values, counts, strict=True)})
        metrics["sapiens_class_counts_in_detector_boxes"] = histograms
    detail = FrameDiagnostics(person_box, detections, labels) if diagnostics else None
    if not accepted:
        return FrameResult(None, rejected[0], metrics, detail)
    accepted.sort(key=lambda item: item.rank, reverse=True)
    preferred = accepted[0]
    if len(accepted) > 1 and preferred.rank - accepted[1].rank < config.min_candidate_lead:
        return FrameResult(None, "ambiguous_person_face", metrics, detail)
    return _render_candidate(image, source_encoding, preferred, person_box, metrics, config, detail)


def _render_candidate(image, source_encoding, preferred, person_box, metrics, config, detail) -> FrameResult:
    x1, y1 = person_box[:2]
    support = preferred.support
    mask_y, mask_x = np.nonzero(support)
    local_left, local_top = mask_x.min(), mask_y.min()
    local_right, local_bottom = mask_x.max() + 1, mask_y.max() + 1
    support = support[local_top:local_bottom, local_left:local_right]
    left, top, _, _ = preferred.box
    origin = (int(x1 + left + local_left), int(y1 + top + local_top))
    mask_box = (*origin, origin[0] + support.shape[1], origin[1] + support.shape[0])
    metrics.update(preferred.metrics, face_mask_box_xyxy=list(mask_box))
    output, compositing = compose_blur(image, support, origin, config.blur_sigma_fraction, config.feather_fraction)
    metrics.update(compositing)
    if compositing["preencode_inside_changed_pixels"] == 0:
        return FrameResult(None, "face_pixels_unchanged", metrics, detail)

    encode_at = perf_counter()
    candidate, validated, output_encoding = encode_jpeg(
        output, source_encoding, mode=config.jpeg_mode, quality=config.jpeg_quality, optimize=config.jpeg_optimize,
    )
    metrics.update({
        "output_format": "JPEG",
        "output_size": list(validated.shape[1::-1]),
        "output_bytes": len(candidate),
        "jpeg_mode": config.jpeg_mode,
        "jpeg_optimized_huffman": config.jpeg_optimize,
        "jpeg_output_subsampling": output_encoding.subsampling,
        "jpeg_quantization_preserved": output_encoding.quantization == source_encoding.quantization,
        "jpeg_progressive_preserved": output_encoding.progressive == source_encoding.progressive,
        "outside_mask_changed_before_encode": compositing["preencode_outside_changed_pixels"],
        "encode_validate_seconds": perf_counter() - encode_at,
        **jpeg_outside_metrics(image, validated, support, origin),
    })
    if detail is not None:
        detail = FrameDiagnostics(person_box, detail.detections, detail.labels, mask_box, support, output)
    return FrameResult(candidate, None, metrics, detail)
