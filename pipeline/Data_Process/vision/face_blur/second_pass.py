"""Revisit tracked first-pass skips with same-frame detection and part evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np

from .image_ops import decode_jpeg, decode_person_mask, pixel_box
from .inference import (
    Box,
    FrameDiagnostics,
    FrameResult,
    InferenceConfig,
    _candidate,
    _face_geometry,
    _person_box,
    _render_candidate,
)
from .models import FACE_PART_IDS, Detection, FaceModels


_DETECTOR_RETRY_REASONS = ("no_face_detection", "detector_confidence_low")
_SEGMENTATION_RETRY_REASONS = (
    "face_parts_overlap_low", "face_parts_fragmented", "too_few_distinct_covered_features", "facial_entity_unconfirmed",
)
_FEATURE_NAMES = ("left_eye", "right_eye", "nose", "mouth")
_FEATURE_COVERAGE = (0.30, 0.30, 0.24, 0.24)


@dataclass(frozen=True)
class SecondPassConfig(InferenceConfig):
    fallback_segmentation_model: str | None = None
    retry_detector_input_size: int = 960

    def __post_init__(self):
        super().__post_init__()
        if self.retry_detector_input_size <= self.detector_input_size or self.retry_detector_input_size % 32:
            raise ValueError("The retry detector resolution must be larger and divisible by 32")


class SecondPassModels(FaceModels):
    def __init__(self, config: SecondPassConfig, device: int, *, profile_prefix: str | None = None):
        # The official graph declares 640 output lengths even with dynamic input.
        # _SCRFD validates all nine runtime lengths, including the larger size.
        super().__init__(config, device, profile_prefix=profile_prefix, detector_log_severity=3)
        self.fallback_path = config.fallback_segmentation_model
        self.fallback = None

    def detect_at(self, rgb: np.ndarray, threshold: float, side: int) -> list[Detection]:
        return self.detector.detect(rgb, threshold, side=side)

    def segment_fallback(self, rgb: np.ndarray) -> np.ndarray:
        if self.fallback_path is None:
            raise RuntimeError("No second-pass fallback segmenter was configured")
        if self.fallback is None:
            # Upload downcast parameters without first allocating a float32 copy on the GPU.
            self.fallback = self.torch.jit.load(self.fallback_path, map_location="cpu").eval()
            self.fallback = self.fallback.to(dtype=self.segment_dtype).to(self.device)
        return self._segment(rgb, self.fallback)


def _feature_count(detection: Detection, features: dict) -> tuple[bool, dict]:
    """Count distinct reliable feature neighborhoods with actual mask support."""
    points = detection.landmarks
    centers = np.vstack((points[:3], points[3:].mean(axis=0)))
    covered, uncovered, not_assessable = [], [], []
    for index, (name, threshold) in enumerate(zip(_FEATURE_NAMES, _FEATURE_COVERAGE, strict=True)):
        audit = features.get(name)
        if audit is None or not audit["exposed"]:
            not_assessable.append(name)
        elif audit["coverage"] >= threshold:
            covered.append(index)
        else:
            uncovered.append(name)
    x1, y1, x2, y2 = detection.box
    minimum_separation = max(2.0, 0.12 * min(x2 - x1, y2 - y1))
    distinct_pair = next(
        ((a, b) for a, b in combinations(covered, 2)
         if np.linalg.norm(centers[a] - centers[b]) >= minimum_separation),
        (),
    )
    covered_regions = [_FEATURE_NAMES[index] for index in covered]
    entity_evidence = []
    supported_nose = "nose" in covered_regions
    if supported_nose:
        entity_evidence.append("supported_nose")
    mouth = features.get("mouth", {})
    supported_mouth_parts = (
        "mouth" in covered_regions and mouth.get("mouth_part_pixels", 0) >= 2
        and mouth["mouth_part_coverage"] >= 0.06
    )
    if supported_mouth_parts:
        entity_evidence.append("supported_mouth_parts")
    separated_eyes = (
        0 in covered and 1 in covered
        and np.linalg.norm(centers[1] - centers[0]) >= max(2.0, 0.18 * (x2 - x1))
    )
    if separated_eyes:
        entity_evidence.append("separated_eyes")
    reason = None
    if not distinct_pair:
        reason = "too_few_distinct_covered_features"
    elif not (supported_mouth_parts or (supported_nose and separated_eyes)):
        # Face/neck labels can cover clustered landmarks on the side or back of the head.
        reason = "facial_entity_unconfirmed"
    return reason is None, {
        "covered_feature_regions": covered_regions,
        "uncovered_visible_feature_regions": uncovered,
        "unassessable_feature_regions": not_assessable,
        "distinct_covered_pair": [_FEATURE_NAMES[index] for index in distinct_pair],
        "partial_feature_coverage": bool(uncovered),
        "feature_region_evidence": features,
        "facial_entity_evidence": entity_evidence,
        "feature_reject_reason": reason,
    }


def _head_shoulders_box(person_mask: np.ndarray) -> Box:
    height, width = person_mask.shape
    bottom = math.ceil(0.62 * height)
    xlo, ylo, span, _ = cv2.boundingRect(person_mask[:bottom])
    if span == 0:
        return 0, 0, width, bottom
    xpad = 0.18 * span
    return pixel_box(
        (xlo - xpad, ylo - 0.14 * bottom, xlo + span + xpad, bottom), width, height,
    )


def _detect_crop(
    models: SecondPassModels, image: np.ndarray, box: Box, threshold: float, side: int,
) -> list[Detection]:
    x1, y1, x2, y2 = box
    found = models.detect_at(image[y1:y2, x1:x2], threshold, side)
    if x1 == y1 == 0:
        return found
    offsets = (x1, y1, x1, y1)
    point_offset = np.array([x1, y1], dtype=np.float32)
    return [
        Detection(
            tuple(value + delta for value, delta in zip(row.box, offsets, strict=True)),
            row.score,
            row.landmarks + point_offset if row.landmarks is not None else None,
        )
        for row in found
    ]


def _detection_stages(person_mask: np.ndarray, config: SecondPassConfig, prior_reason: str | None):
    full = (0, 0, person_mask.shape[1], person_mask.shape[0])
    if prior_reason not in _DETECTOR_RETRY_REASONS:
        yield "person_640", full, config.detector_input_size
    if prior_reason is None or prior_reason in _DETECTOR_RETRY_REASONS:
        yield "person_multiscale", full, config.retry_detector_input_size
        yield "head_shoulders_multiscale", _head_shoulders_box(person_mask), config.retry_detector_input_size


def _evaluate_parts(usable, person_mask, labels, config, diagnostics):
    if labels.shape != person_mask.shape or labels.dtype != np.uint8:
        raise RuntimeError(f"Sapiens labels do not map to the person crop: {labels.shape} {labels.dtype}")
    face_parts = np.isin(labels, FACE_PART_IDS)
    total_person_pixels = cv2.countNonZero(person_mask)
    accepted, rejected, audits = [], [], []
    for detection, geometry in usable:
        audit = {} if diagnostics else None
        candidate, reason = _candidate(
            detection, face_parts, person_mask, labels, total_person_pixels, config, audit,
            geometry=geometry, feature_policy=_feature_count,
        )
        if diagnostics:
            audits.append({"score": detection.score, "reason": reason, "features": audit})
        if candidate is None:
            rejected.append(reason)
        else:
            accepted.append((candidate, detection))
    return accepted, rejected, audits


def _support_gradients(image: np.ndarray, box: Box):
    left, top, right, bottom = box
    halo_left, halo_top = max(0, left - 1), max(0, top - 1)
    halo = image[halo_top:bottom + 1, halo_left:right + 1]
    gray = cv2.cvtColor(halo, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    interior = np.s_[top - halo_top:bottom - halo_top, left - halo_left:right - halo_left]
    return gray[interior], gx[interior], gy[interior]


def _support_visibility(image: np.ndarray, box: Box, support: np.ndarray) -> tuple[float, float]:
    """Measure original luminance and texture within the final face support."""
    gray, gx, gy = _support_gradients(image, box)
    gradient = np.hypot(gx[support], gy[support])
    return float(np.percentile(gray[support], 85)), float(np.percentile(gradient, 80))


def _localized_feature_visibility(
    image: np.ndarray, box: Box, support: np.ndarray, detection: Detection, covered_regions: list[str],
    *, detection_origin: tuple[int, int] = (0, 0),
) -> tuple[list[str], dict]:
    """Require two separate anatomical regions with detail in the covered pixels."""
    left, top, right, bottom = box
    gray, gx, gy = _support_gradients(image, box)
    points = detection.landmarks
    mouth = points[3:].mean(axis=0)
    axis = mouth - points[:2].mean(axis=0)
    axis /= np.linalg.norm(axis)
    centers = np.vstack((points[:3], mouth))
    x1, y1, x2, y2 = detection.box
    short_side = min(x2 - x1, y2 - y1)
    radius = max(2.0, min(8.0, 0.10 * short_side))
    yy, xx = np.ogrid[:support.shape[0], :support.shape[1]]
    verified = []
    evidence = {}
    for index, (name, (x, y)) in enumerate(zip(_FEATURE_NAMES, centers, strict=True)):
        if name not in covered_regions:
            continue
        x = x + detection_origin[0] - left
        y = y + detection_origin[1] - top
        region = support & ((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= radius ** 2)
        count = int(np.count_nonzero(region))
        evidence[name] = {"supported_pixels": count, "verified": False}
        if count < 4:
            continue
        low, high = np.percentile(gray[region], (10, 90))
        contrast = float(high - low)
        dx, dy = gx[region], gy[region]
        axis_gradient = float(np.percentile(np.abs(dx * axis[0] + dy * axis[1]), 80))
        xx_moment, xy_moment, yy_moment = np.mean(dx * dx), np.mean(dx * dy), np.mean(dy * dy)
        eigen_minimum = (xx_moment + yy_moment - math.hypot(xx_moment - yy_moment, 2 * xy_moment)) / 2
        weak_direction_rms = math.sqrt(max(0.0, eigen_minimum))
        if name == "nose":
            resolved = contrast >= 16.0 and weak_direction_rms >= 3.0
        elif name == "mouth":
            resolved = contrast >= 12.0 and axis_gradient >= 3.5
        else:
            # A directional streak across the eye can resemble its contour.
            resolved = contrast >= 16.0 and axis_gradient >= 4.0 and weak_direction_rms >= 3.0
        evidence[name].update({
            "contrast_p90_minus_p10": contrast, "axis_sobel_p80": axis_gradient,
            "weak_direction_gradient_rms": weak_direction_rms, "verified": resolved,
        })
        if resolved:
            verified.append(index)
    # Correlated left/right eyeglass edges count as one eye region.
    separation = max(2.0, 0.12 * short_side)
    pair = next(
        ((a, b) for a, b in combinations(verified, 2)
         if b >= 2 and np.linalg.norm(centers[a] - centers[b]) >= separation),
        (),
    )
    return [_FEATURE_NAMES[index] for index in pair], evidence


def process_frame(
    models: SecondPassModels,
    jpeg_bytes: bytes,
    mask_bytes: bytes,
    bbox_xyxy_normalized,
    config: SecondPassConfig,
    *,
    diagnostics: bool = False,
    prior_skip_reason: str | None = None,
) -> FrameResult:
    """Return a replacement or a skip using only the current image and annotations."""
    started = perf_counter()
    image, source_encoding = decode_jpeg(jpeg_bytes)
    height, width = image.shape[:2]
    person = decode_person_mask(mask_bytes, (height, width))
    person_box = _person_box(bbox_xyxy_normalized, width, height, config.person_margin)
    left, top, right, bottom = person_box
    person_crop = image[top:bottom, left:right]
    person_mask = person[top:bottom, left:right]
    decoded_at = perf_counter()
    metrics = {
        "input_format": "JPEG",
        "input_size": [width, height],
        "input_bytes": len(jpeg_bytes),
        "input_jpeg_subsampling": source_encoding.subsampling,
        "prior_skip_reason": prior_skip_reason,
        "person_crop_xyxy": list(person_box),
        "decode_seconds": decoded_at - started,
        "detector_source": None,
        "segmentation_source": None,
    }
    attempts = []
    detections = []
    usable = []
    best_geometry_failure = None
    for source, crop_box, side in _detection_stages(person_mask, config, prior_skip_reason):
        proposals = _detect_crop(models, person_crop, crop_box, config.detector_threshold, side)
        detections.extend(proposals)
        geometry_failures = []
        for detection in proposals:
            if detection.score < config.confirmation_threshold:
                continue
            geometry, reason = _face_geometry(detection, person_mask, config)
            if geometry is None:
                geometry_failures.append(reason)
                if best_geometry_failure is None or detection.score > best_geometry_failure[0]:
                    best_geometry_failure = (detection.score, reason)
            else:
                usable.append((detection, geometry))
        attempts.append({
            "source": source, "input_side": side, "crop_in_person_roi": list(crop_box),
            "proposals": len(proposals), "max_score": max((row.score for row in proposals), default=None),
            "geometry_pass": len(usable), "geometry_rejections": geometry_failures,
        })
        if usable:
            metrics["detector_source"] = source
            break
    detected_at = perf_counter()
    metrics.update({
        "detection_count": len(detections),
        "detector_attempts": attempts,
        "detector_seconds": detected_at - decoded_at,
        "detector_scores": [detection.score for detection in detections],
    })
    detail = FrameDiagnostics(person_box, detections, None) if diagnostics else None
    if not usable:
        reason = best_geometry_failure[1] if best_geometry_failure else (
            "detector_confidence_low" if detections else "no_face_detection"
        )
        return FrameResult(None, reason, metrics, detail)

    labels = models.segment(person_crop)
    accepted, rejected, audits = _evaluate_parts(usable, person_mask, labels, config, diagnostics)
    parts_attempts = [{"source": "sapiens_lite_0_3b", "rejections": rejected, "accepted": len(accepted)}]
    metrics["segmentation_source"] = "sapiens_lite_0_3b"
    if not accepted and config.fallback_segmentation_model and any(
        reason in _SEGMENTATION_RETRY_REASONS for reason in rejected
    ):
        labels = models.segment_fallback(person_crop)
        accepted, rejected, audits = _evaluate_parts(usable, person_mask, labels, config, diagnostics)
        metrics["segmentation_source"] = "sapiens_lite_0_6b"
        parts_attempts.append({"source": "sapiens_lite_0_6b", "rejections": rejected, "accepted": len(accepted)})
    metrics.update({
        "segmentation_attempts": parts_attempts,
        "segmentation_seconds": perf_counter() - detected_at,
        "candidate_rejections": rejected,
    })
    if diagnostics:
        metrics["detector_landmark_feature_checks"] = audits
        detail = FrameDiagnostics(person_box, detections, labels)
    if not accepted:
        return FrameResult(None, rejected[0], metrics, detail)
    accepted.sort(key=lambda item: item[0].rank, reverse=True)
    if len(accepted) > 1 and accepted[0][0].rank - accepted[1][0].rank < config.min_candidate_lead:
        return FrameResult(None, "ambiguous_person_face", metrics, detail)
    preferred, detection = accepted[0]
    bx1, by1, bx2, by2 = preferred.box
    face_box = (left + bx1, top + by1, left + bx2, top + by2)
    gray_p85, gradient_p80 = _support_visibility(image, face_box, preferred.support)
    metrics.update(face_support_gray_p85=gray_p85, face_support_sobel_p80=gradient_p80)
    if gray_p85 < 32 and gradient_p80 < 5.0:
        metrics.update(preferred.metrics)
        return FrameResult(None, "face_support_low_visibility", metrics, detail)
    pair, evidence = _localized_feature_visibility(
        image, face_box, preferred.support, detection, preferred.metrics["covered_feature_regions"],
        detection_origin=(left, top),
    )
    metrics.update(resolvable_feature_pair=pair, localized_feature_evidence=evidence)
    if not pair:
        metrics.update(preferred.metrics)
        return FrameResult(None, "too_few_resolvable_face_regions", metrics, detail)
    return _render_candidate(image, source_encoding, preferred, person_box, metrics, config, detail)
