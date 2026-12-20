"""Segmentation orchestration."""

from __future__ import annotations

from typing import Protocol

import cv2

from .mask_ops import clean_mask, choose_subject_detection, mask_centroid, write_empty_mask
from .records import DetectionState, FrameRecord, MaskCandidate
from .rows import index_row, record_key


class VideoTracker(Protocol):
    def track(self, image_paths: list, *, init_search_frames: int = 0) -> dict[int, list[MaskCandidate]]:
        ...


def segment_camera_sequence(
    tracker: VideoTracker,
    records: list[FrameRecord],
    *,
    resume: bool,
    postprocess: str,
    min_area_ratio: float,
    max_area_ratio: float,
    clip_frame_count: int,
    clip_init_search: int,
    existing_rows: dict | None = None,
) -> list[dict[str, object]]:
    if not records:
        return []

    existing_rows = existing_rows or {}
    rows_by_position: dict[int, dict[str, object]] = {}
    existing_masks = set()
    for position, record in enumerate(records):
        old = existing_rows.get(record_key(record)) if resume else None
        if old is not None:
            for field in ("image_path", "mask_path"):
                if old[field] != str(getattr(record, field)):
                    raise ValueError(f"Resume {field} differs for {record_key(record)}; use a new run directory")
        if resume and record.mask_path.exists():
            if old is None or any(old.get(field) in (None, "") for field in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")):
                raise ValueError(f"Existing mask lacks an indexed bbox for {record_key(record)}; use a new run directory")
            existing_masks.add(position)
            rows_by_position[position] = dict(old)

    state = DetectionState()
    shared_rows = {}  # One PNG per source RGB, even when nearest selection repeats it.
    for clip_start in range(0, len(records), clip_frame_count):
        clip = list(enumerate(records[clip_start : clip_start + clip_frame_count], start=clip_start))
        track_outputs = {}
        if any(position not in existing_masks for position, _ in clip):
            # Replay the original clip, including saved frames: never join gaps.
            track_outputs = tracker.track(
                [record.image_path for _, record in clip],
                init_search_frames=clip_init_search,
            )
        for sequence_index, (position, record) in enumerate(clip):
            if position in existing_masks:
                state.previous_mask = cv2.imread(str(record.mask_path), cv2.IMREAD_GRAYSCALE)
                if state.previous_mask is None:
                    raise ValueError(f"Could not read existing mask: {record.mask_path}")
                state.previous_centroid = mask_centroid(state.previous_mask)
            else:
                if record.mask_path in shared_rows:
                    rows_by_position[position] = {
                        **shared_rows[record.mask_path],
                        "visual_frame": record.visual_frame,
                        "visual_time_s": f"{record.visual_time_s:.8f}",
                    }
                    state.previous_mask = cv2.imread(str(record.mask_path), cv2.IMREAD_GRAYSCALE)
                    state.previous_centroid = mask_centroid(state.previous_mask)
                else:
                    candidates = track_outputs.get(sequence_index, [])
                    rows_by_position[position] = write_tracked_record(
                        record, candidates, state, postprocess=postprocess,
                        min_area_ratio=min_area_ratio, max_area_ratio=max_area_ratio,
                    )
                    shared_rows[record.mask_path] = dict(rows_by_position[position])
                # Restoring a missing PNG must not erase externally revised boxes.
                old = existing_rows.get(record_key(record)) if resume else None
                if old is not None and old["status"] in {"ok", "skipped_existing"}:
                    rows_by_position[position] = {**old, **rows_by_position[position]}
                    for field in ("conf", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_source"):
                        rows_by_position[position][field] = old.get(field, "")

    return [rows_by_position[index] for index in range(len(records))]


def write_tracked_record(
    record: FrameRecord,
    candidates: list[MaskCandidate],
    state: DetectionState,
    *,
    postprocess: str,
    min_area_ratio: float,
    max_area_ratio: float,
) -> dict[str, object]:
    image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {record.image_path}")

    detection = choose_subject_detection(candidates, image.shape[:2], state, min_area_ratio, max_area_ratio)
    if detection is None:
        write_empty_mask(record.mask_path, image.shape[:2])
        state.previous_mask = None
        state.previous_centroid = None
        return index_row(record, "missing_person")

    mask, conf, bbox = detection
    if postprocess == "clean":
        mask = clean_mask(mask)
    record.mask_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(record.mask_path), mask):
        raise OSError(f"Could not write mask: {record.mask_path}")
    state.previous_mask = mask
    state.previous_centroid = mask_centroid(mask)
    return index_row(record, "ok", conf=conf, bbox=bbox, mask=mask)


