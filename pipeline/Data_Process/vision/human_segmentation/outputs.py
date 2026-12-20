"""Output writers and validation overlays for RGB human segmentation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .constants import CAMERA_IDS, OUTPUT_PIPELINE_NAME
from .records import FrameRecord


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(
    output_dir: Path,
    project_root: Path,
    date: str,
    session: str,
    args,
    records: list[FrameRecord],
    index_rows: list[dict[str, Any]],
    failure_rows: list[dict[str, Any]],
) -> None:
    ok_count = sum(1 for row in index_rows if row["status"] in {"ok", "skipped_existing"})
    payload = {
        "pipeline": OUTPUT_PIPELINE_NAME,
        "date": date,
        "session": session,
        "project_root": str(project_root),
        "output_dir": str(output_dir),
        "model_dir": args.model_dir,
        "checkpoint": args.checkpoint,
        "prompt": args.prompt,
        "conf": args.conf,
        "clip_frame_count": args.clip_frame_count,
        "clip_init_search": args.clip_init_search,
        "postprocess": args.postprocess,
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "device": args.device,
        "frame_records": len(index_rows),
        "selected_frame_records": len(records),
        "ok_records": ok_count,
        "failure_records": len(failure_rows),
        "empty_masks": sum(1 for row in index_rows if int(row["mask_area"]) == 0),
        "image_lookup": "nearest_per_camera_timestamp",
        "bbox_coordinates": "normalized_xyxy_half_open",
        "bbox_source": "new detections: sam31_video; resumed rows: preserved verbatim",
        "resume_tracking": "replay original clips containing missing masks; write missing masks only",
        "command_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (output_dir / "segmentation_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_quad_overlay_video(video_path: Path, records: list[FrameRecord], fps: float, alpha: float) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    frames_by_visual: dict[int, dict[int, FrameRecord]] = {}
    for record in records:
        frames_by_visual.setdefault(record.visual_frame, {})[record.camera_id] = record

    writer: cv2.VideoWriter | None = None
    try:
        for visual_frame in sorted(frames_by_visual):
            missing = [camera_id for camera_id in CAMERA_IDS if camera_id not in frames_by_visual[visual_frame]]
            if missing:
                raise ValueError(f"visual_frame={visual_frame} is missing cameras {missing}")
            panels = []
            panel_size: tuple[int, int] | None = None
            for camera_id in CAMERA_IDS:
                record = frames_by_visual[visual_frame][camera_id]
                panel = make_overlay_panel(record, alpha)
                if panel_size is None:
                    panel_size = (panel.shape[1], panel.shape[0])
                elif (panel.shape[1], panel.shape[0]) != panel_size:
                    panel = cv2.resize(panel, panel_size, interpolation=cv2.INTER_AREA)
                cv2.putText(
                    panel,
                    f"cam{camera_id} frame {visual_frame}",
                    (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                panels.append(panel)
            top = np.hstack([panels[0], panels[1]])
            bottom = np.hstack([panels[2], panels[3]])
            quad = np.vstack([top, bottom])
            if writer is None:
                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (quad.shape[1], quad.shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {video_path}")
            writer.write(quad)
    finally:
        if writer is not None:
            writer.release()
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise OSError(f"Video writer produced no output: {video_path}")


def make_overlay_panel(record: FrameRecord, alpha: float) -> np.ndarray:
    image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(record.mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {record.image_path}")
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {record.mask_path}")
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape[:2]} does not match image shape {image.shape[:2]}: {record.mask_path}"
        )
    overlay = image.copy()
    color = np.zeros_like(image)
    color[:, :, 2] = 255
    foreground = mask > 0
    overlay[foreground] = cv2.addWeighted(image, 1.0 - alpha, color, alpha, 0.0)[foreground]
    return overlay


def write_sample_overlays(output_dir: Path, records: list[FrameRecord], alpha: float) -> None:
    by_camera = {camera_id: [record for record in records if record.camera_id == camera_id] for camera_id in CAMERA_IDS}
    for camera_id, camera_records in by_camera.items():
        if not camera_records:
            continue
        sample_indexes = sorted({0, len(camera_records) // 2, len(camera_records) - 1})
        for sample_index in sample_indexes:
            record = camera_records[sample_index]
            if not record.mask_path.exists():
                continue
            panel = make_overlay_panel(record, alpha)
            out_path = output_dir / "overlays_sample" / f"cam{camera_id}_frame{record.visual_frame}_{record.image_path.stem}.jpg"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out_path), panel):
                raise OSError(f"Could not write sample overlay: {out_path}")
