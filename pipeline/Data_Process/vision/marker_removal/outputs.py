"""Output writers for marker removal."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from Data_Process.vision.mocap_camera_alignment.calibration import CameraCalibration

from .config import CAMERA_IDS, DEEPFILLV2_SOURCE, INPAINTING_BACKEND, PIPELINE_NAME, RemovalConfig
from .context import SessionContext, human_mask_root
from .pathing import project_relative_path


def ensure_output_dirs(output_dir: Path, camera_calibration: CameraCalibration) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "_tmp").mkdir(parents=True, exist_ok=True)
    for camera_id in sorted(camera_calibration.cameras):
        for name in ("masks", INPAINTING_BACKEND):
            (output_dir / f"camera_{camera_id}" / name).mkdir(parents=True, exist_ok=True)


def ensure_camera_output_dirs(output_dir: Path, camera_id: int) -> None:
    (output_dir / f"camera_{camera_id}" / "masks").mkdir(parents=True, exist_ok=True)
    (output_dir / f"camera_{camera_id}" / INPAINTING_BACKEND).mkdir(parents=True, exist_ok=True)
    (output_dir / "_tmp").mkdir(parents=True, exist_ok=True)


def make_quad_frame(removed_by_camera: dict[int, np.ndarray]) -> np.ndarray:
    missing = [camera_id for camera_id in CAMERA_IDS if camera_id not in removed_by_camera]
    if missing:
        raise ValueError(f"Cannot build validation frame; missing cameras {missing}")

    panels = []
    target_size: tuple[int, int] | None = None
    for camera_id in CAMERA_IDS:
        panel = removed_by_camera[camera_id].copy()
        if target_size is None:
            target_size = (panel.shape[1], panel.shape[0])
        elif (panel.shape[1], panel.shape[0]) != target_size:
            panel = cv2.resize(panel, target_size, interpolation=cv2.INTER_AREA)
        cv2.rectangle(panel, (0, 0), (190, 38), (0, 0, 0), thickness=-1)
        cv2.putText(panel, f"camera {camera_id}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    top = np.hstack([panels[0], panels[1]])
    bottom = np.hstack([panels[2], panels[3]])
    return np.vstack([top, bottom])


def make_mask_inpaint_comparison_frame(
    originals_by_camera: dict[int, np.ndarray],
    repair_masks_by_camera: dict[int, np.ndarray],
    removed_by_camera: dict[int, np.ndarray],
) -> np.ndarray:
    """Build a 2x2 camera layout with mask-overlay and DeepFillV2 side by side.

    Each camera cell is ``[original RGB + repair mask | inpainted RGB]``.  The
    red overlay visualizes exactly the binary repair mask handed to DeepFillV2.
    """

    missing = [
        camera_id
        for camera_id in CAMERA_IDS
        if camera_id not in originals_by_camera
        or camera_id not in repair_masks_by_camera
        or camera_id not in removed_by_camera
    ]
    if missing:
        raise ValueError(f"Cannot build mask/inpaint comparison; missing cameras {missing}")

    cells: list[np.ndarray] = []
    target_size: tuple[int, int] | None = None
    for camera_id in CAMERA_IDS:
        original = originals_by_camera[camera_id]
        repair_mask = repair_masks_by_camera[camera_id]
        removed = removed_by_camera[camera_id]
        if repair_mask.shape[:2] != original.shape[:2]:
            raise ValueError(
                f"Repair mask shape {repair_mask.shape[:2]} does not match camera {camera_id} "
                f"RGB shape {original.shape[:2]}"
            )
        if removed.shape[:2] != original.shape[:2]:
            removed = cv2.resize(removed, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_AREA)

        overlay = original.copy()
        selected = repair_mask > 0
        if np.any(selected):
            overlay[selected] = (
                overlay[selected].astype(np.float32) * 0.42 + np.array((0, 0, 255), dtype=np.float32) * 0.58
            ).astype(np.uint8)
        left = _label_panel(overlay, f"camera {camera_id}: RGB + repair mask")
        right = _label_panel(removed.copy(), "DeepFillV2 inpaint")
        cell = np.hstack([left, right])
        if target_size is None:
            target_size = (cell.shape[1], cell.shape[0])
        elif (cell.shape[1], cell.shape[0]) != target_size:
            cell = cv2.resize(cell, target_size, interpolation=cv2.INTER_AREA)
        cells.append(cell)
    return np.vstack([np.hstack([cells[0], cells[1]]), np.hstack([cells[2], cells[3]])])


def _label_panel(panel: np.ndarray, label: str) -> np.ndarray:
    label_height = 42
    cv2.rectangle(panel, (0, 0), (min(panel.shape[1] - 1, 440), label_height), (0, 0, 0), thickness=-1)
    cv2.putText(panel, label, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


class ValidationVideoStream:
    """Append four-view validation frames without retaining the full session in RAM."""

    def __init__(
        self,
        output_dir: Path,
        session: str,
        frame_pairs: list[tuple[int, float, float]],
        first_frame: np.ndarray,
        fps: float,
    ) -> None:
        start = frame_pairs[0][0]
        end = frame_pairs[-1][0]
        self.video_path = output_dir / "dynamic" / f"marker_removed_{session}_{start}_{end}.mp4"
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self.height, self.width = first_frame.shape[:2]
        self.writer = cv2.VideoWriter(
            str(self.video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (self.width, self.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open validation video writer: {self.video_path}")
        self.frame_count = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self.writer.write(frame)
        self.frame_count += 1

    def close(self) -> Path:
        self.writer.release()
        if self.frame_count == 0 or not self.video_path.exists() or self.video_path.stat().st_size == 0:
            raise OSError(f"Validation video writer produced no output: {self.video_path}")
        return self.video_path


def write_validation_preview(
    output_dir: Path,
    session: str,
    frame_pairs: list[tuple[int, float, float]],
    frame: np.ndarray,
) -> Path:
    """Write the first four-view validation frame as a directly reviewable image."""

    start = frame_pairs[0][0]
    end = frame_pairs[-1][0]
    preview_path = output_dir / "dynamic" / f"marker_removed_{session}_{start}_{end}_quad.jpg"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(preview_path), frame):
        raise OSError(f"Could not write validation preview: {preview_path}")
    return preview_path


def write_mask_inpaint_comparison_preview(
    output_dir: Path,
    session: str,
    frame_pairs: list[tuple[int, float, float]],
    frame: np.ndarray,
) -> Path:
    """Write the first four-camera mask-overlay versus inpaint comparison image."""

    start = frame_pairs[0][0]
    end = frame_pairs[-1][0]
    preview_path = output_dir / "dynamic" / f"marker_mask_overlay_vs_inpaint_{session}_{start}_{end}_quad.jpg"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(preview_path), frame):
        raise OSError(f"Could not write mask/inpaint comparison preview: {preview_path}")
    return preview_path


def write_manifest(
    output_dir: Path,
    session: str,
    date: str,
    context: SessionContext,
    config: RemovalConfig,
    validation_video: Path | None,
    devices: list[str] | None = None,
    comparison_preview: Path | None = None,
    manifest_name: str = "manifest.json",
) -> None:
    payload = {
        "pipeline": PIPELINE_NAME,
        "date": date,
        "session": session,
        "command": config.command,
        "method": config.method.manifest_parameters(),
        "inpainting": {
            "backend": INPAINTING_BACKEND,
            "checkpoint": str(config.checkpoint),
            "source": DEEPFILLV2_SOURCE,
            "roi_pad_px": config.roi_pad_px,
            "roi_min_size_px": config.roi_min_size_px,
            "roi_max_size_px": config.roi_max_size_px,
            "roi_merge_distance_px": config.roi_merge_distance_px,
            "blend_feather_px": config.blend_feather_px,
        },
        "skeleton_id": context.markers.skeleton_id,
        "human_mask_source": {"selection": config.human_mask_source,
                              "root": project_relative_path(config.project_root, human_mask_root(config)),
                              "provenance": "camera_N/resume.json records per-image source paths and SHA-256"},
        "time_alignment": {
            "source": "AlignReviews_csv",
            "csv_path": str(context.sync_csv_path),
        },
        "frame_count": len(context.frame_pairs),
        "frame_pairs": [
            {"visual_frame": int(v), "mocap_frame": round(float(m), 8), "visual_time_s": round(float(t), 8)}
            for v, m, t in context.frame_pairs
        ],
        "alignment": {
            "mocap_time_shift_s": config.mocap_time_shift_s,
            "marker_source": "session TRC 53 skeleton markers",
            "spatial_transform": "fixed raw MOCAP to checkerboard world",
            "camera_transform": "cached checkerboard world to camera",
        },
        "quality_control": {
            "residual_brightness_threshold": config.bright_threshold,
            "high_residual_threshold": config.high_residual_threshold,
            "edge_distance_px": config.edge_distance_px,
        },
        "execution": {
            "fps": config.fps,
            "device": config.device,
            "devices": devices,
            "batch_size": config.batch_size,
            "resume": config.resume,
        },
        "outputs": {
            "root": project_relative_path(config.project_root, output_dir),
            "marker_projection": project_relative_path(config.project_root, output_dir / "marker_projection.csv"),
            "qc_metrics": project_relative_path(config.project_root, output_dir / "qc_metrics.csv"),
            "validation_video": project_relative_path(config.project_root, validation_video),
            "mask_overlay_vs_inpaint_preview": project_relative_path(config.project_root, comparison_preview),
        },
        "notes": [
            "masks/ stores 0/128/255 repair masks (128: dark head/shoulder) generated from true TRC marker projections constrained by human masks.",
            f"{INPAINTING_BACKEND}/ stores marker-removed images generated by DeepFillv2 local ROI inference.",
            "validation writes a 2x2 four-camera MP4 from marker-removed images.",
            "validation also writes a 2x2 comparison JPG whose each camera cell is [RGB + repair mask | DeepFillv2 inpaint].",
            "DeepFillv2 is initialized once per worker process and reused across camera jobs.",
            "Method parameters are fixed by the official method contract and cannot be overridden by CLI flags.",
        ],
    }
    (output_dir / manifest_name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")
