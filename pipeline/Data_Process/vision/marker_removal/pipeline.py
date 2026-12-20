"""Marker removal pipeline orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import shutil
import json

import cv2
import numpy as np

from .config import INPAINTING_BACKEND, PROJECTION_FIELDS, QC_FIELDS, RemovalConfig
from .context import human_mask_root, load_session_context, marker_points_world, output_root, session_contract
from .pathing import file_sha256, write_json
if TYPE_CHECKING:
    from .deepfillv2 import DeepFillV2Inpainter
from .masks import build_repair_mask
from .outputs import (
    ensure_camera_output_dirs,
    ensure_output_dirs,
    make_mask_inpaint_comparison_frame,
    make_quad_frame,
    read_csv,
    write_csv,
    write_image,
    write_manifest,
    write_mask_inpaint_comparison_preview,
    write_validation_preview,
    ValidationVideoStream,
)
from .qc import qc_row


def prepare_remove_session(session: str, date: str, config: RemovalConfig):
    context = load_session_context(session, date, config)
    output_dir = output_root(
        config.project_root,
        session,
        config.run_dir,
        config.method.method_id,
    )
    contract = session_contract(context, config)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not config.resume:
            raise FileExistsError(f"Output already exists; select a new --run-dir or use --resume: {output_dir}")
        require_session_contract(output_dir, contract)
    ensure_output_dirs(output_dir, context.camera_calibration)
    write_json(output_dir / "run_contract.json", contract)
    return output_dir


def run_camera_remove(
    session: str,
    date: str,
    camera_id: int,
    config: RemovalConfig,
    inpainter: DeepFillV2Inpainter,
    *,
    worker_id: int | None = None,
) -> dict[str, object]:
    context = load_session_context(session, date, config)
    output_dir = output_root(
        config.project_root,
        session,
        config.run_dir,
        config.method.method_id,
    )
    require_session_contract(output_dir, session_contract(context, config))
    ensure_camera_output_dirs(output_dir, camera_id)
    receipt_path = output_dir / f"camera_{camera_id}" / "resume.json"
    previous = json.loads(receipt_path.read_text()) if config.resume and receipt_path.is_file() else {}
    receipts = {}
    camera = context.camera_calibration.cameras[camera_id]

    projection_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    total_frames = len(context.frame_pairs)

    for visual_frame, mocap_frame, visual_time in context.frame_pairs:
        points_world, valid = marker_points_world(context.markers, context.spatial_transform, mocap_frame)
        image_path = context.image_timelines[camera_id].image_for_visual_time(visual_time)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read RGB image: {image_path}")

        projected = np.full((len(context.markers.marker_names), 2), np.nan, dtype=float)
        camera_depth = np.full(len(context.markers.marker_names), np.nan, dtype=float)
        if np.any(valid):
            projected_valid, depth_valid = camera.project_with_depth(points_world[valid])
            projected[valid] = projected_valid
            camera_depth[valid] = depth_valid
        projection_valid = valid & np.isfinite(camera_depth) & (camera_depth > 0)

        human_mask_path = human_mask_root(config) / session / str(camera_id) / f"{image_path.stem}.png"
        human_mask = cv2.imread(str(human_mask_path), cv2.IMREAD_GRAYSCALE) if human_mask_path.is_file() else None
        if human_mask is None:
            raise FileNotFoundError(f"Missing/unreadable human mask: {human_mask_path}")
        if human_mask.shape[:2] != image.shape[:2]:
            raise ValueError(
                f"Human mask shape {human_mask.shape[:2]} does not match image shape {image.shape[:2]}: "
                f"{human_mask_path}"
            )

        repair_mask, projection_stats, per_marker_rows = build_repair_mask(
            session=session,
            camera_id=camera_id,
            visual_frame=visual_frame,
            mocap_frame=mocap_frame,
            image_path=image_path,
            image=image,
            image_shape=image.shape[:2],
            marker_ids=context.markers.marker_ids,
            marker_names=context.markers.marker_names,
            valid=projection_valid,
            camera_depth=camera_depth,
            projected=projected,
            human_mask=human_mask,
            config=config,
        )
        projection_rows.extend(per_marker_rows)

        stem = f"frame{visual_frame}_{image_path.stem}"
        mask_path = output_dir / f"camera_{camera_id}" / "masks" / f"{stem}.png"
        removed_path = output_dir / f"camera_{camera_id}" / INPAINTING_BACKEND / f"{stem}.jpg"
        flags = set(projection_stats["flags"])
        if int(np.count_nonzero(repair_mask)) == 0:
            if projection_stats["valid_projected_marker_count"]:
                raise ValueError(f"Empty repair mask with valid projected markers: {session} cam{camera_id} frame{visual_frame}")
            flags.add("empty_repair_mask")

        inputs = {"image": str(image_path), "image_sha256": file_sha256(image_path),
                  "human_mask": str(human_mask_path), "human_mask_sha256": file_sha256(human_mask_path)}
        recorded = previous.get(stem)
        if recorded is not None:
            if recorded["inputs"] != inputs:
                raise ValueError(f"Resume input mismatch for {stem}; select a new --run-dir")
            if not mask_path.is_file() or not removed_path.is_file():
                raise FileNotFoundError(f"Resume pair is incomplete: {stem}")
            if (recorded["mask_sha256"] != file_sha256(mask_path) or
                    recorded["rgb_sha256"] != file_sha256(removed_path)):
                raise ValueError(f"Resume output hash mismatch for {stem}")
            saved_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            removed = cv2.imread(str(removed_path), cv2.IMREAD_COLOR)
            if saved_mask is None or not np.array_equal(saved_mask, repair_mask):
                raise ValueError(f"Resume repair mask mismatch for {stem}")
            if removed is None or removed.shape != image.shape:
                raise ValueError(f"Resume RGB is unreadable or has wrong dimensions: {removed_path}")
            flags.add("skipped_existing")
        else:
            # Incomplete camera jobs have no committed receipts. Recompute both
            # artifacts together rather than reusing either unverified member.
            removed = inpainter.repair(image, repair_mask, human_mask) if np.any(repair_mask) else image.copy()
            write_image(mask_path, repair_mask)
            write_image(removed_path, removed)
        receipts[stem] = {"inputs": inputs, "mask_sha256": file_sha256(mask_path),
                          "rgb_sha256": file_sha256(removed_path)}

        qc_rows.append(
            qc_row(
                session=session,
                camera_id=camera_id,
                visual_frame=visual_frame,
                image=image,
                repair_mask=repair_mask,
                removed=removed,
                projection_stats=projection_stats,
                flags=flags,
                config=config,
            )
        )

    write_json(receipt_path, receipts)
    suffix = f"worker{worker_id}_" if worker_id is not None else ""
    projection_csv = output_dir / "_tmp" / f"{suffix}camera_{camera_id}_marker_projection.csv"
    qc_csv = output_dir / "_tmp" / f"{suffix}camera_{camera_id}_qc_metrics.csv"
    write_csv(projection_csv, PROJECTION_FIELDS, projection_rows)
    write_csv(qc_csv, QC_FIELDS, qc_rows)
    return {
        "session": session,
        "camera_id": camera_id,
        "projection_csv": str(projection_csv),
        "qc_csv": str(qc_csv),
        "frames": total_frames,
    }


def finalize_remove_session(
    session: str,
    date: str,
    config: RemovalConfig,
    camera_results: list[dict[str, object]],
    devices: list[str],
):
    output_dir = output_root(
        config.project_root,
        session,
        config.run_dir,
        config.method.method_id,
    )
    projection_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    for result in sorted(camera_results, key=lambda item: int(item["camera_id"])):
        projection_rows.extend(read_csv(Path(str(result["projection_csv"]))))
        qc_rows.extend(read_csv(Path(str(result["qc_csv"]))))
    projection_rows.sort(key=lambda row: (int(row["visual_frame"]), int(row["camera"]), int(row["marker_id"])))
    qc_rows.sort(key=lambda row: (int(row["visual_frame"]), int(row["camera"])))
    write_csv(output_dir / "marker_projection.csv", PROJECTION_FIELDS, projection_rows)
    write_csv(output_dir / "qc_metrics.csv", QC_FIELDS, qc_rows)
    context = load_session_context(session, date, config)
    write_manifest(output_dir, session, date, context, config, None, devices=devices)
    shutil.rmtree(output_dir / "_tmp", ignore_errors=True)
    return output_dir


def run_validation_session(session: str, date: str, config: RemovalConfig):
    context = load_session_context(session, date, config)
    output_dir = output_root(
        config.project_root,
        session,
        config.run_dir,
        config.method.method_id,
    )
    validation_manifest = output_dir / "validation_manifest.json"
    require_session_contract(output_dir, session_contract(context, config), validation=True)
    if validation_manifest.exists():
        raise FileExistsError(f"Validation output already exists: {validation_manifest}")
    validation_video, comparison_preview = run_validation_from_removed_images(
        session,
        date,
        config,
        context,
        output_dir,
    )
    write_manifest(
        output_dir,
        session,
        date,
        context,
        config,
        validation_video,
        comparison_preview=comparison_preview,
        manifest_name="validation_manifest.json",
    )
    return output_dir


def run_validation_from_removed_images(session: str, date: str, config: RemovalConfig, context, output_dir):
    missing_paths: list[str] = []
    comparison_preview_frame: np.ndarray | None = None
    video_writer: ValidationVideoStream | None = None
    total_frames = len(context.frame_pairs)

    for visual_frame, _mocap_frame, visual_time in context.frame_pairs:
        removed_by_camera: dict[int, np.ndarray] = {}
        originals_by_camera: dict[int, np.ndarray] = {}
        repair_masks_by_camera: dict[int, np.ndarray] = {}
        for camera_id in sorted(context.camera_calibration.cameras):
            image_path = context.image_timelines[camera_id].image_for_visual_time(visual_time)
            stem = f"frame{visual_frame}_{image_path.stem}"
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                missing_paths.append(str(image_path))
                continue
            mask_path = output_dir / f"camera_{camera_id}" / "masks" / f"{stem}.png"
            repair_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if repair_mask is None:
                missing_paths.append(str(mask_path))
                continue
            if repair_mask.shape[:2] != original.shape[:2]:
                missing_paths.append(f"{mask_path} (shape={repair_mask.shape[:2]})")
                continue
            removed_path = output_dir / f"camera_{camera_id}" / INPAINTING_BACKEND / f"{stem}.jpg"
            if not removed_path.exists():
                missing_paths.append(str(removed_path))
                continue

            removed = cv2.imread(str(removed_path), cv2.IMREAD_COLOR)
            if removed is None:
                missing_paths.append(str(removed_path))
                continue
            if removed.shape[:2] != original.shape[:2]:
                missing_paths.append(f"{removed_path} (shape={removed.shape[:2]})")
                continue
            removed_by_camera[camera_id] = removed
            originals_by_camera[camera_id] = original
            repair_masks_by_camera[camera_id] = repair_mask

        if len(removed_by_camera) == len(context.camera_calibration.cameras):
            video_frame = make_quad_frame(removed_by_camera)
            if video_writer is None:
                # Stream full-session video frames directly to disk. Keeping all
                # 2x2 frames in a Python list can exhaust GPU-worker host memory.
                video_writer = ValidationVideoStream(
                    output_dir,
                    session,
                    context.frame_pairs,
                    video_frame,
                    config.fps,
                )
                write_validation_preview(output_dir, session, context.frame_pairs, video_frame)
            video_writer.write(video_frame)
            if comparison_preview_frame is None:
                comparison_preview_frame = make_mask_inpaint_comparison_frame(
                    originals_by_camera,
                    repair_masks_by_camera,
                    removed_by_camera,
                )

    if video_writer is None:
        examples = "\n".join(missing_paths[:8])
        raise FileNotFoundError(
            "No existing marker-removed images were found for validation. "
            "Run `remove` first, or use the same --visual-frame/--frame-count/--stride selection. "
            f"Missing examples:\n{examples}"
        )
    if missing_paths:
        partial_video = video_writer.close()
        partial_video.unlink(missing_ok=True)
        examples = "\n".join(missing_paths[:8])
        raise FileNotFoundError(
            f"Validation coverage is incomplete for {session}: "
            f"missing/unreadable camera observations={len(missing_paths)}; "
            f"expected={total_frames * len(context.camera_calibration.cameras)}.\n"
            f"Missing examples:\n{examples}"
        )

    if comparison_preview_frame is None:
        raise FileNotFoundError("No complete RGB/mask/inpaint camera set was found for comparison preview")
    comparison_preview = write_mask_inpaint_comparison_preview(
        output_dir,
        session,
        context.frame_pairs,
        comparison_preview_frame,
    )
    validation_video = video_writer.close()
    return validation_video, comparison_preview


def require_session_contract(output_dir: Path, expected: dict, *, validation: bool = False) -> None:
    path = output_dir / "run_contract.json"
    actual = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if validation and actual is not None:
        # Rendering existing artifacts does not execute inference batches.
        actual["settings"].pop("batch_size", None)
        expected["settings"].pop("batch_size", None)
    if actual != expected:
        raise ValueError(f"Missing/mismatched marker-removal run contract; select a new --run-dir: {output_dir}")
