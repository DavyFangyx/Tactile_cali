"""Audit model behavior and JPEG settings on a small read-only formal RGB sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, features

from .image_ops import decode_jpeg, encode_jpeg, jpeg_outside_metrics, pixel_box
from .inference import FrameResult, InferenceConfig, process_frame
from .models import FACE_PART_IDS, FaceModels


_REPAIRS = (
    "rgb/20260804/S6/rec20260804_200941_胡宇轩_S601_1/3/3_200941.727.jpg",
    "rgb/20260808/S11/rec20260808_145925_Samith_S1103_2/4/4_145931.750.jpg",
)
_FIELDS = "key, mask_key, bbox_json, camera, visual_time_ms"


def _sample(plan: Path, extra_keys: list[str]) -> list[tuple[str, sqlite3.Row]]:
    with sqlite3.connect(f"{plan.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        selections = {}
        dates = [row[0] for row in db.execute("SELECT DISTINCT substr(key, 5, 8) FROM recordings ORDER BY 1")]
        for date_idx, date in enumerate(dates):
            recordings = [
                row[0] for row in db.execute(
                    "SELECT id FROM recordings WHERE key LIKE ? ORDER BY key", (f"rgb/{date}/%",),
                )
            ]
            for camera in (1, 2, 3, 4):
                for index, fraction in enumerate((0.12, 0.48, 0.83)):
                    shift = (camera - 2.5) * 0.045
                    recording = recordings[min(len(recordings) - 1, round((fraction + shift) * len(recordings)))]
                    rows = db.execute(
                        f"SELECT {_FIELDS} FROM frames WHERE recording_id=? AND camera=? AND eligible=1 ORDER BY visual_time_ms",
                        (recording, camera),
                    ).fetchall()
                    if rows:
                        time_fraction = (0.12, 0.24, 0.39, 0.55, 0.69, 0.84)[(date_idx + camera + index * 2) % 6]
                        row = rows[round(time_fraction * (len(rows) - 1))]
                        selections[row["key"]] = ("stratified", row)
        for key in (*_REPAIRS, *extra_keys):
            row = db.execute(f"SELECT {_FIELDS} FROM frames WHERE key=? AND eligible=1", (key,)).fetchone()
            if row is None:
                raise ValueError(f"Requested quality sample is absent: {key}")
            selections[key] = ("repair" if key in _REPAIRS else "directed", row)
        stratified = list(selections.values())
        for clip_index, selection_idx in enumerate((5, 31, 68), 1):
            anchor = stratified[selection_idx][1]
            rows = db.execute(
                f"""SELECT {_FIELDS} FROM frames
                    WHERE recording_id=(SELECT recording_id FROM frames WHERE key=?)
                    AND camera=? AND eligible=1 AND visual_time_ms>=?
                    ORDER BY visual_time_ms LIMIT 5""",
                (anchor["key"], anchor["camera"], anchor["visual_time_ms"]),
            ).fetchall()
            for row in rows:
                selections[row["key"]] = (f"clip_{clip_index}", row)
        return list(selections.values())


def _comparisons(pixels, encoding, result: FrameResult, input_size: int) -> dict:
    detail = result.diagnostics
    metrics = {}
    for label, mode, optimize in (
        ("quality95_optimized", "quality", True), ("source_tables_standard_huffman", "preserve", False),
    ):
        start = perf_counter()
        blob, decoded, metadata = encode_jpeg(
            detail.preencode_rgb, encoding, mode=mode, quality=95, optimize=optimize,
        )
        metrics[label] = {
            "bytes": len(blob),
            "size_delta": len(blob) - input_size,
            "seconds": perf_counter() - start,
            "source_quantization_preserved": metadata.quantization == encoding.quantization,
            **jpeg_outside_metrics(pixels, decoded, detail.final_mask, detail.mask_box[:2]),
        }
    return metrics


def _head_preview(image, result: FrameResult):
    detail = result.diagnostics
    x1, y1, x2, y2 = detail.person_box
    if detail.mask_box:
        face = detail.mask_box
    elif detail.detections:
        lx, ty, rx, by = detail.detections[0].box
        face = (x1 + lx, y1 + ty, x1 + rx, y1 + by)
    else:
        face = (x1, y1, x2, y1 + (y2 - y1) * 0.28)
    face_width, face_height = face[2] - face[0], face[3] - face[1]
    return pixel_box(
        (face[0] - 0.65 * face_width, face[1] - 0.40 * face_height,
         face[2] + 0.65 * face_width, face[3] + 1.05 * face_height),
        image.shape[1], image.shape[0],
    )


def _preview(image, result: FrameResult):
    x1, y1, x2, y2 = _head_preview(image, result)
    original = image[y1:y2, x1:x2]
    after = decode_jpeg(result.jpeg_bytes)[0][y1:y2, x1:x2] if result.jpeg_bytes else original
    overlay = image.copy()
    detail = result.diagnostics
    if detail.labels is not None:
        lx1, ly1, lx2, ly2 = detail.person_box
        crop = overlay[ly1:ly2, lx1:lx2]
        face_neck = np.isin(detail.labels, FACE_PART_IDS)
        crop[face_neck] = (0.58 * crop[face_neck] + 0.42 * np.array([240, 137, 32])).astype(np.uint8)
    if detail.mask_box is not None:
        bx1, by1, bx2, by2 = detail.mask_box
        crop = overlay[by1:by2, bx1:bx2]
        active = detail.final_mask
        crop[active] = (0.40 * image[by1:by2, bx1:bx2][active] + 0.60 * np.array([30, 210, 255])).astype(np.uint8)
    return tuple(_fit(tile, (136, 136)) for tile in (original, after, overlay[y1:y2, x1:x2]))


def _fit(array: np.ndarray, size: tuple[int, int]) -> Image.Image:
    image = Image.fromarray(array)
    factor = min(size[0] / image.width, size[1] / image.height)
    return image.resize(
        (max(1, round(factor * image.width)), max(1, round(factor * image.height))),
        Image.Resampling.LANCZOS,
    )


def _contact_sheet(path: Path, rows: list[tuple[dict, tuple]], columns: int = 3):
    tile_width, tile_height = 420, 177
    height = tile_height * ((len(rows) + columns - 1) // columns)
    grid = Image.new("RGB", (tile_width * columns, height), (25, 28, 32))
    draw = ImageDraw.Draw(grid)
    for idx, (row, tiles) in enumerate(rows):
        x = (idx % columns) * tile_width
        y = (idx // columns) * tile_height
        metrics = row["metrics"]
        score = metrics.get("detector_score", max(metrics["detector_scores"], default=0.0))
        key = Path(row["key"])
        text = f"{row['index']:02}  {key.parts[1]}  {key.name}  {row['kind']}  {score:.2f}"
        draw.text((x + 4, y + 2), text, fill="white")
        draw.text((x + 4, y + 17), row["skip_reason"] or "blurred", fill=(153, 219, 248))
        for col, (label, tile) in enumerate(zip(("Before", "Saved", "Face/neck + mask"), tiles, strict=True)):
            left = x + col * 139
            grid.paste(tile, (left + (136 - tile.width) // 2, y + 34))
            draw.text((left + 4, y + 158), label, fill="white", stroke_width=1, stroke_fill="black")
    grid.save(path, format="JPEG", quality=91, optimize=True)


def _statistics(metrics: list[dict], variant: str | None = None) -> dict:
    if variant is None:
        rows = [(item["metrics"], item["metrics"]["output_bytes"], item["metrics"]["encode_validate_seconds"])
                for item in metrics]
    else:
        rows = [(item["encoding_comparison"][variant], item["encoding_comparison"][variant]["bytes"],
                 item["encoding_comparison"][variant]["seconds"]) for item in metrics]
    original = sum(item["metrics"]["input_bytes"] for item in metrics)
    total = sum(row[1] for row in rows)
    return {
        "n": len(rows), "source_bytes": original, "candidate_bytes": total, "size_delta": total - original,
        "size_delta_ratio": total / original - 1,
        "mean_outside_abs_lsb": mean(row[0]["jpeg_outside_abs_mean"] for row in rows),
        "median_outside_abs_lsb": median(row[0]["jpeg_outside_abs_mean"] for row in rows),
        "max_outside_abs_lsb": max(row[0]["jpeg_outside_abs_max"] for row in rows),
        "mean_outside_changed_fraction": mean(
            row[0]["jpeg_outside_changed_pixels"] / row[0]["jpeg_outside_pixels"] for row in rows
        ),
        "median_encode_seconds": median(row[2] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--segmentation", required=True, type=Path)
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--precision", default="tf32", choices=("float32", "tf32", "bf16"))
    parser.add_argument("--segmentation-resize", default="letterbox", choices=("stretch", "letterbox"))
    parser.add_argument("--key", action="append", default=[])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("Bind the authorized physical GPU using its UUID")
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    config = InferenceConfig(
        str(args.segmentation.resolve()), str(args.detector.resolve()),
        segmentation_precision=args.precision, segmentation_resize=args.segmentation_resize,
    )
    selection = _sample(args.plan, args.key)[:args.limit]
    started = perf_counter()
    models = FaceModels(config, 0, profile_prefix=str(args.output / "scrfd"))
    init_seconds = perf_counter() - started
    records, previews = [], []
    with (args.output / "frames.jsonl").open("x", encoding="utf-8") as stream:
        for idx, (category, row) in enumerate(selection):
            before = perf_counter()
            rgb_path, mask_path = args.dataset / row["key"], args.dataset / row["mask_key"]
            rgb_bytes, mask_bytes = rgb_path.read_bytes(), mask_path.read_bytes()
            result = process_frame(models, rgb_bytes, mask_bytes, json.loads(row["bbox_json"]), config, diagnostics=True)
            elapsed = perf_counter() - before
            if idx == 0:
                profile_path = Path(models.end_detector_profile())
            record = {
                "index": idx, "key": row["key"], "kind": category, "camera": row["camera"],
                "visual_time_ms": row["visual_time_ms"], "elapsed_seconds": elapsed,
                "skip_reason": result.skip_reason, "metrics": result.metrics,
                "rgb_sha256": hashlib.sha256(rgb_bytes).hexdigest(),
                "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
            }
            pixels, encoding = decode_jpeg(rgb_bytes)
            if result.jpeg_bytes:
                record["candidate_sha256"] = hashlib.sha256(result.jpeg_bytes).hexdigest()
                record["encoding_comparison"] = _comparisons(pixels, encoding, result, len(rgb_bytes))
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            previews.append((record, _preview(pixels, result)))
            print(f"{idx + 1}/{len(selection)} {result.skip_reason or 'blurred'} {elapsed:.3f}s", flush=True)

    staged = [record for record in records if record["skip_reason"] is None]
    reference = {}
    for row, tiles in previews:
        date_camera = (Path(row["key"]).parts[1], row["camera"])
        if date_camera not in reference or (reference[date_camera][0]["skip_reason"] and not row["skip_reason"]):
            reference[date_camera] = (row, tiles)
    _contact_sheet(args.output / "six_dates_four_cameras.jpg", list(reference.values()))
    difficult = [item for item in previews if item[0]["kind"] != "stratified"]
    difficult.extend(item for item in previews if item[0]["index"] in (24, 27, 36, 45, 60))
    difficult.extend(sorted(
        (item for item in previews if item[0]["kind"] == "stratified" and item[0]["skip_reason"] is None),
        key=lambda item: -item[0]["metrics"]["chin_pixels_removed"],
    )[:5])
    difficult.extend([item for item in previews if item[0]["skip_reason"]][:5])
    if difficult:
        _contact_sheet(args.output / "repairs_clips_and_difficult.jpg", list({row["index"]: (row, tiles) for row, tiles in difficult}.values()))

    profile = json.loads(profile_path.read_text())
    kernels = Counter(item["args"]["provider"] for item in profile if "provider" in item.get("args", {}))
    if not kernels["CUDAExecutionProvider"]:
        raise RuntimeError(f"ONNX profiling did not confirm CUDA execution: {kernels}")
    summary = {
        "status": "pass" if staged else "all_skipped",
        "config": asdict(config),
        "sample_count": len(records),
        "blurred_count": len(staged),
        "skip_counts": Counter(record["skip_reason"] for record in records if record["skip_reason"]),
        "six_dates_four_cameras_count": len(reference),
        "gpu_visible_uuid": os.environ["CUDA_VISIBLE_DEVICES"],
        "provider_kernel_events_first_frame": kernels,
        "models": models.details(),
        "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
        "opencv": cv2.__version__,
        "process_init_seconds": init_seconds,
        "first_frame_seconds": records[0]["elapsed_seconds"],
        "steady_median_elapsed_seconds": median(item["elapsed_seconds"] for item in records[1:] or records),
        "steady_images_per_second": len(records[1:]) / sum(item["elapsed_seconds"] for item in records[1:])
        if len(records) > 1 else None,
        "elapsed_with_qc_seconds": perf_counter() - started,
        "torch_peak_reserved_mib": models.torch.cuda.max_memory_reserved(0) / 1024**2,
        "outside_preencoded_pixels_changed": sum(
            item["metrics"]["outside_mask_changed_before_encode"] for item in staged
        ),
        "encoding_comparison": {
            "source_tables_optimized": _statistics(staged),
            "quality95_optimized": _statistics(staged, "quality95_optimized"),
            "source_tables_standard_huffman": _statistics(staged, "source_tables_standard_huffman"),
        } if staged else {},
    }
    with (args.output / "SUMMARY.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if not staged:
        raise RuntimeError("Quality sample contained no reliable blur candidate")


if __name__ == "__main__":
    main()
