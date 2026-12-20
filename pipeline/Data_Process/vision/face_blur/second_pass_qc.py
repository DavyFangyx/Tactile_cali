"""Run round-two face blur against a frozen, read-only QC sample manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from Data_Process.dataset_maintenance.metadata import dataset_file

from .image_ops import decode_jpeg
from .sample_qc import _contact_sheet, _preview
from .second_pass import SecondPassConfig, SecondPassModels, process_frame


def _samples(path: Path, split: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    selected = [row for row in rows if row["split"] == split] if split != "all" else rows
    if not selected or len({row["key"] for row in selected}) != len(selected):
        raise ValueError("No samples selected or duplicated sample key")
    return selected


def _write_json(path: Path, value: dict):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _resolution_warmup(models: SecondPassModels, config: SecondPassConfig) -> dict:
    dummy = np.zeros((192, 138, 3), dtype=np.uint8)
    for side in (config.detector_input_size, config.retry_detector_input_size):
        models.detect_at(dummy, config.detector_threshold, side)
    profile = json.loads(Path(models.end_detector_profile()).read_text())
    nodes = Counter(item["args"]["provider"] for item in profile if "provider" in item.get("args", {}))
    if not nodes["CUDAExecutionProvider"]:
        raise RuntimeError(f"ONNX profile did not confirm CUDA kernels: {nodes}")
    return nodes


def _summary(records: list[dict]) -> dict:
    accepted = [row for row in records if not row["skip_reason"]]
    metrics = [row["metrics"] for row in accepted]
    return {
        "sample_count": len(records),
        "blurred_count": len(accepted),
        "skip_counts": Counter(row["skip_reason"] for row in records if row["skip_reason"]),
        "blurred_by_prior_reason": Counter(row["prior_skip_reason"] for row in accepted),
        "blurred_by_detector_source": Counter(item["detector_source"] for item in metrics),
        "blurred_by_segmentation_source": Counter(item["segmentation_source"] for item in metrics),
        "blurred_by_camera": Counter(row["camera"] for row in accepted),
        "partial_feature_coverage": sum(item["partial_feature_coverage"] for item in metrics),
        "admitted_by_feature_count": sum(item["admitted_by_feature_count"] for item in metrics),
        "fallback_attempted": sum(
            row["metrics"]["segmentation_source"] == "sapiens_lite_0_6b" for row in records
        ),
        "outside_preencoded_pixels_changed": sum(item["outside_mask_changed_before_encode"] for item in metrics),
        "jpeg_outside_abs_mean": mean(item["jpeg_outside_abs_mean"] for item in metrics) if metrics else None,
        "jpeg_outside_abs_max": max((item["jpeg_outside_abs_max"] for item in metrics), default=None),
        "source_bytes_of_candidates": sum(item["input_bytes"] for item in metrics),
        "candidate_bytes": sum(item["output_bytes"] for item in metrics),
        "steady_images_per_second": (len(records) - 1) / sum(row["elapsed_seconds"] for row in records[1:])
        if len(records) > 1 else None,
        "steady_median_elapsed_seconds": median(
            row["elapsed_seconds"] for row in records[1:] or records
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--split", choices=("all", "development", "holdout"), required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--torch-memory-limit-mib", type=int)
    args = parser.parse_args()
    config = SecondPassConfig(**json.loads(args.config.read_text()))
    args.output.mkdir(exist_ok=False, parents=True, mode=0o700)
    dataset = args.dataset.resolve(strict=True)
    if (dataset / ".dataset-maintenance.json").exists():
        raise RuntimeError("QC requires Dataset access outside maintenance mode")
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu_uuid.startswith("GPU-") or "," in gpu_uuid:
        raise RuntimeError("QC requires an explicit single physical GPU UUID")
    if args.torch_memory_limit_mib is not None:
        import torch

        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(
            args.torch_memory_limit_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory, 0,
        )
    records, previews, preview_groups = [], [], Counter()
    rows = _samples(args.samples, args.split)
    started = perf_counter()
    models = SecondPassModels(config, 0, profile_prefix=str(args.output / "scrfd"))
    provider_nodes = _resolution_warmup(models, config)
    model_warmup_seconds = perf_counter() - started
    with (args.output / "frames.jsonl").open("x", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            jpeg = dataset_file(dataset, row["key"]).read_bytes()
            mask = dataset_file(dataset, row["mask_key"]).read_bytes()
            rgb_sha, mask_sha = hashlib.sha256(jpeg).hexdigest(), hashlib.sha256(mask).hexdigest()
            if rgb_sha != row["rgb_sha256"] or mask_sha != row["mask_sha256"]:
                raise ValueError(f"Sample bytes differ from parent skip journal: {row['key']}")
            bbox = json.loads(row["bbox_json"]) if isinstance(row["bbox_json"], str) else row["bbox_json"]
            before = perf_counter()
            result = process_frame(
                models, jpeg, mask, bbox, config, diagnostics=True, prior_skip_reason=row["prior_skip_reason"],
            )
            record = {
                **row, "index": index, "kind": row.get("sentinel") or row["split"],
                "elapsed_seconds": perf_counter() - before,
                "skip_reason": result.skip_reason, "metrics": result.metrics,
            }
            if result.jpeg_bytes is not None:
                record["candidate_sha256"] = hashlib.sha256(result.jpeg_bytes).hexdigest()
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            preview_group = (
                result.metrics["detector_source"], result.metrics["segmentation_source"],
                result.skip_reason, result.metrics.get("partial_feature_coverage"),
            )
            directed = row.get("sentinel") in ("r1_p1_73", "r1_p1_81")
            if directed or (len(previews) < 21 and preview_groups[preview_group] < 2):
                pixels, _ = decode_jpeg(jpeg)
                previews.append((record, _preview(pixels, result)))
                preview_groups[preview_group] += 1
            if index % 20 == 0 or index + 1 == len(rows):
                print(f"{index + 1}/{len(rows)} {result.skip_reason or 'blurred'}", flush=True)

    _contact_sheet(args.output / "comparisons.jpg", previews)
    summary = {
        "split": args.split,
        "samples_manifest_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(),
        "config": asdict(config),
        "gpu_visible_uuid": gpu_uuid,
        "provider_kernels_640_and_960": provider_nodes,
        "models": models.details(),
        "torch_peak_reserved_mib": models.torch.cuda.max_memory_reserved(0) / 1024**2,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "model_warmup_seconds": model_warmup_seconds,
        "elapsed_with_qc_seconds": perf_counter() - started,
        **_summary(records),
    }
    _write_json(args.output / "SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
