"""Multiprocess worker orchestration for DeepFillv2 marker removal."""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import queue
import traceback
from typing import Any

from Data_Process.common.sources import resolve_compute_devices
from Data_Process.common.storage import capture_output_scopes, restore_output_scopes

from .config import RemovalConfig
from .pipeline import run_camera_remove


def run_camera_jobs_on_devices(jobs: list[dict[str, Any]], devices: list[str], config: RemovalConfig) -> list[dict[str, Any]]:
    if not jobs:
        return []
    ctx = mp.get_context("spawn")
    job_queue = ctx.Queue()
    result_queue = ctx.Queue()
    for job in jobs:
        job_queue.put(job)
    for _ in devices:
        job_queue.put(None)

    workers = [
        ctx.Process(target=_scoped_worker_main, args=(worker_id, device, config, job_queue, result_queue, capture_output_scopes()), daemon=False)
        for worker_id, device in enumerate(devices)
    ]
    for worker in workers:
        worker.start()

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        while len(results) < len(jobs) and not errors:
            try:
                result = result_queue.get(timeout=10)
            except queue.Empty:
                if not any(worker.is_alive() for worker in workers):
                    errors.append("All marker-removal workers exited before completing every camera job")
                    break
                continue
            if result.get("type") == "worker_error":
                errors.append(
                    f"worker={result['worker_id']} device={result['device']} error={result['error']}\n"
                    f"{result['traceback']}"
                )
                break
            results.append(result)
            print(
                f"[marker-removal] done {len(results)}/{len(jobs)} "
                f"{result['session']} cam{result['camera_id']} device={result['device']}",
                flush=True,
            )
    finally:
        if errors:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
        for worker in workers:
            worker.join()
    if errors:
        raise RuntimeError("; ".join(errors))
    return results


def _scoped_worker_main(worker_id, device, config, job_queue, result_queue, scopes):
    with restore_output_scopes(scopes):
        worker_main(worker_id, device, config, job_queue, result_queue)


def worker_main(worker_id: int, device: str, config: RemovalConfig, job_queue, result_queue) -> None:
    try:
        from .deepfillv2 import DeepFillV2Inpainter

        worker_config = dataclasses.replace(config, device=device)
        inpainter = DeepFillV2Inpainter(
            worker_config.checkpoint,
            device,
            batch_size=worker_config.batch_size,
            roi_pad_px=worker_config.roi_pad_px,
            roi_min_size_px=worker_config.roi_min_size_px,
            roi_max_size_px=worker_config.roi_max_size_px,
            roi_merge_distance_px=worker_config.roi_merge_distance_px,
            blend_feather_px=worker_config.blend_feather_px,
        )
        while True:
            job = job_queue.get()
            if job is None:
                return
            try:
                result = run_camera_remove(
                    job["session"],
                    job["date"],
                    int(job["camera_id"]),
                    worker_config,
                    inpainter,
                    worker_id=worker_id,
                )
                result.update({"type": "job_result", "worker_id": worker_id, "device": device})
                result_queue.put(result)
            except Exception:
                result_queue.put(
                    {
                        "type": "worker_error",
                        "worker_id": worker_id,
                        "device": device,
                        "error": f"{job['session']} cam{job['camera_id']} failed",
                        "traceback": traceback.format_exc(),
                    }
                )
                return
    except Exception as exc:
        result_queue.put(
            {
                "type": "worker_error",
                "worker_id": worker_id,
                "device": device,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def resolve_devices(device: str, gpu_ids: str | None, max_gpus: int, min_free_gb: float, max_util: float) -> list[str]:
    return resolve_compute_devices(device, gpu_ids, max_gpus, min_free_gb, max_util)
