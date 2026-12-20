"""Run bounded CPU readers and persistent CUDA workers under one Dataset publisher."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import errno
from importlib.metadata import PackageNotFoundError, version
import json
import multiprocessing as mp
from multiprocessing.connection import Connection, wait as wait_connections
import os
from pathlib import Path
from pickle import UnpicklingError
from queue import Empty, Full, Queue
import sqlite3
import stat
import subprocess
import sys
from threading import Event, Thread
import time
import traceback

from Data_Process.dataset_maintenance.transaction import FileIdentity, MAINTENANCE_MARKER

from .journal import (
    DriftError, FrameSpec, InputFrame, Outcome, Publisher, SpaceError,
    directory_at, digest, media_parent, read_input, read_metadata_hashes, scoped_parts,
)
from .plan import (
    PLAN_DB, PLAN_SCHEMA, PLAN_SUMMARY, canonical_directory, check_separate, dataset_lock,
    open_plan, read_regular_at, recording_keys, sha256_file, strict_json, write_json,
)
from .round2_plan import ROUND2_PLAN_SCHEMA

GiB = 1 << 30
MiB = 1 << 20
DONE_STATES = ("blurred", "skipped_no_reliable_face", "error")
REPAIRED_KEYS = (
    "rgb/20260804/S6/rec20260804_200941_胡宇轩_S601_1/3/3_200941.727.jpg",
    "rgb/20260808/S11/rec20260808_145925_Samith_S1103_2/4/4_145931.750.jpg",
)


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    utilization_pct: int


@dataclass(frozen=True)
class Parameters:
    gpus: str = "auto"
    workers_per_gpu: str = "1"
    cpu_readers: int = 8
    cpu_threads_per_worker: int = 1
    inflight: int = 32
    commit_batch: int = 12
    spool_limit: int = 256 * MiB
    max_file_bytes: int = 8 * MiB
    min_free_bytes: int = 16 * GiB
    journal_reserve_bytes: int = 2 * GiB
    estimated_growth_bytes: int = 0
    projection_min_samples: int = 256
    space_wait_seconds: float = 30.0
    min_gpu_free_mib: int = 8192
    worker_peak_mib: int = 0
    gpu_reserve_mib: int = 0
    auto_max_gpu_utilization: int = 25
    worker_timeout: float = 180.0
    heartbeat_seconds: float = 15.0
    max_oom_retries: int = 1
    warmup: bool = False
    warmup_key: str = ""
    retry_errors: bool = False
    inference_mode: str = "first_pass"
    isolate_gpu_failures: bool = False

    def check(self) -> None:
        if not (
            self.inference_mode in ("first_pass", "second_pass")
            and self.cpu_readers > 0 and self.cpu_threads_per_worker > 0
            and 0 < self.commit_batch <= self.inflight <= 1024
            and self.max_file_bytes > 0 and self.spool_limit >= self.max_file_bytes
            and self.min_free_bytes >= 0 and self.journal_reserve_bytes >= 0
            and self.estimated_growth_bytes >= 0 and self.projection_min_samples > 0
            and self.space_wait_seconds >= 0 and self.min_gpu_free_mib >= 0
            and self.worker_peak_mib >= 0 and self.gpu_reserve_mib >= 0
            and 0 <= self.auto_max_gpu_utilization <= 100
            and self.worker_timeout > 0 and self.heartbeat_seconds > 0 and self.max_oom_retries >= 0
        ):
            raise ValueError("Invalid runtime limits")


class GpuUnavailable(RuntimeError):
    """Runtime cannot claim the requested GPU capacity safely."""


class WorkerFailure(RuntimeError):
    """A worker died or its required model pipeline failed."""


class GpuOOM(GpuUnavailable):
    def __init__(self, physical_id: int, message: str):
        self.physical_id = physical_id
        super().__init__(f"GPU {physical_id} out of memory: {message}")


def gpu_inventory() -> list[GPU]:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    result = []
    for line in raw.splitlines():
        index, uuid, name, total, used, free, utilization = (value.strip() for value in line.split(","))
        result.append(GPU(int(index), uuid, name, int(total), int(used), int(free), int(utilization)))
    return result


def gpu_processes(gpus: list[GPU]) -> list[dict]:
    uuids = {gpu.uuid: gpu.index for gpu in gpus}
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    result = []
    for line in raw.splitlines():
        uuid, pid, process, memory = (value.strip() for value in line.split(",", 3))
        if uuid in uuids:
            result.append({"gpu": uuids[uuid], "gpu_uuid": uuid, "pid": int(pid), "process": process,
                           "used_mib": int(memory)})
    return result


def _physical_indices(value: str) -> list[int]:
    try:
        result = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise ValueError("Use comma-separated physical GPU indices, or auto") from error
    if not 1 <= len(result) <= 4 or len(set(result)) != len(result) or any(index < 0 for index in result):
        raise ValueError("Choose one to four distinct physical GPU indices")
    return result


def gpu_reserve(gpu: GPU, params: Parameters) -> int:
    return params.gpu_reserve_mib or max(2048, (15 * gpu.total_mib + 99) // 100)


def choose_gpus(params: Parameters) -> list[tuple[GPU, int]]:
    available = {gpu.index: gpu for gpu in gpu_inventory()}
    try:
        worker_counts = (
            {int(index): int(count) for index, count in (item.split(":") for item in params.workers_per_gpu.split(","))}
            if ":" in params.workers_per_gpu else int(params.workers_per_gpu)
        )
    except ValueError as error:
        raise ValueError("Use a worker count or per-card values such as 3:2,5:1") from error
    if isinstance(worker_counts, dict):
        if params.gpus == "auto":
            raise ValueError("Per-card worker counts require explicit physical GPU indices")
        if set(worker_counts) != set(_physical_indices(params.gpus)):
            raise ValueError("Worker counts must cover exactly the selected GPU indices")
        if params.workers_per_gpu.count(":") != len(worker_counts):
            raise ValueError("Repeated GPU worker count")
        workers = worker_counts.__getitem__
    else:
        def workers(_index: int) -> int:
            return worker_counts

    def requirement(gpu: GPU) -> int:
        return max(params.min_gpu_free_mib, gpu_reserve(gpu, params) + workers(gpu.index) * params.worker_peak_mib)

    if params.gpus == "auto":
        ordered = sorted(available.values(), key=lambda gpu: (-gpu.free_mib, gpu.utilization_pct, gpu.index))
        selected = [gpu for gpu in ordered if gpu.free_mib >= requirement(gpu)
                    and gpu.utilization_pct <= params.auto_max_gpu_utilization][:4]
        if not selected:
            raise GpuUnavailable("No GPU meets the automatic memory and utilization thresholds")
    else:
        try:
            selected = [available[index] for index in _physical_indices(params.gpus)]
        except KeyError as error:
            raise GpuUnavailable(f"Physical GPU is absent: {error.args[0]}") from error
        if params.isolate_gpu_failures and (
            any(not gpu.uuid.startswith("GPU-") for gpu in selected)
            or len({gpu.uuid for gpu in selected}) != len(selected)
        ):
            raise GpuUnavailable("Explicit physical GPUs lack distinct CUDA UUIDs")
        for gpu in selected:
            if not params.isolate_gpu_failures and gpu.free_mib < requirement(gpu):
                raise GpuUnavailable(f"GPU {gpu.index} has {gpu.free_mib} MiB free; required {requirement(gpu)} MiB")
    schedule = [(gpu, workers(gpu.index)) for gpu in selected]
    if any(count < 1 for _, count in schedule) or sum(count for _, count in schedule) > params.inflight:
        raise ValueError("Worker count must be positive and fit the in-flight frame limit")
    return schedule


def _looks_like_oom(error: Exception) -> bool:
    label = str(error).casefold()
    return ("out of memory" in label or "cudaerrormemoryallocation" in label
            or "cuda_error_out_of_memory" in label or type(error).__name__ == "OutOfMemoryError")


def _inference_api(mode: str):
    if mode == "second_pass":
        from .second_pass import SecondPassConfig, SecondPassModels, process_frame
        return SecondPassConfig, SecondPassModels, process_frame
    from .inference import InferenceConfig, process_frame
    from .models import FaceModels
    return InferenceConfig, FaceModels, process_frame


def _infer(process_frame, models, config, item: InputFrame, mode: str = "first_pass") -> Outcome:
    kwargs = {}
    if mode == "second_pass":
        if not item.spec.prior_skip_reason:
            raise RuntimeError("Second-pass inference requires an original-byte first-pass skip")
        kwargs["prior_skip_reason"] = item.spec.prior_skip_reason
    result = process_frame(models, item.jpeg, item.mask, item.spec.bbox, config, **kwargs)
    if kwargs:
        result.metrics["prior_skip_reason"] = item.spec.prior_skip_reason
    if (result.jpeg_bytes is None) == (result.skip_reason is None):
        raise RuntimeError("Inference returned an invalid candidate/skip combination")
    if result.jpeg_bytes is not None:
        m = result.metrics
        if (
            m.get("outside_mask_changed_before_encode") != 0
            or m.get("input_size") != m.get("output_size")
            or not isinstance(m.get("input_size"), (list, tuple))
            or len(m["input_size"]) != 2
            or any(type(size) is not int or size <= 0 for size in m["input_size"])
            or m.get("input_format") != "JPEG" or m.get("output_format") != "JPEG"
        ):
            raise RuntimeError("Inference output lacks successful JPEG and compositing checks")
        if mode == "second_pass" and (
            not isinstance(m.get("covered_feature_regions"), (list, tuple))
            or len(set(m["covered_feature_regions"])) < 2
            or type(m.get("partial_feature_coverage")) is not bool
        ):
            raise RuntimeError("Second-pass candidate lacks two distinct covered facial feature regions")
    return Outcome(item.spec, item.input_sha256, item.mask_sha256, result.metrics,
                   jpeg=result.jpeg_bytes, skip_reason=result.skip_reason)


def _gpu_worker(gpu: GPU, cpu_threads: int, config_values: dict, mode: str, jobs, messages,
                warmup: InputFrame | None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(cpu_threads)
    pid = os.getpid()
    started = time.monotonic()
    try:
        import cv2
        import torch
        configuration, model_class, process_frame = _inference_api(mode)

        cv2.setNumThreads(cpu_threads)
        torch.set_num_threads(cpu_threads)
        torch.set_num_interop_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected exactly one UUID-isolated CUDA device for {gpu.uuid}")
        torch.cuda.set_device(0)
        config = configuration(**config_values)
        models = model_class(config, 0)
        cv2.setNumThreads(cpu_threads)
        torch.set_num_threads(cpu_threads)
        loaded = time.monotonic()
        if warmup is not None:
            _infer(process_frame, models, config, warmup, mode)
            torch.cuda.synchronize()
        messages.put(("ready", gpu.index, pid, {
            "uuid": gpu.uuid, "local_cuda_index": 0, "model_load_seconds": loaded - started,
            "warmup_seconds": time.monotonic() - loaded if warmup is not None else 0,
            "backend": models.details(),
        }))
        while True:
            item = jobs.get()
            try:
                before = time.monotonic()
                outcome = _infer(process_frame, models, config, item, mode)
            except ValueError as error:
                outcome = Outcome(
                    item.spec, item.input_sha256, item.mask_sha256, {"error": str(error)[:1000]},
                    error_reason="invalid_input_media_or_annotation",
                )
                if item.spec.prior_skip_reason:
                    outcome.metrics["prior_skip_reason"] = item.spec.prior_skip_reason
            outcome.metrics["worker_pid"] = pid
            outcome.metrics["physical_gpu"] = gpu.index
            outcome.metrics["worker_seconds"] = time.monotonic() - before
            messages.put(("result", gpu.index, pid, outcome))
    except Exception as error:
        messages.put(("oom" if _looks_like_oom(error) else "failure", gpu.index, pid, traceback.format_exc()[-12000:]))


class WorkerPool:
    def __init__(self, schedule: list[tuple[GPU, int]], params: Parameters,
                 config: dict, warmup: InputFrame | None):
        self.schedule = schedule
        self.params = params
        self.config = config
        self.warmup = warmup
        self.context = mp.get_context("spawn")
        self.messages = self._message_queue(params.inflight + sum(count for _, count in schedule))
        self.jobs = {}
        self.processes = []
        self.active = {}
        self.card_counts = Counter()
        self.capacity = {gpu.index: 2 * count for gpu, count in schedule}
        self.ready_workers = set()
        self.started = time.monotonic()

    def _message_queue(self, size: int):
        return self.context.Queue(maxsize=size)

    def __enter__(self):
        try:
            for gpu, count in self.schedule:
                queue = self.context.Queue(maxsize=self.capacity[gpu.index])
                self.jobs[gpu.index] = queue
                for number in range(count):
                    process = self.context.Process(
                        target=_gpu_worker,
                        args=(gpu, self.params.cpu_threads_per_worker, self.config, self.params.inference_mode,
                              queue, self.messages, self.warmup),
                        name=f"face-blur-gpu{gpu.index}-{number + 1}",
                    )
                    process.start()
                    self.processes.append(process)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        for queue in (*self.jobs.values(), self.messages):
            queue.cancel_join_thread()
            queue.close()

    def submit(self, item: InputFrame) -> bool:
        order = sorted(self.jobs, key=lambda index: self.card_counts[index] / self.capacity[index])
        for index in order:
            if not self.card_ready(index) or self.card_counts[index] >= self.capacity[index]:
                continue
            try:
                self.jobs[index].put_nowait(item)
            except Full:
                continue
            self.card_counts[index] += 1
            self.active[item.spec.id] = (index, time.monotonic())
            return True
        return False

    def card_ready(self, index: int) -> bool:
        return len(self.ready_workers) == len(self.processes)

    @property
    def receiving(self) -> bool:
        return bool(self.active) or len(self.ready_workers) < len(self.processes)

    def receive(self, timeout: float):
        try:
            kind, index, pid, payload = self.messages.get(timeout=timeout)
        except Empty:
            now = time.monotonic()
            for process in self.processes:
                if process.exitcode is not None:
                    raise WorkerFailure(f"{process.name} (PID {process.pid}) exited {process.exitcode}")
            if any(now - sent > self.params.worker_timeout for _, sent in self.active.values()):
                raise WorkerFailure("A frame exceeded the CUDA worker timeout")
            if len(self.ready_workers) < len(self.processes) and now - self.started > self.params.worker_timeout:
                raise WorkerFailure("CUDA worker model startup and warmup timed out")
            return None
        if kind == "oom":
            raise GpuOOM(index, payload)
        if kind == "failure":
            raise WorkerFailure(f"GPU {index} worker {pid} failed: {payload}")
        if kind == "result":
            expected, _ = self.active.pop(payload.spec.id)
            if index != expected:
                raise WorkerFailure(f"GPU assignment differs for frame {payload.spec.id}")
            self.card_counts[index] -= 1
        elif kind == "ready":
            if pid in self.ready_workers:
                raise WorkerFailure(f"GPU worker {pid} registered readiness twice")
            self.ready_workers.add(pid)
        return kind, index, pid, payload


@dataclass
class _ResultSender:
    connection: Connection

    def put(self, message) -> None:
        self.connection.send(message)


@dataclass
class _GpuRetirement:
    event: dict
    inputs: list[InputFrame]


class IsolatingWorkerPool(WorkerPool):
    """Give each card its own IPC readers and retire only the failed card."""

    def __init__(self, schedule, params, config, warmup):
        super().__init__(schedule, params, config, warmup)
        self.card_processes = {gpu.index: {} for gpu, _ in schedule}
        self.card_readers = {gpu.index: {} for gpu, _ in schedule}
        self.card_stops = {gpu.index: Event() for gpu, _ in schedule}
        self.card_threads = {}
        self.card_uuids = {gpu.index: gpu.uuid for gpu, _ in schedule}
        self.sent_inputs = {}
        self.delivered_frames = set()
        self.delivered_readiness = set()
        self.delivered_failures = set()
        self.retirements = []
        self.shutdown_threads = []

    def _message_queue(self, size: int):
        # The extra entries accommodate each worker's ordered EOF notification
        # in addition to at most one outstanding result per dispatched frame.
        return Queue(maxsize=size + sum(count for _, count in self.schedule))

    def __enter__(self):
        try:
            for gpu, count in self.schedule:
                index = gpu.index
                jobs = self.context.Queue(maxsize=self.capacity[index])
                self.jobs[index] = jobs
                for number in range(count):
                    reader, sender = self.context.Pipe(duplex=False)
                    process = self.context.Process(
                        target=_gpu_worker,
                        args=(gpu, self.params.cpu_threads_per_worker, self.config, self.params.inference_mode,
                              jobs, _ResultSender(sender), self.warmup),
                        name=f"face-blur-gpu{index}-{number + 1}",
                    )
                    try:
                        process.start()
                    except BaseException:
                        reader.close()
                        raise
                    finally:
                        sender.close()
                    self.processes.append(process)
                    self.card_processes[index][process.pid] = process
                    self.card_readers[index][reader] = process.pid
                thread = Thread(target=self._relay_card, args=(index,), name=f"face-blur-results-{index}",
                                daemon=True)
                thread.start()
                self.card_threads[index] = thread
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _relay_card(self, index: int) -> None:
        readers = self.card_readers[index].copy()
        stopped = self.card_stops[index]
        try:
            while readers and not stopped.is_set():
                for reader in wait_connections(readers, timeout=0.1):
                    pid = readers[reader]
                    try:
                        packet = reader.recv()
                    except (EOFError, OSError, UnpicklingError) as error:
                        del readers[reader]
                        reader.close()
                        packet = ("worker_exit", index, pid, str(error) or "Worker result pipe closed")
                    if isinstance(packet, tuple) and len(packet) == 4 and packet[1:3] == (index, pid):
                        if packet[0] == "result" and isinstance(packet[3], Outcome):
                            self.delivered_frames.add((index, packet[3].spec.id))
                        elif packet[0] == "ready":
                            self.delivered_readiness.add(pid)
                        elif packet[0] in ("oom", "failure", "worker_exit"):
                            self.delivered_failures.add(index)
                    while not stopped.is_set():
                        try:
                            self.messages.put((index, pid, packet), timeout=0.1)
                            break
                        except Full:
                            continue
        finally:
            for reader in readers:
                reader.close()

    @staticmethod
    def _reap_card(processes, relay) -> None:
        deadline = time.monotonic() + 1
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
        for process in processes:
            process.join()
            process.close()
        if relay is not None:
            relay.join()

    def _stop_card(self, index: int) -> None:
        self.card_stops[index].set()
        processes = list(self.card_processes[index].values())
        for process in processes:
            if process.is_alive():
                process.terminate()
        jobs = self.jobs.pop(index)
        jobs.cancel_join_thread()
        jobs.close()
        relay = self.card_threads.get(index)
        if relay is None:
            for reader in self.card_readers[index]:
                reader.close()
        thread = Thread(target=self._reap_card, args=(processes, relay),
                        name=f"face-blur-reap-{index}", daemon=True)
        thread.start()
        self.shutdown_threads.append(thread)

    def __exit__(self, *_):
        for index in tuple(self.jobs):
            self._stop_card(index)
        for thread in self.shutdown_threads:
            thread.join(timeout=3)

    def submit(self, item: InputFrame) -> bool:
        if not super().submit(item):
            return False
        self.sent_inputs[item.spec.id] = item
        return True

    def card_ready(self, index: int) -> bool:
        return self.ready_workers.issuperset(self.card_processes[index])

    @property
    def receiving(self) -> bool:
        return bool(self.active) or any(not self.card_ready(index) for index in self.jobs)

    def _retire(self, index: int, pid: int | None, kind: str, reason: str):
        owed = [frame_id for frame_id, (gpu, _) in self.active.items() if gpu == index]
        inputs = [self.sent_inputs.pop(frame_id) for frame_id in owed]
        for frame_id in owed:
            del self.active[frame_id]
        card_pids = sorted(self.card_processes[index])
        self.ready_workers.difference_update(card_pids)
        self._stop_card(index)
        event = {"physical_gpu": index, "gpu_uuid": self.card_uuids[index],
                 "worker_pid": pid, "retired_worker_pids": card_pids, "kind": kind,
                 "reason": reason[-12000:], "requeued_frames": len(inputs), "at": timestamp(),
                 "remaining_physical_gpus": sorted(self.jobs)}
        self.retirements.append(event)
        return "gpu_retired", index, pid, _GpuRetirement(event, inputs)

    def _expired(self):
        now = time.monotonic()
        for frame_id, (index, sent) in self.active.items():
            if (now - sent > self.params.worker_timeout and index not in self.delivered_failures
                    and (index, frame_id) not in self.delivered_frames):
                return self._retire(index, None, "frame_timeout", "A dispatched frame exceeded the CUDA worker timeout")
        if now - self.started > self.params.worker_timeout:
            for index in self.jobs:
                if index not in self.delivered_failures and any(
                    pid not in self.ready_workers and pid not in self.delivered_readiness
                    for pid in self.card_processes[index]
                ):
                    return self._retire(index, None, "startup_timeout", "CUDA worker startup and warmup timed out")
        return None

    def receive(self, timeout: float):
        expired = self._expired()
        if expired:
            return expired
        try:
            index, pid, packet = self.messages.get(timeout=timeout)
        except Empty:
            return self._expired()
        if index not in self.jobs:
            if isinstance(packet, tuple) and len(packet) == 4 and isinstance(packet[3], Outcome):
                self.delivered_frames.discard((index, packet[3].spec.id))
            return None
        if not isinstance(packet, tuple) or len(packet) != 4 or packet[1:3] != (index, pid):
            return self._retire(index, pid, "worker_protocol", "Result channel GPU or PID did not match its sender")
        kind, _, _, payload = packet
        if kind in ("oom", "failure", "worker_exit"):
            if kind == "worker_exit":
                process = self.card_processes[index][pid]
                process.join(timeout=0.02)
                payload = f"{payload}; exit code {process.exitcode}"
            return self._retire(index, pid, kind, str(payload))
        if kind == "ready":
            if (pid in self.ready_workers or not isinstance(payload, dict)
                    or payload.get("uuid") != self.card_uuids[index] or payload.get("local_cuda_index") != 0):
                return self._retire(index, pid, "worker_protocol", "Invalid or duplicate CUDA readiness")
            self.ready_workers.add(pid)
            self.delivered_readiness.discard(pid)
        elif kind == "result":
            sent = self.sent_inputs.get(payload.spec.id) if isinstance(payload, Outcome) else None
            if (sent is None or self.active[sent.spec.id][0] != index or pid not in self.ready_workers
                    or payload.spec != sent.spec or payload.input_sha256 != sent.input_sha256
                    or payload.mask_sha256 != sent.mask_sha256 or not isinstance(payload.metrics, dict)
                    or payload.metrics.get("worker_pid") != pid or payload.metrics.get("physical_gpu") != index):
                return self._retire(index, pid, "worker_protocol", "Result did not match a frame bound to its GPU")
            del self.active[sent.spec.id]
            del self.sent_inputs[sent.spec.id]
            self.delivered_frames.discard((index, sent.spec.id))
            self.card_counts[index] -= 1
        else:
            return self._retire(index, pid, "worker_protocol", f"Unrecognized worker message: {kind}")
        return kind, index, pid, payload


def load_frozen_plan(plan_dir: Path, expected_hash: str | None) -> tuple[sqlite3.Connection, dict]:
    receipt = strict_json((plan_dir / PLAN_SUMMARY).read_bytes())
    if (receipt.get("schema") not in (PLAN_SCHEMA, ROUND2_PLAN_SCHEMA)
            or receipt.get("status") != "pass" or receipt.get("issue_count")):
        raise DriftError("Frozen plan failed or has an invalid receipt")
    path = plan_dir / PLAN_DB
    actual_hash = sha256_file(path)
    if actual_hash != receipt.get("plan_sha256") or (expected_hash is not None and actual_hash != expected_hash):
        raise DriftError("Frozen plan digest differs from the authorized receipt")
    plan = open_plan(path)
    try:
        row = plan.execute("SELECT payload FROM settings WHERE id = 1").fetchone()
        expected = dict(receipt)
        del expected["plan_sha256"]
        if row is None or json.loads(row[0]) != expected:
            raise DriftError("Frozen plan settings differ from its receipt")
    except BaseException:
        plan.close()
        raise
    return plan, receipt


def bind_inference(config_path: Path, mode: str = "first_pass") -> tuple[dict, dict]:
    configuration, _, _ = _inference_api(mode)
    requested = strict_json(config_path.read_bytes())
    requested_config = configuration(**requested)
    config = asdict(requested_config)
    weights = {}
    names = ["segmentation_model", "detector_model"]
    if mode == "second_pass" and config.get("fallback_segmentation_model"):
        names.append("fallback_segmentation_model")
    for name in names:
        path = Path(config[name]).resolve(strict=True)
        config[name] = str(path)
        weights[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    source = Path(__file__).parent
    module_names = ["image_ops.py", "inference.py", "models.py"]
    if mode == "second_pass":
        module_names.append("second_pass.py")
    modules = {name: sha256_file(source / name) for name in module_names}
    packages = {}
    for name in ("torch", "onnxruntime-gpu", "opencv-python", "Pillow", "numpy", "TurboJPEG"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return config, {"config": config, "model_weights": weights, "algorithm_code_sha256": modules,
                    "python": sys.version.split()[0], "package_versions": packages}


def metadata_guard(plan: sqlite3.Connection, root_fd: int, root: Path) -> int:
    expected = {}
    for row in plan.execute("SELECT key, meta_sha256, bbox_sha256 FROM recordings"):
        expected[row["key"]] = (row["meta_sha256"], row["bbox_sha256"])
    if set(recording_keys(root)) != set(expected):
        raise DriftError("Formal recording membership differs from the frozen plan")
    for key, hashes in expected.items():
        if read_metadata_hashes(root_fd, key) != hashes:
            raise DriftError(f"Recording metadata or bbox bytes changed: {key}")
    return 2 * len(expected)


def non_target_snapshot(root_fd: int, date_list: list[str]) -> dict:
    snapshot = {}
    for relative in ("README.md", "RGB_dataset_statistics.json", "bvh", "mocap", "smpl", "pressure",
                     "config/time_alignment", "config/foot_sensor_layout",
                     *(f"config/calibration/{date}.json" for date in date_list)):
        parts = tuple(relative.split("/"))
        try:
            with directory_at(root_fd, parts[:-1]) as descriptor:
                info = os.stat(parts[-1], dir_fd=descriptor, follow_symlinks=False)
                record = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
                if relative.endswith((".md", ".json")):
                    record.append(digest(read_regular_at(descriptor, parts[-1])[0]))
                snapshot[relative] = record
        except FileNotFoundError:
            snapshot[relative] = None
    return snapshot


def pending_frames(plan: sqlite3.Connection, database: sqlite3.Connection):
    last_id = 0
    while True:
        rows = plan.execute("SELECT * FROM frames WHERE id > ? AND eligible = 1 ORDER BY id LIMIT 512",
                            (last_id,)).fetchall()
        if not rows:
            return
        present = {row[0] for row in database.execute(
            "SELECT frame_id FROM results WHERE frame_id BETWEEN ? AND ?", (rows[0]["id"], rows[-1]["id"]),
        )}
        retries = {row[0]: (row[1], row[2]) for row in database.execute(
            "SELECT frame_id,input_sha256,mask_sha256 FROM error_retries WHERE frame_id BETWEEN ? AND ?",
            (rows[0]["id"], rows[-1]["id"]),
        )}
        for row in rows:
            if row["id"] not in present:
                frame = FrameSpec.from_row(row)
                if row["id"] in retries:
                    image_hash, mask_hash = retries[row["id"]]
                    if (frame.expected_input_sha256 not in (None, image_hash)
                            or frame.expected_mask_sha256 not in (None, mask_hash)):
                        raise DriftError(f"Retry history differs from parent skip binding: {frame.key}")
                    frame = replace(frame, expected_input_sha256=image_hash, expected_mask_sha256=mask_hash)
                yield frame
        last_id = rows[-1]["id"]


class SpaceBudget:
    def __init__(self, root_fd: int, receipt: dict, params: Parameters):
        self.root_fd = root_fd
        self.receipt = receipt
        self.params = params
        self.completed = 0
        self.net = 0
        self.completed_by_stratum = Counter()
        self.net_by_stratum = Counter()
        self.population_by_stratum = {}
        for key, counts in receipt["by_date_camera"].items():
            linked = counts.get("rgb_nlink_gt1", 0)
            self.population_by_stratum[f"{key}/0"] = counts["eligible"] - linked
            if linked:
                self.population_by_stratum[f"{key}/1"] = linked
        self.max_committed_net_bytes = 0
        self.min_observed_free_bytes = None
        self.latest = None

    def update(self, database: sqlite3.Connection, plan: sqlite3.Connection) -> None:
        plan_file = Path(plan.execute("PRAGMA database_list").fetchone()["file"])
        database.execute("ATTACH DATABASE ? AS frozen", (f"{plan_file.as_uri()}?mode=ro&immutable=1",))
        try:
            rows = database.execute(
                """SELECT substr(r.target,5,8) AS date, f.camera, f.rgb_nlink>1 AS linked,
                   count(*) AS completed, coalesce(sum(r.output_allocated - r.reclaimed_allocated),0) AS net
                   FROM results r JOIN frozen.frames f ON f.id=r.frame_id
                   WHERE r.state IN ('blurred','skipped_no_reliable_face') GROUP BY date,f.camera,linked""",
            ).fetchall()
        finally:
            database.execute("DETACH DATABASE frozen")
        self.completed_by_stratum.clear()
        self.net_by_stratum.clear()
        for row in rows:
            stratum = f"{row['date']}/{row['camera']}/{row['linked']}"
            self.completed_by_stratum[stratum] = row["completed"]
            self.net_by_stratum[stratum] = row["net"]
        self.completed = self.completed_by_stratum.total()
        self.net = self.net_by_stratum.total()
        self.max_committed_net_bytes = max(self.max_committed_net_bytes, self.net)

    def record(self, completed: Counter, net: dict) -> None:
        self.completed_by_stratum.update(completed)
        self.net_by_stratum.update(net)
        self.completed += completed.total()
        self.net += sum(net.values())
        self.max_committed_net_bytes = max(self.max_committed_net_bytes, self.net)

    def snapshot(self) -> dict:
        try:
            fs = os.fstatvfs(self.root_fd)
        except OSError as error:
            if error.errno == errno.EBADF and self.latest is not None:
                return self.latest
            raise
        free = fs.f_bavail * fs.f_frsize
        self.min_observed_free_bytes = (free if self.min_observed_free_bytes is None
                                        else min(free, self.min_observed_free_bytes))
        total = self.receipt["counts"]["eligible"]
        remaining = max(0, total - self.completed)
        configured = self.params.estimated_growth_bytes * remaining // total
        stratum_projection = {}
        for stratum, population in self.population_by_stratum.items():
            measured = self.completed_by_stratum[stratum]
            remaining_in_stratum = max(0, population - measured)
            if measured >= self.params.projection_min_samples and remaining_in_stratum:
                stratum_projection[stratum] = (
                    max(0, self.net_by_stratum[stratum]) * remaining_in_stratum // measured
                )
        # Never project hard-linked or single-camera samples onto unrelated populations.
        rolling = sum(stratum_projection.values())
        forecast = max(configured, rolling)
        threshold = (self.params.min_free_bytes + self.params.journal_reserve_bytes
                     + self.params.spool_limit + forecast)
        self.latest = {
            "free_bytes": free, "minimum_free_bytes_observed": self.min_observed_free_bytes,
            "free_inodes": fs.f_favail,
            "committed_net_allocated_bytes": self.net, "maximum_net_allocated_bytes": self.max_committed_net_bytes,
            "estimated_remaining_growth_bytes": forecast, "rolling_remaining_growth_bytes": rolling,
            "rolling_growth_bytes_by_date_camera_and_link_class": stratum_projection,
            "minimum_free_bytes": self.params.min_free_bytes, "required_free_bytes": threshold,
            "spool_limit_bytes": self.params.spool_limit, "journal_reserve_bytes": self.params.journal_reserve_bytes,
        }
        return self.latest

    def check(self, heartbeat) -> None:
        end = time.monotonic() + self.params.space_wait_seconds
        while True:
            data = self.snapshot()
            if data["free_bytes"] > data["required_free_bytes"] and data["free_inodes"] > self.params.inflight:
                return
            heartbeat("waiting_for_free_space", force=True)
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise SpaceError(
                    f"Filesystem budget exhausted: available={data['free_bytes']}, "
                    f"required={data['required_free_bytes']}, available_inodes={data['free_inodes']}",
                )
            time.sleep(min(2.0, remaining))


def _run_pipeline(publisher: Publisher, plan: sqlite3.Connection, schedule: list[tuple[GPU, int]],
                  params: Parameters, config: dict, budget: SpaceBudget, state, warmup: InputFrame | None) -> None:
    source = pending_frames(plan, publisher.database)
    ready = deque()
    reads = {}
    batch = []
    source_finished = False
    batch_start = None
    pool_class = IsolatingWorkerPool if params.isolate_gpu_failures else WorkerPool
    with (
        ThreadPoolExecutor(max_workers=params.cpu_readers) as cpu,
        pool_class(schedule, params, config, warmup) as pool,
    ):
        state.start_pool(pool)
        while not source_finished or reads or ready or pool.active or batch:
            occupancy = len(reads) + len(ready) + len(pool.active) + len(batch)
            while (pool.jobs and not source_finished and occupancy < params.inflight
                   and len(reads) < 2 * params.cpu_readers):
                spec = next(source, None)
                if spec is None:
                    source_finished = True
                    break
                reads[cpu.submit(read_input, publisher.root_fd, spec, params.max_file_bytes)] = spec
                occupancy += 1

            for future in tuple(reads) if pool.jobs else ():
                if not future.done():
                    continue
                spec = reads.pop(future)
                try:
                    ready.append(future.result())
                except (OSError, ValueError, DriftError) as error:
                    metrics = {"error": str(error)[:1000]}
                    if spec.prior_skip_reason:
                        metrics["prior_skip_reason"] = spec.prior_skip_reason
                    batch.append(Outcome(spec, None, None, metrics,
                                         error_reason="input_identity_or_io_error"))

            while ready and pool.submit(ready[0]):
                ready.popleft()

            retired_card = False
            if pool.receiving:
                message = pool.receive(timeout=0.02 if reads or ready else 0.2)
                while message is not None:
                    kind, index, pid, payload = message
                    if kind == "result":
                        if payload.jpeg is not None and len(payload.jpeg) > params.max_file_bytes:
                            raise SpaceError(f"Candidate exceeds configured per-frame byte limit: {payload.spec.key}")
                        batch.append(payload)
                        state.computed += 1
                    elif kind == "gpu_retired":
                        ready.extendleft(reversed(payload.inputs))
                        state.record_gpu_failure(payload.event)
                        retired_card = True
                    else:
                        state.record_worker(index, pid, payload)
                    if len(batch) >= params.commit_batch:
                        break
                    message = pool.receive(timeout=0)

            if batch and batch_start is None:
                batch_start = time.monotonic()
            if batch and (
                not pool.jobs or len(batch) >= params.commit_batch or time.monotonic() - batch_start >= 0.75
                or (source_finished and not reads and not ready and not pool.active)
            ):
                budget.check(state.heartbeat)
                to_publish = batch[:params.commit_batch]
                while sum(len(item.jpeg or b"") + 4096 for item in to_publish if item.jpeg is not None) > params.spool_limit:
                    if len(to_publish) == 1:
                        raise SpaceError("Single candidate does not fit configured spool limit")
                    to_publish = to_publish[:len(to_publish) // 2]
                commit_started = time.monotonic()
                receipt = publisher.publish_batch(to_publish)
                state.record_commit(to_publish, receipt, time.monotonic() - commit_started)
                del batch[:len(to_publish)]
                batch_start = time.monotonic() if batch else None
            state.heartbeat("running", force=retired_card, active={
                "cpu_reads": len(reads), "ready_frames": len(ready), "gpu_frames": len(pool.active),
                "commit_buffer": len(batch),
            })
            if not pool.jobs and not batch:
                if sum(state.counts[key] for key in DONE_STATES) == state.plan_receipt["counts"]["eligible"]:
                    break
                for future in reads:
                    future.cancel()
                failures = ", ".join(f"GPU {item['physical_gpu']} ({item['kind']})" for item in pool.retirements)
                raise GpuUnavailable(f"All selected physical GPUs failed: {failures}")


def _summary_groups(database: sqlite3.Connection) -> dict:
    result = {}
    rows = database.execute(
        """SELECT substr(target,5,8) AS date, substr(target,-16,1) AS camera,
           state, coalesce(reason,'') AS reason, count(*) AS total,
           sum(input_size) AS input_bytes, coalesce(sum(output_size),0) AS output_bytes,
           coalesce(sum(output_allocated - reclaimed_allocated),0) AS net_bytes
           FROM results GROUP BY date,camera,state,reason""",
    )
    for row in rows:
        entry = result.setdefault(f"{row['date']}/{row['camera']}", {
            "counts": {}, "skip_reasons": {}, "error_reasons": {}, "input_bytes": 0,
            "candidate_bytes": 0, "net_allocated_bytes": 0,
        })
        entry["counts"][row["state"]] = entry["counts"].get(row["state"], 0) + row["total"]
        if row["reason"]:
            bucket = entry["skip_reasons"] if row["state"] == "skipped_no_reliable_face" else entry["error_reasons"]
            bucket[row["reason"]] = bucket.get(row["reason"], 0) + row["total"]
        entry["input_bytes"] += row["input_bytes"]
        entry["candidate_bytes"] += row["output_bytes"]
        entry["net_allocated_bytes"] += row["net_bytes"]
    return result


def _round2_summary(database: sqlite3.Connection) -> dict:
    result = {
        "blurred_full_visible_feature_coverage": 0, "blurred_partial_visible_feature_coverage": 0,
        "blurred_admitted_by_feature_count": 0, "blurred_by_detector_source": {},
        "blurred_by_segmentation_source": {}, "outcomes_by_parent_skip_reason": {},
    }
    for row in database.execute(
        """SELECT json_extract(metrics,'$.prior_skip_reason') AS prior, state,
           json_extract(metrics,'$.partial_feature_coverage') AS partial,
           json_extract(metrics,'$.admitted_by_feature_count') AS admitted,
           json_extract(metrics,'$.detector_source') AS detector,
           json_extract(metrics,'$.segmentation_source') AS segmenter,count(*) AS count
           FROM results GROUP BY prior,state,partial,admitted,detector,segmenter""",
    ):
        prior = result["outcomes_by_parent_skip_reason"].setdefault(row["prior"] or "<missing>", {})
        prior[row["state"]] = prior.get(row["state"], 0) + row["count"]
        if row["state"] == "blurred":
            key = "blurred_partial_visible_feature_coverage" if row["partial"] else "blurred_full_visible_feature_coverage"
            result[key] += row["count"]
            if row["admitted"]:
                result["blurred_admitted_by_feature_count"] += row["count"]
            for group, origin in (("blurred_by_detector_source", row["detector"]),
                                  ("blurred_by_segmentation_source", row["segmenter"])):
                result[group][origin or "<missing>"] = result[group].get(origin or "<missing>", 0) + row["count"]
    return result


def _verify_rgb_inventory(plan: sqlite3.Connection, root_fd: int, receipt: dict) -> dict:
    round2 = receipt["schema"] == ROUND2_PLAN_SCHEMA
    protected_count = 0
    full_count = 0
    for row in plan.execute("SELECT id, key FROM recordings"):
        key = row["key"]
        by_camera = {}
        for frame in plan.execute("SELECT camera, key FROM frames WHERE recording_id = ?", (row["id"],)):
            by_camera.setdefault(frame["camera"], {})[frame["key"].rsplit("/", 1)[-1]] = None
        if round2:
            protected = plan.execute(
                """SELECT camera,key,rgb_dev,rgb_ino,rgb_size,rgb_mtime_ns
                   FROM protected_frames WHERE recording_id = ?""",
                (row["id"],),
            )
            for frame in protected:
                name = frame["key"].rsplit("/", 1)[-1]
                current = by_camera.setdefault(frame["camera"], {})
                if name in current:
                    raise DriftError(f"Parent-blurred image is unexpectedly eligible: {frame['key']}")
                current[name] = FileIdentity(frame["rgb_dev"], frame["rgb_ino"], frame["rgb_size"], frame["rgb_mtime_ns"])
        for camera in range(1, 5):
            expected = by_camera.get(camera, {})
            with directory_at(root_fd, (*scoped_parts(key), str(camera))) as parent:
                with os.scandir(parent) as files:
                    seen = set()
                    for entry in files:
                        if not entry.name.lower().endswith((".jpg", ".jpeg")):
                            continue
                        seen.add(entry.name)
                        identity = expected.get(entry.name)
                        if identity is not None:
                            info = entry.stat(follow_symlinks=False)
                            if not stat.S_ISREG(info.st_mode) or FileIdentity.from_stat(info) != identity:
                                raise DriftError(f"Already blurred first-pass image changed: {key}/{camera}/{entry.name}")
                            protected_count += 1
                if seen != expected.keys():
                    raise DriftError(f"Formal RGB names differ from the frozen inventory in {key}/{camera}")
                full_count += len(seen)
    if full_count != receipt.get("full_rgb_count", receipt["counts"]["rgb"]):
        raise DriftError("Formal RGB inventory count differs from the frozen plan")
    if protected_count != receipt.get("protected_parent_blur_count", 0):
        raise DriftError("Previously blurred first-pass inventory count differs")
    if not round2:
        return {"rgb_name_count": full_count}
    keys = {row[0] for row in plan.execute(
        "SELECT min(id) FROM protected_frames GROUP BY substr(key,5,8)",
    )}
    for key in REPAIRED_KEYS:
        row = plan.execute("SELECT id FROM protected_frames WHERE key=?", (key,)).fetchone()
        if row is not None:
            keys.add(row[0])
    checked = []
    for frame_id in sorted(keys):
        row = plan.execute("SELECT * FROM protected_frames WHERE id=?", (frame_id,)).fetchone()
        identity = FileIdentity(row["rgb_dev"], row["rgb_ino"], row["rgb_size"], row["rgb_mtime_ns"])
        with media_parent(root_fd, row["key"]) as (parent, name):
            payload, _ = read_regular_at(parent, name, identity, max_bytes=identity.size)
        if digest(payload) != row["rgb_sha256"]:
            raise DriftError(f"Previously blurred image sample differs: {row['key']}")
        checked.append({"key": row["key"], "sha256": row["rgb_sha256"]})
    return {"rgb_name_count": full_count, "protected_parent_blur_identities_verified": protected_count,
            "protected_parent_blur_hash_samples": checked, "parent": receipt["parent"]}


def verify_final(publisher: Publisher, plan: sqlite3.Connection, root: Path,
                 receipt: dict, initial_non_targets: dict) -> dict:
    database = publisher.database
    root_fd = publisher.root_fd
    plan_file = Path(plan.execute("PRAGMA database_list").fetchone()["file"])
    database.execute("ATTACH DATABASE ? AS frozen", (f"{plan_file.as_uri()}?mode=ro&immutable=1",))
    try:
        mismatches = database.execute(
            """SELECT count(*) FROM frozen.frames f LEFT JOIN results r ON r.frame_id = f.id
               WHERE r.target IS NULL OR r.target != f.key OR f.eligible != 1 OR r.input_size != f.rgb_size
               OR r.state NOT IN ('blurred','skipped_no_reliable_face')
               OR length(coalesce(r.input_sha256,'')) != 64 OR length(coalesce(r.mask_sha256,'')) != 64
               OR (r.state = 'blurred' AND (length(coalesce(r.output_sha256,'')) != 64
                    OR json_extract(r.metrics,'$.outside_mask_changed_before_encode') IS NOT 0
                    OR json_extract(r.metrics,'$.input_format') IS NOT 'JPEG'
                    OR json_extract(r.metrics,'$.output_format') IS NOT 'JPEG'
                    OR json_extract(r.metrics,'$.input_size') IS NOT json_extract(r.metrics,'$.output_size')))
               OR (r.state = 'skipped_no_reliable_face' AND (r.reason IS NULL OR r.output_sha256 IS NOT NULL))""",
        ).fetchone()[0]
        if receipt["schema"] == ROUND2_PLAN_SCHEMA:
            mismatches += database.execute(
                """SELECT count(*) FROM results r LEFT JOIN frozen.frames f ON r.frame_id=f.id
                   WHERE f.id IS NULL OR r.input_sha256 IS NOT f.expected_input_sha256
                   OR r.mask_sha256 IS NOT f.expected_mask_sha256
                   OR json_extract(r.metrics,'$.prior_skip_reason') IS NOT f.prior_skip_reason
                   OR (r.state='blurred' AND (
                       coalesce(json_array_length(r.metrics,'$.covered_feature_regions'),0) < 2
                       OR coalesce(json_type(r.metrics,'$.partial_feature_coverage'),'') NOT IN ('true','false')))""",
            ).fetchone()[0]
    finally:
        database.execute("DETACH DATABASE frozen")
    if mismatches:
        raise DriftError(f"{mismatches} terminal rows are missing, invalid or outside the frozen frame binding")
    metadata_count = metadata_guard(plan, root_fd, root)
    date_list = sorted({key.split("/")[0] for key in receipt["by_date_camera"]})
    if non_target_snapshot(root_fd, date_list) != initial_non_targets:
        raise DriftError("Sampled non-target Dataset identities changed during execution")

    samples = {row[0] for row in database.execute(
        """SELECT min(frame_id) FROM results
           WHERE state IN ('blurred','skipped_no_reliable_face')
           GROUP BY substr(target,5,8), substr(target,-16,1), state""",
    )}
    for key in REPAIRED_KEYS:
        row = plan.execute("SELECT id FROM frames WHERE key = ?", (key,)).fetchone()
        if row is not None:
            samples.add(row[0])

    inventory = _verify_rgb_inventory(plan, root_fd, receipt)

    checked = []
    for frame_id in sorted(samples):
        frame = FrameSpec.from_row(plan.execute("SELECT * FROM frames WHERE id = ?", (frame_id,)).fetchone())
        row = database.execute("SELECT * FROM results WHERE frame_id = ?", (frame_id,)).fetchone()
        if row is None or row["target"] != frame.key:
            raise DriftError(f"Sample result missing or not bound: {frame.key}")
        if row["state"] == "blurred":
            expected = FileIdentity(row["output_dev"], row["output_inode"], row["output_size"], row["output_mtime_ns"])
            wanted = row["output_sha256"]
        elif row["state"] == "skipped_no_reliable_face":
            expected, wanted = frame.rgb, row["input_sha256"]
        else:
            raise DriftError(f"Sample has no successful terminal result: {frame.key}")
        with media_parent(root_fd, frame.key) as (parent, name):
            data, _ = read_regular_at(parent, name, expected, max_bytes=expected.size)
            if digest(data) != wanted:
                raise DriftError(f"Sample image hash differs: {frame.key}")
        with media_parent(root_fd, frame.mask_key, for_mask=True) as (parent, name):
            data, _ = read_regular_at(parent, name, frame.mask, max_bytes=frame.mask.size)
            if digest(data) != row["mask_sha256"]:
                raise DriftError(f"Sample mask hash differs: {frame.mask_key}")
        checked.append({"key": frame.key, "state": row["state"], "sha256": wanted,
                        "mask_sha256": row["mask_sha256"]})
    return {"verified": True, "metadata_hash_count": metadata_count, **inventory,
            "terminal_frame_bindings_verified": receipt["counts"]["eligible"],
            "sampled_results": checked, "non_target_controls": initial_non_targets,
            "online_input_decode_and_candidate_checks": True}


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def process_identity(pid: int) -> dict | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return {"pid": pid, "start_ticks": int(fields[19]), "kernel_state": fields[0], "boot_id": boot_id}


class AttemptReport:
    def __init__(self, attempt: Path, params: Parameters):
        self.attempt = attempt
        self.params = params
        self.started_at = timestamp()
        self.started = time.monotonic()
        self.identity = process_identity(os.getpid())
        self.last_heartbeat = float("-inf")
        self.workers_seen = 0
        self.worker_details = {}
        self.worker_ids = set()
        self.active_gpu_workers = {}
        self.current_pool_started = None
        self.current_pool_ready = None
        self.computed = 0
        self.first_commit = None
        self.last_commit = None
        self.published_batches = 0
        self.publication_wall_seconds = 0.0
        self.worker_timing_total = Counter()
        self.worker_timing_count = Counter()
        self.counts = {"blurred": 0, "skipped_no_reliable_face": 0, "error": 0, "prepared": 0}
        self.at_start = dict(self.counts)
        self.current_schedule = []
        self.budget = None
        self.plan_receipt = None
        self.maintenance = False
        self.spool_peak = 0
        self.gpu_latest = None
        self.gpu_start = None
        self.gpu_processes_start = None
        self.gpu_peaks = {}
        self.gpu_pressure_streak = Counter()
        self.oom_events = []
        self.gpu_failure_events = []
        self.error_retry = None
        self.active = {}
        self.telemetry_error = None

    def start_pool(self, pool: WorkerPool) -> None:
        self.workers_seen = 0
        self.current_pool_started = time.monotonic()
        self.current_pool_ready = None
        self.worker_ids = {process.pid for process in pool.processes}
        self.active_gpu_workers = {}
        self.current_schedule = [
            {"gpu": gpu.index, "gpu_uuid": gpu.uuid, "workers": count,
             "initial_free_mib": gpu.free_mib, "reserve_mib": gpu_reserve(gpu, self.params)}
            for gpu, count in pool.schedule
        ]
        if self.gpu_start is None:
            self.gpu_start = [asdict(gpu) for gpu, _ in pool.schedule]
            try:
                self.gpu_processes_start = gpu_processes([gpu for gpu, _ in pool.schedule])
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.telemetry_error = str(error)
        self.heartbeat("warming_workers", force=True)

    def record_worker(self, index: int, pid: int, value: dict) -> None:
        self.worker_details[str(pid)] = {**value, "physical_gpu": index}
        self.active_gpu_workers.setdefault(str(index), []).append(pid)
        self.workers_seen += 1
        if self.workers_seen == len(self.worker_ids):
            self.current_pool_ready = time.monotonic()

    def record_gpu_failure(self, event: dict) -> None:
        self.active_gpu_workers.pop(str(event["physical_gpu"]), None)
        self.gpu_failure_events.append(event)
        if event["kind"] == "oom":
            self.oom_events.append({**event, "will_retry": False})

    def record_commit(self, batch: list[Outcome], receipt: dict, duration: float) -> None:
        now = time.monotonic()
        self.published_batches += 1
        self.publication_wall_seconds += duration
        if self.first_commit is None:
            self.first_commit = now
            self.first_commit_count = sum(item.error_reason is None for item in batch)
        self.last_commit = now
        completed = Counter()
        for item in batch:
            if item.jpeg is not None:
                self.counts["blurred"] += 1
            elif item.skip_reason is not None:
                self.counts["skipped_no_reliable_face"] += 1
            else:
                self.counts["error"] += 1
            if item.error_reason is None:
                completed[item.spec.space_stratum] += 1
            for name in ("decode_seconds", "detector_seconds", "segmentation_seconds",
                         "encode_validate_seconds", "worker_seconds"):
                seconds = item.metrics.get(name)
                if type(seconds) in (int, float):
                    self.worker_timing_total[name] += seconds
                    self.worker_timing_count[name] += 1
        self.spool_peak = max(self.spool_peak, receipt["spool_peak_bytes"])
        self.budget.record(completed, receipt["net_allocated_by_stratum"])

    def sample_gpu(self, now: float) -> None:
        selected_ids = {item["gpu"] for item in self.current_schedule}
        if not selected_ids:
            return
        try:
            observed = [gpu for gpu in gpu_inventory() if gpu.index in selected_ids]
            apps = gpu_processes(observed)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.telemetry_error = str(error)
            return
        self.gpu_latest = {
            "sampled_at": timestamp(), "elapsed_seconds": now - self.started,
            "devices": [asdict(gpu) for gpu in observed], "processes": apps,
        }
        self.telemetry_error = None
        for gpu in observed:
            own = sum(app["used_mib"] for app in apps if app["gpu"] == gpu.index and app["pid"] in self.worker_ids)
            external = sum(app["used_mib"] for app in apps if app["gpu"] == gpu.index and app["pid"] not in self.worker_ids)
            per_worker = max((app["used_mib"] for app in apps
                              if app["gpu"] == gpu.index and app["pid"] in self.worker_ids), default=0)
            row = self.gpu_peaks.setdefault(str(gpu.index), {
                "peak_device_used_mib": 0, "peak_our_processes_mib": 0, "peak_external_processes_mib": 0,
                "peak_single_worker_mib": 0, "minimum_observed_free_mib": gpu.free_mib,
            })
            row["peak_device_used_mib"] = max(row["peak_device_used_mib"], gpu.used_mib)
            row["peak_our_processes_mib"] = max(row["peak_our_processes_mib"], own)
            row["peak_external_processes_mib"] = max(row["peak_external_processes_mib"], external)
            row["peak_single_worker_mib"] = max(row["peak_single_worker_mib"], per_worker)
            row["minimum_observed_free_mib"] = min(row["minimum_observed_free_mib"], gpu.free_mib)
            self.gpu_pressure_streak[gpu.index] = self.gpu_pressure_streak[gpu.index] + 1 if (
                gpu.free_mib < gpu_reserve(gpu, self.params)
            ) else 0

    def snapshot(self, state: str) -> dict:
        elapsed = time.monotonic() - self.started
        eligible = self.plan_receipt["counts"]["eligible"] if self.plan_receipt else None
        finished = sum(self.counts[key] for key in DONE_STATES)
        completed_here = finished - sum(self.at_start[key] for key in DONE_STATES)
        first_commit_elapsed = None if self.first_commit is None else self.first_commit - self.started
        steady_rate = None
        if self.first_commit is not None and self.last_commit > self.first_commit:
            steady_rate = (completed_here - self.first_commit_count) / (self.last_commit - self.first_commit)
        return {
            "state": state, "attempt": self.attempt.name, "process": self.identity,
            "started_at": self.started_at, "heartbeat_at": timestamp(), "elapsed_seconds": elapsed,
            "plan_sha256": self.plan_receipt["plan_sha256"] if self.plan_receipt else None,
            "eligible": eligible, "ineligible": self.plan_receipt["counts"]["ineligible"] if self.plan_receipt else None,
            **self.counts, "pending": max(0, eligible - finished - self.counts["prepared"]) if eligible is not None else None,
            "finished_this_attempt": completed_here, "computed_this_attempt": self.computed,
            "first_commit_seconds": first_commit_elapsed, "images_per_second": completed_here / max(elapsed, 0.001),
            "steady_commit_images_per_second": steady_rate, "inflight": self.active,
            "published_batches": self.published_batches, "publication_wall_seconds": self.publication_wall_seconds,
            "mean_worker_timing_seconds": {
                name: self.worker_timing_total[name] / sample_count
                for name, sample_count in self.worker_timing_count.items()
            },
            "worker_pool_start_to_ready_seconds": (
                self.current_pool_ready - self.current_pool_started if self.current_pool_ready is not None else None
            ),
            "maintenance_marker": self.maintenance, "spool_peak_bytes": self.spool_peak,
            "space": self.budget.snapshot() if self.budget is not None else None,
            "settings": asdict(self.params), "inference_batch": 1, "schedule": self.current_schedule,
            "gpu_prelaunch": self.gpu_start, "gpu_processes_prelaunch": self.gpu_processes_start,
            "gpu_latest": self.gpu_latest, "gpu_sampled_peaks": self.gpu_peaks,
            "gpu_workers": self.worker_details, "oom_events": self.oom_events,
            "active_gpu_workers": self.active_gpu_workers, "gpu_failure_events": self.gpu_failure_events,
            "error_retry": self.error_retry,
            "gpu_telemetry_error": self.telemetry_error,
        }

    def heartbeat(self, state: str, *, force: bool = False, active: dict | None = None) -> None:
        if active is not None:
            self.active = active
        now = time.monotonic()
        if not force and now - self.last_heartbeat < self.params.heartbeat_seconds:
            return
        if self.gpu_latest is None or now - self.gpu_latest["elapsed_seconds"] - self.started >= self.params.heartbeat_seconds:
            self.sample_gpu(now)
        write_json(self.attempt / "STATUS.json", self.snapshot(state))
        self.last_heartbeat = now
        if (state == "running" and not self.params.isolate_gpu_failures
                and any(streak >= 2 for streak in self.gpu_pressure_streak.values())):
            raise GpuUnavailable("GPU memory safety margin was crossed in consecutive samples")

    def terminal(self, state: str, exit_code: int, **results) -> int:
        report = {**self.snapshot(state), **results, "ended_at": timestamp(), "exit_code": exit_code}
        write_json(self.attempt / "TERMINAL.json", report)
        write_json(self.attempt / "STATUS.json", report)
        print(json.dumps({key: report[key] for key in (
            "state", "eligible", "ineligible", "blurred", "skipped_no_reliable_face", "error",
            "pending", "prepared", "maintenance_marker", "elapsed_seconds", "images_per_second", "exit_code",
        )}, ensure_ascii=False), flush=True)
        return exit_code


def _run_under_lock(root: Path, root_fd: int, runtime: Path, plan: sqlite3.Connection, receipt: dict,
                    schedule_params: Parameters, config: dict, algorithm: dict, state: AttemptReport) -> int:
    state.maintenance = os.path.lexists(root / MAINTENANCE_MARKER)
    info = os.fstat(root_fd)
    if [str(root), info.st_dev, info.st_ino] != [
        receipt["dataset_root"], receipt["dataset_device"], receipt["dataset_inode"],
    ]:
        raise DriftError("Dataset root identity differs from the frozen plan")
    metadata_guard(plan, root_fd, root)
    dates = sorted({key.split("/")[0] for key in receipt["by_date_camera"]})
    protected = non_target_snapshot(root_fd, dates)
    binding = {"plan_sha256": receipt["plan_sha256"], "dataset_root": [str(root), info.st_dev, info.st_ino],
               "algorithm": algorithm, "non_target_controls": protected}
    budget = SpaceBudget(root_fd, receipt, schedule_params)
    state.budget = budget
    with Publisher(root_fd, runtime, binding, spool_limit=schedule_params.spool_limit,
                   max_candidate_bytes=schedule_params.max_file_bytes) as publisher:
        state.maintenance = publisher.owns_marker
        state.counts = publisher.counts()
        budget.update(publisher.database, plan)
        try:
            pending = receipt["counts"]["eligible"] - sum(state.counts[key] for key in DONE_STATES)
            if (pending or state.counts["error"]) and any(state.counts.values()) and not publisher.owns_marker:
                raise DriftError("Incomplete journal is missing its Dataset maintenance marker")
            if publisher.owns_marker:
                publisher.recover(plan)
                state.counts = publisher.counts()
                budget.update(publisher.database, plan)
                if schedule_params.retry_errors and state.counts["error"]:
                    budget.check(state.heartbeat)
                    state.error_retry = publisher.retry_errors(plan)
                    state.counts = publisher.counts()
                pending = receipt["counts"]["eligible"] - sum(state.counts[key] for key in DONE_STATES)
            state.at_start = dict(state.counts)
            if pending:
                budget.check(state.heartbeat)
                schedule = choose_gpus(schedule_params)
                warmup = _warmup_frame(publisher, plan, schedule_params)
                publisher.start_maintenance()
                state.maintenance = True
                publisher.clean_spool()
                try:
                    _run_with_oom_recovery(publisher, plan, schedule, schedule_params, config, budget, state, warmup)
                finally:
                    state.active_gpu_workers.clear()

            state.counts = publisher.counts()
            budget.update(publisher.database, plan)
            groups = _summary_groups(publisher.database)
            if (state.counts["error"] or state.counts["prepared"]
                    or state.counts["blurred"] + state.counts["skipped_no_reliable_face"] != receipt["counts"]["eligible"]):
                return state.terminal("failed", 2, reason="Incomplete or erroneous frame results", by_date_camera=groups)
            state.heartbeat("verifying", force=True)
            verification = verify_final(publisher, plan, root, receipt, protected)
            round2 = {"second_pass_summary": _round2_summary(publisher.database)} if receipt["schema"] == ROUND2_PLAN_SCHEMA else {}
            if publisher.owns_marker:
                publisher.clean_spool()
                publisher.finish_maintenance()
            state.maintenance = False
            status = "completed_with_skips" if state.counts["skipped_no_reliable_face"] else "completed"
            return state.terminal(status, 0, verification=verification, by_date_camera=groups,
                                  algorithm=algorithm, journal=str(publisher.journal_path), **round2)
        except BaseException:
            state.maintenance = publisher.owns_marker
            try:
                state.counts = publisher.counts()
                budget.update(publisher.database, plan)
            except sqlite3.Error:
                pass
            raise


def _warmup_frame(publisher: Publisher, plan: sqlite3.Connection, params: Parameters) -> InputFrame | None:
    if not params.warmup and not params.warmup_key:
        return None
    if params.warmup_key:
        row = plan.execute("SELECT * FROM frames WHERE key = ? AND eligible = 1", (params.warmup_key,)).fetchone()
        if row is None:
            raise ValueError("Warmup sample is outside the eligible plan")
        example = FrameSpec.from_row(row)
    else:
        example = next(pending_frames(plan, publisher.database), None)
    return read_input(publisher.root_fd, example, params.max_file_bytes) if example is not None else None


def _run_with_oom_recovery(publisher: Publisher, plan: sqlite3.Connection, schedule: list[tuple[GPU, int]],
                           params: Parameters, config: dict, budget: SpaceBudget, state: AttemptReport,
                           warmup: InputFrame | None) -> None:
    for trial in range(params.max_oom_retries + 1):
        try:
            _run_pipeline(publisher, plan, schedule, params, config, budget, state, warmup)
            return
        except GpuOOM as error:
            retry = trial < params.max_oom_retries and any(
                gpu.index == error.physical_id and count > 1 for gpu, count in schedule
            )
            schedule = [
                (gpu, count - 1 if retry and gpu.index == error.physical_id else count)
                for gpu, count in schedule
            ]
            state.oom_events.append({
                "physical_gpu": error.physical_id, "will_retry": retry,
                "next_worker_counts": {str(gpu.index): count for gpu, count in schedule},
                "time": timestamp(), "error": str(error)[-12000:],
            })
            state.heartbeat("retrying_oom" if retry else "failed_oom", force=True)
            if not retry:
                raise
            gpu_ids = ",".join(str(gpu.index) for gpu, _ in schedule)
            counts = ",".join(f"{gpu.index}:{count}" for gpu, count in schedule)
            schedule = choose_gpus(replace(params, gpus=gpu_ids, workers_per_gpu=counts))


def run_attempt(dataset: Path, run_root: Path, attempt: Path, config_path: Path, params: Parameters,
                *, expected_plan_sha256: str | None = None) -> int:
    report = AttemptReport(attempt, params)
    try:
        params.check()
        report.heartbeat("starting", force=True)
        root = canonical_directory(dataset)
        run_root = canonical_directory(run_root)
        check_separate(root, run_root)
        runtime = canonical_directory(run_root / "runtime")
        plan, receipt = load_frozen_plan(canonical_directory(run_root / "plan"), expected_plan_sha256)
        report.plan_receipt = receipt
        with closing(plan):
            second_pass = receipt["schema"] == ROUND2_PLAN_SCHEMA
            if second_pass != (params.inference_mode == "second_pass"):
                raise DriftError("Second-pass inference mode and frozen second-pass plan must be used together")
            config, algorithm = bind_inference(config_path, params.inference_mode)
            report.maintenance = os.path.lexists(root / MAINTENANCE_MARKER)
            with dataset_lock(root, exclusive=True, same_device_as=runtime) as root_fd:
                return _run_under_lock(root, root_fd, runtime, plan, receipt, params, config, algorithm, report)
    except (GpuUnavailable, SpaceError) as error:
        return report.terminal("resource_blocked", 3, reason=str(error), failure_type=type(error).__name__)
    except KeyboardInterrupt:
        return report.terminal("interrupted", 130, reason="Interrupted by signal")
    except Exception as error:
        traceback.print_exc()
        if isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EDQUOT}:
            return report.terminal("resource_blocked", 3, reason=str(error), failure_type=type(error).__name__)
        return report.terminal("failed", 1, reason=str(error), failure_type=type(error).__name__)
