"""Drive the real publisher and spawned-worker scheduler with CPU-only workers."""

from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import sqlite3
import struct

import pytest

from Data_Process.dataset_maintenance.metadata import BBOX_COORDINATES, BBOX_SCHEMA, RECORDING_SCHEMA
from Data_Process.tests.vision.test_face_blur_runtime import METRICS, RECORDING, _image_bytes
from Data_Process.vision.face_blur import runner
from Data_Process.vision.face_blur.journal import Outcome
from Data_Process.vision.face_blur.plan import freeze_plan, write_json


def _cpu_gpu_worker(gpu, _threads, config, _mode, jobs, messages, _warmup):
    pid = os.getpid()
    trace = Path(config["trace"])
    (trace / f"started-{gpu.index}-{pid}").touch()
    fails = gpu.index in config["failed_gpus"]
    if fails and config["fault"] == "startup_oom":
        messages.put(("oom", gpu.index, pid, "simulated CUDA out of memory during warmup"))
        return
    messages.put(("ready", gpu.index, pid, {"uuid": gpu.uuid, "local_cuda_index": 0}))
    while True:
        item = jobs.get()
        metrics = {**METRICS, "physical_gpu": gpu.index, "worker_pid": pid}
        outcome = Outcome(
            item.spec, item.input_sha256, item.mask_sha256, metrics, jpeg=_image_bytes(170),
        )
        result = ("result", gpu.index, pid, outcome)
        if fails:
            (trace / f"failed-{gpu.index}").write_text(str(item.spec.id))
            if config["fault"] == "partial_pipe":
                packet = pickle.dumps(result)
                truncated = struct.pack("!i", len(packet)) + packet[:16]
                os.write(messages.connection.fileno(), truncated)
                os._exit(79)
            if config["fault"] == "crash":
                os._exit(79)
            messages.put(("oom", gpu.index, pid, "simulated CUDA out of memory"))
            return
        messages.put(result)


@pytest.fixture
def isolated_run(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    run = tmp_path / "run"
    runtime = run / "runtime"
    runtime.mkdir(parents=True)
    root = dataset / RECORDING
    for camera in range(1, 5):
        (root / str(camera)).mkdir(parents=True)
        (root / "human_masks" / str(camera)).mkdir(parents=True)
    write_json(root / "meta.json", {
        "schema": RECORDING_SCHEMA, "path_root": "dataset", "date": "20260419", "group": "S11",
        "recording": root.name, "session": "S1101", "rgb": "repaired", "repair_method": "method_1_offset",
        "bbox_path": f"{RECORDING}/bbox.json",
        "clock": {"cameras": {str(camera): {"origin_ms": 86399999, "day_offset": 0} for camera in range(1, 5)}},
    })
    boxes = {}
    originals = {}
    for sequence in range(1, 7):
        camera = (sequence - 1) % 4 + 1
        stem = f"{camera}_000000.{sequence:03d}"
        key = f"{camera}/{stem}.jpg"
        path = root / key
        originals[path] = _image_bytes(20 * sequence)
        path.write_bytes(originals[path])
        (root / "human_masks" / str(camera) / f"{stem}.png").write_bytes(_image_bytes(255, png=True))
        boxes[key] = [0.2, 0.2, 0.6, 0.8]
    write_json(root / "bbox.json", {
        "schema": BBOX_SCHEMA, "coordinate_convention": BBOX_COORDINATES, "bbox_xyxy_normalized": boxes,
    })
    receipt = freeze_plan(dataset, run / "plan", expected_frames=6, expected_recordings=1)
    assert receipt["status"] == "pass"
    inventory = [
        runner.GPU(i, f"GPU-00000000-0000-0000-0000-{i:012d}", "CPU fixture", 20000, 19984, 16, 100)
        for i in range(2)
    ]
    monkeypatch.setattr(runner, "gpu_inventory", lambda: inventory)
    monkeypatch.setattr(runner, "gpu_processes", lambda _gpus: [])
    monkeypatch.setattr(runner, "_gpu_worker", _cpu_gpu_worker)
    params = runner.Parameters(
        gpus="0,1", workers_per_gpu="0:1,1:1", isolate_gpu_failures=True,
        cpu_readers=2, inflight=6, commit_batch=2,
        min_free_bytes=0, journal_reserve_bytes=0, worker_peak_mib=4096,
        heartbeat_seconds=0.001, worker_timeout=15, max_oom_retries=0,
    )
    return dataset, run, runtime, receipt, originals, params


def _attempt(setup, monkeypatch, name, failed_gpus, fault):
    dataset, run, runtime, receipt, _, params = setup
    attempt = runtime / name
    attempt.mkdir()
    configuration = {"trace": str(attempt), "failed_gpus": failed_gpus, "fault": fault}
    monkeypatch.setattr(runner, "bind_inference", lambda _path, _mode: (configuration, {"fixture": True}))
    exit_code = runner.run_attempt(
        dataset, run, attempt, run / "unused_config.json", params,
        expected_plan_sha256=receipt["plan_sha256"],
    )
    return exit_code, attempt, json.loads((attempt / "TERMINAL.json").read_bytes())


def _results(runtime):
    with closing(sqlite3.connect(runtime / "journal.sqlite3")) as db:
        return [(frame_id, state, json.loads(metrics)) for frame_id, state, metrics in
                db.execute("SELECT frame_id,state,metrics FROM results ORDER BY frame_id")]


@pytest.mark.parametrize("fault", ["oom", "crash", "startup_oom", "partial_pipe"])
def test_failed_card_keeps_same_healthy_pid_and_completes_run(isolated_run, monkeypatch, fault):
    dataset, _, runtime, _, originals, params = isolated_run
    with pytest.raises(runner.GpuUnavailable, match="has 16 MiB free"):
        runner.choose_gpus(replace(params, isolate_gpu_failures=False))
    exit_code, attempt, terminal = _attempt(isolated_run, monkeypatch, "attempt01", (0,), fault)

    assert exit_code == 0
    assert (terminal["blurred"], terminal["error"], terminal["pending"]) == (6, 0, 0)
    event, = terminal["gpu_failure_events"]
    assert event["physical_gpu"] == 0
    assert event["kind"] == ("worker_exit" if fault in {"crash", "partial_pipe"} else "oom")
    if fault == "partial_pipe":
        assert "end of file during message" in event["reason"]
    assert terminal["gpu_sampled_peaks"]["1"]["minimum_observed_free_mib"] == 16
    assert len(list(attempt.glob("started-0-*"))) == 1
    healthy_start, = attempt.glob("started-1-*")
    healthy_pid = int(healthy_start.name.rsplit("-", 1)[1])
    outcomes = {frame_id: (state, metrics["physical_gpu"], metrics["worker_pid"])
                for frame_id, state, metrics in _results(runtime)}
    assert len(outcomes) == 6
    if fault != "startup_oom":
        returned_frame = int((attempt / "failed-0").read_text())
        assert outcomes[returned_frame] == ("blurred", 1, healthy_pid)
    assert set(outcomes.values()) == {("blurred", 1, healthy_pid)}
    assert all(path.read_bytes() == _image_bytes(170) for path in originals)
    assert not (dataset / ".dataset-maintenance.json").exists()


def test_all_failed_cards_preserve_pending_and_resume_same_journal(isolated_run, monkeypatch):
    dataset, _, runtime, _, originals, _ = isolated_run
    exit_code, _, terminal = _attempt(isolated_run, monkeypatch, "attempt01", (0, 1), "oom")

    assert exit_code == 3
    assert terminal["state"] == "resource_blocked"
    assert (terminal["pending"], terminal["error"], terminal["prepared"]) == (6, 0, 0)
    assert {event["physical_gpu"] for event in terminal["gpu_failure_events"]} == {0, 1}
    marker = dataset / ".dataset-maintenance.json"
    journal = runtime / "journal.sqlite3"
    inode = journal.stat().st_ino
    assert marker.is_file()
    assert _results(runtime) == []
    assert all(path.read_bytes() == blob for path, blob in originals.items())

    resumed, _, terminal = _attempt(isolated_run, monkeypatch, "attempt02", (), "oom")
    assert resumed == 0
    assert (terminal["blurred"], terminal["pending"], terminal["error"]) == (6, 0, 0)
    assert journal.stat().st_ino == inode
    assert not marker.exists()
    assert all(path.read_bytes() == _image_bytes(170) for path in originals)
