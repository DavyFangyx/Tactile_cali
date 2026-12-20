"""Freeze, launch, monitor or resume a formal RGB face-blur run."""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from .plan import canonical_directory, check_separate, freeze_plan, strict_json, sync_directory, write_json
from .runner import Parameters, gpu_inventory, gpu_processes, process_identity, run_attempt, timestamp
from .round2_plan import freeze_round2_plan

MODULE = "Data_Process.vision.face_blur"
LOG_LIMIT = 16 << 20
ATTEMPT_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,48}")


def _write_exit(attempt: Path, code: int) -> None:
    descriptor, scratch = tempfile.mkstemp(prefix=".exit-", dir=attempt)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(f"{code}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(scratch, attempt / "EXIT_CODE")
        sync_directory(attempt)
    finally:
        if os.path.lexists(scratch):
            os.unlink(scratch)


def _prepare_attempt(args, *, create: bool) -> tuple[Path, Path]:
    if not ATTEMPT_PATTERN.fullmatch(args.attempt):
        raise ValueError("Invalid attempt name")
    root = canonical_directory(args.run_root)
    dataset = canonical_directory(args.dataset)
    check_separate(dataset, root)
    runtime = root / "runtime"
    if create:
        runtime.mkdir(exist_ok=True)
    canonical_directory(runtime)
    attempt = runtime / args.attempt
    if create:
        attempt.mkdir()
        sync_directory(runtime)
        sync_directory(root)
    return root, canonical_directory(attempt)


def _params(values: dict) -> Parameters:
    result = Parameters(**values)
    result.check()
    return result


def _run_worker(request_path: Path) -> int:
    request = strict_json(request_path.read_bytes())
    attempt = request_path.parent

    def interrupt(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    return run_attempt(
        Path(request["dataset"]), Path(request["run_root"]), attempt,
        Path(request["config"]), _params(request["settings"]),
        expected_plan_sha256=request["plan_sha256"],
    )


def _record_output(output, attempt: Path) -> None:
    log_path = attempt / "run.log"
    log_size = 0
    log = log_path.open("xb")
    try:
        while chunk := output.read1(65536):
            if log_size + len(chunk) > LOG_LIMIT:
                log.close()
                os.replace(log_path, attempt / "run.log.1")
                log = log_path.open("xb")
                log_size = 0
            log.write(chunk)
            log.flush()
            log_size += len(chunk)
    finally:
        log.close()


def _supervise(request_path: Path) -> int:
    attempt = request_path.parent
    command = [sys.executable, "-u", "-m", MODULE, "_worker", str(request_path)]
    child = None
    reason = None
    code = 1
    reader = None
    output_failure = []
    try:
        child = subprocess.Popen(
            command, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        write_json(attempt / "IDENTITY.json", {
            "argv": command, "worker": process_identity(child.pid),
            "supervisor": process_identity(os.getpid()), "started_at": timestamp(),
        })
        def output_reader() -> None:
            try:
                with child.stdout:
                    _record_output(child.stdout, attempt)
            except Exception as error:
                output_failure.append(f"{type(error).__name__}: {error}")
                try:
                    child.terminate()
                except ProcessLookupError:
                    pass

        reader = threading.Thread(target=output_reader, daemon=True)
        reader.start()
        returncode = child.wait()
        code = returncode if returncode >= 0 else 128 - returncode
        if returncode < 0:
            reason = f"Worker exited by signal {-returncode}"
    except Exception as error:
        traceback.print_exc()
        reason = f"{type(error).__name__}: {error}"
    finally:
        if child is not None and (reason is not None or code != 0):
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if child.poll() is None:
                child.wait()
        if reader is not None:
            reader.join(timeout=5)
        if output_failure and reason is None:
            reason = output_failure[0]
        if not (attempt / "TERMINAL.json").is_file():
            current = _read_optional(attempt / "STATUS.json") or {}
            summary = {
                **current, "state": "failed", "ended_at": timestamp(), "exit_code": code,
                "reason": reason or "Worker exited without a terminal receipt",
            }
            write_json(attempt / "TERMINAL.json", summary)
            write_json(attempt / "STATUS.json", summary)
        _write_exit(attempt, code)
    return code


def _read_optional(path: Path) -> dict | None:
    return strict_json(path.read_bytes()) if path.is_file() else None


def status(attempt: Path, *, compact: bool = False) -> dict:
    identity = _read_optional(attempt / "IDENTITY.json")
    launched = _read_optional(attempt / "LAUNCH.json")
    current = _read_optional(attempt / "STATUS.json")
    ending = _read_optional(attempt / "TERMINAL.json")
    if ending is not None:
        current = ending
    exit_path = attempt / "EXIT_CODE"
    exit_code = int(exit_path.read_text()) if exit_path.is_file() else None
    worker = (identity or {}).get("worker") or (current or {}).get("process")
    now = process_identity(worker["pid"]) if worker else None
    alive = bool(now and now["kernel_state"] != "Z"
                 and all(now[field] == worker[field] for field in ("start_ticks", "boot_id")))
    if compact and current is not None:
        current = {key: current.get(key) for key in (
            "state", "heartbeat_at", "eligible", "ineligible", "blurred", "skipped_no_reliable_face",
            "error", "pending", "prepared", "finished_this_attempt", "computed_this_attempt", "elapsed_seconds",
            "steady_commit_images_per_second", "maintenance_marker", "spool_peak_bytes", "space",
            "gpu_latest", "gpu_sampled_peaks", "inflight",
            "active_gpu_workers", "gpu_failure_events", "oom_events", "reason", "failure_type",
        )}
    return {
        "attempt_path": str(attempt), "identity": identity, "launcher": launched, "process": now,
        "identity_alive": alive, "status": current, "terminal": ending is not None if compact else ending,
        "exit_code": exit_code,
    }


def observe(attempt: Path, label: str) -> dict:
    target = attempt / "OBSERVATIONS.json"
    prior = _read_optional(target) or {"observations": []}
    observations = prior["observations"]
    current = status(attempt, compact=True)
    worker = (current["identity"] or {}).get("worker")
    if worker is None:
        raise ValueError("Attempt has no registered main worker")
    binding = {key: worker[key] for key in ("pid", "start_ticks", "boot_id")}
    if prior.get("process", binding) != binding:
        raise ValueError("Attempt observations refer to a different process")
    if len(observations) >= 20 or any(item["label"] == label for item in observations):
        raise ValueError("Observation log is full or already contains that label")
    tick = time.monotonic()
    observations.append({
        "label": label, "recorded_at": timestamp(), "monotonic": tick,
        "seconds_from_first": tick - observations[0]["monotonic"] if observations else 0,
        "status": current["status"], "identity_alive": current["identity_alive"],
        "terminal": current["terminal"], "exit_code": current["exit_code"],
    })
    report = {"attempt": str(attempt), "process": binding, "observations": observations}
    write_json(target, report)
    return report


def _start(args) -> int:
    args.config = args.config.resolve(strict=True)
    values = {field.name: getattr(args, field.name) for field in fields(Parameters)}
    settings = _params(values)
    root, attempt = _prepare_attempt(args, create=True)
    request_path = attempt / "REQUEST.json"
    write_json(request_path, {
        "dataset": str(args.dataset.absolute()), "run_root": str(root),
        "config": str(args.config), "plan_sha256": args.plan_sha256, "settings": asdict(settings),
    })
    command = [sys.executable, "-u", "-m", MODULE, "_supervise", str(request_path)]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    with (attempt / "supervisor.log").open("xb") as log:
        child = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    write_json(attempt / "LAUNCH.json", {"argv": command, "cwd": os.getcwd(),
                                        "start_argv": [sys.executable, "-m", MODULE, *sys.argv[1:]],
                                        "started_at": timestamp(), "supervisor": process_identity(child.pid)})
    for _ in range(50):
        if (attempt / "STATUS.json").is_file() or child.poll() is not None:
            break
        time.sleep(0.1)
    data = status(attempt, compact=True)
    print(json.dumps(data, ensure_ascii=False))
    return data["exit_code"] if data["exit_code"] is not None else (child.poll() or 0)


def _add_parameters(parser) -> None:
    names = {
        "spool_limit": "spool-limit-bytes",
        "max_file_bytes": "max-file-bytes",
        "commit_batch": "commit-batch",
    }
    defaults = Parameters()
    for field in fields(Parameters):
        flag = "--" + names.get(field.name, field.name.replace("_", "-"))
        default = getattr(defaults, field.name)
        if isinstance(default, bool):
            parser.add_argument(flag, action="store_true", default=default, dest=field.name)
        else:
            parser.add_argument(flag, type=type(default), default=default, dest=field.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    plan = commands.add_parser("plan", help="freeze Dataset JPEG, mask and metadata identities")
    plan.add_argument("--dataset", type=Path, required=True)
    plan.add_argument("--run-root", type=Path, required=True)
    plan.add_argument("--expected-frames", type=int)
    plan.add_argument("--expected-recordings", type=int)
    second_round = commands.add_parser("plan-round2", help="freeze only the verified first-pass skips")
    second_round.add_argument("--dataset", type=Path, required=True)
    second_round.add_argument("--run-root", type=Path, required=True)
    second_round.add_argument("--parent-run", type=Path, required=True)
    second_round.add_argument("--parent-attempt", default="attempt03")

    start = commands.add_parser("start", help="start or resume from the same run root in a detached attempt")
    start.add_argument("--dataset", type=Path, required=True)
    start.add_argument("--run-root", type=Path, required=True)
    start.add_argument("--attempt", required=True)
    start.add_argument("--config", type=Path, required=True)
    start.add_argument("--plan-sha256", required=True)
    _add_parameters(start)

    query = commands.add_parser("status", help="verify process identity and print bounded run status")
    query.add_argument("--run-root", required=True, type=Path)
    query.add_argument("--attempt", required=True)
    query.add_argument("--compact", action="store_true")
    sample = commands.add_parser("observe", help="record an operator checkpoint for the current worker")
    sample.add_argument("--run-root", required=True, type=Path)
    sample.add_argument("--attempt", required=True)
    sample.add_argument("--label", required=True)
    commands.add_parser("preflight", help="list physical CUDA device identities and current compute jobs")
    for action in ("_supervise", "_worker"):
        commands.add_parser(action).add_argument("request", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        report = freeze_plan(args.dataset, args.run_root / "plan", expected_frames=args.expected_frames,
                             expected_recordings=args.expected_recordings)
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report["status"] == "pass" else 2
    if args.action == "plan-round2":
        report = freeze_round2_plan(args.dataset, args.run_root / "plan", args.parent_run,
                                    parent_attempt=args.parent_attempt)
        print(json.dumps(report, ensure_ascii=False))
        return 0
    if args.action == "start":
        return _start(args)
    if args.action == "_supervise":
        return _supervise(args.request)
    if args.action == "_worker":
        return _run_worker(args.request)
    if args.action == "preflight":
        devices = gpu_inventory()
        print(json.dumps({"devices": [asdict(gpu) for gpu in devices], "processes": gpu_processes(devices)}))
        return 0
    if not ATTEMPT_PATTERN.fullmatch(args.attempt):
        parser.error("Invalid attempt name")
    attempt = canonical_directory(args.run_root / "runtime" / args.attempt)
    if args.action == "observe":
        if not ATTEMPT_PATTERN.fullmatch(args.label):
            parser.error("Invalid observation label")
        print(json.dumps(observe(attempt, args.label), indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(status(attempt, compact=args.compact), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
