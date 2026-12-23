#!/usr/bin/env python3
"""Formal Stage-1 axis extraction and Stage-2 decoupling experiment runner.

Subcommands
-----------
build-cache   Build the adapted fixed-T native-object cache for datasets.
run-fold      Run Stage-1 and Stage-2 protocols for one outer fold.
run-sweep     Launch a dynamic 4-GPU queue (one worker per GPU) over folds.
aggregate     Aggregate protocol results into metric/effect/coverage tables.
validate      Validate completion matrices, checkpoints (load+sha256),
              provenance and split/task bindings.
smoke         Tiny real-data smoke on one fold with limited objects/protocols/
              pairings into smoke subdirectories (checkpoint load/leakage).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import errno
import json
import shutil
import subprocess
import sys
import time
from collections import Counter

def _disable_thp_for_process():
    """Disable transparent huge pages (THP) for this process.

    Large CPU allocations with THP enabled stall in kernel memory management
    (measured 28 s vs 0.05 s for a 216x131072 float32 fill).  prctl
    PR_SET_THP_DISABLE only changes the process memory-allocation behaviour;
    it does not change any research setting.
    """
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
    except Exception:
        pass


_disable_thp_for_process()

import torch
_DOMAINBED_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _DOMAINBED_ROOT not in sys.path:
    sys.path.insert(0, _DOMAINBED_ROOT)
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_stage1_stage2_formal as F

ALLOWED_CUDA_DEFAULT = "4,5,6,7"
DEFAULT_STAGE1_ROOT = os.path.join(
    "experiments", "full_sequence_har", "stage1_axis_formal")
DEFAULT_STAGE2_ROOT = os.path.join(
    "experiments", "full_sequence_har", "stage2_decoupling_formal")
DEFAULT_STAGE1_ROOT_PER_TIMESTEP_128_V1 = os.path.join(
    "experiments", "full_sequence_har",
    "stage1_axis_formal_per_timestep_128_v1")
DEFAULT_STAGE2_ROOT_PER_TIMESTEP_128_V1 = os.path.join(
    "experiments", "full_sequence_har",
    "stage2_decoupling_formal_per_timestep_128_v1")
DEFAULT_CACHE_ROOT = os.path.join(
    "experiments", "full_sequence_har", "stage1_axis_formal",
    "adapted_cache")
DEFAULT_CACHE_SUBDIR = "adapted_cache"
DEFAULT_SPLIT_DIR = os.path.join(
    "experiments", "full_sequence_har", "splits")


def _version(args):
    return str(getattr(args, "representation_version", None) or
               F.ENC.REPRESENTATION_VERSION_LEGACY)


def _is_new_version(args):
    return _version(args) == F.ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1


def _stage_roots(args, root):
    default_s1 = (DEFAULT_STAGE1_ROOT_PER_TIMESTEP_128_V1
                  if _is_new_version(args) else DEFAULT_STAGE1_ROOT)
    default_s2 = (DEFAULT_STAGE2_ROOT_PER_TIMESTEP_128_V1
                  if _is_new_version(args) else DEFAULT_STAGE2_ROOT)
    s1 = _resolve(getattr(args, "stage1_root", None) or default_s1, root)
    s2 = _resolve(getattr(args, "stage2_root", None) or default_s2, root)
    return s1, s2


def _cache_root(args, root, stage1_root):
    if getattr(args, "cache_root", None):
        return _resolve(args.cache_root, root)
    default_cache = _resolve(DEFAULT_CACHE_ROOT, root)
    if os.path.isdir(default_cache):
        return default_cache
    return os.path.join(stage1_root, DEFAULT_CACHE_SUBDIR)


def _resolve(path, project_root):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.join(project_root, path)


def _parse_device(device_str, allowed_str):
    if not str(device_str).startswith("cuda"):
        return str(device_str)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is "
                           "False")
    idx = int(str(device_str).split(":")[1]) if ":" in str(device_str) else 0
    allowed = {int(x) for x in str(allowed_str).split(",")
               if str(x).strip() != ""}
    if idx not in allowed:
        raise ValueError(
            f"CUDA device {idx} is not in allowed physical GPU set "
            f"{sorted(allowed)}")
    if idx >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {idx} >= device count "
                         f"{torch.cuda.device_count()}")
    return f"cuda:{idx}"


def _project_root(args):
    return os.path.abspath(args.project_root or SD.DEFAULT_PROJECT_ROOT)


def cmd_build_cache(args):
    root = _project_root(args)
    stage1_root, _ = _stage_roots(args, root)
    cache_root = _cache_root(args, root, stage1_root)
    split_dir = _resolve(args.split_dir or DEFAULT_SPLIT_DIR, root)
    results = []
    for ds in args.datasets:
        res = F.build_adapted_cache(
            ds, root, cache_root, target_T=F.TARGET_T,
            workers=int(args.workers), resume=not args.force,
            split_dir=split_dir,
            max_instances=args.max_instances,
            retry_failed=int(args.retries))
        results.append(res)
        print(json.dumps({"cache_built": res}, ensure_ascii=False),
              flush=True)
    print(json.dumps({"cache_root": cache_root, "results": results},
                     ensure_ascii=False, indent=2))


def cmd_run_fold(args):
    root = _project_root(args)
    stage1_root, stage2_root = _stage_roots(args, root)
    cache_root = _cache_root(args, root, stage1_root)
    split_dir = _resolve(args.split_dir or DEFAULT_SPLIT_DIR, root)
    device = _parse_device(args.device, args.allowed_cuda_devices)
    enc_cfg = F.encoder_config_for_version(_version(args))
    t0 = time.time()
    res = F.run_fold_formal(
        args.dataset, int(args.fold), device=device, project_root=root,
        cache_root=cache_root, stage1_out_dir=stage1_root,
        stage2_out_dir=stage2_root, split_dir=split_dir,
        resume=not args.no_resume, verbose=args.verbose,
        encoder_config=enc_cfg,
        max_objects=args.max_objects, max_protocols=args.max_protocols,
        max_pairings=args.max_pairings)
    out = {
        "dataset": args.dataset, "fold": int(args.fold),
        "device": device,
        "representation_version": _version(args),
        "elapsed_sec": round(time.time() - t0, 2),
        "stage1_completed": res["stage1"].get("completed"),
        "stage2_completed": res["stage2"].get("completed"),
        "n_protocols": res["stage1"].get("n_protocols"),
        "stage1_protocols": {
            k: {"objects_evaluated": v.get("objects_evaluated"),
                "checkpoints_saved": v.get("checkpoints_saved")}
            for k, v in res["stage1"].get("protocol_results", {}).items()},
        "stage2_protocols": {
            k: {"pairings_evaluated": v.get("pairings_evaluated"),
                "checkpoints_saved": v.get("checkpoints_saved")}
            for k, v in res["stage2"].get("protocol_results", {}).items()},
        "stage1_results": os.path.join(stage1_root, args.dataset,
                                       f"fold_{int(args.fold)}",
                                       "results.json"),
        "stage2_results": os.path.join(stage2_root, args.dataset,
                                       f"fold_{int(args.fold)}",
                                       "results.json"),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


def _task_completed(stage_root, dataset, fold):
    for sroot in (stage_root[0], stage_root[1]):
        p = os.path.join(sroot, dataset, f"fold_{int(fold)}", "results.json")
        if not os.path.exists(p):
            return False
        try:
            r = F._read_json(p)
            if not r.get("completed"):
                return False
            if any(str(k).startswith("max_") and r.get(k) is not None
                   for k in ("max_objects_smoke_limit",
                             "max_pairings_smoke_limit",
                             "max_protocols_smoke_limit")):
                return False
        except Exception:
            return False
    return True


def cmd_run_sweep(args):
    root = _project_root(args)
    stage1_root, stage2_root = _stage_roots(args, root)
    cache_root = _cache_root(args, root, stage1_root)
    split_dir = _resolve(args.split_dir or DEFAULT_SPLIT_DIR, root)
    gpus = [int(x) for x in str(args.gpus).split(",") if str(x).strip()]
    allowed = {4, 5, 6, 7}
    if not set(gpus) <= allowed:
        raise ValueError(f"only physical GPUs 4,5,6,7 are permitted; got "
                         f"{gpus}")
    slots_per_gpu = max(1, int(getattr(args, "slots_per_gpu", 1)))
    slots = [(int(g), int(s_i)) for g in gpus
             for s_i in range(slots_per_gpu)]
    # Build task queue
    tasks = []
    for ds in args.datasets:
        binding = F._split_binding_info(ds, root, split_dir=split_dir)
        folds = ([int(x) for x in args.folds] if args.folds else
                 list(range(int(binding["n_folds"]))))
        for fold in folds:
            tasks.append((ds, int(fold)))
    log_dir = os.path.join(stage1_root, "logs", "queue")
    os.makedirs(log_dir, exist_ok=True)
    events_path = os.path.join(log_dir, "queue_events.jsonl")
    state_path = os.path.join(log_dir, "queue_state.json")
    script_path = os.path.abspath(__file__)
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    events = []
    disk_blocked = False

    def _log_ev(ev):
        nonlocal disk_blocked
        ev["time_unix"] = time.time()
        events.append(ev)
        try:
            with open(events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            disk_blocked = True
        try:
            print(json.dumps(ev, ensure_ascii=False), flush=True)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            disk_blocked = True

    def _free_bytes(path):
        while not os.path.exists(path):
            path = os.path.dirname(path)
        return shutil.disk_usage(path).free

    pending = []
    skipped = []
    for ds, fold in tasks:
        if args.skip_completed and _task_completed((stage1_root, stage2_root),
                                                    ds, fold):
            skipped.append({"dataset": ds, "fold": fold})
            _log_ev({"event": "skip_completed", "dataset": ds,
                     "fold": fold})
        else:
            pending.append((ds, fold))
    running = {}
    attempts = Counter()
    completed = []
    failed_final = []
    queue_idx = 0
    t_start = time.time()
    while pending or running:
        free_bytes = min(_free_bytes(stage1_root), _free_bytes(stage2_root))
        if free_bytes < float(args.min_free_gb) * 1024 ** 3:
            if not disk_blocked:
                _log_ev({"event": "pause_dispatch_low_disk",
                         "free_bytes": free_bytes,
                         "min_free_gb": args.min_free_gb})
            disk_blocked = True
        # launch on free (gpu, slot) slots
        for slot in slots:
            if disk_blocked:
                break
            if slot in running:
                continue
            if not pending:
                break
            gpu, slot_idx = slot
            ds, fold = pending[0]
            pending = pending[1:]
            rec = {"dataset": ds, "fold": fold, "gpu": gpu,
                   "slot": int(slot_idx),
                   "attempt": attempts[(ds, fold)] + 1,
                   "start_time": time.time()}
            log_path = os.path.join(
                log_dir, f"{F._safe_name(ds)}_fold{fold}_gpu{gpu}_"
                         f"s{slot_idx}_attempt{rec['attempt']}.log")
            cmd = [
                sys.executable, script_path, "run-fold",
                "--dataset", ds, "--fold", str(fold),
                "--device", f"cuda:{gpu}",
                "--allowed_cuda_devices", ",".join(str(x) for x in gpus),
                "--project_root", root,
                "--stage1_root", stage1_root,
                "--stage2_root", stage2_root,
                "--cache_root", cache_root,
                "--split_dir", split_dir,
                "--representation_version", _version(args),
            ]
            if args.verbose:
                cmd.append("--verbose")
            lf = open(log_path, "a", encoding="utf-8")
            lf.write("\n" + json.dumps({"event": "launch", "cmd": cmd,
                                        "time_unix": time.time()},
                                       ensure_ascii=False) + "\n")
            lf.flush()
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=True)
            rec.update({"proc": proc, "log_path": log_path, "log_fh": lf,
                        "cmd": cmd})
            running[slot] = rec
            attempts[(ds, fold)] += 1
            _log_ev({"event": "launch", "dataset": ds, "fold": fold,
                     "gpu": gpu, "slot": int(slot_idx),
                     "attempt": rec["attempt"],
                     "log_path": log_path})
        if not running:
            if disk_blocked:
                break
            continue
        time.sleep(float(args.poll_seconds))
        now = time.time()
        for slot in list(running.keys()):
            rec = running[slot]
            proc = rec["proc"]
            rc = proc.poll()
            timed_out = (now - rec["start_time"]) > float(args.timeout_sec)
            if rc is None and not timed_out:
                continue
            if rc is None and timed_out:
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except Exception:
                    proc.kill()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
                rc = -9
                reason = f"timeout_after_{args.timeout_sec}s"
            elif rc != 0:
                reason = f"nonzero_exit_{rc}"
            else:
                reason = None
            rec["log_fh"].close()
            elapsed = time.time() - rec["start_time"]
            ds, fold, gpu_i = rec["dataset"], rec["fold"], rec["gpu"]
            if rc == 0:
                completed.append({"dataset": ds, "fold": fold,
                                  "gpu": gpu_i, "elapsed_sec": elapsed,
                                  "attempt": rec["attempt"],
                                  "log_path": rec["log_path"]})
                _log_ev({"event": "completed", "dataset": ds,
                         "fold": fold, "gpu": gpu_i,
                         "elapsed_sec": round(elapsed, 2),
                         "attempt": rec["attempt"]})
            else:
                _log_ev({"event": "failed", "dataset": ds, "fold": fold,
                         "gpu": gpu_i, "returncode": rc,
                         "reason": reason, "attempt": rec["attempt"],
                         "elapsed_sec": round(elapsed, 2),
                         "log_path": rec["log_path"]})
                if rec["attempt"] < int(args.retries) + 1:
                    pending.append((ds, fold))
                else:
                    failed_final.append({
                        "dataset": ds, "fold": fold, "gpu": gpu_i,
                        "returncode": rc, "reason": reason,
                        "attempt": rec["attempt"],
                        "log_path": rec["log_path"]})
            del running[slot]
        state = {
            "schema": "tactile_stage1_stage2_queue_state/v1",
            "updated_at_unix": time.time(),
            "elapsed_sec": time.time() - t_start,
            "gpus": gpus,
            "pending": [{"dataset": d, "fold": f} for d, f in pending],
            "running": [{"dataset": r["dataset"], "fold": r["fold"],
                         "gpu": r["gpu"], "slot": r.get("slot"),
                         "start_time": r["start_time"],
                         "attempt": r["attempt"]}
                        for _slot, r in running.items()],
            "completed": completed,
            "skipped_completed": skipped,
            "failed_final": failed_final,
            "n_events": len(events),
            "events_log": events_path,
        }
        try:
            F._write_json(state_path, state)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            disk_blocked = True
            _log_ev({"event": "pause_dispatch_state_disk_full"})
    final = {
        "schema": "tactile_stage1_stage2_queue_final/v1",
        "elapsed_sec": time.time() - t_start,
        "n_tasks": len(tasks),
        "n_completed": len(completed),
        "n_skipped_completed": len(skipped),
        "n_failed_final": len(failed_final),
        "status": ("paused_low_disk" if disk_blocked and pending
                   else "finished"),
        "pending": [{"dataset": d, "fold": f} for d, f in pending],
        "completed": completed,
        "skipped_completed": skipped,
        "failed_final": failed_final,
        "gpus": gpus,
        "state_path": state_path,
        "events_log": events_path,
    }
    try:
        F._write_json(os.path.join(log_dir, "queue_final.json"), final)
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
    print(json.dumps({k: v for k, v in final.items()
                      if k not in ("completed", "skipped_completed")},
                     ensure_ascii=False, indent=2))
    if failed_final or (disk_blocked and pending):
        raise SystemExit(2)



def cmd_aggregate(args):
    root = _project_root(args)
    stage1_root, stage2_root = _stage_roots(args, root)
    cache_root = _cache_root(args, root, stage1_root)
    split_dir = _resolve(args.split_dir or DEFAULT_SPLIT_DIR, root)
    s1 = F.aggregate_stage1_formal(
        stage1_root, args.datasets, cache_root=cache_root,
        split_dir=split_dir)
    s2 = F.aggregate_stage2_formal(
        stage2_root, args.datasets, cache_root=cache_root,
        split_dir=split_dir)
    print(json.dumps({"stage1_aggregate": s1, "stage2_aggregate": s2},
                     ensure_ascii=False, indent=2))


def cmd_validate(args):
    root = _project_root(args)
    stage1_root, stage2_root = _stage_roots(args, root)
    cache_root = _cache_root(args, root, stage1_root)
    split_dir = _resolve(args.split_dir or DEFAULT_SPLIT_DIR, root)
    res = F.validate_formal_outputs(
        stage1_root, stage2_root, cache_root=cache_root, datasets=args.datasets,
        split_dir=split_dir, workers=int(args.workers),
        validate_checkpoints=not args.skip_checkpoint_load)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("checkpoint_errors",)},
                     ensure_ascii=False, indent=2))
    if not res.get("valid"):
        raise SystemExit(1)


def cmd_smoke(args):
    root = _project_root(args)
    stage1_root, stage2_root = _stage_roots(args, root)
    smoke_s1 = os.path.join(stage1_root, "smoke")
    smoke_s2 = os.path.join(stage2_root, "smoke")
    cache_root = _cache_root(args, root, stage1_root)
    split_dir = _resolve(args.split_dir or DEFAULT_SPLIT_DIR, root)
    device = _parse_device(args.device, args.allowed_cuda_devices)
    enc_cfg = F.encoder_config_for_version(_version(args))
    t0 = time.time()
    res = F.run_fold_formal(
        args.dataset, int(args.fold), device=device, project_root=root,
        cache_root=cache_root, stage1_out_dir=smoke_s1,
        stage2_out_dir=smoke_s2, split_dir=split_dir, resume=False,
        verbose=True, encoder_config=enc_cfg,
        max_objects=int(args.max_objects),
        max_protocols=int(args.max_protocols),
        max_pairings=int(args.max_pairings))
    # validate saved checkpoints and leakage/protocol isolation in smoke
    ckpt_dirs = []
    for base in (os.path.join(smoke_s1, args.dataset,
                              f"fold_{int(args.fold)}", "checkpoints"),
                 os.path.join(smoke_s2, args.dataset,
                              f"fold_{int(args.fold)}", "checkpoints")):
        if os.path.isdir(base):
            for dp, dn, fn in os.walk(base):
                if "checkpoint_index.json" in fn:
                    ckpt_dirs.append(dp)
    val_results = [F.validate_checkpoint_dir(d) for d in ckpt_dirs]
    val_errors = [e for r in val_results for e in r.get("errors", [])]
    prov_checks = F._validate_protocol_result_leakage(
        smoke_s1, smoke_s2, datasets=[args.dataset], workers=1)
    out = {
        "schema": "tactile_stage1_stage2_formal_smoke/v1",
        "dataset": args.dataset, "fold": int(args.fold),
        "device": device,
        "elapsed_sec": round(time.time() - t0, 2),
        "max_objects": args.max_objects,
        "max_protocols": args.max_protocols,
        "max_pairings": args.max_pairings,
        "n_checkpoint_dirs": len(ckpt_dirs),
        "checkpoint_validation_all_valid": len(val_errors) == 0,
        "checkpoint_validation_errors": val_errors[:20],
        "checkpoint_templates": dict(Counter(
            r.get("template") for r in val_results)),
        "checkpoint_selected_epochs_present": all(
            r.get("selected_epoch") is not None for r in val_results),
        "leakage_protocol_checks": prov_checks,
        "stage1_results": os.path.join(smoke_s1, args.dataset,
                                       f"fold_{int(args.fold)}",
                                       "results.json"),
        "stage2_results": os.path.join(smoke_s2, args.dataset,
                                       f"fold_{int(args.fold)}",
                                       "results.json"),
        "note": "small real-data runner smoke with limited objects/protocols/"
                "pairings; not a formal result",
    }
    F._write_json(os.path.join(smoke_s2, "smoke_summary.json"), out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if val_errors or not prov_checks.get("valid"):
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    def add_common(p):
        p.add_argument("--project_root", default=None)
        p.add_argument("--stage1_root", default=None)
        p.add_argument("--stage2_root", default=None)
        p.add_argument("--cache_root", default=None)
        p.add_argument("--split_dir", default=None)
        p.add_argument(
            "--representation_version", default=F.ENC.
            REPRESENTATION_VERSION_LEGACY,
            choices=[F.ENC.REPRESENTATION_VERSION_LEGACY,
                     F.ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1],
            help="per_timestep_128_v1 writes to a separate versioned "
                 "results directory by default")
        p.add_argument("--datasets", nargs="+", default=list(
            SD.DEFAULT_TASK_DATASETS if hasattr(SD, "DEFAULT_TASK_DATASETS")
            else ["TactileSelfAction", "TactileUnderPressureAction",
                  "TactileMovePortAction"]))
    p = sub.add_parser("build-cache")
    add_common(p)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--max_instances", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_build_cache)
    p = sub.add_parser("run-fold")
    add_common(p)
    p.add_argument("--dataset", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--allowed_cuda_devices", default=ALLOWED_CUDA_DEFAULT)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--max_objects", type=int, default=None)
    p.add_argument("--max_protocols", type=int, default=None)
    p.add_argument("--max_pairings", type=int, default=None)
    p.set_defaults(func=cmd_run_fold)
    p = sub.add_parser("run-sweep")
    add_common(p)
    p.add_argument("--gpus", default=ALLOWED_CUDA_DEFAULT)
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--timeout_sec", type=float, default=7200.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--poll_seconds", type=float, default=5.0)
    p.add_argument("--slots_per_gpu", type=int, default=1,
                   help="concurrent run-fold processes per physical GPU")
    p.add_argument("--min_free_gb", type=float, default=50.0,
                   help="stop launching folds below this free-space reserve")
    p.add_argument("--skip_completed", action="store_true", default=True)
    p.add_argument("--no_skip_completed", dest="skip_completed",
                   action="store_false")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_run_sweep)
    p = sub.add_parser("aggregate")
    add_common(p)
    p.set_defaults(func=cmd_aggregate)
    p = sub.add_parser("validate")
    add_common(p)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip_checkpoint_load", action="store_true")
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("smoke")
    add_common(p)
    p.add_argument("--dataset", default="TactileSelfAction")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--allowed_cuda_devices", default=ALLOWED_CUDA_DEFAULT)
    p.add_argument("--max_objects", type=int, default=4)
    p.add_argument("--max_protocols", type=int, default=2)
    p.add_argument("--max_pairings", type=int, default=2)
    p.set_defaults(func=cmd_smoke)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
