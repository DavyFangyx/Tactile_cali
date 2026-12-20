#!/usr/bin/env python3
"""Build the MovePort EMG Stage-1 component cache for healthy main windows.

Uses ``experiments/emg_first_stage/artifacts/window_index_main.csv`` (21,738
healthy main action windows) and the registered EMG operators in
``experiments/emg_first_stage/emgfs/operators.py`` with parameters from
``params_v1.json`` and ``configs/emg_components.json``.

All per-window computations run in float64.  Exact trial-level constant
channels are detected from raw values (max == min) in ``emgfs.io.load_trial``
and passed to every window of that trial; ``wave.raw``/``wave.centered`` are
stored as float64, derived components as float32 (same cache layout as
tactile).  Undefined values are stored as 0 in X only when V=0 and are never
interpreted as observed zeros.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from domainbed import emg_components as EC

STAGE_DIR = str(EC.EMG_FIRST_STAGE_DIR)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _component_arrays_from_ops(ops, group_masks):
    """Map operators.compute_window (float64) output to all cached components.

    Returns ``(X_vals, V_masks)`` dicts of arrays per component id; invalid
    entries in X_vals are zero-filled and V_masks is False.
    """
    x = ops["x"]
    nan_to_zero = lambda a: np.where(np.isfinite(a), a, 0.0)
    all_true_x = lambda: np.ones(x.shape, dtype=bool)
    all_true_28 = lambda: np.ones((2, 8), dtype=bool)
    phase_defined = ops["status"]["phase_defined"]
    q_defined = ops["status"]["q_defined"]
    pi_defined = ops["status"]["pi_defined"]
    asym_defined = np.isfinite(ops["asym"])
    p2r = ops["peak_to_rms"]
    p2r_valid = np.isfinite(p2r)
    v_env = ops["v_env"]
    v_env_valid = ~ops["status"]["v_env_degenerate"]
    eta = ops["eta"]
    eta_valid = np.isfinite(eta)
    D = ops["D"]
    D_sp = np.stack([D.real, D.imag], axis=1)
    m_left = group_masks["left_leg"].reshape(2, 8).astype(np.float64)
    m_right = group_masks["right_leg"].reshape(2, 8).astype(np.float64)
    X = {
        "wave.raw": ops["r"],
        "mean.mu": ops["mu"],
        "wave.centered": x,
        "amp.A": ops["A"],
        "amp.a": ops["a"],
        "wave.u": ops["u"],
        "amp.mav": ops["mav"],
        "amp.peak": ops["peak"],
        "amp.peak_to_rms": np.where(p2r_valid, p2r, 0.0),
        "env.e": ops["e"],
        "env.a_env": ops["a_env"],
        "env.v_env": v_env,
        "env.xi": ops["xi"],
        "spec.D": D_sp,
        "spec.p": ops["p"],
        "spec.S": ops["S"],
        "spec.q": nan_to_zero(ops["q"]),
        "spec.phase": nan_to_zero(ops["phase"]),
        "coord.A_tot": np.asarray([ops["A_tot"]], dtype=np.float64),
        "coord.pi": nan_to_zero(ops["pi"]),
        "coord.LR_sum": ops["LR_sum"],
        "coord.LR_diff": ops["LR_diff"],
        "coord.asym": nan_to_zero(ops["asym"]),
        "coord.G": ops["G"],
        "coord.eta": nan_to_zero(eta),
        "wave.group_left": x * m_left[None, :, :],
        "wave.complement_left": x * (1.0 - m_left[None, :, :]),
        "wave.group_right": x * m_right[None, :, :],
        "wave.complement_right": x * (1.0 - m_right[None, :, :]),
        "wave.abs_v": ops["v_abs"],
        "wave.square_z": ops["z_sq"],
    }
    V = {
        "wave.raw": all_true_x(),
        "mean.mu": all_true_28(),
        "wave.centered": all_true_x(),
        "amp.A": all_true_28(),
        "amp.a": all_true_28(),
        "wave.u": np.broadcast_to(
            ~ops["status"]["degenerate_zero_amplitude"][None, :, :],
            x.shape).copy(),
        "amp.mav": all_true_28(),
        "amp.peak": all_true_28(),
        "amp.peak_to_rms": np.broadcast_to(p2r_valid, (2, 8)).copy()
        if False else p2r_valid.copy(),
        "env.e": all_true_x(),
        "env.a_env": all_true_28(),
        "env.v_env": np.broadcast_to(v_env_valid[None, :, :], x.shape).copy(),
        "env.xi": all_true_x(),
        "spec.D": np.ones(D_sp.shape, dtype=bool),
        "spec.p": np.ones(ops["p"].shape, dtype=bool),
        "spec.S": np.ones(ops["S"].shape, dtype=bool),
        "spec.q": np.broadcast_to(q_defined[None, :, :], ops["q"].shape).copy(),
        "spec.phase": np.broadcast_to(phase_defined, ops["phase"].shape).copy(),
        "coord.A_tot": np.ones((1,), dtype=bool),
        "coord.pi": np.broadcast_to(pi_defined, (2, 8)).copy(),
        "coord.LR_sum": np.ones((8,), dtype=bool),
        "coord.LR_diff": np.ones((8,), dtype=bool),
        "coord.asym": asym_defined.copy(),
        "coord.G": np.ones(ops["G"].shape, dtype=bool),
        "coord.eta": eta_valid.copy(),
        "wave.group_left": all_true_x(),
        "wave.complement_left": all_true_x(),
        "wave.group_right": all_true_x(),
        "wave.complement_right": all_true_x(),
        "wave.abs_v": all_true_x(),
        "wave.square_z": all_true_x(),
    }
    return X, V


def _phase_undefined_from_ops(ops):
    return (~np.asarray(ops["status"]["phase_defined"], dtype=bool)).astype(
        np.uint8)


def _refs_from_ops(ops, ref_high_abs_count, ref_high_abs_any):
    st = ops["status"]
    const = np.asarray(st["constant_zero_variance"], dtype=bool)
    zero_act = np.asarray(st["zero_activation"], dtype=bool)
    degen = np.asarray(st["degenerate_zero_amplitude"], dtype=bool)
    code = np.zeros((2, 8), dtype=np.int8)
    code[zero_act] = 1
    code[const] = 2
    phase_def = np.asarray(st["phase_defined"], dtype=bool)
    mu = np.asarray(ops["mu"], dtype=np.float64)
    const_vals = np.full((2, 8), np.nan, dtype=np.float64)
    if np.any(const):
        const_vals[const] = mu[const]
    return {
        "constant_zero_variance": const,
        "zero_activation": zero_act,
        "degenerate_zero_amplitude": degen,
        "channel_status_code": code,
        "q_undefined": ~np.asarray(st["q_defined"], dtype=bool),
        "pi_undefined": ~np.asarray(st["pi_defined"], dtype=bool),
        "asym_undefined": ~np.isfinite(ops["asym"]),
        "peak_to_rms_undefined": ~np.isfinite(ops["peak_to_rms"]),
        "v_env_degenerate": np.asarray(st["v_env_degenerate"], dtype=bool),
        "u_degenerate": np.asarray(st["u_degenerate"], dtype=bool),
        "phase_undefined_count": np.sum(~phase_def, axis=0).astype(np.int32),
        "phase_defined_count": np.sum(phase_def, axis=0).astype(np.int32),
        "A_tot_defined": bool(ops["A_tot"] > 0.0),
        "G_zero": bool(not np.any(ops["G"] > 0.0)),
        "high_abs_flag_any": bool(ref_high_abs_any),
        "high_abs_sample_count": int(ref_high_abs_count),
        "window_mean_total_power_A_tot": np.asarray(
            [ops["A_tot"]], dtype=np.float64),
        "window_mu": mu,
        "constant_value_uV": const_vals,
    }


def _process_trial(task):
    """Worker: load one trial, compute all windows in float64, write memmaps."""
    if STAGE_DIR not in sys.path:
        sys.path.insert(0, STAGE_DIR)
    import importlib
    from emgfs import io as EIO
    from emgfs import operators as OPS
    if STAGE_DIR not in sys.path:
        sys.path.insert(0, STAGE_DIR)

    cache_dir = task["cache_dir"]
    rows = task["rows"]  # list of (row_idx, start_sample)
    comp_specs = task["component_specs"]
    group_masks = {k: np.asarray(v, dtype=np.float64)
                   for k, v in task["group_masks"].items()}
    ops_mod = importlib.reload(OPS) if False else OPS
    trial = EIO.load_trial(task["path"], project_root=task["project_root"])
    const_mask = np.asarray(trial["constant_channel_mask"], dtype=bool)
    nwin = len(rows)
    # accumulators per component
    acc_X = {cid: [] for cid in comp_specs}
    acc_V = {cid: [] for cid in comp_specs}
    phase_undef_list = []
    refs_acc = {}
    metric_acc = {}
    diagnostics = {
        "n_windows": nwin,
        "constant_mean_x_max_abs": 0.0,
        "normal_mean_x_max_abs": 0.0,
        "r_mu_x_max_abs_err": 0.0,
        "high_abs_count_mismatch": 0,
        "phase_undefined_mismatch": 0,
        "n_constant_channels": int(np.sum(const_mask)),
    }
    # pre-extract raw windows reference order
    for row_idx, start in rows:
        r = np.array(trial["r_raw"][int(start):int(start) + EC.WINDOW_SAMPLES],
                     dtype=np.float64, copy=True)
        ops = ops_mod.compute_window(
            r, constant_mask=const_mask, fs_hz=EC.FS_HZ,
            epsilon_uV=EC.EPSILON_UV,
            zero_rms_threshold=EC.ZERO_RMS_THRESHOLD)
        X, V = _component_arrays_from_ops(ops, group_masks)
        for cid, spec in comp_specs.items():
            arr = np.asarray(X[cid])
            if tuple(arr.shape) != tuple(spec["shape"]):
                raise ValueError(f"{cid}: shape {arr.shape} != {spec['shape']}")
            acc_X[cid].append(arr.astype(spec.get("cache_dtype", "float32"),
                                         copy=False))
            acc_V[cid].append(np.asarray(V[cid], dtype=np.uint8))
        phase_undef_list.append(_phase_undefined_from_ops(ops))
        high_cnt = int(ops["diagnostics"]["high_abs_sample_count"])
        high_any = bool(ops["diagnostics"]["high_abs_any"])
        refs = _refs_from_ops(ops, high_cnt, high_any)
        for k, val in refs.items():
            if np.ndim(val) == 0:
                refs_acc.setdefault(k, []).append(np.asarray(val))
            else:
                refs_acc.setdefault(k, []).append(np.asarray(val))
        met = EC.operator_window_metrics(ops)
        for k, val in met.items():
            metric_acc.setdefault(k, []).append(val)
        # diagnostics in float64
        dg = ops["diagnostics"]
        diagnostics["constant_mean_x_max_abs"] = max(
            diagnostics["constant_mean_x_max_abs"],
            float(dg.get("constant_mean_x_max_abs", 0.0)))
        diagnostics["normal_mean_x_max_abs"] = max(
            diagnostics["normal_mean_x_max_abs"],
            float(dg.get("normal_mean_x_max_abs", 0.0)))
        diagnostics["r_mu_x_max_abs_err"] = max(
            diagnostics["r_mu_x_max_abs_err"],
            float(dg.get("r_minus_mu_plus_x_max_abs_err", 0.0)))
        diagnostics["phase_undefined_mismatch"] += int(
            metric_acc.get("phase_undefined_consistency__n_fail", [0])[-1])
        if "high_abs_flag_any" in task["window_high_abs"]:
            pass
    # stack per component and write to memmap slice
    row_ids = np.asarray([r[0] for r in rows], dtype=np.int64)
    lo = int(row_ids.min())
    hi = int(row_ids.max()) + 1
    if not np.array_equal(row_ids, np.arange(lo, hi)):
        raise ValueError("trial windows are not contiguous in cache rows")
    sl = slice(lo, hi)
    for cid in comp_specs:
        safe = cid.replace("/", "_")
        cdir = os.path.join(cache_dir, "components", safe)
        xm = np.lib.format.open_memmap(
            os.path.join(cdir, "X.npy"), mode="r+")
        vm = np.lib.format.open_memmap(
            os.path.join(cdir, "V.npy"), mode="r+")
        xm[sl] = np.stack(acc_X[cid], axis=0)
        vm[sl] = np.stack(acc_V[cid], axis=0)
        del xm, vm
    pup = np.lib.format.open_memmap(
        os.path.join(cache_dir, "phase_undefined.npy"), mode="r+")
    pup[sl] = np.stack(phase_undef_list, axis=0)
    del pup
    refs_out = {k: np.stack(v, axis=0) for k, v in refs_acc.items()}
    metrics_out = {k: np.asarray(v) for k, v in metric_acc.items()}
    return {"trial_id": task["trial_id"], "row_lo": lo, "row_hi": hi,
            "refs": refs_out, "metrics": metrics_out,
            "diagnostics": diagnostics}


def build_cache(args):
    cfg = EC.load_component_config(args.config)
    rows = EC.load_window_index(args.window_index)
    if args.max_windows:
        rows = rows[:int(args.max_windows)]
    n = len(rows)
    arr = EC.window_index_arrays(rows)
    out_dir = Path(args.out_dir).resolve()
    comp_root = out_dir / "components"
    os.makedirs(comp_root, exist_ok=True)
    ids = list(args.components) if args.components else list(
        cfg["default_components"])
    comp_specs = {}
    for cid in ids:
        c = dict(cfg["components"][cid])
        if not c.get("cached", True):
            raise ValueError(f"component {cid} marked not cached")
        comp_specs[cid] = c
        safe = cid.replace("/", "_")
        cdir = comp_root / safe
        cdir.mkdir(parents=True, exist_ok=True)
        shape = (n,) + tuple(c["shape"])
        dtype = np.float64 if c.get("cache_dtype") == "float64" else np.float32
        # preallocate via open_memmap (avoids a full zero-fill write pass);
        # every row is overwritten by exactly one worker trial slice.
        mm = np.lib.format.open_memmap(cdir / "X.npy", mode="w+",
                                       dtype=dtype, shape=shape)
        del mm
        mm = np.lib.format.open_memmap(cdir / "V.npy", mode="w+",
                                       dtype=np.uint8, shape=shape)
        del mm
    # phase undefined mask full shape
    mm = np.lib.format.open_memmap(
        out_dir / "phase_undefined.npy", mode="w+", dtype=np.uint8,
        shape=(n, EC.N_BINS, 2, 8))
    del mm
    # group masks from config
    group_masks = cfg["dataset_metadata"]["muscle_group_masks_flat16"]
    # task list per trial (rows grouped contiguously in window_index_main)
    trial_ids, start_idx = [], []
    seen = {}
    for i, tid in enumerate(arr["trial_id"].tolist()):
        if tid not in seen:
            seen[tid] = i
            trial_ids.append(tid)
            start_idx.append(i)
    start_idx.append(n)
    tasks = []
    for k, tid in enumerate(trial_ids):
        lo, hi = start_idx[k], start_idx[k + 1]
        sub = rows[lo:hi]
        path = sub[0]["path"]
        win_rows = [(lo + j, int(sub[j]["start_sample"]))
                    for j in range(len(sub))]
        tasks.append({
            "trial_id": tid, "path": path, "rows": win_rows,
            "cache_dir": str(out_dir),
            "project_root": str(EC.PROJECT_ROOT),
            "component_specs": comp_specs,
            "group_masks": group_masks,
            "window_high_abs": [],
        })
    ref_keys = [
        "constant_zero_variance", "zero_activation",
        "degenerate_zero_amplitude", "channel_status_code", "q_undefined",
        "pi_undefined", "asym_undefined", "peak_to_rms_undefined",
        "v_env_degenerate", "u_degenerate", "phase_undefined_count",
        "phase_defined_count", "A_tot_defined", "G_zero",
        "high_abs_flag_any", "high_abs_sample_count",
        "window_mean_total_power_A_tot", "window_mu", "constant_value_uV",
    ]
    # Infer ref shapes from first worker result; allocate later after init?
    # We collect worker returns (small) and fill arrays after all workers.
    t0 = time.time()
    refs_parts = {}
    metrics_parts = []
    diag_agg = {
        "constant_mean_x_max_abs": 0.0,
        "normal_mean_x_max_abs": 0.0,
        "r_mu_x_max_abs_err": 0.0,
        "phase_undefined_mismatch": 0,
        "n_constant_channels": 0,
        "n_trials": len(tasks),
    }
    workers = max(1, int(args.workers))
    print(f"building EMG cache: n_windows={n} n_trials={len(tasks)} "
          f"components={len(ids)} workers={workers} dtype_raw64=True",
          flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_process_trial, t): t["trial_id"] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            tid = futs[fut]
            res = fut.result()
            lo, hi = int(res["row_lo"]), int(res["row_hi"])
            for k, v in res["refs"].items():
                refs_parts.setdefault(k, []).append((lo, hi, v))
            metrics_parts.append((lo, hi, res["metrics"]))
            for k, v in res["diagnostics"].items():
                if k == "n_windows":
                    continue
                if k in ("n_constant_channels",):
                    diag_agg[k] += int(v)
                elif isinstance(v, bool):
                    diag_agg[k] = diag_agg.get(k, False) or v
                elif isinstance(v, float):
                    diag_agg[k] = max(float(diag_agg.get(k, 0.0)), float(v))
                else:
                    diag_agg[k] = max(int(diag_agg.get(k, 0)), int(v))
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)} trials] {time.time()-t0:.1f}s",
                      flush=True)
    # assemble refs
    refs = {}
    for k, parts in refs_parts.items():
        sample = parts[0][2][0]
        shape = (n,) + tuple(sample.shape)
        dtype = sample.dtype
        arr_out = np.zeros(shape, dtype=dtype)
        if dtype == bool:
            arr_out = np.zeros(shape, dtype=bool)
        for lo, hi, v in parts:
            arr_out[lo:hi] = v
        refs[k] = arr_out
    # assemble operator window metrics
    metric_keys = sorted(metrics_parts[0][2].keys())
    metrics = {}
    for k in metric_keys:
        sample = metrics_parts[0][2][k]
        dtype = sample.dtype if np.issubdtype(sample.dtype, np.integer) \
            else np.float64
        arr_out = np.zeros((n,), dtype=dtype)
        for lo, hi, m in metrics_parts:
            arr_out[lo:hi] = m[k]
        metrics[k] = arr_out
    # meta arrays (window index + aliases for shared analysis conventions)
    meta = dict(arr)
    meta["y"] = np.asarray(arr["label_id"], dtype=np.int64)
    meta["domain"] = np.asarray([f"S{int(s)}" for s in arr["subject"]],
                                dtype="<U8")
    meta["session"] = np.asarray(arr["trial_id"], dtype="<U64")
    np.savez(out_dir / "meta.npz", **meta)
    np.savez(out_dir / "refs.npz", **refs)
    # sensor metadata arrays
    sensor_layout = {
        "dataset": EC.DATASET_NAME,
        "modality": "EMG",
        "unit": "uV (source values; uV^2 for mean-square; uV^2/Hz for PSD)",
        "unit_is_calibrated": False,
        "fs_hz": EC.FS_HZ, "dt_s": 1.0 / EC.FS_HZ,
        "window_samples": EC.WINDOW_SAMPLES,
        "stride_samples": 500,
        "window_sec": 0.5, "stride_sec": 0.25,
        "canonical_shape": [2, 8],
        "side_order": ["left", "right"],
        "muscle_order": ["Vlat", "RF", "ST", "TA", "MG", "LG", "SOL", "IL"],
        "channel_names_flat16": list(
            cfg["dataset_metadata"]["canonical_flat_channel_order"]),
        "time_axis": "native sample indices n=0..999, t_n=n/2000 s",
        "frequency_axis_hz": "0,2,...,1000 Hz (501 one-sided bins, rectangular window)",
        "muscle_group_masks_flat16": group_masks,
        "reference_status": {
            "rest_noise_reference": "missing_reference",
            "mvc_reference": "missing_reference",
            "fixed_reference_amplitude": "missing_reference",
            "fixed_reference_spectrum": "missing_reference",
            "fixed_reference_envelope": "missing_reference",
            "note": "First version has no external rest/MVC/fixed reference; "
                    "still is a posture condition, not rest; no zero reference "
                    "is fabricated.",
        },
        "physical_note": "Source EMG values in uV per README; no physical "
                         "force calibration; RMS/mean-square are signal "
                         "amplitude descriptors, not muscle force or energy.",
    }
    channel_names = np.asarray(
        cfg["dataset_metadata"]["canonical_flat_channel_order"])
    freq_hz = np.arange(0, EC.N_BINS, dtype=np.float64) * (EC.FS_HZ / EC.N_FFT)
    np.savez(
        out_dir / "sensor.npz",
        channel_names_flat16=channel_names,
        side_order=np.asarray(["left", "right"]),
        muscle_order=np.asarray(sensor_layout["muscle_order"]),
        time_n=np.arange(EC.WINDOW_SAMPLES, dtype=np.int64),
        time_s=np.arange(EC.WINDOW_SAMPLES, dtype=np.float64) / EC.FS_HZ,
        freq_hz=freq_hz,
        kappa=np.asarray(
            [1.0] + [2.0] * (EC.N_BINS - 2) + [1.0], dtype=np.float64),
        muscle_group_names=np.asarray(list(group_masks.keys())),
        muscle_group_masks=np.asarray(
            [group_masks[k] for k in group_masks.keys()], dtype=np.uint8),
    )
    # manifest
    comp_entries = {}
    for cid in ids:
        c = dict(comp_specs[cid])
        safe = cid.replace("/", "_")
        xp = out_dir / "components" / safe / "X.npy"
        vp = out_dir / "components" / safe / "V.npy"
        # n_valid from V file in chunks (uint8)
        n_valid = 0
        n_elem = 0
        vm = np.load(vp, mmap_mode="r")
        for s in range(0, n, 1024):
            blk = np.asarray(vm[s:s + 1024], dtype=bool)
            n_valid += int(blk.sum())
            n_elem += int(blk.size)
        entry = dict(c)
        entry.update({
            "component_id": cid,
            "path": os.path.join("components", safe),
            "X_file": "X.npy", "V_file": "V.npy",
            "dtype": c.get("cache_dtype", "float32"),
            "n_samples": int(n),
            "n_valid": int(n_valid), "n_elements": int(n_elem),
            "validity_role": "loss_and_analysis_evaluation_mask; invalid "
                             "entries stored 0 and must be interpreted via V",
            "phase_undefined_file": "phase_undefined.npy"
            if cid == "spec.phase" else None,
            "params": dict(c.get("params", {})),
        })
        comp_entries[cid] = entry
    manifest = {
        "cache_version": 2,
        "schema": {
            "version": 2,
            "meta_file": "meta.npz",
            "sensor_file": "sensor.npz",
            "refs_file": "refs.npz",
            "component_files": "components/<id>/{X.npy,V.npy}",
            "phase_undefined_mask_file": "phase_undefined.npy",
            "validity": "V_k has same shape as X_k (uint8 on disk); invalid "
                        "values are stored 0 but must be read via V_k",
            "meta_keys": list(meta.keys()),
            "refs_keys": list(refs.keys()),
            "center_rule": "float64 centering; constant_zero_variance "
                           "channels have x=0 exactly and mu=original "
                           "constant value; raw/centered stored float64; "
                           "derived components float32",
        },
        "dataset": EC.DATASET_NAME,
        "base_dataset": "MovePortEMG",
        "task_type": "emg_components",
        "source_cache": {
            "window_index_file": str(Path(args.window_index).resolve()),
            "window_index_sha256": _sha256_file(args.window_index),
            "params_v1_file": str(
                (EC.EMG_FIRST_STAGE_DIR / "configs" / "params_v1.json").resolve()),
            "params_v1_sha256": _sha256_file(
                EC.EMG_FIRST_STAGE_DIR / "configs" / "params_v1.json"),
            "component_config_file": str(Path(args.config).resolve()),
            "component_config_sha256": _sha256_file(args.config),
            "input_shape": [1000, 2, 8],
            "num_classes": 4,
            "classes": ["still", "back", "forward", "halfsquat"],
            "tactile_label_map": EC.TACTILE_LABEL_MAP,
            "environments": [f"S{i}" for i in range(1, 25)],
            "window_count_expected_healthy_main": 21738,
            "window_count_cached": int(n),
        },
        "n_windows": int(n),
        "n_source_windows": 21738,
        "config": {
            "fs_hz": EC.FS_HZ,
            "window_samples": EC.WINDOW_SAMPLES,
            "window_sec": 0.5,
            "stride_samples": 500,
            "stride_sec": 0.25,
            "zero_rms_threshold": EC.ZERO_RMS_THRESHOLD,
            "epsilon_uV": EC.EPSILON_UV,
            "high_abs_threshold_uV": 3200.0,
            "component_config_path": str(Path(args.config).resolve()),
            "operators_path": str(
                (EC.EMG_FIRST_STAGE_DIR / "emgfs" / "operators.py").resolve()),
            "no_filtering_no_resampling": True,
            "no_stft_no_welch_no_events_no_imv_no_external_reference": True,
        },
        "sensor_layout": sensor_layout,
        "components": comp_entries,
        "selected_components": ids,
        "core_components": [c for c in cfg["core_components"] if c in ids],
        "physical_groups": cfg["physical_groups"],
        "units_note": sensor_layout["physical_note"],
        "operator_checks": {
            "window_metrics_file": str(
                Path(args.operator_metrics_out).resolve()
                if args.operator_metrics_out else
                (EC.RUN_DIR / "operator_checks" / "window_metrics.npz")),
            "build_diagnostics": diag_agg,
        },
        "build_metadata": {
            "n_workers": workers,
            "max_windows_subset": args.max_windows,
            "subset_warning": (
                "SMOKE SUBSET ONLY; not the formal 21,738-window cache"
                if args.max_windows else None),
            "raw_values_float64": True,
            "constant_channel_detection": "trial-level exact max(r)==min(r) "
                                          "from emgfs.io.load_trial",
        },
    }
    _save_json(out_dir / "manifest.json", manifest)
    # save operator metrics separately in operator_checks
    om_path = Path(args.operator_metrics_out) if args.operator_metrics_out \
        else (EC.RUN_DIR / "operator_checks" / "window_metrics.npz")
    om_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(om_path, **metrics)
    _save_json(om_path.with_suffix(".manifest.json"), {
        "window_index_file": str(Path(args.window_index).resolve()),
        "window_index_sha256": _sha256_file(args.window_index),
        "n_windows": int(n),
        "metrics_keys": metric_keys,
        "relations": EC.OPERATOR_RELATIONS,
    })
    _save_json(EC.RUN_DIR / "operator_checks" / "build_diagnostics.json", {
        "cache_dir": str(out_dir),
        "n_windows": int(n),
        "n_components": len(ids),
        "diagnostics": diag_agg,
        "elapsed_s": round(time.time() - t0, 2),
    })
    print(f"wrote EMG component cache -> {out_dir} "
          f"({len(ids)} components, {time.time()-t0:.1f}s)", flush=True)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(EC.DEFAULT_COMPONENT_CONFIG))
    ap.add_argument("--window_index", default=str(EC.WINDOW_INDEX_MAIN))
    ap.add_argument("--out_dir", default=str(
        EC.RUN_DIR / "cache" / "EMGMovePortAction_components"))
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_windows", type=int, default=None,
                    help="SMOKE ONLY: cap windows from window index")
    ap.add_argument("--operator_metrics_out", default=None)
    args = ap.parse_args()
    build_cache(args)


if __name__ == "__main__":
    main()
