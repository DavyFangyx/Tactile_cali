#!/usr/bin/env python3
"""Prepare parameterized tactile window caches for DomainBed.

Default per-dataset settings:
  TactileSelfAction          hz=30,  input (T, 2, 4, 12), scale=1.0 (no z-score)
  TactileUnderPressureAction hz=100, input (T, 2, 1, 16), scale=1.0
  TactileMovePortAction      hz=60,  input (T, 2, 11, 31), scale=1.0

The physical window length is controlled by --window_sec (default 0.5 s) so
the number of frames is T = round(hz * window_sec) and differs with hz.
Output cache layout:
  <out_dir>/<DatasetName>/X.npy        float32 memmap (N, *input_shape)
  <out_dir>/<DatasetName>/meta.npz     y, session, domain
  <out_dir>/<DatasetName>/manifest.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter

import numpy as np


_PROJECT_ROOT_DEFAULT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

def _resolve_project_root(root: str) -> str:
    return os.path.abspath(root)


def _window_count(n_frames: int, T: int, stride: int) -> int:
    if n_frames < T:
        return 0
    return 1 + (n_frames - T) // stride


def _resample_regular(arr: np.ndarray, src_hz: float, dst_hz: float) -> np.ndarray:
    """Linearly resample arr (n_frames, ...) along axis 0."""
    if abs(src_hz - dst_hz) < 1e-6 or len(arr) == 0:
        return arr.astype(np.float32, copy=False)
    n = len(arr)
    duration = (n - 1) / src_hz
    n_out = int(np.floor(duration * dst_hz)) + 1
    t_src = np.arange(n, dtype=np.float64) / src_hz
    t_dst = np.arange(n_out, dtype=np.float64) / dst_hz
    flat = arr.reshape(n, -1).astype(np.float64)
    out = np.empty((n_out, flat.shape[1]), dtype=np.float32)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(t_dst, t_src, flat[:, c])
    return out.reshape((n_out,) + arr.shape[1:])


def _write_windows(ds_man: dict, item_gen):
    """item_gen yields (frames, label, session, domain) per sequence/session.

    frames: (n_frames, *input_shape_tail) at target hz.
    Two-pass: collect frames metadata first to allocate memmap.
    """
    # materialize only the count pass separately; callers pass list of loaders.
    raise NotImplementedError


def build_self(args, out_dir: str, project_root: str):
    manifest_csv = os.path.join(
        project_root, "experiments", "subject_specificity_pilot",
        "session_manifest.csv")
    data_root = os.path.join(project_root, "data", "selfcollected",
                             "tactile_canonical_v31")
    rows = list(csv.DictReader(open(manifest_csv, encoding="utf-8")))
    rows.sort(key=lambda r: (int(r["subject"]), int(r["action"]),
                             int(r["rep"]), r["code"]))
    hz = float(args.self_hz)
    T = int(round(hz * args.window_sec))
    stride = max(1, int(round(hz * args.stride_sec)))
    input_shape = (T, 2, 4, 12)
    classes = [str(i) for i in range(1, 12)]
    env_order = ["S5", "S6", "S7", "S8", "S10", "S11", "S12", "S13", "S14"]

    def _load_one(row):
        code = row["code"]
        base = os.path.join(project_root, "data", "selfcollected",
                            "tactile_canonical_v31", row["path"].split("/")[-1])
        # row['path'] is tactile_canonical_v31/date/Sx/code; resolve from project data
        p = os.path.join(project_root, "data", row["path"])
        if not os.path.isdir(p):
            p = os.path.join(project_root, "data", "selfcollected",
                             "tactile_canonical_v31", os.path.basename(
                                 os.path.dirname(p)), os.path.basename(p))
        # robust: use session manifest path components under project/data
        cand = os.path.join(project_root, "data",
                            "selfcollected", "tactile_canonical_v31",
                            row["path"].split("tactile_canonical_v31/")[-1])
        p = cand
        feet = []
        t_ranges = []
        for side in ("left", "right"):
            f = os.path.join(p, side + ".npz")
            if not os.path.exists(f):
                return None
            with np.load(f, allow_pickle=True) as z:
                x = np.asarray(z["processed48"], np.float64)
                t = np.asarray(z["wall_time_day_s"], np.float64)
                rq = np.asarray(z["row_quality_flags"])
                cv = np.asarray(z["cell_valid"], bool)
            valid = np.isfinite(t) & (rq == 0)
            if int(valid.sum()) <= 50:
                return None
            xv = np.where(cv, x, 0.0)[valid]
            tv = t[valid]
            feet.append((tv, xv))
            t_ranges.append((float(tv.min()), float(tv.max())))
        lo = max(r[0] for r in t_ranges)
        hi = min(r[1] for r in t_ranges)
        if hi - lo < args.window_sec:
            return None
        t_grid = np.arange(lo, hi + 1e-9, 1.0 / hz)
        if len(t_grid) < 2:
            return None
        out_feet = []
        for side_i, (tv, xv) in enumerate(feet):
            flat = np.empty((len(t_grid), xv.shape[1]), np.float32)
            for c in range(xv.shape[1]):
                flat[:, c] = np.interp(t_grid, tv, xv[:, c])
            out_feet.append(flat.reshape(len(t_grid), 4, 12))
        frames = np.stack(out_feet, axis=1).astype(np.float32)
        return frames, int(row["action"]) - 1, code, "S" + str(row["subject"])

    # count pass
    items = []
    for row in rows:
        res = _load_one(row)
        if res is None:
            continue
        items.append(res)
    total = sum(_window_count(len(f[0]), T, stride) for f in items)
    ds_dir = os.path.join(out_dir, "TactileSelfAction")
    os.makedirs(ds_dir, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(ds_dir, "X.npy"), mode="w+",
                                  dtype=np.float32, shape=(total,) + input_shape)
    ys = np.empty(total, np.int64)
    sessions = np.empty(total, dtype="<U32")
    domains = np.empty(total, dtype="<U16")
    pos = 0
    for frames, label, code, domain in items:
        n_win = _window_count(len(frames), T, stride)
        for k in range(n_win):
            s = k * stride
            win = frames[s:s + T]
            if args.self_norm == "sample_zscore":
                mu = win.mean(axis=(0, 2, 3), keepdims=True)
                sd = win.std(axis=(0, 2, 3), keepdims=True)
                win = (win - mu) / (sd + np.float32(1e-6))
            else:
                win = win * np.float32(args.self_scale)
            X[pos] = win
            ys[pos] = label
            sessions[pos] = code
            domains[pos] = domain
            pos += 1
    X.flush()
    np.savez(os.path.join(ds_dir, "meta.npz"), y=ys[:pos],
             session=sessions[:pos], domain=domains[:pos])
    manifest = {
        "dataset": "TactileSelfAction", "task_type": "classification",
        "input_shape": list(input_shape), "num_classes": 11,
        "classes": classes, "environments": env_order,
        "n_windows": int(pos), "n_sessions": int(len(items)),
        "config": {"hz": hz, "window_sec": args.window_sec,
                   "stride_sec": args.stride_sec, "T": T, "stride_frames": stride,
                   "normalization": args.self_norm,
                   "scale": None if args.self_norm != "none" else args.self_scale,
                   "norm_scope": "per-window, per-foot z-score over T*H*W; eps=1e-6"
                                  if args.self_norm == "sample_zscore" else None,
                   "source": "selfcollected/tactile_canonical_v31"},
        "domain_counts": dict(Counter(domains[:pos].tolist())),
        "class_counts": dict(Counter(ys[:pos].astype(int).tolist())),
    }
    _save_json(os.path.join(ds_dir, "manifest.json"), manifest)
    print("TactileSelfAction:", manifest["n_windows"], "windows,", len(items), "sessions")


def build_underpressure(args, out_dir: str, project_root: str):
    up_root = os.path.join(project_root, "data", "underpressure", "processed_v1")
    index_csv = os.path.join(up_root, "index.csv")
    import pandas as pd
    df = pd.read_csv(index_csv)
    hz = float(args.underpressure_hz)
    T = int(round(hz * args.window_sec))
    stride = max(1, int(round(hz * args.stride_sec)))
    # pressure at native 100 Hz [frames, 2 feet, 16 sensors] -> (T, 2 feet, 1, 16)
    input_shape = (T, 2, 1, 16)
    env_order = [f"S{i}" for i in range(1, 11)]
    classes = ["Walk", "Jog", "Stairs", "Jump"]

    def _group(seq: str):
        if seq.startswith("Walk"):
            return 0
        if seq.startswith("Jog"):
            return 1
        if seq.startswith("Stairs"):
            return 2
        if seq.startswith("Jump") or seq.startswith("Hop"):
            return 3
        return None

    def _resolve_path(row):
        p = str(row["npz_path"])
        if os.path.exists(p):
            return p
        # stale absolute prefix in index.csv -> resolve inside current project data
        cand = os.path.join(up_root, str(row["subject"]),
                            str(row["sequence"]) + ".npz")
        return cand

    items = []
    for row in df.itertuples(index=False):
        label = _group(str(row.sequence))
        if label is None:
            continue
        if not str(row.status).lower().startswith("ok"):
            continue
        p = _resolve_path(row._asdict() if hasattr(row, "_asdict") else {
            "npz_path": row.npz_path, "subject": row.subject,
            "sequence": row.sequence})
        if not os.path.exists(p):
            print("skip missing", p)
            continue
        with np.load(p, allow_pickle=True) as z:
            pressure = np.asarray(z["pressure"], np.float32)
        if pressure.ndim != 3 or pressure.shape[1:] != (2, 16):
            print("skip bad shape", p, pressure.shape)
            continue
        pressure = _resample_regular(pressure, 100.0, hz)
        frames = pressure[:, :, None, :]  # (n, 2 feet, 1, 16): C=2, H=1, W=16
        items.append((frames, label, f"{row.subject}:{row.sequence}",
                      str(row.subject)))

    total = sum(_window_count(len(f[0]), T, stride) for f in items)
    ds_dir = os.path.join(out_dir, "TactileUnderPressureAction")
    os.makedirs(ds_dir, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(ds_dir, "X.npy"), mode="w+",
                                  dtype=np.float32, shape=(total,) + input_shape)
    ys = np.empty(total, np.int64)
    sessions = np.empty(total, dtype="<U48")
    domains = np.empty(total, dtype="<U16")
    pos = 0
    for frames, label, sess, domain in items:
        n_win = _window_count(len(frames), T, stride)
        for k in range(n_win):
            s = k * stride
            X[pos] = frames[s:s + T]
            ys[pos] = label
            sessions[pos] = sess
            domains[pos] = domain
            pos += 1
    X.flush()
    np.savez(os.path.join(ds_dir, "meta.npz"), y=ys[:pos],
             session=sessions[:pos], domain=domains[:pos])
    manifest = {
        "dataset": "TactileUnderPressureAction", "task_type": "classification",
        "input_shape": list(input_shape), "num_classes": 4,
        "classes": classes, "environments": env_order,
        "n_windows": int(pos), "n_sessions": int(len(items)),
        "config": {"hz": hz, "window_sec": args.window_sec,
                   "stride_sec": args.stride_sec, "T": T, "stride_frames": stride,
                   "scale": 1.0, "source": "underpressure/processed_v1"},
        "domain_counts": dict(Counter(domains[:pos].tolist())),
        "class_counts": dict(Counter(ys[:pos].astype(int).tolist())),
    }
    _save_json(os.path.join(ds_dir, "manifest.json"), manifest)
    print("TactileUnderPressureAction:", manifest["n_windows"], "windows,", len(items), "sequences")


def build_moveport(args, out_dir: str, project_root: str):
    mp_root = os.path.join(project_root, "data", "moveport", "extracted")
    hz = float(args.moveport_hz)
    T = int(round(hz * args.window_sec))
    stride = max(1, int(round(hz * args.stride_sec)))
    # raw ips csv = 2 feet x (11 x 31) sensor grid (MATLAB reshape [11, 682/11/2, 2])
    input_shape = (T, 2, 11, 31)
    env_order = [f"S{i}" for i in range(1, 25)]
    classes = ["still", "forward", "back", "halfsquat"]
    cond_to_label = {c: i for i, c in enumerate(classes)}

    def _read_ips(path: str):
        with open(path, "r", newline="") as fh:
            first = fh.readline()
            ncols = first.count(",") + 1
            arr = np.loadtxt(path, delimiter=",", skiprows=1,
                             usecols=range(1, ncols), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        # csv is channels x samples -> samples x channels
        return np.ascontiguousarray(arr.T, dtype=np.float32)

    items = []
    for s in range(1, 25):
        sdir = os.path.join(mp_root, str(s))
        if not os.path.isdir(sdir):
            continue
        for cond in classes:
            cdir = os.path.join(sdir, cond)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                if not (fn.startswith("ips_") and fn.endswith(".csv")):
                    continue
                p = os.path.join(cdir, fn)
                frames = _read_ips(p)
                if frames.shape[1] != 682:
                    print("skip bad channels", p, frames.shape)
                    continue
                frames = _resample_regular(frames, 60.0, hz)
                # MATLAB reshape [11, 31, 2]: linear idx i + 11*j + 341*k
                frames = frames.reshape(len(frames), 2, 31, 11).transpose(0, 1, 3, 2)
                frames = np.ascontiguousarray(frames, dtype=np.float32)
                items.append((frames, cond_to_label[cond], f"S{s}:{cond}:{fn}",
                              f"S{s}"))

    total = sum(_window_count(len(f[0]), T, stride) for f in items)
    ds_dir = os.path.join(out_dir, "TactileMovePortAction")
    os.makedirs(ds_dir, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(ds_dir, "X.npy"), mode="w+",
                                  dtype=np.float32, shape=(total,) + input_shape)
    ys = np.empty(total, np.int64)
    sessions = np.empty(total, dtype="<U64")
    domains = np.empty(total, dtype="<U16")
    pos = 0
    for frames, label, sess, domain in items:
        n_win = _window_count(len(frames), T, stride)
        for k in range(n_win):
            s = k * stride
            X[pos] = frames[s:s + T]
            ys[pos] = label
            sessions[pos] = sess
            domains[pos] = domain
            pos += 1
    X.flush()
    np.savez(os.path.join(ds_dir, "meta.npz"), y=ys[:pos],
             session=sessions[:pos], domain=domains[:pos])
    manifest = {
        "dataset": "TactileMovePortAction", "task_type": "classification",
        "input_shape": list(input_shape), "num_classes": 4,
        "classes": classes, "environments": env_order,
        "n_windows": int(pos), "n_sessions": int(len(items)),
        "config": {"hz": hz, "window_sec": args.window_sec,
                   "stride_sec": args.stride_sec, "T": T, "stride_frames": stride,
                   "scale": 1.0, "source": "moveport/extracted (IPS only)"},
        "domain_counts": dict(Counter(domains[:pos].tolist())),
        "class_counts": dict(Counter(ys[:pos].astype(int).tolist())),
    }
    _save_json(os.path.join(ds_dir, "manifest.json"), manifest)
    print("TactileMovePortAction:", manifest["n_windows"], "windows,", len(items), "trials")


def _save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["TactileSelfAction", "TactileUnderPressureAction",
                             "TactileMovePortAction"])
    ap.add_argument("--out_dir", default=os.path.join(_PROJECT_ROOT_DEFAULT, "data", "domainbed_tactile"))
    ap.add_argument("--project_root", default=_PROJECT_ROOT_DEFAULT)
    ap.add_argument("--window_sec", type=float, default=0.5)
    ap.add_argument("--stride_sec", type=float, default=0.25)
    ap.add_argument("--self_hz", type=float, default=30.0)
    ap.add_argument("--underpressure_hz", type=float, default=100.0)
    ap.add_argument("--moveport_hz", type=float, default=60.0)
    ap.add_argument("--self_norm", choices=["sample_zscore", "none"],
                    default="none")
    ap.add_argument("--self_scale", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    root = _resolve_project_root(args.project_root)
    for ds in args.datasets:
        if ds == "TactileSelfAction":
            build_self(args, args.out_dir, root)
        elif ds == "TactileUnderPressureAction":
            build_underpressure(args, args.out_dir, root)
        elif ds == "TactileMovePortAction":
            build_moveport(args, args.out_dir, root)
        else:
            raise ValueError(ds)


if __name__ == "__main__":
    main()
