#!/usr/bin/env python
"""Re-implementation of the UnderPressure dataset parsing/synchronisation layer.

Semantics follow the official repository (InterDigitalInc/UnderPressure):
  * parsing.py  -> MoticonTXT / MVNX / SyncCSV parsers
  * preprocess.py::parse_sequence -> sync + resampling to a common timeline

The official code is PyTorch-based and recomputes vGRFs/contacts at the end.
Here we only build the *aligned raw data layer*: pressure, insole kinematics,
MVNX orientations / positions / root trajectory, synchronised to the insole
frame rate.  Foot-contact labels derived with the official rule are added as a
clearly-marked derived field (not raw data).

Everything is plain numpy; the large .mvnx XML files are parsed with a streaming
iterparse so that no full DOM is ever built.

Units / conventions
-------------------
pressure          N/cm^2        (16 cells per insole, Moticon sensor order 1..16)
total_force       N            (Moticon "left/right total force")
cop               dimensionless X,Y in [-0.5, +0.5] (Moticon CoP)
acceleration      g            (Moticon accelerometer)
angular           deg/s        (Moticon gyroscope)
joint_quat        unit quaternion (w, x, y, z) exactly as exported by Xsens MVN
joint_pos_global  m            (Xsens global frame, Z up)
root_traj         m            (pelvis global position, joint index 0)
skeleton          m            (identity-frame joint positions minus pelvis, official reference)
force_bw          body weights (official per-cell force = area[cm^2]*pressure[N/cm^2] / (9.81*weight[kg]))
contact           bool [T,2,2] front/back x left/right (official Contacts.from_forces)
"""
import argparse
import io
import json
import math
import os
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# constants copied from the official data.py / parsing.py
# ----------------------------------------------------------------------------
CELL_AREAS = {
    4: [9.461907386779785, 8.415483474731445, 10.215210914611816, 10.031301498413086,
        10.03982162475586, 9.951156616210938, 13.936635971069336, 13.902280807495117,
        11.974284172058105, 9.510015487670898, 9.57705020904541, 9.693796157836914,
        7.969557762145996, 7.802539825439453, 9.645974159240723, 5.009629726409912],
    6: [11.304717063903809, 10.080912590026855, 12.208270072937012, 11.987248420715332,
        11.995275497436523, 11.900033950805664, 16.465539932250977, 16.648794174194336,
        14.309170722961426, 11.36436939239502, 11.437858581542969, 11.5789794921875,
        9.409321784973145, 9.276507377624512, 11.4599609375, 5.939790725708008],
}
FRONT_CELLS = [8, 9, 10, 11, 12, 13, 14, 15]   # 0-based cell indices
BACK_CELLS = [0, 1, 2, 3]
INODE_FRAMERATES = (10.0, 25.0, 50.0, 100.0)

# official TOPOLOGY joint order == Xsens MVN segment order
JOINT_NAMES = [
    "pelvis", "spine_1", "spine_2", "spine_3", "spine_4", "neck", "head",
    "right_clavicle", "right_shoulder", "right_elbow", "right_wrist",
    "left_clavicle", "left_shoulder", "left_elbow", "left_wrist",
    "right_hip", "right_knee", "right_ankle", "right_foot",
    "left_hip", "left_knee", "left_ankle", "left_foot",
]
MVNX_SEGMENT_LABELS = [
    "Pelvis", "L5", "L3", "T12", "T8", "Neck", "Head",
    "RightShoulder", "RightUpperArm", "RightForeArm", "RightHand",
    "LeftShoulder", "LeftUpperArm", "LeftForeArm", "LeftHand",
    "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToe",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToe",
]

REPO = Path(__file__).resolve().parents[1]
DEFAULT_EXTRACTED = REPO / "data/underpressure/extracted"
DEFAULT_OUT = REPO / "data/underpressure/processed_v1"
SUBJECTS_CSV = REPO / "config/underpressure/subjects.csv"


def load_subjects(csv_path=SUBJECTS_CSV):
    import csv
    out = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["Id"]] = dict(
                gender=row["Gender"], age=int(row["Age"]), height_cm=int(row["Height"]),
                shoe_length_cm=int(row["Shoe Length"]), arm_length_cm=int(row["Arm Length"]),
                weight_kg=int(row["Weight"]), insole_size=int(row["Insoles Size"]),
            )
    return out


# ----------------------------------------------------------------------------
# Moticon .txt
# ----------------------------------------------------------------------------
def _parse_dataheader(header):
    if header == "time":
        return "time", "s"
    remainder = header[15:] if header.startswith("External Input") else header
    m = re.fullmatch(r"(?P<quantity>.[^\[]*)\[(?P<unit>.*)\]", remainder)
    if m is None:
        raise ValueError(f"failed to parse Moticon header {header!r}")
    return m.group("quantity"), m.group("unit")


def _fill_missing_columns(data):
    """Linear interpolation + endpoint replication (official _fill_missing_values)."""
    out = data.copy()
    n = out.shape[0]
    idx = np.arange(n)
    for j in range(out.shape[1]):
        col = out[:, j]
        valid = ~np.isnan(col)
        if not valid.any():
            continue
        out[:, j] = np.interp(idx, idx[valid], col[valid])
    return out


def parse_moticon(path):
    path = Path(path)
    text = path.read_text("utf-8")
    lines = text.splitlines()
    rows = [line for line in lines if line]

    measurement = next(line for line in rows if line.startswith("# Measurement "))
    hdr_line = next(line for line in rows if line.startswith("# time"))
    headers = hdr_line[2:].split("\t")
    names_units = [_parse_dataheader(h) for h in headers]
    names = [q for q, _ in names_units]
    units = [u for _, u in names_units]

    # measurement metadata
    msize = re.search(r"\bSize\s+(\d+)", measurement)
    insole_size = int(msize.group(1)) if msize else None
    mdt = re.search(r"# Measurement (.*?) \(([^)]*)\)", measurement)
    start_dt = end_dt = None
    try:
        start_dt = datetime.strptime(mdt.group(1), "%a, %d %b %Y - %H:%M:%S.%f")
        hh, mm, ss = mdt.group(2).split(":")
        end_dt = start_dt + timedelta(hours=int(hh), minutes=int(mm), seconds=float(ss))
    except Exception:
        pass

    body = "\n".join(line for line in rows if not line.startswith("#"))
    data = np.genfromtxt(io.StringIO(body), delimiter="\t", dtype=np.float64,
                         missing_values="", filling_values=np.nan, autostrip=True)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != len(names):
        raise ValueError(f"{path}: {data.shape[1]} data columns vs {len(names)} headers")

    # drop columns that are always missing, exactly like the official parser
    always_valid = ~np.isnan(data).all(axis=0)
    data = data[:, always_valid]
    names = [n for n, ok in zip(names, always_valid) if ok]
    units = [u for u, ok in zip(units, always_valid) if ok]
    data = _fill_missing_columns(data)

    qindex = {n: i for i, n in enumerate(names)}
    required = (
        [f"left pressure {i}" for i in range(1, 17)] +
        [f"right pressure {i}" for i in range(1, 17)] +
        ["left total force", "right total force",
         "left center of pressure X", "left center of pressure Y",
         "right center of pressure X", "right center of pressure Y",
         "left acceleration X", "left acceleration Y", "left acceleration Z",
         "right acceleration X", "right acceleration Y", "right acceleration Z",
         "left angular X", "left angular Y", "left angular Z",
         "right angular X", "right angular Y", "right angular Z"]
    )
    missing = [q for q in required if q not in qindex]
    if missing:
        raise KeyError(f"{path.name}: missing Moticon quantities {missing[:5]}...")

    def stack_lr(prefix, suffixes):
        def qname(side, suffix):
            return f"{side} {prefix}" + (f" {suffix}" if suffix else "")
        left = np.stack([data[:, qindex[qname("left", s)]] for s in suffixes], axis=-1)
        right = np.stack([data[:, qindex[qname("right", s)]] for s in suffixes], axis=-1)
        return np.stack([left, right], axis=1)  # [F,2,ncols]

    pressure = stack_lr("pressure", [str(i) for i in range(1, 17)])            # F,2,16
    total_force = stack_lr("total force", [""]).squeeze(-1)                      # F,2
    cop = stack_lr("center of pressure", ["X", "Y"])                             # F,2,2
    acceleration = stack_lr("acceleration", ["X", "Y", "Z"])                     # F,2,3
    angular = stack_lr("angular", ["X", "Y", "Z"])                               # F,2,3

    timestamps = data[:, qindex["time"]]
    dt = np.diff(timestamps).mean()
    framerate_raw = float(1.0 / dt) if dt > 0 else float("nan")
    framerate = min(INODE_FRAMERATES, key=lambda fr: abs(framerate_raw - fr))

    return dict(
        pressure=pressure.astype(np.float32),
        total_force=total_force.astype(np.float32),
        cop=cop.astype(np.float32),
        acceleration=acceleration.astype(np.float32),
        angular=angular.astype(np.float32),
        timestamps=timestamps.astype(np.float64),
        framerate=float(framerate),
        framerate_raw=framerate_raw,
        insole_size=insole_size,
        start_datetime=start_dt.isoformat() if start_dt else None,
        end_datetime=end_dt.isoformat() if end_dt else None,
        units={n: u for n, u in zip(names, units)},
        n_frames=int(data.shape[0]),
    )


# ----------------------------------------------------------------------------
# Xsens .mvnx (streaming)
# ----------------------------------------------------------------------------
def parse_mvnx(path):
    path = Path(path)
    ns = "{http://www.xsens.com/mvn/mvnx}"
    framerate = None
    segment_labels = []
    setup = []          # first 3 frames: identity, tpose, tpose-isb
    quats, positions = [], []
    frame_no = 0
    root = None
    context = None
    try:
        context = ET.iterparse(str(path), events=("start", "end"))
        for event, elem in context:
            tag = elem.tag
            if event == "start":
                if root is None:
                    root = elem
                if tag == ns + "subject":
                    framerate = float(elem.attrib["frameRate"])
                elif tag == ns + "segment" and elem.attrib.get("label"):
                    segment_labels.append(elem.attrib["label"])
            else:  # end
                if tag == ns + "frame":
                    o = elem.find(ns + "orientation")
                    p = elem.find(ns + "position")
                    q = np.fromstring(o.text, sep=" ", dtype=np.float64)
                    x = np.fromstring(p.text, sep=" ", dtype=np.float64)
                    if q.size % 4 or x.size % 3:
                        raise ValueError(f"{path.name}: bad frame {frame_no} payload")
                    q = q.reshape(-1, 4)
                    x = x.reshape(-1, 3)
                    if frame_no < 3:
                        setup.append((elem.attrib.get("type"), q.copy(), x.copy()))
                    else:
                        quats.append(q.astype(np.float32))
                        positions.append(x.astype(np.float32))
                    frame_no += 1
                    elem.clear()
                    if root is not None and frame_no % 2000 == 0:
                        # drop processed children from the <frames> parent
                        frames_node = root.find(f".//{ns}frames")
                        if frames_node is not None:
                            frames_node.clear()
    finally:
        if context is not None:
            del context

    if framerate is None:
        raise ValueError(f"{path.name}: <subject frameRate=...> not found")
    if len(setup) < 1:
        raise ValueError(f"{path.name}: no setup frames")
    if not quats:
        raise ValueError(f"{path.name}: no motion frames")

    skeleton_pos = setup[0][2]                       # identity frame, global positions
    skeleton = (skeleton_pos - skeleton_pos[[0]]).astype(np.float32)
    return dict(
        framerate=float(framerate),
        joint_quat=np.stack(quats).astype(np.float32),       # N,23,4 (w,x,y,z)
        joint_pos_global=np.stack(positions).astype(np.float32),  # N,23,3 (m)
        skeleton=skeleton,                                   # 23,3 (root-relative identity pose)
        setup_frame_types=[s[0] for s in setup],
        segment_labels=segment_labels or MVNX_SEGMENT_LABELS,
        n_motion_frames=len(quats),
        n_total_frames=frame_no,
    )


# ----------------------------------------------------------------------------
# sync.csv
# ----------------------------------------------------------------------------
def parse_sync(path):
    import csv
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["obj"]] = (int(row["start"]), int(row["stop"]))
    for key in ("mocap", "left_insole", "right_insole"):
        if key not in out:
            raise KeyError(f"{Path(path).name}: missing sync entry {key!r}")
    return out


# ----------------------------------------------------------------------------
# resampling helpers
# ----------------------------------------------------------------------------
def sample_indices(n_out, start, stop):
    """Official indices: arange(nframes)/nframes*(stop-start)+start."""
    return np.arange(n_out, dtype=np.float64) / n_out * (stop - start) + start


def linear_resample(arr, idx):
    """Linear interpolation along axis 0, matching util.lerp_select."""
    n = arr.shape[0]
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.ceil(idx).astype(np.int64)
    clip0 = np.clip(i0, 0, n - 1)
    clip1 = np.clip(i1, 0, n - 1)
    w = (idx - i0).astype(np.float64)
    w = w.reshape((-1,) + (1,) * (arr.ndim - 1))
    out = arr[clip0].astype(np.float64) * (1.0 - w) + arr[clip1].astype(np.float64) * w
    return out


def slerp_resample(arr, idx):
    """Quaternion slerp along axis 0, matching util.SU2.slerp (q = w,x,y,z)."""
    n = arr.shape[0]
    i0 = np.clip(np.floor(idx).astype(np.int64), 0, n - 1)
    i1 = np.clip(np.ceil(idx).astype(np.int64), 0, n - 1)
    w = (idx - np.floor(idx)).astype(np.float64)
    q0 = arr[i0].astype(np.float64)
    q1 = arr[i1].astype(np.float64)
    dot = np.clip((q0 * q1).sum(axis=-1, keepdims=True), -1.0, 1.0)
    q0 = np.where(dot < 0.0, -q0, q0)
    dot = np.abs(dot)
    angle = np.arccos(dot)
    theta = w.reshape((-1,) + (1,) * (arr.ndim - 1)) * angle
    small = angle <= 1e-20
    wy = np.where(small, w.reshape((-1,) + (1,) * (arr.ndim - 1)),
                  np.sin(theta) / np.sin(np.where(small, 1.0, angle)))
    wx = np.cos(theta) - dot * wy
    return (wx * q0 + wy * q1)


def resample_lr(arr, left_idx, right_idx):
    """Resample a [F,2,...] left/right array with independent per-side indices."""
    left = linear_resample(arr[:, 0], left_idx)
    right = linear_resample(arr[:, 1], right_idx)
    return np.stack([left, right], axis=1)


# ----------------------------------------------------------------------------
# official contact labels (derived)
# ----------------------------------------------------------------------------
def _moving_windows(x, size, axis):
    left = (size - size % 2) // 2
    right = size - left - 1
    pad = [(0, 0)] * x.ndim
    pad[axis] = (left, right)
    xp = np.pad(x, pad, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(xp, size, axis=axis)


def sma(x, size, axis):
    return _moving_windows(x, size, axis).mean(axis=-1)


def gma(x, size, std, axis):
    xx = 0.5 * (1.0 + np.arange(-size, size, 2.0))
    kernel = 1.0 / (std * math.sqrt(2 * math.pi)) * np.exp(-0.5 * (xx / std) ** 2)
    windows = _moving_windows(x, kernel.size, axis)
    kernel = kernel * (kernel.size / kernel.sum())
    # sliding_window_view puts the window axis last, whatever the original axis
    shape = [1] * (x.ndim + 1)
    shape[-1] = kernel.size
    return (kernel.reshape(shape) * windows).mean(axis=-1)


def contacts_from_forces(forces):
    """Official data.Contacts.from_forces; forces: [T,2,16] body-weight units."""
    forces = gma(forces, size=5, std=1.667, axis=0)
    foot_forces = forces.sum(axis=-1)[:, None, :]                 # T,1,2
    total_force = foot_forces.sum(axis=-1, keepdims=True)        # T,1,1
    front = forces[..., FRONT_CELLS].sum(axis=-1)                # T,2
    back = forces[..., BACK_CELLS].sum(axis=-1)                  # T,2
    loc_forces = np.stack([front, back], axis=1)                 # T,2,2
    loc_foot_forces = loc_forces.sum(axis=1, keepdims=True)      # T,1,2
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(loc_foot_forces != 0, total_force / loc_foot_forces, 0.0)
    loc_forces = loc_forces * scale
    contacts = (foot_forces >= 0.10) & (loc_forces >= 0.05)
    prev = contacts
    for _ in range(100):  # official loop is unbounded; convergence is fast in practice
        contacts = sma(prev.astype(np.float32), 11, axis=0) > 0.5
        if np.array_equal(contacts, prev):
            return contacts
        prev = contacts
    return contacts


# ----------------------------------------------------------------------------
# one sequence
# ----------------------------------------------------------------------------
def extract_sequence(task):
    subject, sequence, extracted, out_root, subj_meta = task
    t0 = time.perf_counter()
    mot_path = extracted / f"{subject}-insoles" / subject / "moticon.txt" / f"{sequence}.txt"
    mv_path = extracted / f"{subject}-mocap-mvnx" / subject / "xsens.mvnx" / f"{sequence}.mvnx"
    sy_path = extracted / f"{subject}-insoles" / subject / "sync.csv" / f"{sequence}.csv"
    out_path = out_root / subject / f"{sequence}.npz"
    row = dict(subject=subject, sequence=sequence, status="", n_frames=0,
               duration_s=float("nan"), framerate=float("nan"), mocap_framerate=float("nan"),
               insole_size=-1, weight_kg=subj_meta["weight_kg"], npz_path="", npz_bytes=0,
               raw_mocap_frames=0, raw_insole_frames=0,
               mocap_start=-1, mocap_stop=-1, left_start=-1, left_stop=-1,
               right_start=-1, right_stop=-1,
               pressure_min=float("nan"), pressure_max=float("nan"),
               mean_bodyweight_ratio=float("nan"), quat_norm_max_err=float("nan"),
               shapes="", warnings="", error="", seconds=0.0)
    try:
        mot = parse_moticon(mot_path)
        mv = parse_mvnx(mv_path)
        sync = parse_sync(sy_path)

        warnings = []
        V = mot["framerate"]
        mocap_rate = mv["framerate"]
        ms, me = sync["mocap"]
        ls, le = sync["left_insole"]
        rs, re_ = sync["right_insole"]

        duration = (me - ms) / mocap_rate
        n_out = int(round(duration * V / 1.0))  # official: (me-ms) * insole_rate / mocap_rate
        if n_out <= 0:
            raise ValueError(f"invalid output length {n_out} (sync mocap {ms}..{me})")

        mocap_idx = sample_indices(n_out, ms, me)
        left_idx = sample_indices(n_out, ls, le)
        right_idx = sample_indices(n_out, rs, re_)

        for label, idx, raw_n in (("mocap", mocap_idx, mv["n_motion_frames"]),
                                  ("left_insole", left_idx, mot["n_frames"]),
                                  ("right_insole", right_idx, mot["n_frames"])):
            if idx.min() < 0 or idx.max() > raw_n - 1:
                warnings.append(f"{label}_sync_out_of_range(max={idx.max():.1f},raw={raw_n})")

        # mocap (motion frames only: official frames[3:])
        joint_quat = slerp_resample(mv["joint_quat"], mocap_idx).astype(np.float32)
        joint_pos_global = linear_resample(mv["joint_pos_global"], mocap_idx).astype(np.float32)
        root_traj = joint_pos_global[:, 0, :]
        joint_pos_rel = (joint_pos_global - root_traj[:, None, :]).astype(np.float32)

        # insoles, each side resampled with its own sync range
        pressure = resample_lr(mot["pressure"], left_idx, right_idx).astype(np.float32)
        total_force = resample_lr(mot["total_force"], left_idx, right_idx).astype(np.float32)
        cop = resample_lr(mot["cop"], left_idx, right_idx).astype(np.float32)
        acceleration = resample_lr(mot["acceleration"], left_idx, right_idx).astype(np.float32)
        angular = resample_lr(mot["angular"], left_idx, right_idx).astype(np.float32)

        # official derived per-cell force in body-weight units
        size = mot["insole_size"] or subj_meta["insole_size"]
        if size not in CELL_AREAS:
            raise ValueError(f"unsupported insole size {size!r}")
        areas = np.asarray(CELL_AREAS[size], dtype=np.float32)
        weight = float(subj_meta["weight_kg"])
        force_bw = (pressure * areas[None, None, :]) / (9.81 * weight)
        contact = contacts_from_forces(force_bw.astype(np.float64))   # T,2,2 (FB,LR)

        # ---- sanity ----
        pmin = float(np.nanmin(pressure)); pmax = float(np.nanmax(pressure))
        if pmin < -1e-4:
            warnings.append(f"negative_pressure(min={pmin:.4g} N/cm2)")
        quat_norm = np.linalg.norm(joint_quat.astype(np.float64), axis=-1)
        quat_err = float(np.nanmax(np.abs(quat_norm - 1.0)))
        if quat_err > 1e-3:
            warnings.append(f"quat_norm_err({quat_err:.2g})")
        if not np.isfinite(joint_pos_global).all():
            warnings.append("nonfinite_joint_positions")
        mean_total = float(np.nanmean(total_force.sum(axis=1)))
        bw_ratio = mean_total / (9.81 * weight)
        if not (0.5 <= bw_ratio <= 1.5):
            warnings.append(f"mean_total_force_ratio({bw_ratio:.2f} BW)")
        # compare the *sync intervals* (the insole files themselves have extra
        # margin before/after the synchronised window, so full-file duration is
        # not expected to match the mocap span)
        left_dur = (le - ls) / V
        right_dur = (re_ - rs) / V
        if abs(left_dur - duration) > 0.5 or abs(right_dur - duration) > 0.5:
            warnings.append(f"sync_duration_mismatch(mocap={duration:.2f}s,"
                            f"left={left_dur:.2f}s,right={right_dur:.2f}s)")
        lr_offset = (rs - ls, re_ - le)
        if abs(lr_offset[0] - lr_offset[1]) > 5:
            warnings.append(f"lr_sync_offset_inconsistent({lr_offset})")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        # np.savez_compressed appends ".npz" unless the path already ends with it
        tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_path,
            subject=np.array(subject), sequence=np.array(sequence),
            framerate=np.float32(V), mocap_framerate=np.float32(mocap_rate),
            n_frames=np.int64(n_out), duration_s=np.float32(duration),
            pressure=pressure, total_force=total_force, cop=cop,
            acceleration=acceleration, angular=angular,
            joint_quat=joint_quat, joint_pos_global=joint_pos_global,
            joint_pos_rel=joint_pos_rel, root_traj=root_traj,
            skeleton=mv["skeleton"], joint_names=np.array(JOINT_NAMES),
            mvnx_segment_labels=np.array(mv["segment_labels"]),
            force_bw=force_bw.astype(np.float32),
            contact=contact, contact_foot=contact.any(axis=1),
            cell_areas=areas, insole_size=np.int64(size), weight_kg=np.float32(weight),
            sync_mocap=np.array([ms, me], dtype=np.int64),
            sync_left_insole=np.array([ls, le], dtype=np.int64),
            sync_right_insole=np.array([rs, re_], dtype=np.int64),
            raw_mocap_frames=np.int64(mv["n_motion_frames"]),
            raw_insole_frames=np.int64(mot["n_frames"]),
            insole_framerate_raw=np.float32(mot["framerate_raw"]),
        )
        os.replace(tmp_path, out_path)

        row.update(status="ok" if not warnings else "warn", n_frames=n_out,
                   duration_s=duration, framerate=V, mocap_framerate=mocap_rate,
                   insole_size=size, npz_path=str(out_path),
                   npz_bytes=out_path.stat().st_size,
                   raw_mocap_frames=mv["n_motion_frames"], raw_insole_frames=mot["n_frames"],
                   mocap_start=ms, mocap_stop=me, left_start=ls, left_stop=le,
                   right_start=rs, right_stop=re_,
                   pressure_min=pmin, pressure_max=pmax,
                   mean_bodyweight_ratio=bw_ratio, quat_norm_max_err=quat_err,
                   shapes=(f"pressure={pressure.shape}|total_force={total_force.shape}|"
                           f"cop={cop.shape}|joint_quat={joint_quat.shape}|"
                           f"joint_pos_global={joint_pos_global.shape}|"
                           f"joint_pos_rel={joint_pos_rel.shape}|root_traj={root_traj.shape}|"
                           f"contact={contact.shape}"),
                   warnings="; ".join(warnings))
    except Exception as exc:  # record, never silently skip
        row.update(status="fail", error=f"{type(exc).__name__}: {exc}",
                   warnings=row["warnings"])
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


INDEX_FIELDS = ["subject", "sequence", "status", "n_frames", "shapes", "duration_s", "framerate",
                "mocap_framerate", "insole_size", "weight_kg", "npz_path", "npz_bytes",
                "raw_mocap_frames", "raw_insole_frames", "mocap_start", "mocap_stop",
                "left_start", "left_stop", "right_start", "right_stop",
                "pressure_min", "pressure_max", "mean_bodyweight_ratio",
                "quat_norm_max_err", "warnings", "error", "seconds"]


def discover(extracted, subjects):
    """Return per-subject sequence intersections (mocap & insoles & sync)."""
    tasks = []
    for sid in subjects:
        mot_dir = extracted / f"{sid}-insoles" / sid / "moticon.txt"
        mv_dir = extracted / f"{sid}-mocap-mvnx" / sid / "xsens.mvnx"
        sy_dir = extracted / f"{sid}-insoles" / sid / "sync.csv"
        s_mot = {p.stem for p in mot_dir.glob("*.txt")}
        s_mv = {p.stem for p in mv_dir.glob("*.mvnx")}
        s_sy = {p.stem for p in sy_dir.glob("*.csv")}
        tasks.append((sid, sorted(s_mot & s_mv & s_sy),
                      dict(only_insoles=sorted(s_mot - s_mv - s_sy),
                           only_mocap=sorted(s_mv - s_mot - s_sy),
                           missing_sync=sorted((s_mot & s_mv) - s_sy))))
    return tasks


def _worker(args):
    return extract_sequence(args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extracted", type=Path, default=DEFAULT_EXTRACTED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--subjects", nargs="+", default=[f"S{i}" for i in range(1, 11)])
    ap.add_argument("--sequences", nargs="*", default=None,
                    help="restrict to these sequence stems (debug)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--index", type=Path, default=None)
    args = ap.parse_args(argv)

    subjects_meta = load_subjects()
    discovered = discover(args.extracted, args.subjects)
    tasks = []
    coverage = {}
    for sid, seqs, extra in discovered:
        if args.sequences:
            seqs = [s for s in seqs if s in set(args.sequences)]
        coverage[sid] = dict(n_sequences=len(seqs), **extra)
        for seq in seqs:
            tasks.append((sid, seq, args.extracted, args.out, subjects_meta[sid]))

    print(f"{len(tasks)} sequences across {len(args.subjects)} subjects; jobs={args.jobs}", flush=True)
    t0 = time.perf_counter()
    rows = []
    if args.jobs > 1 and len(tasks) > 1:
        with Pool(args.jobs) as pool:
            for row in pool.imap_unordered(_worker, tasks, chunksize=1):
                rows.append(row)
                print(f"[{len(rows):>3}/{len(tasks)}] {row['subject']} {row['sequence']:<26} "
                      f"{row['status']:<4} F={row['n_frames']:>6} {row['seconds']:>5.1f}s "
                      f"{row['error'][:60]}", flush=True)
    else:
        for task in tasks:
            row = _worker(task)
            rows.append(row)
            print(f"[{len(rows):>3}/{len(tasks)}] {row['subject']} {row['sequence']:<26} "
                  f"{row['status']:<4} F={row['n_frames']:>6} {row['seconds']:>5.1f}s "
                  f"{row['error'][:60]}", flush=True)

    rows.sort(key=lambda r: (r["subject"], r["sequence"]))
    index_path = args.index or (args.out / "index.csv")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with open(index_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)

    meta = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        extracted_root=str(args.extracted), output_root=str(args.out),
        output_framerate="insole framerate (snapped to 10/25/50/100 Hz), official formula "
                         "n_out=round((mocap_stop-mocap_start)*insole_rate/mocap_rate)",
        subjects={sid: coverage[sid] for sid in args.subjects},
        totals=dict(sequences=len(rows),
                    ok=sum(r["status"] == "ok" for r in rows),
                    warn=sum(r["status"] == "warn" for r in rows),
                    fail=sum(r["status"] == "fail" for r in rows),
                    frames=int(sum(r["n_frames"] for r in rows)),
                    bytes=int(sum(r["npz_bytes"] for r in rows)),
                    seconds=round(time.perf_counter() - t0, 1)),
        failed=[dict(subject=r["subject"], sequence=r["sequence"], error=r["error"])
                for r in rows if r["status"] == "fail"],
    )
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["totals"], indent=2))
    print(f"index: {index_path}")
    return 0 if meta["totals"]["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
