"""触觉行数据 → 视觉帧网格的对齐（绝对墙钟最近行语义，2026-09-27 起）。

数值源与质量源分开传入：值（清洗产物 processed48 + wall_time_day_s）按
``nearest_indices`` 直接映射；valid/fake 掩码用 ``resample_quality`` 从
管线 quality_rows 行级标记映射（含 dropout 跨段 fake 传播）。两路都落在同一
帧网格上。
"""

from __future__ import annotations

import numpy as np

def nearest_indices(times_s: np.ndarray, targets_s: np.ndarray) -> np.ndarray:
    """Index of the nearest element of ``times_s`` (ascending) for each target."""
    times_s = np.asarray(times_s, dtype=float)
    targets_s = np.asarray(targets_s, dtype=float)
    if times_s.ndim != 1 or targets_s.ndim != 1:
        raise ValueError("times and targets must be 1D")
    if not len(times_s):
        raise ValueError("empty pressure clock")
    if not np.isfinite(times_s).all() or not np.isfinite(targets_s).all():
        raise ValueError("nearest-row mapping needs finite times")
    if np.any(np.diff(times_s) < 0):
        raise ValueError("nonmonotonic pressure clock; sorting source rows is forbidden")
    if len(times_s) == 1:
        return np.zeros(len(targets_s),dtype=np.int64)
    idx = np.clip(np.searchsorted(times_s, targets_s), 1, len(times_s) - 1)
    left = idx - 1
    return np.where(np.abs(times_s[left] - targets_s) <= np.abs(times_s[idx] - targets_s), left, idx)


def fake_gap_frame_marks(raw_rows: np.ndarray, row_fake: np.ndarray,
                         t_sub: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Frames whose nearest pressure row is a fake row, nearest-value semantics.

    The absolute nearest-row selection only sees rows with a wall-clock
    timestamp, so fake rows inside a dropout span never land on any frame.
    Each run of such rows sits between two real rows (or before the first /
    after the last real row); every frame whose wall time falls inside that
    run's span is marked fake.  No timeline reconstruction, no interpolation:
    the span is bounded by the two neighbouring real rows, and boundary frames
    stay with their real row (conservative at ±1 frame).
    """
    marks = np.zeros(len(targets), dtype=bool)
    if raw_rows.size == 0:
        return marks
    for k in range(len(raw_rows) - 1):
        lo, hi = raw_rows[k], raw_rows[k + 1]
        if hi - lo > 1 and row_fake[lo + 1:hi].any():
            marks |= (targets > t_sub[k]) & (targets < t_sub[k + 1])
    if raw_rows[0] > 0 and row_fake[:raw_rows[0]].any():
        marks |= targets < t_sub[0]
    if raw_rows[-1] < len(row_fake) - 1 and row_fake[raw_rows[-1] + 1:].any():
        marks |= targets > t_sub[-1]
    return marks


def resample_quality(left: tuple, right: tuple, n_frames: int, *,
                     video_start_day_s: float | None = None,
                     pressure_epoch_day_s: float | None = None,
                     fps: float = 40.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Map quality rows to the video frame grid; values are mapped separately
    by the caller from the cleaning pipeline's rows (``nearest_indices``).

    Pack = ``(t_us, raw_t_us, valid, fake)`` per foot (pipeline quality_rows).

    Absolute mode (default when the wall-clock anchors are available and the
    rows carry raw timestamps): video frame ``i`` has wall time
    ``video_start_day_s + i/fps`` (the source camera's jpeg clock); row ``j``
    has wall time ``pressure_epoch_day_s + raw_t_us[j]/1e6`` (``started_at_iso``
    + raw ``time.monotonic`` bridge -- the same clock, S2 §三 证据 C).
    Quality flags are taken from the nearest row; no interpolation.  Video
    frames outside the source span clamp to the edge row and are counted.
    Fake rows that carry no raw timestamp (dropout spans) are invisible to
    that selection; their flags are propagated onto the frame span between the
    neighbouring real rows (see ``fake_gap_frame_marks``).

    Legacy mode (no anchors or no raw timestamps): the previous normalized
    grid, with nearest-row flags instead of linear interpolation.
    """
    target = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    absolute = (video_start_day_s is not None and pressure_epoch_day_s is not None
                and np.isfinite(left[1]).any() and np.isfinite(right[1]).any())
    out = {}

    def map_foot(pack: tuple) -> tuple[np.ndarray, np.ndarray, int, int]:
        time, raw_time, valid, fake = pack
        if absolute:
            # Map onto real raw samples only: rows without a raw timestamp
            # (bridge/interpolated rows) are never selected as a source row.
            has_raw = np.isfinite(raw_time)
            raw_rows = np.flatnonzero(has_raw)
            t_sub = raw_time[raw_rows] / 1e6 + pressure_epoch_day_s
            targets = video_start_day_s + np.arange(n_frames, dtype=np.float64) / fps
            idx = raw_rows[nearest_indices(t_sub, targets)]
            n_clamp_start = int((targets < t_sub[0]).sum())
            n_clamp_end = int((targets > t_sub[-1]).sum())
            frame_fake = fake[idx].astype(np.uint8)
            frame_fake |= fake_gap_frame_marks(raw_rows, fake, t_sub, targets).astype(np.uint8)
        else:
            idx = np.rint(target * max(len(time) - 1, 0)).astype(int)
            n_clamp_start = n_clamp_end = 0
            frame_fake = fake[idx].astype(np.uint8)
        return valid[idx], frame_fake, n_clamp_start, n_clamp_end

    left_valid, left_fake, lc0, lc1 = map_foot(left)
    right_valid, right_fake, rc0, rc1 = map_foot(right)
    fake = np.maximum(left_fake, right_fake).astype(np.uint8)
    valid = np.minimum(left_valid, right_valid).astype(np.uint8)
    valid = np.minimum(valid, 1 - fake).astype(np.uint8)
    out.update(
        alignment_method="nearest_values_absolute_t_us" if absolute else "nearest_values_normalized_t_us",
        absolute=absolute,
        video_frame0_wall_s=video_start_day_s, pressure_epoch_wall_s=pressure_epoch_day_s,
        out_of_span_frames_left=(lc0, lc1), out_of_span_frames_right=(rc0, rc1),
    )
    if absolute:
        frame_times = video_start_day_s + np.arange(n_frames, dtype=np.float64) / fps
    else:
        frame_times = target
    return valid, fake, frame_times, out




def _map_quality_targets(pack, targets_s, pressure_epoch_day_s):
    """Old absolute nearest-row/fake-span mapping on an explicit target array."""
    time,raw_time,valid,fake = map(np.asarray,pack)
    if any(a.ndim != 1 for a in (time,raw_time,valid,fake)) or len({len(a) for a in (time,raw_time,valid,fake)}) != 1:
        raise ValueError("quality pack needs one shared row space")
    raw_rows = np.flatnonzero(np.isfinite(raw_time))
    t_sub = raw_time[raw_rows]/1e6+pressure_epoch_day_s
    idx = raw_rows[nearest_indices(t_sub,targets_s)]
    frame_fake = fake[idx].astype(np.uint8)
    frame_fake |= fake_gap_frame_marks(raw_rows,fake,t_sub,targets_s).astype(np.uint8)
    return dict(row0=idx,valid=valid[idx],fake=frame_fake,selected_time_s=t_sub[nearest_indices(t_sub,targets_s)],
                out_of_span=(targets_s<t_sub[0])|(targets_s>t_sub[-1]),
                clamp_counts=(int((targets_s<t_sub[0]).sum()),int((targets_s>t_sub[-1]).sum())))


def resample_quality_targets(left,right,targets_s,*,pressure_epoch_day_s):
    """Return legacy flags on finite explicit wall times, without clock fallback.

    Result follows resample_quality's (valid,fake,times,metadata) signature.
    metadata['left'/'right'] additionally exposes independent quality row indices.
    """
    targets = np.asarray(targets_s,dtype=np.float64)
    if targets.ndim != 1 or not np.isfinite(targets).all() or not np.isfinite(pressure_epoch_day_s):
        raise ValueError("explicit wall targets and epoch must be finite")
    left_map = _map_quality_targets(left,targets,pressure_epoch_day_s)
    right_map = _map_quality_targets(right,targets,pressure_epoch_day_s)
    fake = np.maximum(left_map["fake"],right_map["fake"]).astype(np.uint8)
    valid = np.minimum(left_map["valid"],right_map["valid"]).astype(np.uint8)
    valid = np.minimum(valid,1-fake).astype(np.uint8)
    return valid,fake,targets,dict(alignment_method="nearest_values_absolute_t_us",absolute=True,
        pressure_epoch_wall_s=pressure_epoch_day_s,left=left_map,right=right_map,
        out_of_span_frames_left=left_map["clamp_counts"],out_of_span_frames_right=right_map["clamp_counts"])


def align_session(native_paths,observations,output_path,*,project_root=None):
    """Join native values and independent quality rows to camera-major observations.

    Requires both frozen quality packs and a finite wall clock. Edge values and
    old flags stay intact; usable also requires in-span, eligible source rows.
    Nonmonotonic source clocks are unsupported, and never sorted or stretched.
    Native clocks can pass midnight as monotonically unwrapped seconds >86400;
    wrapped or differently unwrapped targets are rejected explicitly.
    """
    from pathlib import Path
    import hashlib
    from Data_Process.common.storage import ensure_new_output,payload_sha256
    out = ensure_new_output(output_path,project_root=project_root)
    if out.suffix != ".npz": raise ValueError("aligned output must end in .npz")
    obs = list(observations)
    keys = [(int(o["camera"]),int(o["visual_frame"])) for o in obs]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise ValueError("observations must have unique camera-major frame keys")
    if any(k[0] not in (1,2,3,4) for k in keys): raise ValueError("camera must be 1..4")
    targets = np.asarray([o["target_wall_time_s"] for o in obs],dtype=np.float64)
    if not np.isfinite(targets).all(): raise ValueError("missing wall-clock targets")
    for camera in (1,2,3,4):
        camera_targets = targets[[k[0] == camera for k in keys]]
        if np.any(np.diff(camera_targets)<0):
            raise ValueError("camera targets wrap or go backward; explicit day unwrap is required")
    payload = dict(schema_version=np.asarray("aligned_pressure_explicit_targets.v1"),
        camera=np.asarray([k[0] for k in keys],dtype=np.int64),
        visual_frame=np.asarray([k[1] for k in keys],dtype=np.int64),target_wall_time_s=targets,
        units=np.asarray("source_sensor_units"))
    side_maps = {}
    hashes = {}
    for side in ("left","right"):
        path = Path(native_paths[side])
        hashes[side] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as z: data = {k:z[k] for k in z.files}
        required = [f"{side}_{k}" for k in ("t_us","raw_t_us","valid","fake")]
        if any(k not in data for k in required): raise ValueError(f"{side}: missing quality rows; full alignment unavailable")
        wall = data["wall_time_day_s"]
        native = data["native_receive_time_s"]
        value_rows = np.flatnonzero(np.isfinite(wall))
        times = wall[value_rows]
        value_idx = value_rows[nearest_indices(times,targets)]
        if len(targets) and ((times[0]-targets.max()>43200) or
                             (targets.min()-times[-1]>43200)):
            raise ValueError("wall-clock day unwrap mismatch; explicit common day origin is required")
        offsets = wall[np.isfinite(wall)&np.isfinite(native)]-native[np.isfinite(wall)&np.isfinite(native)]
        if not len(offsets) or not np.allclose(offsets,offsets[0],rtol=0,atol=1e-9):
            raise ValueError(f"{side}: missing or inconsistent native wall epoch")
        # Subtraction can lose a few ulps; median restores the common bridge.
        epoch = float(np.median(offsets))
        pack = tuple(data[k] for k in required)
        mapped = _map_quality_targets(pack,targets,epoch)
        value_oos = (targets<times[0])|(targets>times[-1])
        source_usable = data["row_alignment_eligible"][value_idx].astype(bool)
        source_usable &= np.isfinite(data["processed48"][value_idx]).all(axis=1)
        usable = source_usable & ~value_oos & ~mapped["out_of_span"] & mapped["valid"].astype(bool) & ~mapped["fake"].astype(bool)
        payload.update({side+"48":data["processed48"][value_idx],
            side+"_value_row0":value_idx,side+"_quality_row0":mapped["row0"],
            side+"_selected_value_time_s":wall[value_idx],side+"_selected_quality_time_s":mapped["selected_time_s"],
            side+"_value_time_residual_s":wall[value_idx]-targets,
            side+"_quality_time_residual_s":mapped["selected_time_s"]-targets,
            side+"_valid":mapped["valid"],side+"_fake":mapped["fake"],
            side+"_value_out_of_span":value_oos,side+"_quality_out_of_span":mapped["out_of_span"],
            side+"_out_of_span":value_oos|mapped["out_of_span"],
            side+"_source_usable":source_usable,side+"_usable":usable,
            side+"_row_quality_flags":data["row_quality_flags"][value_idx],
            side+"_cell_valid":data["cell_valid"][value_idx],
            side+"_cell_review_flags":data["cell_review_flags"][value_idx]})
        side_maps[side] = mapped
    fake = np.maximum(side_maps["left"]["fake"],side_maps["right"]["fake"]).astype(np.uint8)
    valid = np.minimum(side_maps["left"]["valid"],side_maps["right"]["valid"]).astype(np.uint8)
    payload["fake"] = fake
    payload["valid"] = np.minimum(valid,1-fake).astype(np.uint8)
    payload["out_of_span"] = payload["left_out_of_span"]|payload["right_out_of_span"]
    payload["usable"] = payload["left_usable"]&payload["right_usable"]
    with out.open("xb") as f: np.savez_compressed(f,**payload)
    return dict(schema_version=1,status="COMPLETE",aligned_path=str(out),
        npz_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),native_sha256=hashes,
        observations=len(obs),usable_observations=int(payload["usable"].sum()),
        valid_observations=int(payload["valid"].sum()),fake_observations=int(fake.sum()),
        out_of_span_observations=int(payload["out_of_span"].sum()),
        observations_sha256=payload_sha256(obs),units="source_sensor_units",
        alignment_method="nearest_values_absolute_t_us",camera_major=True)
