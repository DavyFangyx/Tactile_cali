"""Self-contained tactile physics / sensor / component operators for the
complete-sequence HAR protocol.

This module owns the physical operator definitions and sensor-layout metadata
used by the new complete-sequence pipeline and its component/treatment
experiments.  It is derived from the historical window-protocol operator
registry (identical formulas/parameter semantics) but has no dependency on
archived old-window modules, old-window caches or old-window scripts.

Components follow ``X_k = phi_k(X; eta_k)`` with an explicit validity mask
``V_k`` (same shape as ``X_k``).  Invalid cells/events are stored as 0 in
``X_k`` but must be interpreted through ``V_k``.  Self-collected ADC data is
uncalibrated amplitude and is never labeled as N or Pa.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import OrderedDict

import numpy as np

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(MODULE_DIR, "configs",
                                   "tactile_sequence_components.json")
DEFAULT_PROJECT_ROOT = os.path.abspath(
    os.path.join(MODULE_DIR, "..", ".."))

FIVE_GROUPS = (
    "load_magnitude",
    "contact_geometry",
    "load_distribution",
    "timing",
    "bilateral",
)

OUTPUT_CONFIGS = (
    "static_field",      # [B, 2, H, W]
    "time_curve",        # [B, T, d...]
    "spatiotemporal_field",  # [B, T, 2, H, W]
    "low_dim",           # [B, d...]
)


def load_component_config(path=None):
    path = path or DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dataset_key(dataset):
    """TactileSelfActionSession shares the TactileSelfAction cache/config."""
    return "TactileSelfAction" if dataset == "TactileSelfActionSession" else dataset


# ---------------------------------------------------------------------------
# Sensor metadata configuration
# ---------------------------------------------------------------------------
def _read_dots_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["dot_index"]))
    return np.array([[float(r["norm_x"]), float(r["norm_y"])] for r in rows],
                    dtype=np.float64)


def _self_collected_coords(project_root):
    """Return coords [2, H=4, W=12, 2] with coordinate order (AP, ML).

    Channel k (0..47) = dot_index k+1 = cached flat reshape(4, 12) row-major.
    AP = norm_y (toe high), ML = norm_x (medial high for both feet).
    """
    root = os.path.join(project_root, "data", "selfcollected", "tactile_config",
                        "foot_sensor_layout")
    out = []
    for foot in ("left", "right"):
        xy = _read_dots_csv(os.path.join(root, f"{foot}foot_dots.csv"))
        if xy.shape[0] != 48:
            raise ValueError(f"expected 48 cells in {foot}foot_dots.csv")
        xy = xy.reshape(4, 12, 2)
        coords = np.stack([xy[..., 1], xy[..., 0]], axis=-1)  # AP, ML
        out.append(coords)
    return np.stack(out, axis=0)


def _resolve_project_path(project_root, rel_path):
    if rel_path is None:
        return None
    if os.path.isabs(str(rel_path)):
        return str(rel_path)
    return os.path.join(project_root, str(rel_path))


def _load_json_if_exists(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _resolve_existing_project_path(project_root, rel_path):
    cands = []
    if os.path.isabs(str(rel_path)):
        cands.append(str(rel_path))
    else:
        cands.append(os.path.join(project_root, str(rel_path)))
        if os.path.abspath(project_root) != os.path.abspath(
                DEFAULT_PROJECT_ROOT):
            cands.append(os.path.join(DEFAULT_PROJECT_ROOT, str(rel_path)))
    for p in cands:
        if os.path.exists(p):
            return p
    return cands[0] if cands else None


def _load_underpressure_layout_arrays(layout, project_root):
    """Load config/underpressure/layout_arrays.npz (no pickle, small arrays)."""
    rel = layout.get("layout_arrays_file",
                     "config/underpressure/layout_arrays.npz")
    path = _resolve_existing_project_path(project_root, rel)
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"UnderPressure layout arrays not found: {path}. Expected "
            f"config/underpressure/layout_arrays.npz.")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    return arrays, path


def _load_underpressure_layout_meta(layout, project_root):
    rel = layout.get("layout_json_file", "config/underpressure/layout.json")
    path = _resolve_existing_project_path(project_root, rel)
    return _load_json_if_exists(path)


def _underpressure_coords(project_root, layout=None):
    """Return official 16-cell polygon-centroid coordinates [2,1,16,2] (AP, ML).

    Cell index 0..15 matches the native cached channel order; the right foot
    geometry is mirrored and channel order is not reversed.  The previous
    4x4 index-space proxy is removed.
    """
    layout = layout or {}
    if not layout.get("layout_arrays_file"):
        layout = dict(layout)
        layout.setdefault("layout_arrays_file",
                          "config/underpressure/layout_arrays.npz")
    arrays, _ = _load_underpressure_layout_arrays(layout, project_root)
    if "coords" not in arrays:
        raise KeyError("UnderPressure layout_arrays.npz missing 'coords'")
    return np.asarray(arrays["coords"], dtype=np.float64)


def _moveport_coords(H, W):
    # cached axes [H=11 row, W=31 col]; channel linear = h + 11*w
    hh, ww = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ap = ww / max(W - 1.0, 1.0)
    ml = hh / max(H - 1.0, 1.0)
    xy = np.stack([ap, ml], axis=-1).astype(np.float64)  # (H, W, 2)
    return np.stack([xy, xy], axis=0)


def _build_region_masks(regions_cfg, H, W):
    if not regions_cfg:
        # default: one full-foot region
        return ["all"], np.ones((1, H, W), dtype=bool)
    names = list(regions_cfg.get("names", []))
    if regions_cfg.get("cells") is not None:
        masks = []
        for cells in regions_cfg["cells"]:
            m = np.zeros(H * W, dtype=bool)
            m[np.asarray(cells, dtype=np.int64)] = True
            masks.append(m.reshape(H, W))
        if not names:
            names = [f"region{i}" for i in range(len(masks))]
        return names, np.stack(masks, axis=0)
    if regions_cfg.get("region_axis") == "W":
        b = list(regions_cfg.get("boundaries",
                                 np.linspace(0, W, 4).astype(int).tolist()))
        masks = []
        for i in range(len(b) - 1):
            m = np.zeros((H, W), dtype=bool)
            m[:, int(b[i]):int(b[i + 1])] = True
            masks.append(m)
        if not names:
            names = [f"region{i}" for i in range(len(masks))]
        return names, np.stack(masks, axis=0)
    if regions_cfg.get("region_axis") == "H":
        b = list(regions_cfg.get("boundaries",
                                 np.linspace(0, H, 4).astype(int).tolist()))
        masks = []
        for i in range(len(b) - 1):
            m = np.zeros((H, W), dtype=bool)
            m[int(b[i]):int(b[i + 1]), :] = True
            masks.append(m)
        if not names:
            names = [f"region{i}" for i in range(len(masks))]
        return names, np.stack(masks, axis=0)
    raise ValueError(f"Unsupported region config: {regions_cfg}")


def _to_float_or_nan(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _to_int_or_none(x):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return None
        if isinstance(x, str) and x.strip() == "":
            return None
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _meta_length(meta):
    for k in ("y", "session", "domain", "subject", "insole_size", "weight_kg"):
        if k in meta and meta[k] is not None:
            try:
                return len(np.asarray(meta[k]))
            except TypeError:
                continue
    raise ValueError("Cannot infer sample count from sample metadata")


def _resolve_underpressure_npz_path(row, project_root, layout):
    """Resolve processed sequence npz; stale absolute prefixes in index.csv
    fall back to <metadata_npz_dir>/<subject>/<sequence>.npz (same rule as
    the complete-sequence data layer)."""
    raw = str(row.get("npz_path", "") or "")
    if raw:
        if os.path.exists(raw):
            return raw, "index_npz_path_exists"
        cand_raw = _resolve_project_path(project_root, raw)
        if cand_raw and os.path.exists(cand_raw):
            return cand_raw, "index_npz_path_resolved_under_project"
    sub = str(row.get("subject", ""))
    seq = str(row.get("sequence", ""))
    base_rel = layout.get("metadata_npz_dir",
                          "data/underpressure/processed_v1")
    base = _resolve_project_path(project_root, base_rel)
    cand = os.path.join(base, sub, seq + ".npz")
    if os.path.exists(cand):
        return cand, "project_processed_v1_fallback"
    return None, "npz_not_found_fallback_to_index_table"


def _load_underpressure_index(project_root, layout):
    rel = layout.get("metadata_index_csv",
                     "data/underpressure/processed_v1/index.csv")
    path = _resolve_existing_project_path(project_root, rel)
    by_session, by_subject = {}, {}
    subject_sizes = {}
    rows = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if not str(row.get("status", "")).lower().startswith("ok"):
                    continue
                subj = str(row.get("subject", "")).strip()
                seq = str(row.get("sequence", "")).strip()
                rec = {
                    "subject": subj,
                    "sequence": seq,
                    "session": f"{subj}:{seq}",
                    "weight_kg": _to_float_or_nan(row.get("weight_kg")),
                    "insole_size": _to_int_or_none(row.get("insole_size")),
                    "npz_path": row.get("npz_path", ""),
                }
                rows.append(rec)
                by_session[rec["session"]] = rec
                if subj not in by_subject:
                    by_subject[subj] = dict(rec)
                else:
                    prev = by_subject[subj]
                    if rec["insole_size"] is not None:
                        if prev.get("insole_size") is None:
                            prev["insole_size"] = rec["insole_size"]
                        elif prev["insole_size"] != rec["insole_size"]:
                            prev["insole_size_conflict"] = True
                    if np.isfinite(rec["weight_kg"]):
                        if not np.isfinite(prev.get("weight_kg", np.nan)):
                            prev["weight_kg"] = rec["weight_kg"]
                        elif abs(prev["weight_kg"] - rec["weight_kg"]) > 1e-3:
                            prev["weight_conflict"] = True
                if rec["insole_size"] is not None:
                    subject_sizes.setdefault(subj, set()).add(rec["insole_size"])
    else:
        path = None
    return {
        "path": path,
        "rows": rows,
        "by_session": by_session,
        "by_subject": by_subject,
        "subject_size_sets": {k: sorted(v) for k, v in subject_sizes.items()},
    }


def load_underpressure_metadata(project_root, meta=None, indices=None,
                                config=None, verify_npz=True):
    """Resolve per-sample UnderPressure subject / weight_kg / insole_size.

    Sources: processed_v1/index.csv (weight_kg, insole_size, npz_path),
    processed sequence npz metadata (insole_size, weight_kg, cell_areas) via
    stale-prefix-safe fallback, and layout.json subject_insole_sizes as a
    subject-size fallback.  Samples with missing/invalid insole_size raise an
    explicit error (area cannot be fabricated); missing weight_kg is recorded
    as NaN and left invalid for weight normalization.
    """
    config = config if config is not None else load_component_config()
    layout = config["datasets"]["TactileUnderPressureAction"]["sensor_layout"]
    layout_meta = _load_underpressure_layout_meta(layout, project_root) or {}
    area_by_size = {}
    try:
        arrays, _ = _load_underpressure_layout_arrays(layout, project_root)
        for size, key in (layout.get("cell_area", {}).get("by_size", {})
                          or {}).items():
            arr = np.asarray(arrays[key], dtype=np.float64)
            if arr.ndim == 3 and arr.shape[0] == 2:
                area_by_size[int(size)] = arr[0]
    except FileNotFoundError:
        arrays = {}

    index_info = _load_underpressure_index(project_root, layout)
    layout_sizes = layout_meta.get("subject_insole_sizes", {}) or {}
    if meta is None:
        return {
            "source_file": index_info["path"],
            "by_subject": {
                k: {"subject": k, "insole_size": v.get("insole_size"),
                    "weight_kg": v.get("weight_kg")}
                for k, v in index_info["by_subject"].items()},
            "subject_insole_sizes": layout_sizes,
            "subject_size_sets": index_info["subject_size_sets"],
            "layout_json_file": _resolve_project_path(
                project_root, layout.get("layout_json_file",
                                         "config/underpressure/layout.json")),
        }

    n_total = _meta_length(meta)
    if indices is None:
        pos = np.arange(n_total, dtype=np.int64)
    else:
        pos = np.asarray(indices, dtype=np.int64)
        if pos.ndim != 1:
            raise ValueError(
                f"UnderPressure metadata indices must be 1-D, got shape "
                f"{pos.shape}")
        if pos.size > 0 and (int(pos.min()) < 0 or
                             int(pos.max()) >= int(n_total)):
            raise ValueError(
                f"UnderPressure metadata indices out of range for "
                f"{n_total} samples: [{int(pos.min())}, {int(pos.max())}]")
    N = len(pos)

    def _arr(name):
        if name not in meta or meta[name] is None:
            return None
        return np.asarray(meta[name])

    subject_meta = _arr("subject")
    weight_meta = _arr("weight_kg")
    size_meta = _arr("insole_size")
    session_meta = _arr("session")
    domain_meta = _arr("domain")

    subjects = np.empty(N, dtype=object)
    infrastructures = np.empty(N, dtype=object)
    weights = np.full(N, np.nan, dtype=np.float64)
    sizes = np.full(N, -1, dtype=np.int64)
    npz_stat = {}
    verify_cache = {}
    n_session_match = n_subject_match = 0
    n_weight_missing = n_size_missing = 0
    g = float(layout.get("reference_weight", {}).get("gravity_m_s2", 9.80665))

    for out_i, src_i in enumerate(pos):
        i = int(src_i)
        sess = None
        if session_meta is not None and i < len(session_meta):
            sess = str(session_meta[i])
        dom = None
        if domain_meta is not None and i < len(domain_meta):
            dom = str(domain_meta[i])
        subj = None
        if subject_meta is not None and i < len(subject_meta):
            subj = str(subject_meta[i])
        if not subj:
            if sess and ":" in sess:
                subj = sess.split(":", 1)[0]
            elif dom:
                subj = dom
        if not subj:
            has_direct_size = (
                size_meta is not None and i < len(size_meta) and
                _to_int_or_none(size_meta[i]) is not None)
            if not has_direct_size:
                raise ValueError(
                    f"UnderPressure sample {i}: cannot determine subject from "
                    f"session/domain metadata")
            subj = ""
        rec = None
        match_kind = "none"
        if sess:
            key = sess if ":" in sess else f"{subj}:{sess}"
            if key in index_info["by_session"]:
                rec = index_info["by_session"][key]
                match_kind = "session"
            elif sess in index_info["by_session"]:
                rec = index_info["by_session"][sess]
                match_kind = "session"
        if rec is None:
            rec = index_info["by_subject"].get(subj)
            if rec is not None:
                match_kind = "subject"
        if match_kind == "session":
            n_session_match += 1
        elif match_kind == "subject":
            n_subject_match += 1

        seq = rec.get("sequence") if rec else (sess.split(":", 1)[1]
                                               if sess and ":" in sess
                                               else None)
        w = np.nan
        if weight_meta is not None and i < len(weight_meta):
            w = _to_float_or_nan(weight_meta[i])
        if not np.isfinite(w) and rec is not None:
            w = _to_float_or_nan(rec.get("weight_kg"))
        sz = None
        if size_meta is not None and i < len(size_meta):
            sz = _to_int_or_none(size_meta[i])
        if sz is None and rec is not None:
            sz = rec.get("insole_size")
        if sz is None:
            fallback_sz = layout_sizes.get(subj)
            if fallback_sz is not None:
                sz = int(fallback_sz)

        # Verify / prefer processed sequence npz metadata when readable.
        vkey = (subj, seq)
        if verify_npz and rec is not None and seq:
            if vkey not in verify_cache:
                row = dict(rec)
                row["subject"] = subj
                row["sequence"] = seq
                path, status = _resolve_underpressure_npz_path(
                    row, project_root, layout)
                vinfo = {"path": path, "status": status, "verified": False,
                         "npz_size": None, "npz_weight_kg": None}
                if path:
                    with np.load(path, allow_pickle=False) as z:
                        if "insole_size" in z.files:
                            vinfo["npz_size"] = int(z["insole_size"])
                        if "weight_kg" in z.files:
                            vinfo["npz_weight_kg"] = float(z["weight_kg"])
                        if "cell_areas" in z.files and vinfo["npz_size"] is not None:
                            ref_area = area_by_size.get(vinfo["npz_size"])
                            if ref_area is not None:
                                npz_area = np.asarray(
                                    z["cell_areas"], dtype=np.float64)
                                if not np.allclose(
                                        npz_area, ref_area.reshape(-1),
                                        rtol=1e-5, atol=1e-6):
                                    raise ValueError(
                                        f"UnderPressure processed npz "
                                        f"cell_areas disagree with layout "
                                        f"table for size "
                                        f"{vinfo['npz_size']}: {path}")
                        vinfo["verified"] = True
                verify_cache[vkey] = vinfo
            vinfo = verify_cache[vkey]
            npz_stat[vinfo["status"]] = npz_stat.get(vinfo["status"], 0) + 1
            if vinfo["npz_weight_kg"] is not None:
                npz_w = _to_float_or_nan(vinfo["npz_weight_kg"])
                if np.isfinite(w) and np.isfinite(npz_w) and \
                        abs(w - npz_w) > 1e-3:
                    raise ValueError(
                        f"UnderPressure weight_kg mismatch for {subj}:{seq}: "
                        f"index/meta={w} vs processed npz={npz_w}")
                if not np.isfinite(w):
                    w = npz_w
            if sz is None and vinfo["npz_size"] is not None:
                sz = vinfo["npz_size"]
            if sz is not None and vinfo["npz_size"] is not None and \
                    int(sz) != int(vinfo["npz_size"]):
                raise ValueError(
                    f"UnderPressure insole_size mismatch for {subj}:{seq}: "
                    f"index/meta={sz} vs processed npz={vinfo['npz_size']}")

        if not np.isfinite(w) or w <= 0:
            n_weight_missing += 1
            w = np.nan
        if sz is None or int(sz) < 0:
            n_size_missing += 1
        else:
            sizes[out_i] = int(sz)
        subjects[out_i] = subj
        infrastructures[out_i] = seq
        weights[out_i] = w

    if n_size_missing > 0:
        bad = [int(pos[i]) for i in np.flatnonzero(sizes < 0)[:10]]
        raise ValueError(
            f"UnderPressure: missing insole_size metadata for "
            f"{n_size_missing}/{N} selected samples (e.g. meta indices "
            f"{bad}); cannot assign per-sample cell area without fabricating "
            f"metadata.")

    size_arr = sizes.astype(np.int64)
    weight_arr = weights.astype(np.float32)
    ref_weight_N = np.where(np.isfinite(weights) & (weights > 0),
                            weights * g, np.nan).astype(np.float32)
    subject_arr = np.asarray(subjects.astype(str), dtype="<U16")
    sequence_arr = np.asarray(infrastructures.astype(str), dtype="<U48")
    subject_summary = {}
    for subj in sorted(set(subject_arr.tolist())):
        mask = subject_arr == subj
        szv = sorted(set(size_arr[mask].tolist()))
        wv = weight_arr[mask][np.isfinite(weight_arr[mask])]
        subject_summary[subj] = {
            "insole_size": int(szv[0]) if len(szv) == 1 else szv,
            "weight_kg": float(np.median(wv)) if len(wv) else None,
            "n_samples": int(mask.sum()),
        }
    return {
        "subject": subject_arr,
        "sequence": sequence_arr,
        "session_key": np.asarray([f"{s}:{q}" for s, q in
                                   zip(subject_arr.tolist(),
                                       sequence_arr.tolist())], dtype="<U64"),
        "weight_kg": weight_arr,
        "insole_size": size_arr,
        "reference_weight_N": ref_weight_N,
        "gravity_m_s2": g,
        "source_file": index_info["path"],
        "source": ("data/underpressure/processed_v1/index.csv joined by "
                   "subject:sequence or subject/domain, with processed "
                   "sequence npz verification/fallback"),
        "subject_insole_sizes": layout_sizes,
        "by_subject": subject_summary,
        "n_samples": int(N),
        "source_n_samples": int(n_total),
        "sample_indices_applied": bool(indices is not None),
        "selected_indices": (
            None if indices is None else [int(x) for x in pos.tolist()]),
        "missing_weight_samples": int(n_weight_missing),
        "missing_insole_size_samples": int(n_size_missing),
        "session_matches": int(n_session_match),
        "subject_fallback_matches": int(n_subject_match),
        "npz_verification": {
            "unique_sequences_checked": len(verify_cache),
            "status_counts": npz_stat,
            "cell_areas_checked_against_layout_table": True,
        },
        "conversion": {
            "reference_weight": "w_N = weight_kg * gravity_m_s2",
            "gravity_m_s2": g,
            "unit": "N",
            "note": "recorded body mass (subject-constant), not measured "
                    "ground reaction force; usable when load_unit=N",
        },
        "layout_json_file": _resolve_project_path(
            project_root, layout.get("layout_json_file",
                                     "config/underpressure/layout.json")),
    }


def _resolve_selected_metadata_array(metadata, key, sample_indices, name):
    """Return a per-sample metadata array aligned to ``sample_indices``.

    Metadata produced by :func:`load_underpressure_metadata` records whether a
    selection has already been applied via ``sample_indices_applied`` and
    ``selected_indices``.  We never infer slicing state from array lengths:
    an already-selected array is kept as-is (and checked against the requested
    indices), while a full/unsliced array is always indexed by
    ``sample_indices`` (supporting reordering, repetition and subsets).
    """
    if metadata is None or metadata.get(key) is None:
        return None
    arr = np.asarray(metadata[key])
    si = None if sample_indices is None else np.asarray(
        sample_indices, dtype=np.int64)
    if si is not None:
        if si.ndim != 1:
            raise ValueError(f"{name}: sample_indices must be 1-D")
    already = bool(metadata.get("sample_indices_applied", False))
    stored = metadata.get("selected_indices")
    stored = None if stored is None else np.asarray(stored, dtype=np.int64)
    if already:
        if si is not None and stored is not None and \
                not np.array_equal(si, stored):
            raise ValueError(
                f"{name}: sample_metadata was already selected with different "
                f"sample_indices (metadata={stored.tolist()[:8]}..., "
                f"requested={si.tolist()[:8]}...)")
        return arr
    if si is None:
        return arr
    if arr.ndim < 1:
        raise ValueError(f"{name}: per-sample metadata must have ndim >= 1")
    if si.size > 0 and (int(si.min()) < 0 or int(si.max()) >= int(arr.shape[0])):
        raise ValueError(
            f"{name}: sample_indices out of range for metadata length "
            f"{arr.shape[0]}: [{int(si.min())}, {int(si.max())}]")
    return arr[si]


def _metadata_selection_flags(metadata, sample_indices):
    """Describe whether per-sample arrays returned to the caller are sliced."""
    if metadata is None:
        return False, None
    already = bool(metadata.get("sample_indices_applied", False))
    if sample_indices is not None:
        si = np.asarray(sample_indices, dtype=np.int64)
        if already:
            stored = metadata.get("selected_indices")
            if stored is not None and not np.array_equal(
                    si, np.asarray(stored, dtype=np.int64)):
                raise ValueError(
                    "sample_metadata was already selected with different "
                    "sample_indices")
        return True, [int(x) for x in si.tolist()]
    if already:
        stored = metadata.get("selected_indices")
        return True, (None if stored is None else
                      [int(x) for x in np.asarray(stored).tolist()])
    return False, None


def get_sensor_meta(dataset, config=None, project_root=None,
                    sample_meta=None, sample_indices=None,
                    sample_metadata=None):
    """Resolve sensor layout metadata for one tactile dataset.

    The active cell mask is either an explicit config array
    (``sensor_layout.active_mask``) or the full grid (``all_cells``); data
    caches are never scanned to derive an active mask.

    ``sample_meta`` / ``sample_indices`` (or precomputed ``sample_metadata``)
    supply per-sample information for datasets with per-sample cell areas or
    reference weights (UnderPressure insole size / weight_kg).  The returned
    per-sample arrays (``cell_area``, ``reference_weight_by_sample`` etc.) are
    aligned to ``sample_indices`` order.  Whether a selection was applied is
    recorded explicitly via ``per_sample_metadata_selection_applied`` and
    ``per_sample_metadata_selected_indices`` instead of inferring it from
    array lengths.
    """
    config = config if config is not None else load_component_config()
    project_root = project_root or DEFAULT_PROJECT_ROOT
    dskey = _dataset_key(dataset)
    ds_cfg = config["datasets"][dskey]
    layout = dict(ds_cfg["sensor_layout"])
    H, W = [int(x) for x in layout["grid_shape"]]

    up_arrays = None
    up_meta = None
    if dskey == "TactileUnderPressureAction":
        up_arrays, _ = _load_underpressure_layout_arrays(layout, project_root)
        up_meta = _load_underpressure_layout_meta(layout, project_root)

    # coordinates (AP, ML) per foot: [2, H, W, 2]
    coords = layout.get("coords")
    if coords is not None:
        coords = np.asarray(coords, dtype=np.float64)
    elif dskey == "TactileSelfAction":
        coords = _self_collected_coords(project_root)
    elif dskey == "TactileUnderPressureAction":
        if "coords" not in up_arrays:
            raise KeyError("UnderPressure layout_arrays.npz missing 'coords'")
        coords = np.asarray(up_arrays["coords"], dtype=np.float64)
    elif dskey == "TactileMovePortAction":
        coords = _moveport_coords(H, W)
    else:
        raise ValueError(f"No coordinate source for {dataset}")
    if coords.shape != (2, H, W, 2):
        raise ValueError(f"{dataset}: coords shape {coords.shape} != "
                         f"(2,{H},{W},2)")

    # regions
    region_names, region_masks = _build_region_masks(
        layout.get("regions"), H, W)
    region_id = None
    if up_arrays is not None and "region_id" in up_arrays:
        rid = np.asarray(up_arrays["region_id"], dtype=np.int64).reshape(-1)
        if rid.size == H * W:
            region_id = rid
            cfg_regions = layout.get("regions") or {}
            if cfg_regions.get("cells") is not None:
                cfg_ids = np.full(H * W, -1, dtype=np.int64)
                for r, cells in enumerate(cfg_regions["cells"]):
                    cfg_ids[np.asarray(cells, dtype=np.int64)] = r
                if not np.array_equal(cfg_ids, rid):
                    raise ValueError(
                        "UnderPressure config region cells disagree with "
                        "config/underpressure/layout_arrays.npz region_id")

    # adjacency (optional metadata; not used by existing operators)
    adjacency = None
    if up_arrays is not None and "adjacency" in up_arrays:
        adjacency = np.asarray(up_arrays["adjacency"], dtype=bool)
        if adjacency.shape != (H * W, H * W):
            raise ValueError(
                f"UnderPressure adjacency shape {adjacency.shape} != "
                f"({H*W},{H*W})")

    # ---- cell area ------------------------------------------------------
    # Supported modes:
    #   static scalar/dict with value -> [2,H,W]
    #   None -> uniform proxy 1.0 (never claimed physical area)
    #   dict mode=per_sample_insole_size -> per-sample [N,2,H,W] selected by
    #        each sample's insole_size table; no global scalar fabrication.
    # Explicit per-sample metadata selection state (never inferred from length)
    _sel_applied, _sel_indices = _metadata_selection_flags(
        sample_metadata, sample_indices)
    area_cfg = layout.get("cell_area")
    area_explicit = False
    area_source = layout.get("cell_area_source", "")
    cell_area_by_size = None
    cell_area_sizes = None
    cell_area_requires_sample = False
    area_unit = layout.get("cell_area_unit", "cell_area_proxy")

    if isinstance(area_cfg, dict) and \
            area_cfg.get("mode") == "per_sample_insole_size":
        area_explicit = True
        area_unit = str(area_cfg.get("unit", "cm^2"))
        area_source = area_cfg.get("source", area_source)
        arrays = up_arrays
        if arrays is None:
            rel = area_cfg.get("arrays_file") or layout.get(
                "layout_arrays_file")
            path = _resolve_project_path(project_root, rel)
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: np.asarray(z[k]) for k in z.files}
        by_size_cfg = area_cfg.get("by_size") or {}
        if not by_size_cfg:
            for key in arrays:
                if key.startswith("cell_area_cm2_size"):
                    by_size_cfg[key.rsplit("size", 1)[-1]] = key
        if not by_size_cfg:
            raise ValueError(f"{dataset}: per-sample cell_area config has no "
                             f"by_size tables")
        cell_area_by_size = {}
        for size_str, key in by_size_cfg.items():
            arr = np.asarray(arrays[key], dtype=np.float64)
            if arr.shape != (2, H, W):
                if arr.size == H * W:
                    arr = np.broadcast_to(arr.reshape(H, W), (2, H, W))
                elif arr.shape == (2, 1, H * W):
                    arr = arr.reshape(2, H, W)
                else:
                    raise ValueError(
                        f"{dataset}: cell area table {key} shape {arr.shape} "
                        f"cannot be mapped to (2,{H},{W})")
            cell_area_by_size[int(size_str)] = arr.astype(np.float32).copy()

        if sample_metadata is None and sample_meta is not None:
            sample_metadata = load_underpressure_metadata(
                project_root, meta=sample_meta, indices=sample_indices,
                config=config, verify_npz=True)
        if sample_metadata is not None and \
                sample_metadata.get("insole_size") is not None:
            sizes = np.asarray(_resolve_selected_metadata_array(
                sample_metadata, "insole_size", sample_indices,
                "UnderPressure insole_size"), dtype=np.int64)
            _sel_applied, _sel_indices = _metadata_selection_flags(
                sample_metadata, sample_indices)
            unknown = sorted(set(sizes.tolist()) - set(cell_area_by_size))
            if len(unknown) > 0 or (sizes < 0).any():
                raise ValueError(
                    f"{dataset}: unknown/missing insole_size values "
                    f"{unknown} or negative sizes; available size tables "
                    f"{sorted(cell_area_by_size)}. Cannot fabricate area.")
            cell_area = np.stack(
                [cell_area_by_size[int(s)] for s in sizes], axis=0)
            cell_area_sizes = sizes
            cell_area_mode = "per_sample_insole_size"
        else:
            # No sample metadata: do not fabricate one size for all samples.
            cell_area = np.full((2, H, W), np.nan, dtype=np.float32)
            cell_area_requires_sample = True
            cell_area_mode = "per_sample_insole_size_requires_sample_metadata"
            area_source = (str(area_source) +
                           " [no sample metadata supplied; cell_area is NaN "
                           "placeholder and operators will refuse to use it]")
    else:
        if area_cfg is not None:
            area_explicit = True
            if isinstance(area_cfg, dict):
                val = area_cfg.get("value")
                if val is None:
                    raise ValueError(f"{dataset}: cell_area dict missing value")
                area_val = float(val)
                area_unit = area_cfg.get("unit", "cell_area")
            else:
                area_val = float(area_cfg)
                area_unit = layout.get("cell_area_unit", "cell_area")
            cell_area_mode = "explicit_static"
        else:
            area_val = float(layout.get("cell_area_proxy", 1.0))
            area_unit = layout.get("cell_area_unit", "cell_area_proxy")
            cell_area_mode = "uniform_proxy"
        cell_area = np.full((2, H, W), area_val, dtype=np.float32)

    # ---- units ----------------------------------------------------------
    raw_unit = ds_cfg.get("unit", "unit")
    calibrated = bool(ds_cfg.get("unit_is_calibrated", False))
    if raw_unit == "ADC_amplitude":
        load_unit = "ADC_amplitude"
    elif area_explicit and calibrated:
        au = str(area_unit).replace(" ", "")
        if raw_unit == "N/cm^2" and ("cm^2" in au or au == "cm2"):
            load_unit = "N"
        elif raw_unit == "psi":
            load_unit = f"psi*{area_unit}"
        else:
            load_unit = f"{raw_unit}*{area_unit}"
    else:
        load_unit = ds_cfg.get("load_unit")
        if load_unit is None:
            if raw_unit == "N/cm^2":
                load_unit = "N/cm^2_cell_proxy"
            elif raw_unit == "psi":
                load_unit = "psi_cell_proxy"
            else:
                load_unit = f"{raw_unit}_cell_proxy"

    # active mask
    active_cfg = layout.get("active_mask")
    eff_source = layout.get("active_mask_source", "all_cells")
    if active_cfg is not None:
        active_mask = np.asarray(active_cfg, dtype=bool)
        eff_source = "explicit_config"
    elif eff_source in ("all_cells", None):
        active_mask = np.ones((2, H, W), dtype=bool)
        eff_source = "all_cells"
    else:
        raise ValueError(
            f"{dataset}: unsupported active_mask_source={eff_source!r}; "
            f"only an explicit config active_mask array or full-grid "
            f"all_cells is supported (no cache-derived active mask)")
    if active_mask.shape != (2, H, W):
        raise ValueError(f"{dataset}: active_mask shape {active_mask.shape} "
                         f"!= (2,{H},{W})")

    theta = layout.get("theta")
    theta = None if theta is None else float(theta)
    theta_mode = layout.get("theta_mode", "fixed" if theta is not None
                            else "relative_cell_p95")
    theta_unit = layout.get("theta_unit", raw_unit)
    theta_frac = layout.get("theta_frac")
    if theta_mode == "relative_cell_p95" and theta_frac is None:
        theta_frac = 0.20
    if theta is None and theta_mode == "fixed":
        raise ValueError(f"{dataset}: theta_mode=fixed requires theta")
    theta_source = layout.get("theta_source", "not specified")

    coord_scale = layout.get("coord_scale") or {}
    origin = np.asarray(coord_scale.get("origin", [0.0, 0.0]),
                        dtype=np.float64)
    scale = np.asarray(coord_scale.get("scale", [1.0, 1.0]),
                       dtype=np.float64)

    # ---- reference weight -------------------------------------------------
    ref_weight = layout.get("reference_weight")
    weight_norm = None
    weight_reason = None
    weight_missing_note = None
    weight_by_sample = None
    if isinstance(ref_weight, dict) and \
            ref_weight.get("mode") == "per_sample_weight_kg":
        w_unit = str(ref_weight.get("unit", "N"))
        if sample_metadata is None and sample_meta is not None:
            sample_metadata = load_underpressure_metadata(
                project_root, meta=sample_meta, indices=sample_indices,
                config=config, verify_npz=True)
        if sample_metadata is not None and \
                sample_metadata.get("weight_kg") is not None:
            kg = np.asarray(_resolve_selected_metadata_array(
                sample_metadata, "weight_kg", sample_indices,
                "UnderPressure weight_kg"), dtype=np.float64)
            _sel_applied, _sel_indices = _metadata_selection_flags(
                sample_metadata, sample_indices)
            g = float(ref_weight.get(
                "gravity_m_s2",
                sample_metadata.get("gravity_m_s2", 9.80665)))
            w_N = np.where(np.isfinite(kg) & (kg > 0),
                           kg * g, np.nan).astype(np.float32)
            weight_by_sample = w_N
            n_valid = int(np.isfinite(w_N).sum())
            n_missing = int(w_N.size - n_valid)
            if not calibrated or w_unit != load_unit:
                weight_reason = (
                    f"reference_weight unit {w_unit} does not match "
                    f"calibrated load unit {load_unit}"
                    if calibrated else
                    "dataset unit is uncalibrated; physical weight "
                    "normalization not claimed")
            elif n_valid == 0:
                weight_reason = ("no valid positive weight_kg samples for "
                                 "per-sample reference weight")
            else:
                weight_norm = {
                    "mode": "per_sample",
                    "per_sample": True,
                    "value": None,
                    "unit": w_unit,
                    "source": ref_weight.get("source", ""),
                    "conversion": ref_weight.get(
                        "conversion", f"w_N = weight_kg * {g}"),
                    "gravity_m_s2": g,
                    "applicability": ref_weight.get("applicability", ""),
                    "n_valid_samples": n_valid,
                    "n_missing_samples": n_missing,
                }
                if n_missing > 0:
                    weight_missing_note = (
                        f"{n_missing}/{w_N.size} selected samples have "
                        f"missing/invalid weight_kg; their norm.weight V_k=0")
        else:
            weight_reason = ("per-sample reference weight requires sample "
                             "metadata (subject/weight_kg from index.csv or "
                             "provided arrays); none supplied")
    elif isinstance(ref_weight, dict) and ref_weight.get("value") is not None:
        w_unit = str(ref_weight.get("unit", ""))
        if w_unit == load_unit and calibrated:
            try:
                w_val = float(ref_weight["value"])
                if w_val > 0:
                    weight_norm = {
                        "value": w_val,
                        "unit": w_unit,
                        "source": ref_weight.get("source", "config"),
                        "per_sample": False,
                    }
            except (TypeError, ValueError):
                weight_norm = None
        if weight_norm is None:
            weight_reason = (
                f"reference_weight unit {w_unit} does not match calibrated "
                f"load unit {load_unit}" if calibrated else
                "dataset unit is uncalibrated; physical weight normalization "
                "not claimed")
    if weight_norm is None and weight_reason is None:
        if ref_weight is None:
            weight_reason = "no reference_weight configured"
        elif isinstance(ref_weight, dict):
            weight_reason = "invalid reference_weight config"
        else:
            weight_reason = "invalid reference_weight config"

    # ---- layout provenance / approximations ------------------------------
    layout_sources = {}
    layout_approximations = {}
    layout_status = None
    layout_validation = None
    subject_insole_sizes = None
    if up_meta is not None:
        layout_sources = dict(up_meta.get("sources", {}))
        layout_sources["layout_arrays_file"] = layout.get(
            "layout_arrays_file")
        layout_status = up_meta.get("status")
        layout_validation = up_meta.get("validation")
        subject_insole_sizes = up_meta.get("subject_insole_sizes")
        layout_approximations = {
            "coordinates_size_template": (
                up_meta.get("coordinates", {}) or {}).get("size_assumption"),
            "regions": (layout.get("regions", {}) or {}).get(
                "approximation") or (up_meta.get("regions", {}) or {}).get(
                    "note"),
            "adjacency": (up_meta.get("adjacency", {}) or {}).get(
                "status"),
            "adjacency_method": (up_meta.get("adjacency", {}) or {}).get(
                "method"),
            "adjacency_max_gap_fraction_of_length": (up_meta.get(
                "adjacency", {}) or {}).get("max_gap_fraction_of_length"),
            "missing": up_meta.get("missing"),
        }

    return {
        "dataset": dataset,
        "config_key": dskey,
        "H": H,
        "W": W,
        "unit": raw_unit,
        "unit_is_calibrated": calibrated,
        "load_unit": load_unit,
        "physical_note": ds_cfg.get("physical_note", ""),
        "load_conversion_note": layout.get(
            "load_conversion_note", ds_cfg.get("load_conversion_note", "")),
        "coords": coords.astype(np.float32),          # [2,H,W,2] AP,ML
        "coords_order": layout.get("coords_order", ["AP", "ML"]),
        "coords_unit": layout.get("coords_unit", "normalized_0_1"),
        "coords_source": layout.get("coords_source", ""),
        "coords_note": layout.get("coords_note", ""),
        "coords_shape": list(coords.shape),
        "cell_area": cell_area.astype(np.float32),    # [2,H,W] or [N,2,H,W]
        "cell_area_explicit": bool(area_explicit),
        "cell_area_unit": area_unit,
        "cell_area_note": layout.get("cell_area_note", ""),
        "cell_area_source": area_source,
        "cell_area_mode": cell_area_mode,
        "cell_area_requires_sample": bool(cell_area_requires_sample),
        "cell_area_by_size": cell_area_by_size,
        "cell_area_sizes": cell_area_sizes,
        "cell_area_rule": (
            (area_cfg or {}).get("rule") if isinstance(area_cfg, dict)
            else None),
        "active_mask": active_mask.astype(bool),      # [2,H,W]
        "active_mask_source": eff_source,
        "active_mask_note": layout.get("active_mask_note", ""),
        "theta": theta,
        "theta_mode": theta_mode,
        "theta_frac": None if theta_frac is None else float(theta_frac),
        "theta_unit": theta_unit,
        "theta_source": theta_source,
        "region_names": region_names,
        "region_masks": region_masks.astype(bool),    # [R,H,W]
        "region_id": region_id,
        "region_definition": layout.get("regions", {}),
        "adjacency": adjacency,
        "adjacency_status": (layout.get("adjacency") or {}).get("status"),
        "adjacency_note": (layout.get("adjacency") or {}).get("note"),
        "layout_sources": layout_sources,
        "layout_approximations": layout_approximations,
        "layout_status": layout_status,
        "layout_validation": layout_validation,
        "subject_insole_sizes": subject_insole_sizes,
        "coord_origin": origin.astype(np.float32),
        "coord_scale_value": scale.astype(np.float32),
        "reference_weight": weight_norm,
        "reference_weight_by_sample": weight_by_sample,
        "per_sample_metadata_selection_applied": bool(_sel_applied),
        "per_sample_metadata_selected_indices": _sel_indices,
        "weight_norm_unavailable_reason": weight_reason,
        "weight_norm_missing_note": weight_missing_note,
        "raw_config": ds_cfg,
    }


def save_sensor_meta_npz(path, sensor):
    arrays = {
        "coords": sensor["coords"],
        "cell_area": sensor["cell_area"],
        "active_mask": sensor["active_mask"],
        "region_masks": sensor["region_masks"],
        "region_names": np.asarray(sensor["region_names"]),
        "coord_origin": sensor["coord_origin"],
        "coord_scale_value": sensor["coord_scale_value"],
    }
    if sensor.get("cell_area_by_size"):
        for size, arr in sensor["cell_area_by_size"].items():
            arrays[f"cell_area_by_size_{int(size)}"] = np.asarray(arr)
    if sensor.get("cell_area_sizes") is not None:
        arrays["cell_area_sizes"] = np.asarray(
            sensor["cell_area_sizes"], dtype=np.int64)
    if sensor.get("adjacency") is not None:
        arrays["adjacency"] = np.asarray(sensor["adjacency"], dtype=bool)
    if sensor.get("region_id") is not None:
        arrays["region_id"] = np.asarray(sensor["region_id"], dtype=np.int64)
    if sensor.get("reference_weight_by_sample") is not None:
        arrays["reference_weight_by_sample"] = np.asarray(
            sensor["reference_weight_by_sample"], dtype=np.float32)
    np.savez(path, **arrays)


def sensor_manifest_entry(sensor):
    """JSON-serializable sensor metadata (arrays saved separately)."""
    keys = ("dataset", "config_key", "H", "W", "unit", "unit_is_calibrated",
            "load_unit", "physical_note", "load_conversion_note",
            "coords_order", "coords_unit", "coords_source", "coords_note",
            "coords_shape", "cell_area_explicit", "cell_area_unit",
            "cell_area_note", "cell_area_source", "cell_area_mode",
            "cell_area_requires_sample", "cell_area_rule",
            "active_mask_source", "active_mask_note", "theta", "theta_mode",
            "theta_frac", "theta_unit", "theta_source", "region_names",
            "region_definition", "adjacency_status", "adjacency_note",
            "layout_sources", "layout_approximations", "layout_status",
            "layout_validation", "subject_insole_sizes", "reference_weight",
            "reference_weight_by_sample",
            "per_sample_metadata_selection_applied",
            "per_sample_metadata_selected_indices",
            "weight_norm_unavailable_reason", "weight_norm_missing_note")
    out = {k: sensor.get(k) for k in keys}
    out["coord_origin"] = sensor["coord_origin"].tolist()
    out["coord_scale"] = sensor["coord_scale_value"].tolist()
    out["cell_area_shape"] = list(np.asarray(sensor["cell_area"]).shape)
    out["cell_area_sizes_available"] = (
        sorted(int(x) for x in sensor["cell_area_by_size"].keys())
        if sensor.get("cell_area_by_size") else None)
    if sensor.get("cell_area_sizes") is not None:
        sz = np.asarray(sensor["cell_area_sizes"])
        out["cell_area_sizes_unique"] = sorted(set(int(x) for x in sz.tolist()))
        out["n_samples_with_cell_area_size"] = int(sz.size)
    if sensor.get("reference_weight_by_sample") is not None:
        w = np.asarray(sensor["reference_weight_by_sample"], dtype=np.float64)
        good = np.isfinite(w) & (w > 0)
        summary = {
            "shape": list(w.shape),
            "n_valid": int(good.sum()),
            "n_missing": int((~good).sum()),
            "valid_min_N": float(w[good].min()) if good.any() else None,
            "valid_max_N": float(w[good].max()) if good.any() else None,
            "arrays_file": "sensor.npz",
            "array_key": "reference_weight_by_sample",
        }
        out["reference_weight_by_sample"] = summary
        out["reference_weight_by_sample_summary"] = {
            "shape": list(w.shape),
            "n_valid": int(good.sum()),
            "n_missing": int((~good).sum()),
            "valid_min_N": float(w[good].min()) if good.any() else None,
            "valid_max_N": float(w[good].max()) if good.any() else None,
            "arrays_file": "sensor.npz",
            "array_key": "reference_weight_by_sample",
        }
    else:
        out["reference_weight_by_sample"] = None
    if sensor.get("adjacency") is not None:
        adj = np.asarray(sensor["adjacency"], dtype=int)
        out["adjacency"] = adj.tolist()
        out["adjacency_edges"] = int(adj.sum() // 2)
        out["adjacency_arrays_file"] = "sensor.npz"
    else:
        out["adjacency"] = None
    if sensor.get("region_id") is not None:
        out["region_id"] = np.asarray(sensor["region_id"]).astype(int).tolist()
    else:
        out["region_id"] = None
    out["arrays_file"] = "sensor.npz"
    return out


def load_sensor_meta_npz(path, manifest_entry=None):
    """Reload sensor arrays + manifest metadata (for component cache)."""
    z = np.load(path, allow_pickle=True)
    sensor = dict(manifest_entry or {})
    sensor["coords"] = z["coords"].astype(np.float32)
    sensor["cell_area"] = z["cell_area"].astype(np.float32)
    sensor["active_mask"] = z["active_mask"].astype(bool)
    sensor["region_masks"] = z["region_masks"].astype(bool)
    sensor["region_names"] = [str(x) for x in z["region_names"].tolist()]
    sensor["coord_origin"] = z["coord_origin"].astype(np.float32)
    sensor["coord_scale_value"] = z["coord_scale_value"].astype(np.float32)
    by_size = {}
    for key in z.files:
        if key.startswith("cell_area_by_size_"):
            size = int(key.rsplit("_", 1)[-1])
            by_size[size] = z[key].astype(np.float32)
    sensor["cell_area_by_size"] = by_size or None
    sensor["cell_area_sizes"] = (
        z["cell_area_sizes"].astype(np.int64)
        if "cell_area_sizes" in z.files else None)
    sensor["adjacency"] = (
        z["adjacency"].astype(bool) if "adjacency" in z.files else None)
    sensor["region_id"] = (
        z["region_id"].astype(np.int64) if "region_id" in z.files else None)
    sensor["reference_weight_by_sample"] = (
        z["reference_weight_by_sample"].astype(np.float32)
        if "reference_weight_by_sample" in z.files else None)
    return sensor


# ---------------------------------------------------------------------------
# Component context: shared intermediate computations
# ---------------------------------------------------------------------------
def _count_contiguous_runs(mask, axis=1):
    """Count contiguous True runs along ``axis`` (bool array)."""
    m = np.moveaxis(np.asarray(mask, dtype=bool), axis, -1)
    if m.shape[-1] == 0:
        return np.zeros(m.shape[:-1], dtype=np.int32)
    prev = np.concatenate(
        [np.zeros_like(m[..., :1]), m[..., :-1]], axis=-1)
    starts = m & ~prev
    return starts.sum(axis=-1).astype(np.int32)


class ComponentContext:
    """Lazy intermediate quantities over a batch of cached windows."""

    def __init__(self, X, sensor, comp_cfg=None, sample_indices=None):
        self.X_raw = np.asarray(X, dtype=np.float32)
        if self.X_raw.ndim != 5 or self.X_raw.shape[2] != 2:
            raise ValueError(f"Expected X[N,T,2,H,W], got {self.X_raw.shape}")
        self.sensor = sensor
        self.comp_cfg = comp_cfg or {}
        N, T, C, H, W = self.X_raw.shape
        if (H, W) != (sensor["H"], sensor["W"]):
            raise ValueError(f"X grid {(H, W)} != sensor "
                             f"{(sensor['H'], sensor['W'])}")
        self.N, self.T, self.C, self.H, self.W = N, T, C, H, W
        hz = self.comp_cfg.get("hz", sensor.get("hz", 1.0))
        self.hz = float(hz if hz is not None else 1.0)
        if self.hz <= 0:
            raise ValueError(f"hz must be positive, got {self.hz}")
        self.dt = 1.0 / self.hz
        self.cell_valid = sensor["active_mask"].astype(bool)  # [2,H,W]

        # ---- per-sample metadata selection semantics -------------------
        # ``sample_indices`` selects/reorders/repeats rows of FULL per-sample
        # metadata arrays as supplied in ``sensor``.  If the sensor already
        # carries metadata sliced by an explicit prior selection, it must say
        # so via ``per_sample_metadata_selection_applied`` (plus
        # ``per_sample_metadata_selected_indices``); otherwise we always index
        # by sample_indices and never infer slicing from equal lengths.
        metadata_applied = bool(
            sensor.get("per_sample_metadata_selection_applied", False))
        metadata_selected = sensor.get(
            "per_sample_metadata_selected_indices")
        if sample_indices is not None:
            si = np.asarray(sample_indices, dtype=np.int64)
            if si.ndim != 1:
                raise ValueError("sample_indices must be 1-D")
            if metadata_applied:
                if metadata_selected is not None and not np.array_equal(
                        si, np.asarray(metadata_selected, dtype=np.int64)):
                    raise ValueError(
                        "sample_indices mismatch: sensor per-sample metadata "
                        "was already selected by different indices")
                selection = None  # arrays already aligned; keep order
            else:
                selection = si
        else:
            selection = None

        def _select_per_sample(arr, name):
            if arr.ndim < 1:
                raise ValueError(
                    f"{name}: per-sample metadata must have ndim >= 1")
            if selection is not None:
                if selection.size > 0 and (
                        int(selection.min()) < 0 or
                        int(selection.max()) >= int(arr.shape[0])):
                    raise ValueError(
                        f"sample_indices out of range for per-sample {name} "
                        f"of length {arr.shape[0]}: "
                        f"[{int(selection.min())}, {int(selection.max())}]")
                arr = arr[selection]
            if arr.shape[0] != N:
                raise ValueError(
                    f"per-sample {name} has {arr.shape[0]} samples but X has "
                    f"{N}; pass sample_indices or matching metadata (or mark "
                    f"per_sample_metadata_selection_applied when pre-sliced)")
            return arr

        # ---- cell area: static [2,H,W] or per-sample [N,2,H,W] ----------
        ca = np.asarray(sensor["cell_area"], dtype=np.float32)
        if ca.ndim == 3:
            if ca.shape != (2, H, W):
                raise ValueError(
                    f"sensor cell_area shape {ca.shape} != (2,{H},{W})")
        elif ca.ndim == 4:
            if ca.shape[1:] != (2, H, W):
                raise ValueError(
                    f"per-sample cell_area shape {ca.shape} != "
                    f"(N,2,{H},{W})")
            ca = _select_per_sample(ca, "cell_area")
        else:
            raise ValueError(
                f"sensor cell_area must be [2,H,W] or [N,2,H,W], got "
                f"{ca.shape}")
        if not np.isfinite(ca).all():
            raise ValueError(
                "sensor cell_area contains non-finite values (missing "
                "per-sample area metadata cannot be fabricated); supply "
                "sample metadata / insole_size or explicit cell areas")
        if np.any(ca <= 0):
            raise ValueError("sensor cell_area must be positive")
        self.cell_area = ca  # resolved: [2,H,W] static or [N,2,H,W]
        if ca.ndim == 3:
            self.area_for_field = ca[None, None, :, :, :]   # 1,1,2,H,W
            self.area_per_batch = ca[None, :, :, :]         # 1,2,H,W
        else:
            self.area_for_field = ca[:, None, :, :, :]      # N,1,2,H,W
            self.area_per_batch = ca                        # N,2,H,W

        # per-sample reference weights (if configured and available)
        self.weight_by_sample = None
        wb = sensor.get("reference_weight_by_sample")
        if wb is not None:
            wb = np.asarray(wb, dtype=np.float32)
            if wb.ndim != 1:
                raise ValueError(
                    f"reference_weight_by_sample must be 1-D, got {wb.shape}")
            wb = _select_per_sample(wb, "reference_weight_by_sample")
            self.weight_by_sample = wb

        # validity of the raw field: finite + active cell
        finite = np.isfinite(self.X_raw)
        self.V_field = finite & self.cell_valid[None, None, :, :, :]  # N,T,2,H,W
        raw = np.where(self.V_field, self.X_raw, 0.0).astype(np.float32)
        self.F = (raw * self.area_for_field).astype(np.float32)
        self.frame_valid = np.any(self.V_field, axis=(3, 4))  # N,T,2
        self._cache = {}

    # -- helpers ---------------------------------------------------------
    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def theta_threshold(self):
        """Return raw-input contact threshold, scalar or [N,2,H,W]."""
        sensor = self.sensor
        if sensor["theta_mode"] == "fixed":
            return float(sensor["theta"])
        frac = float(sensor["theta_frac"])
        x = np.where(self.V_field, self.X_raw, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                p95 = np.nanpercentile(x, 95, axis=1)  # N,2,H,W
        p95 = np.where(np.isfinite(p95) & (p95 > 0), p95, np.inf)
        thr = frac * p95
        # collapse to scalar/inf when all cells share the same rule and values
        return thr.astype(np.float32)

    def contact_mask(self):
        def _fn():
            thr = self.theta_threshold()
            if np.ndim(thr) == 0:
                m = self.X_raw > thr
            else:
                m = self.X_raw > thr[:, None, :, :, :]
            m = m & self.V_field
            return m.astype(bool)
        return self._get("M", _fn)

    def load_total(self):
        """L(t) = sum_i F_i, shape (N,T,2)."""
        def _fn():
            L = self.F.sum(axis=(3, 4), dtype=np.float64).astype(np.float32)
            V = self.frame_valid.copy()
            return L, V
        return self._get("L", _fn)

    def region_load(self):
        """L_r(t) = sum_{i in r} F_i, shape (N,T,2,R)."""
        def _fn():
            masks = self.sensor["region_masks"].astype(np.float32)  # R,H,W
            R = masks.shape[0]
            Ff = self.F.reshape(self.N, self.T, 2, self.H * self.W)
            Lr = np.einsum("ntcf,rf->ntcr", Ff, masks.reshape(R, -1),
                           optimize=True).astype(np.float32)
            # region validity: region contains at least one active cell
            reg_active = np.zeros((2, R), dtype=bool)
            for f in range(2):
                for r in range(R):
                    reg_active[f, r] = bool(np.any(
                        self.cell_valid[f] & self.sensor["region_masks"][r]))
            V = self.frame_valid[:, :, :, None] & \
                reg_active[None, None, :, :]  # N,T,2,R
            return Lr, V
        return self._get("Lr", _fn)

    def area_contact(self):
        def _fn():
            M = self.contact_mask().astype(np.float32)
            area = (M * self.area_for_field).sum(axis=(3, 4))
            area = area.astype(np.float32)
            V = self.frame_valid.copy()
            return area, V
        return self._get("Ac", _fn)

    def region_contact_stats(self):
        """Per-region contact runs along time: N,T,2,R -> stats over N,2,R."""
        def _fn():
            M = self.contact_mask()
            masks = self.sensor["region_masks"].astype(bool)  # R,H,W
            R = masks.shape[0]
            Mf = M.reshape(self.N, self.T, 2, self.H * self.W).astype(np.float32)
            Mr = (Mf @ masks.reshape(R, -1).T.astype(np.float32)) > 0
            has = Mr.any(axis=1)                       # N,2,R
            n_contacts = _count_contiguous_runs(Mr, axis=1)
            first_idx = np.argmax(Mr, axis=1).astype(np.int32)
            last_idx = (self.T - 1 - np.argmax(Mr[:, ::-1], axis=1)).astype(
                np.int32)
            single = (n_contacts == 1)
            first_time = np.where(
                has, first_idx.astype(np.float32) * self.dt, 0.0
            ).astype(np.float32)
            return {
                "M_region": Mr, "has": has, "n_contacts": n_contacts,
                "first_idx": first_idx, "last_idx": last_idx,
                "first_time": first_time,
                "single_event_valid": single,
            }
        return self._get("region_contact_stats", _fn)

    def cell_events(self):
        """Per-cell fixed-window contact statistics.

        Mainline window statistics (all contiguous contact frames are summed,
        multi-contact stays valid):
          * ``duration_map`` D_i = dt * sum_t M_i(t); no contact -> 0 valid.
          * ``t_on`` / ``t_off`` = first / last observed contact time in the
            fixed window (undefined when no contact); not true touchdown /
            landing times; their difference is a window span.
        Event-only metadata (``n_contacts``, ``single_event_valid``,
        ``invalid_reason_code``) is recorded alongside for separate
        single-contact-event analyses.
        """
        def _fn():
            M = self.contact_mask()
            F = np.where(self.V_field, self.F, -np.inf)
            has_contact = M.any(axis=1)               # N,2,H,W
            any_valid = self.V_field.any(axis=1)      # N,2,H,W
            n_contacts = _count_contiguous_runs(M, axis=1)  # N,2,H,W
            single_event = (n_contacts == 1)
            t_on_idx = np.argmax(M, axis=1).astype(np.float32)
            t_off_idx = (self.T - 1 - np.argmax(M[:, ::-1], axis=1)).astype(np.float32)
            peak_idx = np.argmax(F, axis=1).astype(np.float32)
            t_on = np.where(has_contact, t_on_idx * self.dt, 0.0).astype(np.float32)
            t_off = np.where(has_contact, t_off_idx * self.dt, 0.0).astype(np.float32)
            V_event = has_contact & self.cell_valid[None]
            V_peak = (any_valid & has_contact) & self.cell_valid[None]
            t_peak = np.where(V_peak, peak_idx * self.dt, 0.0).astype(np.float32)
            # Fixed-window total contact duration: sum ALL contact frames.
            # Multiple contact runs stay valid; no contact -> 0 valid.
            dur = (M.sum(axis=1).astype(np.float32) * self.dt)
            V_dur = any_valid & self.cell_valid[None]
            dur = np.where(V_dur, dur, 0.0).astype(np.float32)
            reason = np.zeros(n_contacts.shape, dtype=np.int8)
            reason[n_contacts == 0] = 1
            reason[n_contacts > 1] = 2
            return {
                "t_on": t_on, "t_off": t_off, "V_on": V_event,
                "V_off": V_event, "t_peak": t_peak, "V_peak": V_peak,
                "duration_map": dur, "V_duration_map": V_dur,
                "n_contacts": n_contacts,
                "single_event_valid": single_event,
                "invalid_reason_code": reason,
            }
        return self._get("cell_events", _fn)

    def foot_events(self):
        """Foot-level fixed-window contact statistics vs single-event fields.

        Contiguous contact runs are extracted from any-cell foot contact.
        Mainline fixed-window statistics:
          * ``total_contact_duration`` D_l = dt * sum_t 1[exists i M_li(t)=1]
            (all contact frames summed; multi-contact valid; no contact -> 0
            valid whenever any foot frame is valid).
          * ``window_first_contact_time`` / ``window_last_contact_time`` =
            first / last observed contact time in the window (undefined if no
            contact; not true touchdown/landing times).
          * ``window_contact_span`` = t_last - t_first (a span, not a single
            support duration).
        Single-contact-event fields (``single_event_*``) require exactly one
        contiguous run; multi-contact yields V=0 / 0 values and reason code 2
        (``multi_contact_span``), without changing the window statistics.
        Reason codes: 0 valid single event, 1 no contact, 2 multiple contacts.
        """
        def _fn():
            M = self.contact_mask()
            Mf = M.any(axis=(3, 4)) & self.frame_valid  # N,T,2
            has = Mf.any(axis=1)                        # N,2
            n_contacts = _count_contiguous_runs(Mf, axis=1)
            single = (n_contacts == 1)
            on_idx = np.argmax(Mf, axis=1)
            off_idx = self.T - 1 - np.argmax(Mf[:, ::-1], axis=1)
            t_on = np.where(has, on_idx * self.dt, 0.0).astype(np.float32)
            t_off = np.where(has, off_idx * self.dt, 0.0).astype(np.float32)
            span = np.where(has, t_off - t_on, 0.0).astype(np.float32)
            total_dur = (Mf.sum(axis=1).astype(np.float32) * self.dt)
            V_total_dur = self.frame_valid.any(axis=1)  # N,2
            total_dur = np.where(V_total_dur, total_dur, 0.0).astype(
                np.float32)
            single_on = np.where(single, on_idx * self.dt, 0.0).astype(np.float32)
            single_off = np.where(single, off_idx * self.dt, 0.0).astype(
                np.float32)
            single_dur = np.where(single, t_off - t_on, 0.0).astype(np.float32)
            reason = np.zeros(has.shape, dtype=np.int8)
            reason[~has] = 1
            reason[n_contacts > 1] = 2
            return {
                "M_foot": Mf,
                "has_contact": has,
                "n_contacts": n_contacts,
                "window_first_contact_time": t_on,
                "window_last_contact_time": t_off,
                "window_contact_span": span,
                "total_contact_duration": total_dur,
                "V_total_contact_duration": V_total_dur,
                "single_event_on_time": single_on,
                "single_event_off_time": single_off,
                "single_event_duration": single_dur,
                "single_event_valid": single,
                "invalid_reason_code": reason,
                "V_window_contact": has,
                "V_single_event": single,
            }
        return self._get("foot_events", _fn)

    def event_boundary_flags(self):
        """Contact existing on first/last window frame is potentially a
        truncation of an event that started before / continues after the
        fixed window.  Flags are saved for marking; they do not silently
        invalidate V_k by default."""
        def _fn():
            M = self.contact_mask()
            fe = self.foot_events()
            Mf = fe["M_foot"]
            cell_n = _count_contiguous_runs(M, axis=1)
            cell_at_start = M[:, 0] & self.cell_valid[None]
            cell_at_end = M[:, -1] & self.cell_valid[None]
            foot_at_start = Mf[:, 0] & fe["V_window_contact"]
            foot_at_end = Mf[:, -1] & fe["V_window_contact"]
            return {
                "cell_contact_at_window_start": cell_at_start.astype(bool),
                "cell_contact_at_window_end": cell_at_end.astype(bool),
                "foot_contact_at_window_start": foot_at_start.astype(bool),
                "foot_contact_at_window_end": foot_at_end.astype(bool),
                "cell_single_event_touches_window_boundary":
                    ((cell_n == 1) & (cell_at_start | cell_at_end)).astype(bool),
                "foot_single_event_touches_window_boundary":
                    (fe["V_single_event"] &
                     (Mf[:, 0] | Mf[:, -1])).astype(bool),
            }
        return self._get("event_boundary_flags", _fn)

    def contact_phase_intervals(self):
        """Single-contact-event first/last foot frame indices for phase
        resampling.  Multi-contact foot sequences are invalid (no spanning
        across off-contact gaps); reason codes: 0 valid, 1 no contact,
        2 multiple contacts, 3 single-frame/zero-duration contact."""
        def _fn():
            fe = self.foot_events()
            Mf = fe["M_foot"]  # N,T,2
            on_idx = np.argmax(Mf, axis=1)
            off_idx = self.T - 1 - np.argmax(Mf[:, ::-1], axis=1)
            single = fe["V_single_event"]
            valid = single & (off_idx > on_idx)
            i0 = np.where(valid, on_idx, 0).astype(np.int64)
            i1 = np.where(valid, off_idx, 0).astype(np.int64)
            durations = np.where(
                valid, (i1 - i0).astype(np.float32) * self.dt, 0.0
            ).astype(np.float32)
            reason = np.zeros(single.shape, dtype=np.int8)
            reason[~fe["has_contact"]] = 1
            reason[fe["n_contacts"] > 1] = 2
            reason[single & ~valid] = 3
            return {"i0": i0, "i1": i1, "valid": valid,
                    "durations": durations,
                    "n_contacts": fe["n_contacts"].copy(),
                    "invalid_reason_code": reason}
        return self._get("phase_intervals", _fn)

    def q_and_cop(self, use_scaled_coords=False):
        key = "q_cop_scaled" if use_scaled_coords else "q_cop"
        def _fn():
            q_eps = float(self.comp_cfg.get("q_eps", 1e-8))
            L, V_L = self.load_total()  # N,T,2
            good = (np.abs(L) > q_eps) & V_L
            denom = np.where(good, L, 1.0)
            q = self.F / denom[:, :, :, None, None]  # N,T,2,H,W
            q = np.where(good[:, :, :, None, None] & self.V_field,
                         q, 0.0).astype(np.float32)
            V_q = good[:, :, :, None, None] & self.V_field
            coords = self.sensor["coords"].astype(np.float32)  # 2,H,W,2
            if use_scaled_coords:
                origin = self.sensor["coord_origin"]
                scale = self.sensor["coord_scale_value"]
                if np.any(scale == 0):
                    raise ValueError(
                        f"coordinate scale must be nonzero, got {scale}")
                coords = ((coords - origin[None, None, None, :]) /
                          scale[None, None, None, :]).astype(np.float32)
            if not use_scaled_coords:
                # weighted coordinate sums
                c = np.einsum("ntfhw,fhwc->ntfc", q, coords,
                              optimize=True).astype(np.float32)  # N,T,2,2
                V_c = good[:, :, :, None] & np.ones_like(c, dtype=bool)
                # covariance
                diff = coords[None, None, :, :, :, :] - c[:, :, :, None, None, :]
                # diff: N,T,2,H,W,2
                K = np.einsum("ntfhw,ntfhwc,ntfhwd->ntfcd", q, diff, diff,
                              optimize=True).astype(np.float32)
                V_K = good[:, :, :, None, None] & np.ones_like(K, dtype=bool)
                return {"q": q, "V_q": V_q, "cop": c, "V_cop": V_c,
                        "K_q": K, "V_Kq": V_K}
            c = np.einsum("ntfhw,fhwc->ntfc", q, coords,
                          optimize=True).astype(np.float32)
            V_c = good[:, :, :, None] & np.ones_like(c, dtype=bool)
            return {"q": q, "V_q": V_q, "cop": c, "V_cop": V_c}
        return self._get(key, _fn)

    def contact_geometry(self):
        def _fn():
            M = self.contact_mask()
            coords = self.sensor["coords"].astype(np.float32)
            w = M.astype(np.float32) * self.area_for_field
            total = w.sum(axis=(3, 4), dtype=np.float64)  # N,T,2
            good = (total > 0) & self.frame_valid
            denom = np.where(good, total, 1.0)
            alpha = w / denom[:, :, :, None, None]
            mu = np.einsum("ntfhw,fhwc->ntfc", alpha, coords,
                           optimize=True).astype(np.float32)
            V_mu = good[:, :, :, None] & np.ones_like(mu, dtype=bool)
            diff = coords[None, None, :, :, :, :] - mu[:, :, :, None, None, :]
            K = np.einsum("ntfhw,ntfhwc,ntfhwd->ntfcd", alpha, diff, diff,
                          optimize=True).astype(np.float32)
            V_K = good[:, :, :, None, None] & np.ones_like(K, dtype=bool)
            return {"centroid": mu, "V_centroid": V_mu,
                    "K_M": K, "V_KM": V_K, "alpha": alpha}
        return self._get("contact_geom", _fn)

    def diff_field(self):
        def _fn():
            # forward adjacent difference over true sampling interval dt=1/hz
            d = np.diff(self.F, axis=1) * self.hz
            V = self.V_field[:, 1:] & self.V_field[:, :-1]
            return d.astype(np.float32), V
        return self._get("diff_field", _fn)

    @staticmethod
    def diff_curve(arr, V, hz, axis=1):
        d = np.diff(arr, axis=axis) * hz
        # generic adjacent validity
        sl0 = [slice(None)] * arr.ndim
        sl1 = [slice(None)] * arr.ndim
        sl0[axis] = slice(1, None)
        sl1[axis] = slice(0, -1)
        Vd = V[tuple(sl0)] & V[tuple(sl1)]
        return d.astype(np.float32), Vd.astype(bool)


# ---------------------------------------------------------------------------
# Component builders (registry)
# ---------------------------------------------------------------------------
COMPONENT_REGISTRY = OrderedDict()


def register_component(component_id, builder, meta):
    COMPONENT_REGISTRY[component_id] = {
        "builder": builder,
        "meta": dict(meta),
    }


def _ev(name):
    return name


def _b_field_full(ctx, cfg, sensor):
    return ctx.F.copy(), ctx.V_field.copy(), None


def _b_load_total(ctx, cfg, sensor):
    return ctx.load_total()


def _b_load_region(ctx, cfg, sensor):
    return ctx.region_load()


def _b_load_peak(ctx, cfg, sensor):
    F = np.where(ctx.V_field, ctx.F, -np.inf)
    pk = F.max(axis=(3, 4))
    V = ctx.V_field.any(axis=(3, 4))
    X = np.where(V, pk, 0.0).astype(np.float32)
    return X, V, None


def _b_field_mean(ctx, cfg, sensor):
    cnt = ctx.V_field.sum(axis=1)  # N,2,H,W
    s = np.where(ctx.V_field, ctx.F, 0.0).sum(axis=1, dtype=np.float64)
    V = cnt > 0
    X = np.where(V, s / np.maximum(cnt, 1), 0.0).astype(np.float32)
    return X, V, None


def _b_field_peak(ctx, cfg, sensor):
    F = np.where(ctx.V_field, ctx.F, -np.inf)
    pk = F.max(axis=1)
    V = ctx.V_field.any(axis=1)
    X = np.where(V, pk, 0.0).astype(np.float32)
    return X, V, None


def _b_field_integral(ctx, cfg, sensor):
    s = np.where(ctx.V_field, ctx.F, 0.0).sum(axis=1, dtype=np.float64) * ctx.dt
    V = ctx.V_field.any(axis=1)
    X = np.where(V, s, 0.0).astype(np.float32)
    params = {"dt": ctx.dt, "hz": ctx.hz}
    return X, V, params


def _b_field_snapshot(ctx, cfg, sensor):
    idx = cfg.get("snapshot_index")
    idx = ctx.T // 2 if idx is None else int(idx)
    idx = max(0, min(ctx.T - 1, idx))
    X = np.where(ctx.V_field[:, idx], ctx.F[:, idx], 0.0).astype(np.float32)
    V = ctx.V_field[:, idx].copy()
    return X, V, {"snapshot_index": idx, "t0": idx * ctx.dt,
                  "snapshot_selection": "config" if cfg.get("snapshot_index")
                  is not None else "middle_frame_default"}


def _diff_params(ctx, extra=None):
    p = {
        "hz": ctx.hz,
        "dt": ctx.dt,
        "T_diff": int(max(ctx.T - 1, 0)),
        "difference_scheme": "forward_adjacent: (Z[t+1]-Z[t])/dt",
        "time_interval_source": "actual window sampling rate 1/hz",
    }
    if extra:
        p.update(extra)
    return p


def _b_field_diff(ctx, cfg, sensor):
    X, V = ctx.diff_field()
    return X, V, _diff_params(ctx)


def _b_field_rate_max(ctx, cfg, sensor):
    d, V = ctx.diff_field()
    dm = np.where(V, d, -np.inf)
    pk = dm.max(axis=1)
    Vc = V.any(axis=1)
    X = np.where(Vc, pk, 0.0).astype(np.float32)
    return X, Vc, _diff_params(ctx, {"reduction": "max_t dF/dt over valid diffs"})


def _b_field_rate_min(ctx, cfg, sensor):
    d, V = ctx.diff_field()
    dm = np.where(V, d, np.inf)
    mn = dm.min(axis=1)
    Vc = V.any(axis=1)
    X = np.where(Vc, mn, 0.0).astype(np.float32)
    return X, Vc, _diff_params(ctx, {"reduction": "min_t dF/dt over valid diffs"})


def _b_load_rate(ctx, cfg, sensor):
    L, V = ctx.load_total()
    X, Vd = ComponentContext.diff_curve(L, V, ctx.hz, axis=1)
    return X, Vd, _diff_params(ctx)


def _b_load_region_rate(ctx, cfg, sensor):
    Lr, V = ctx.region_load()
    X, Vd = ComponentContext.diff_curve(Lr, V, ctx.hz, axis=1)
    return X, Vd, _diff_params(ctx)


def _b_mask_contact(ctx, cfg, sensor):
    M = ctx.contact_mask()
    return M.astype(np.uint8), ctx.V_field.copy(), {
        "theta_mode": sensor["theta_mode"], "theta": sensor["theta"],
        "theta_frac": sensor["theta_frac"], "theta_unit": sensor["theta_unit"]}


def _b_area_contact(ctx, cfg, sensor):
    A, V = ctx.area_contact()
    return A, V, {"cell_area_unit": sensor["cell_area_unit"],
                  "cell_area_explicit": sensor["cell_area_explicit"]}


def _b_area_rate(ctx, cfg, sensor):
    A, V = ctx.area_contact()
    X, Vd = ComponentContext.diff_curve(A, V, ctx.hz, axis=1)
    return X, Vd, _diff_params(ctx)


def _b_contact_centroid(ctx, cfg, sensor):
    g = ctx.contact_geometry()
    return g["centroid"], g["V_centroid"], {"coords_unit": sensor["coords_unit"]}


def _b_contact_moment(ctx, cfg, sensor):
    g = ctx.contact_geometry()
    return g["K_M"], g["V_KM"], {"coords_unit": sensor["coords_unit"]}


def _b_dist_relative(ctx, cfg, sensor):
    g = ctx.q_and_cop()
    return g["q"], g["V_q"], {"q_eps": float(cfg.get("q_eps", 1e-8))}


def _b_dist_region_ratio(ctx, cfg, sensor):
    Lr, V_Lr = ctx.region_load()
    L, V_L = ctx.load_total()
    q_eps = float(cfg.get("q_eps", 1e-8))
    good = (np.abs(L) > q_eps) & V_L
    denom = np.where(good, L, 1.0)
    X = Lr / denom[:, :, :, None]
    V = V_Lr & good[:, :, :, None]
    X = np.where(V, X, 0.0).astype(np.float32)
    return X, V, {"q_eps": q_eps}


def _b_dist_cop(ctx, cfg, sensor):
    g = ctx.q_and_cop()
    return g["cop"], g["V_cop"], {"coords_unit": sensor["coords_unit"],
                                  "coord_order": sensor["coords_order"]}


def _b_dist_load_moment(ctx, cfg, sensor):
    g = ctx.q_and_cop()
    return g["K_q"], g["V_Kq"], {"coords_unit": sensor["coords_unit"]}


def _b_dist_cop_velocity(ctx, cfg, sensor):
    g = ctx.q_and_cop()
    X, V = ComponentContext.diff_curve(g["cop"], g["V_cop"], ctx.hz, axis=1)
    return X, V, _diff_params(ctx)


def _b_dist_rate(ctx, cfg, sensor):
    g = ctx.q_and_cop()
    X, V = ComponentContext.diff_curve(g["q"], g["V_q"], ctx.hz, axis=1)
    return X, V, _diff_params(ctx)


def _b_time_first_contact(ctx, cfg, sensor):
    e = ctx.cell_events()
    return e["t_on"], e["V_on"], {
        "time_origin": "window_start", "unit_time": "s", "hz": ctx.hz,
        "event_scope": "fixed_window_first_observed_contact_time",
        "interpretation": "first observed contact sample in the fixed window; "
                          "not a true touchdown/onset time",
        "multi_event_policy": "keep_window_observation; see refs "
                              "cell_n_contacts",
        "no_contact_validity": "undefined/V=0"}


def _b_time_last_contact(ctx, cfg, sensor):
    e = ctx.cell_events()
    return e["t_off"], e["V_off"], {
        "time_origin": "window_start", "unit_time": "s", "hz": ctx.hz,
        "event_scope": "fixed_window_last_observed_contact_time",
        "interpretation": "last observed contact sample in the fixed window; "
                          "not a true liftoff/landing time",
        "multi_event_policy": "keep_window_observation; see refs "
                              "cell_n_contacts",
        "no_contact_validity": "undefined/V=0",
        "span_definition": "t_last - t_first is a window span, not a single "
                           "support duration"}


def _b_time_peak_time(ctx, cfg, sensor):
    e = ctx.cell_events()
    return e["t_peak"], e["V_peak"], {
        "time_origin": "window_start", "unit_time": "s", "hz": ctx.hz,
        "event_scope": "window_reduction_peak_time",
        "multi_event_policy": "keep_window_argmax; see refs cell_n_contacts"}


def _b_time_contact_duration_map(ctx, cfg, sensor):
    e = ctx.cell_events()
    return e["duration_map"], e["V_duration_map"], {
        "time_origin": "window_start", "unit_time": "s", "hz": ctx.hz,
        "event_scope": "fixed_window_cell_total_contact_duration",
        "definition": "D_i = dt * sum_t M_i(t) over all contact frames; "
                      "multiple contact runs remain valid; no contact -> 0 "
                      "valid",
        "multi_event_policy": "sum_all_contact_frames_multi_valid",
        "n_contacts_ref": "refs.npz:cell_n_contacts"}


def _b_time_peak_time_foot(ctx, cfg, sensor):
    L, V_L = ctx.load_total()
    fe = ctx.foot_events()
    Lm = np.where(V_L, L, -np.inf)
    idx = np.argmax(Lm, axis=1)
    V = fe["V_window_contact"] & V_L.any(axis=1)
    X = np.where(V, idx * ctx.dt, 0.0).astype(np.float32)
    return X, V, {"time_origin": "window_start", "unit_time": "s",
                  "hz": ctx.hz, "event_scope": "window_reduction_peak_time",
                  "multi_event_policy": "keep_window_argmax",
                  "n_contacts_ref": "refs.npz:foot_n_contacts"}


def _b_time_contact_duration_foot(ctx, cfg, sensor):
    fe = ctx.foot_events()
    return fe["total_contact_duration"], fe["V_total_contact_duration"], {
        "unit_time": "s", "hz": ctx.hz,
        "event_scope": "fixed_window_foot_total_contact_duration",
        "definition": "D_l = dt * sum_t 1[exists i: M_li(t)=1] over all "
                      "contact frames; multiple contact runs remain valid; "
                      "no contact -> 0 valid",
        "multi_event_policy": "sum_all_contact_frames_multi_valid",
        "n_contacts_ref": "refs.npz:foot_n_contacts",
        "window_span_ref": "refs.npz:foot_window_contact_span",
        "span_note": "window_contact_span (t_last - t_first) is a window "
                     "span, not a single support duration"}


def _b_time_post_contact_peak_region(ctx, cfg, sensor):
    Lr, V_Lr = ctx.region_load()  # N,T,2,R
    fe = ctx.foot_events()
    rs = ctx.region_contact_stats()  # N,2,R stats
    # Restrict regional peak search to its single contact interval so a
    # second contact event after an off-contact gap cannot be selected.
    t_idx = np.arange(ctx.T, dtype=np.int32)[None, :, None, None]
    in_interval = ((t_idx >= rs["first_idx"][:, None, :, :]) &
                   (t_idx <= rs["last_idx"][:, None, :, :]))
    Lm = np.where(V_Lr & in_interval & rs["single_event_valid"][:, None, :, :],
                  Lr, -np.inf)
    idx = np.argmax(Lm, axis=1)  # N,2,R
    peak_ok = np.isfinite(Lm.max(axis=1)) & (Lm.max(axis=1) > 0) & \
        V_Lr.any(axis=1)
    reg_has = rs["single_event_valid"] & peak_ok
    t_peak_reg = idx.astype(np.float32) * ctx.dt
    V = reg_has & fe["V_single_event"][:, :, None]
    X = np.where(V, t_peak_reg - fe["single_event_on_time"][:, :, None],
                 0.0).astype(np.float32)
    return X, V, {"time_origin": "window_start", "unit_time": "s",
                  "hz": ctx.hz, "reference_event": "foot_single_contact_on_time",
                  "event_scope": "single_contact_event",
                  "multi_event_policy": "single_event_only_invalidated_V0_X0",
                  "multi_event_reason": "multi_contact_span",
                  "n_contacts_ref": "refs.npz:foot_n_contacts,"
                                    "region_n_contacts",
                  "region_names": list(sensor.get("region_names", []))}


def _region_first_contact(ctx, sensor):
    rs = ctx.region_contact_stats()
    return rs["first_time"], rs["has"], rs["single_event_valid"], \
        rs["n_contacts"]


def _b_time_region_load_diff(ctx, cfg, sensor):
    t_on, has, single, n_contacts = _region_first_contact(ctx, sensor)
    R = t_on.shape[-1]
    pairs = cfg.get("region_diff_pairs", [[2, 1], [1, 0]])
    pairs = [[int(b), int(a)] for b, a in pairs
             if int(b) < R and int(a) < R]
    if not pairs:
        pairs = [[R - 1, 0]]
    vals, Vs = [], []
    for b, a in pairs:
        vals.append(t_on[..., b] - t_on[..., a])
        Vs.append(has[..., b] & has[..., a] & single[..., b] & single[..., a])
    X = np.stack(vals, axis=-1).astype(np.float32)
    V = np.stack(Vs, axis=-1)
    names = cfg.get("region_diff_pair_names")
    rnames = list(sensor.get("region_names", [])) or \
        [f"region{i}" for i in range(R)]
    if not names or len(names) != len(pairs):
        names = [f"{rnames[b]}_minus_{rnames[a]}_first_contact"
                 for b, a in pairs]
    else:
        formatted = []
        for nm, (b, a) in zip(names, pairs):
            nm = str(nm)
            if "{" in nm:
                try:
                    nm = nm.format(region_a=rnames[a], region_b=rnames[b],
                                   a=a, b=b)
                except (IndexError, KeyError, ValueError):
                    pass
            formatted.append(nm)
        names = formatted
    return X, V, {"pairs": pairs, "pair_names": names,
                  "region_names": rnames,
                  "time_origin": "window_start", "unit_time": "s",
                  "event_scope": "single_contact_event_per_region",
                  "multi_event_policy": "single_event_only_invalidated_V0_X0",
                  "multi_event_reason": "multi_contact_span",
                  "n_contacts_ref": "refs.npz:region_n_contacts"}


def _b_bilateral_split(ctx, cfg, sensor):
    L, V = ctx.load_total()
    return L, V, {"foot_order": ["left", "right"], "foot_axis": 2,
                  "selection": "split (L_L, L_R)"}


def _b_bilateral_left(ctx, cfg, sensor):
    L, V = ctx.load_total()
    return L[:, :, 0:1], V[:, :, 0:1], {"foot": "left", "foot_index": 0,
                                         "selection": "foot_select L_left"}


def _b_bilateral_right(ctx, cfg, sensor):
    L, V = ctx.load_total()
    return L[:, :, 1:2], V[:, :, 1:2], {"foot": "right", "foot_index": 1,
                                         "selection": "foot_select L_right"}


def _b_bilateral_sum(ctx, cfg, sensor):
    L, V = ctx.load_total()
    X = L.sum(axis=2, keepdims=True)
    Vb = (V[:, :, 0] & V[:, :, 1])[:, :, None]
    X = np.where(Vb, X, 0.0).astype(np.float32)
    return X, Vb, None


def _b_bilateral_diff(ctx, cfg, sensor):
    L, V = ctx.load_total()
    X = (L[:, :, 0] - L[:, :, 1])[:, :, None]
    Vb = (V[:, :, 0] & V[:, :, 1])[:, :, None]
    X = np.where(Vb, X, 0.0).astype(np.float32)
    return X, Vb, None


def _b_bilateral_asymmetry(ctx, cfg, sensor):
    L, V = ctx.load_total()
    q_eps = float(cfg.get("q_eps", 1e-8))
    s = L.sum(axis=2)
    d = L[:, :, 0] - L[:, :, 1]
    good = (np.abs(s) > q_eps) & V[:, :, 0] & V[:, :, 1]
    X = np.where(good, d / np.where(good, s, 1.0), 0.0)[:, :, None]
    Vb = good[:, :, None]
    return X.astype(np.float32), Vb, {"q_eps": q_eps}


def _b_bilateral_event_diff(ctx, cfg, sensor):
    fe = ctx.foot_events()
    L, V_L = ctx.load_total()
    Lm = np.where(V_L, L, -np.inf)
    peak_idx = np.argmax(Lm, axis=1)
    t_peak = peak_idx.astype(np.float32) * ctx.dt
    fc_diff = (fe["window_first_contact_time"][:, 1] -
               fe["window_first_contact_time"][:, 0])
    pk_diff = t_peak[:, 1] - t_peak[:, 0]
    V_fc = fe["V_window_contact"][:, 1] & fe["V_window_contact"][:, 0]
    V_pk = (V_fc & V_L.any(axis=1)[:, 0] & V_L.any(axis=1)[:, 1])
    names = cfg.get("bilateral_event_names",
                    ["first_contact_time_R_minus_L", "foot_peak_time_R_minus_L"])
    X = np.stack([np.where(V_fc, fc_diff, 0.0),
                  np.where(V_pk, pk_diff, 0.0)], axis=-1).astype(np.float32)
    V = np.stack([V_fc, V_pk], axis=-1)
    return X, V, {"event_names": names[:2], "time_origin": "window_start",
                  "unit_time": "s",
                  "event_scope": "window_first_contact_and_window_peak",
                  "multi_event_policy": "keep_window_quantities",
                  "n_contacts_ref": "refs.npz:foot_n_contacts"}


def _b_norm_frame_total(ctx, cfg, sensor):
    g = ctx.q_and_cop()
    return g["q"], g["V_q"], {
        "transform": "per_frame_single_foot_total_load",
        "available": bool(g["V_q"].any()),
        "reference": "L(t) stored per window/foot/time in "
                     "refs.npz:frame_total_reference_L",
        "restore": "F_i = q_i * L(t) where valid",
        "invalid_reason": "invalid where |L(t)|<=q_eps, foot frame invalid, "
                          "or cell invalid/inactive",
        "q_eps": float(cfg.get("q_eps", 1e-8))}


def _b_norm_region_ratio(ctx, cfg, sensor):
    X, V, params = _b_dist_region_ratio(ctx, cfg, sensor)
    params = dict(params or {})
    params.update({
        "transform": "region_ratio_Lr_over_L",
        "available": bool(V.any()),
        "reference": "L(t) in refs.npz:region_ratio_reference_L and "
                     "L_r(t) in refs.npz:region_ratio_reference_Lr",
        "restore": "L_r = q_r * L(t) where valid",
        "invalid_reason": "invalid where |L(t)|<=q_eps or region/frame invalid",
    })
    return X, V, params


def _b_norm_weight(ctx, cfg, sensor):
    ref = sensor.get("reference_weight")
    calibrated = bool(sensor.get("unit_is_calibrated", False))
    unavailable_reason = sensor.get("weight_norm_unavailable_reason")
    base = {"transform": "fixed_reference_weight_F_over_w"}

    def _unavailable(reason, per_sample=False, ref_value=None):
        X = np.zeros_like(ctx.F, dtype=np.float32)
        V = np.zeros_like(ctx.V_field, dtype=bool)
        p = dict(base)
        p.update({"available": False,
                  "per_sample": bool(per_sample),
                  "reference_weight": ref_value,
                  "reason": reason, "unit": None,
                  "output_unit": None, "unit_match": False})
        return X, V, p

    if ref is None:
        return _unavailable(unavailable_reason or "no reference_weight")
    is_per_sample = bool(ref.get("per_sample") or
                         ref.get("mode") == "per_sample")
    if not isinstance(ref, dict):
        return _unavailable("invalid reference_weight config")
    unit_match = bool(calibrated and
                      str(ref.get("unit", "")) == sensor["load_unit"])
    if is_per_sample:
        w_arr = ctx.weight_by_sample
        if not unit_match:
            return _unavailable(
                f"reference_weight unit {ref.get('unit')} does not match "
                f"calibrated load unit {sensor['load_unit']}",
                per_sample=True, ref_value=ref)
        if w_arr is None:
            return _unavailable(
                unavailable_reason or
                "per-sample reference weight array unavailable",
                per_sample=True, ref_value=ref)
        valid_w = np.isfinite(w_arr) & (w_arr > 0)
        if not bool(valid_w.any()):
            return _unavailable(
                unavailable_reason or
                "no valid positive per-sample reference weights",
                per_sample=True, ref_value=ref)
        w_safe = np.where(valid_w, w_arr, 1.0).astype(np.float32)
        V = ctx.V_field & valid_w[:, None, None, None, None]
        X = np.where(V, ctx.F / w_safe[:, None, None, None, None],
                     0.0).astype(np.float32)
        p = dict(base)
        p.update({
            "available": True, "per_sample": True,
            "reference_weight": ref,
            "reference_unit": ref.get("unit"),
            "reference_weight_source": ref.get("source"),
            "reference_weight_conversion": ref.get("conversion"),
            "output_unit": "ratio", "unit_match": True,
            "n_samples_valid": int(valid_w.sum()),
            "n_samples_missing": int((~valid_w).sum()),
            "missing_weight_validity": "V_k=0 for samples with missing/"
                                       "invalid weight; values stored 0",
            "restore": "F_i = (F_i/w_i) * w_i where V_k valid; w_i stored "
                       "in refs.npz:weight_reference",
        })
        return X, V, p
    if not unit_match:
        return _unavailable(
            f"reference_weight unit {ref.get('unit')} does not match "
            f"calibrated load unit {sensor['load_unit']}"
            if calibrated else
            "dataset unit is uncalibrated; physical weight normalization "
            "not claimed", per_sample=False, ref_value=None)
    if ref.get("value") is None:
        return _unavailable(unavailable_reason or
                            "reference_weight value missing")
    try:
        w = float(ref["value"])
    except (TypeError, ValueError):
        return _unavailable("invalid reference_weight value")
    if w <= 0:
        return _unavailable("reference_weight must be positive")
    X = np.where(ctx.V_field, ctx.F / w, 0.0).astype(np.float32)
    V = ctx.V_field.copy()
    p = dict(base)
    p.update({
        "available": True, "per_sample": False,
        "reference_weight": ref,
        "reference_unit": ref["unit"], "output_unit": "ratio",
        "unit_match": True, "n_samples_valid": int(ctx.N),
        "n_samples_missing": 0,
        "restore": "F_i = (F_i/w) * w where V_k valid; w stored in "
                   "refs.npz:weight_reference",
    })
    return X, V, p


def _b_norm_coord_cop(ctx, cfg, sensor):
    origin = np.asarray(sensor["coord_origin"], dtype=np.float32)
    scale = np.asarray(sensor["coord_scale_value"], dtype=np.float32)
    if not np.isfinite(scale).all() or np.any(scale == 0):
        X = np.zeros((ctx.N, ctx.T, 2, 2), dtype=np.float32)
        V = np.zeros((ctx.N, ctx.T, 2, 2), dtype=bool)
        return X, V, {
            "transform": "coordinate_scale_D_inv_r_minus_r0",
            "available": False,
            "origin": origin.tolist(), "scale": scale.tolist(),
            "reason": "coordinate scale must be finite and nonzero",
            "coords_unit": "transformed_normalized_coords"}
    g = ctx.q_and_cop(use_scaled_coords=True)
    return g["cop"], g["V_cop"], {
        "transform": "coordinate_scale_D_inv_r_minus_r0",
        "available": bool(g["V_cop"].any()),
        "origin": origin.tolist(),
        "scale": scale.tolist(),
        "restore": "r = D * r_tilde + r0 (affine inverse; origin/scale in "
                   "params and refs.npz:coord_scale_reference_*)",
        "coords_unit": "transformed_normalized_coords"}


def _b_norm_phase_field(ctx, cfg, sensor):
    Tp = int(cfg.get("phase_steps", 16))
    pi = ctx.contact_phase_intervals()
    out = np.zeros((ctx.N, Tp, 2, ctx.H, ctx.W), dtype=np.float32)
    V = np.zeros((ctx.N, Tp, 2, ctx.H, ctx.W), dtype=bool)
    for n in range(ctx.N):
        for f in range(2):
            if not pi["valid"][n, f]:
                continue
            i0, i1 = int(pi["i0"][n, f]), int(pi["i1"][n, f])
            src = ctx.F[n, i0:i1 + 1, f]  # (L,H,W)
            src_valid = ctx.V_field[n, i0:i1 + 1, f]  # (L,H,W)
            L = src.shape[0]
            xp = np.linspace(0.0, L - 1.0, Tp)
            i_lo = np.floor(xp).astype(int)
            i_hi = np.minimum(i_lo + 1, L - 1)
            frac = (xp - i_lo)[:, None, None]
            vals = src[i_lo] * (1.0 - frac) + src[i_hi] * frac
            need_hi = (i_hi != i_lo)[:, None, None]
            v_interp = src_valid[i_lo] & (~need_hi | src_valid[i_hi])
            valid_cells = ctx.cell_valid[f]  # (H,W)
            v_phase = valid_cells[None, :, :] & v_interp
            V[n, :, f] = v_phase
            out[n, :, f] = np.where(v_phase, vals, 0.0)
    n_valid = int(pi["valid"].sum())
    n_invalid = int((~pi["valid"]).sum())
    n_multi = int((pi["n_contacts"] > 1).sum())
    return out, V, {"transform": "contact_process_phase_resample",
                    "available": bool(n_valid > 0),
                    "phase_steps": Tp,
                    "n_valid_foot_samples": n_valid,
                    "n_invalid_foot_samples": n_invalid,
                    "n_multi_contact_foot_samples": n_multi,
                    "event_scope": "single_contact_event",
                    "multi_event_policy": "single_event_only_invalidated_"
                                          "V0_X0_never_span_gap",
                    "multi_event_reason": "multi_contact_span",
                    "n_contacts_ref": "refs.npz:foot_n_contacts",
                    "phase_reason_code_ref":
                        "refs.npz:phase_invalid_reason_code",
                    "invalid_reason_codes": {
                        "0": "valid_single_contact_event",
                        "1": "no_contact",
                        "2": "multi_contact_span",
                        "3": "single_frame_zero_duration_invalid"},
                    "invalid_reason": "event-analysis quantity requiring "
                                      "exactly one contiguous foot contact "
                                      "run with >=2 contact frames and "
                                      "nonzero duration (multi-contact spans "
                                      "are not merged/smoothed/filled); or no "
                                      "valid cell; invalid entries stored 0 "
                                      "with V_k=0",
                    "tau_definition": "(t - t_on)/D resampled on [0,1]",
                    "durations_ref": "refs.npz:phase_durations",
                    "interval_frames_ref": "refs.npz:phase_intervals_frames",
                    "note": "absolute duration lost; resampling not lossless; "
                            "validity requires bracketing source frames valid"}


def _b_norm_zscore_field(ctx, cfg, sensor):
    eps = float(cfg.get("zscore_eps", 1e-6))
    Vf = ctx.V_field
    cnt = Vf.sum(axis=(1, 3, 4)).astype(np.float64)  # N,2
    s = np.where(Vf, ctx.F, 0.0).sum(axis=(1, 3, 4), dtype=np.float64)
    mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0).astype(np.float32)
    diff = np.where(Vf, ctx.F - mean[:, None, :, None, None], 0.0)
    ss = (diff.astype(np.float64) ** 2).sum(axis=(1, 3, 4))
    std = np.sqrt(np.where(cnt > 0, ss / np.maximum(cnt, 1), 0.0)).astype(np.float32)
    good = (std > eps)[:, None, :, None, None]
    V = Vf & good
    X = np.where(V, (ctx.F - mean[:, None, :, None, None]) /
                 np.maximum(std[:, None, :, None, None], eps), 0.0)
    X = X.astype(np.float32)
    return X, V, {"transform": "per_window_per_foot_zscore",
                  "available": bool(V.any()),
                  "stats_scope": "valid active cells over T*H*W per window per foot",
                  "eps": eps, "mean_std_ref": "refs.npz:zscore_mean_std",
                  "invalid_reason": "valid cell with sigma>eps required; "
                                    "otherwise V_k=0",
                  "restore": "F = z * sigma + mu using refs zscore_mean_std",
                  "note": "sample-wise normalization; refs needed to restore scale"}


# Register all components -----------------------------------------------------
def _reg_all():
    specs = [
        ("field.full", _b_field_full, {
            "physical_group": "reference", "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["F_i(t)=X_i(t)*A_i (area conversion per dataset; "
                               "proxy A_i=1 where area unavailable)"],
            "description": "complete tactile load/pressure field reference",
            "validity": "active sensor cell and finite input"}),
        ("load.total", _b_load_total, {
            "physical_group": "load_magnitude", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["spatial_sum_i(F_i) -> L(t)"],
            "description": "single-foot total load time curve",
            "validity": "per foot/frame valid active cells"}),
        ("load.region", _b_load_region, {
            "physical_group": "load_magnitude", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["spatial_region_sum_i_in_Omega_r(F_i) -> L_r(t)"],
            "description": "regional load time curves",
            "validity": "region contains active cell and foot frame valid"}),
        ("load.peak", _b_load_peak, {
            "physical_group": "load_magnitude", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["spatial_max_i(F_i) -> F_max(t)"],
            "description": "per-frame spatial peak cell load",
            "validity": "any active cell valid"}),
        ("field.mean", _b_field_mean, {
            "physical_group": "load_magnitude", "output_config": "static_field",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["temporal_mean over valid frames(F_i(t))"],
            "description": "mean load map over window", "validity": "valid cell"}),
        ("field.peak", _b_field_peak, {
            "physical_group": "load_magnitude", "output_config": "static_field",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["temporal_max over valid frames(F_i(t))"],
            "description": "peak load map over window", "validity": "valid cell"}),
        ("field.integral", _b_field_integral, {
            "physical_group": "load_magnitude", "output_config": "static_field",
            "kind": "continuous", "unit_field": "load_unit_time",
            "operator_chain": ["temporal_integral int_I F_i(t) dt"],
            "description": "window load impulse map; J=|I|*mean at fixed duration",
            "validity": "valid cell"}),
        ("field.snapshot", _b_field_snapshot, {
            "physical_group": "load_magnitude", "output_config": "static_field",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["temporal_select t=t0 -> F_i(t0)"],
            "description": "fixed-time snapshot load map", "validity": "valid cell at t0"}),
        ("field.diff", _b_field_diff, {
            "physical_group": "load_magnitude", "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "load_unit_rate",
            "operator_chain": ["first_order_time_difference dF/dt"],
            "description": "local loading/unloading rate field",
            "validity": "both adjacent frames valid"}),
        ("field.rate_max", _b_field_rate_max, {
            "physical_group": "load_magnitude", "output_config": "static_field",
            "kind": "continuous", "unit_field": "load_unit_rate",
            "operator_chain": ["temporal_max_t first_order_difference dF_i/dt"],
            "description": "per-cell peak loading rate map over window",
            "validity": "valid cell with at least one valid adjacent frame pair"}),
        ("field.rate_min", _b_field_rate_min, {
            "physical_group": "load_magnitude", "output_config": "static_field",
            "kind": "continuous", "unit_field": "load_unit_rate",
            "operator_chain": ["temporal_min_t first_order_difference dF_i/dt"],
            "description": "per-cell peak unloading rate map over window",
            "validity": "valid cell with at least one valid adjacent frame pair"}),
        ("load.rate", _b_load_rate, {
            "physical_group": "load_magnitude", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit_rate",
            "operator_chain": ["first_order_time_difference dL/dt"],
            "description": "overall loading/unloading rate",
            "validity": "both adjacent frames valid"}),
        ("load.region_rate", _b_load_region_rate, {
            "physical_group": "load_magnitude", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit_rate",
            "operator_chain": ["first_order_time_difference dL_r/dt"],
            "description": "regional loading/unloading rate",
            "validity": "both adjacent frames valid and region active"}),
        ("mask.contact", _b_mask_contact, {
            "physical_group": "contact_geometry", "output_config": "spatiotemporal_field",
            "kind": "binary", "unit_field": "binary",
            "operator_chain": ["threshold M_i(t)=1[X_i(t)>theta_i] on raw "
                               "input field (pressure/ADC/psi; theta_unit "
                               "recorded in params)"],
            "description": "contact mask binary time series",
            "validity": "active cell and finite; 0 is valid non-contact"}),
        ("area.contact", _b_area_contact, {
            "physical_group": "contact_geometry", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "cell_area_unit",
            "operator_chain": ["spatial_sum(A_i(t) * M_i(t)) -> A_c(t)"],
            "description": "contact area time curve (per-sample area when configured)",
            "validity": "per foot/frame valid active cells"}),
        ("area.rate", _b_area_rate, {
            "physical_group": "contact_geometry", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "cell_area_unit_per_s",
            "operator_chain": ["first_order_time_difference dA_c/dt"],
            "description": "contact area change rate",
            "validity": "both adjacent frames valid"}),
        ("contact.centroid", _b_contact_centroid, {
            "physical_group": "contact_geometry", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "coords_unit",
            "operator_chain": ["area_weighted_contact_centroid sum alpha_i r_i"],
            "description": "contact geometry centroid μ_M(t)",
            "validity": "contact area > 0 and foot frame valid"}),
        ("contact.moment", _b_contact_moment, {
            "physical_group": "contact_geometry", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "coords_unit_squared",
            "operator_chain": ["area_weighted_second_moment K_M(t)"],
            "description": "contact geometry second moment",
            "validity": "contact area > 0 and foot frame valid"}),
        ("dist.relative", _b_dist_relative, {
            "physical_group": "load_distribution", "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "ratio",
            "operator_chain": ["q_i(t)=F_i(t)/L(t) with L>eps"],
            "description": "relative load distribution field",
            "validity": "valid cell, foot frame valid and |L|>q_eps"}),
        ("dist.region_ratio", _b_dist_region_ratio, {
            "physical_group": "load_distribution", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "ratio",
            "operator_chain": ["q_r(t)=L_r(t)/L(t) with L>eps"],
            "description": "regional load share", "validity": "L_r valid and |L|>q_eps"}),
        ("dist.cop", _b_dist_cop, {
            "physical_group": "load_distribution", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "coords_unit",
            "operator_chain": ["load_weighted_center c(t)=sum q_i r_i"],
            "description": "center of pressure / load (proxy if uncalibrated)",
            "validity": "valid cell, |L|>q_eps"}),
        ("dist.load_moment", _b_dist_load_moment, {
            "physical_group": "load_distribution", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "coords_unit_squared",
            "operator_chain": ["load_weighted_second_moment K_q(t)"],
            "description": "load distribution spatial moment",
            "validity": "valid cell, |L|>q_eps"}),
        ("dist.cop_velocity", _b_dist_cop_velocity, {
            "physical_group": "load_distribution", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "coords_unit_per_s",
            "operator_chain": ["first_order_time_difference dc/dt"],
            "description": "COP / load-center velocity",
            "validity": "both adjacent frames valid and above q_eps"}),
        ("dist.rate", _b_dist_rate, {
            "physical_group": "load_distribution", "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "ratio_per_s",
            "operator_chain": ["first_order_time_difference dq_i/dt"],
            "description": "relative distribution change rate",
            "validity": "both adjacent frames valid and above q_eps"}),
        ("time.first_contact", _b_time_first_contact, {
            "physical_group": "timing", "output_config": "static_field",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["first_observed_window_contact_time "
                               "min{t in window: M_i(t)=1}"],
            "description": "first observed contact time in the fixed window "
                           "(window statistic; not true touchdown/onset)",
            "validity": "V=0 where no contact occurs in the window; multiple "
                        "contact runs remain valid window observations"}),
        ("time.last_contact", _b_time_last_contact, {
            "physical_group": "timing", "output_config": "static_field",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["last_observed_window_contact_time "
                               "max{t in window: M_i(t)=1}"],
            "description": "last observed contact time in the fixed window "
                           "(window statistic; not true liftoff/landing); "
                           "t_last-t_first is a window span",
            "validity": "V=0 where no contact occurs in the window; multiple "
                        "contact runs remain valid window observations"}),
        ("time.peak_time", _b_time_peak_time, {
            "physical_group": "timing", "output_config": "static_field",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["peak_time argmax_t F_i(t)"],
            "description": "peak time map relative to window start",
            "validity": "requires contact and valid cell"}),
        ("time.contact_duration_map", _b_time_contact_duration_map, {
            "physical_group": "timing", "output_config": "static_field",
            "kind": "continuous", "unit_field": "s",
            "operator_chain": ["fixed_window_total_contact_duration "
                               "D_i=dt*sum_t M_i(t)"],
            "description": "per-cell total contact duration over fixed window "
                           "(sums all contact frames; multi-contact valid)",
            "validity": "valid active cell; no contact -> 0 valid; multiple "
                        "contiguous contact runs remain valid"}),
        ("time.peak_time_foot", _b_time_peak_time_foot, {
            "physical_group": "timing", "output_config": "low_dim",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["foot_peak_time argmax_t L(t)"],
            "description": "per-foot load peak time",
            "validity": "requires foot contact event"}),
        ("time.contact_duration_foot", _b_time_contact_duration_foot, {
            "physical_group": "timing", "output_config": "low_dim",
            "kind": "continuous", "unit_field": "s",
            "operator_chain": ["fixed_window_foot_total_contact_duration "
                               "D_l=dt*sum_t 1[exists i: M_li(t)=1]"],
            "description": "per-foot total contact duration over fixed window "
                           "(sums all contact frames; not first-to-last span)",
            "validity": "valid foot frames; no contact -> 0 valid; multiple "
                        "contact runs remain valid"}),
        ("time.post_contact_peak_region", _b_time_post_contact_peak_region, {
            "physical_group": "timing", "output_config": "low_dim",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["single_event_region_peak_time - "
                               "single_event_foot_contact_time"],
            "description": "single-contact-event time from foot contact onset "
                           "to regional load peak (event analysis quantity)",
            "validity": "requires exactly one contiguous foot and region "
                        "contact run; multi-contact invalid (V=0, reason "
                        "code multi_contact_span)"}),
        ("time.region_load_diff", _b_time_region_load_diff, {
            "physical_group": "timing", "output_config": "low_dim",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["single_event_t_on(b)-t_on(a) for configured "
                               "region pairs"],
            "description": "regional loading time differences for a single "
                           "contact event (event analysis quantity)",
            "validity": "requires both regions have exactly one contiguous "
                        "contact run; multi-contact invalid (V=0, reason "
                        "code multi_contact_span)"}),
        ("bilateral.split", _b_bilateral_split, {
            "physical_group": "bilateral", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["foot_axis_split (L_L,L_R)"],
            "description": "left/right load time curves",
            "validity": "per foot/frame valid"}),
        ("bilateral.left", _b_bilateral_left, {
            "physical_group": "bilateral", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["foot_axis_select L_left"],
            "description": "left-foot load time curve",
            "validity": "per foot/frame valid"}),
        ("bilateral.right", _b_bilateral_right, {
            "physical_group": "bilateral", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["foot_axis_select L_right"],
            "description": "right-foot load time curve",
            "validity": "per foot/frame valid"}),
        ("bilateral.sum", _b_bilateral_sum, {
            "physical_group": "bilateral", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["L_+=L_L+L_R"],
            "description": "bilateral total load", "validity": "both feet valid"}),
        ("bilateral.diff", _b_bilateral_diff, {
            "physical_group": "bilateral", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["L_-=L_L-L_R"],
            "description": "left-right load difference", "validity": "both feet valid"}),
        ("bilateral.asymmetry", _b_bilateral_asymmetry, {
            "physical_group": "bilateral", "output_config": "time_curve",
            "kind": "continuous", "unit_field": "ratio",
            "operator_chain": ["a=(L_L-L_R)/(L_L+L_R) with sum>eps"],
            "description": "relative left-right asymmetry",
            "validity": "both feet valid and |L_L+L_R|>q_eps"}),
        ("bilateral.event_diff", _b_bilateral_event_diff, {
            "physical_group": "bilateral", "output_config": "low_dim",
            "kind": "event_time", "unit_field": "s",
            "operator_chain": ["t_R - t_L for corresponding foot events"],
            "description": "bilateral event time differences",
            "validity": "requires both feet event valid"}),
        ("norm.weight", _b_norm_weight, {
            "physical_group": "load_magnitude", "is_transform": True,
            "transform_name": "fixed_reference_weight",
            "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "ratio",
            "operator_chain": ["F_tilde_i=F_i/w (fixed or per-sample "
                               "reference load w; unit must match load_unit)"],
            "description": "reference-weight normalized load field",
            "validity": "requires supplied fixed or per-sample reference "
                        "weight with matching calibrated force unit; "
                        "missing per-sample weight -> V_k=0 for that sample"}),
        ("norm.frame_total", _b_norm_frame_total, {
            "physical_group": "load_distribution", "is_transform": True,
            "transform_name": "per_frame_single_foot_total_load",
            "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "ratio",
            "operator_chain": ["F_i(t)/L(t)", "explicit transform version of q_i(t)"],
            "description": "per-frame total-load normalized field",
            "validity": "valid cell, foot frame valid and |L|>q_eps"}),
        ("norm.region_ratio", _b_norm_region_ratio, {
            "physical_group": "load_distribution", "is_transform": True,
            "transform_name": "region_ratio",
            "output_config": "time_curve",
            "kind": "continuous", "unit_field": "ratio",
            "operator_chain": ["L_r/L"],
            "description": "region share transform",
            "validity": "L_r valid and |L|>q_eps"}),
        ("norm.coord_cop", _b_norm_coord_cop, {
            "physical_group": "load_distribution", "is_transform": True,
            "transform_name": "coordinate_scale",
            "output_config": "time_curve",
            "kind": "continuous", "unit_field": "transformed_coords",
            "operator_chain": ["r_tilde=D^{-1}(r-r0)", "COP with transformed coords"],
            "description": "COP in specified normalized foot coordinate frame",
            "validity": "same as COP"}),
        ("norm.phase_field", _b_norm_phase_field, {
            "physical_group": "load_magnitude", "is_transform": True,
            "transform_name": "contact_process_phase",
            "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "load_unit",
            "operator_chain": ["tau=(t-t_on)/D", "resample field on T' phase grid"],
            "description": "phase-resampled contact-process field",
            "validity": "requires valid foot contact duration; duration stored in refs"}),
        ("norm.zscore_field", _b_norm_zscore_field, {
            "physical_group": "load_magnitude", "is_transform": True,
            "transform_name": "per_window_per_foot_zscore",
            "output_config": "spatiotemporal_field",
            "kind": "continuous", "unit_field": "zscore",
            "operator_chain": ["(F-mu)/(sigma+eps) per window per foot"],
            "description": "per-window per-foot z-score field",
            "validity": "valid cell and sigma>eps; refs mean/std stored"}),
    ]
    for cid, fn, meta in specs:
        register_component(cid, fn, meta)


_reg_all()


def component_catalog_ids(config=None):
    config = config or load_component_config()
    return list(config.get("default_components",
                           list(COMPONENT_REGISTRY.keys())))


def build_component_spec(component_id, ctx, result_unit, params, config):
    meta = COMPONENT_REGISTRY[component_id]["meta"]
    overrides = (config.get("component_overrides") or {}).get(component_id, {})
    spec = {
        "component_id": component_id,
        "physical_group": meta.get("physical_group"),
        "output_config": meta.get("output_config"),
        "kind": meta.get("kind"),
        "unit": result_unit,
        "operator_chain": meta.get("operator_chain", []),
        "description": meta.get("description", ""),
        "validity": meta.get("validity", ""),
        "is_transform": bool(meta.get("is_transform", False)),
        "transform_name": meta.get("transform_name"),
        "validity_role": (
            "loss_and_analysis_evaluation_mask; not fed as encoder input "
            "in this skeleton (invalid entries are stored as 0 and must be "
            "interpreted via V_k)"),
        "params": {},
    }
    # metadata overrides from config (e.g. unit label / notes)
    for k, v in overrides.items():
        if k == "params":
            continue
        spec[k] = v
    spec["params"].update(meta.get("default_params", {}))
    if params:
        spec["params"].update(params)
    if overrides.get("params"):
        spec["params"].update(overrides["params"])
    spec["params"].setdefault("hz", ctx.hz)
    spec["params"].setdefault("T", ctx.T)
    spec["params"].setdefault("grid_shape", [ctx.H, ctx.W])
    return spec


def compute_component(ctx, component_id, config=None, sensor=None):
    """Compute one component: returns (X_k, V_k, spec).

    ``X_k`` has per-sample shape excluding batch; ``V_k`` has the same shape
    for components except low_dim where validity is stored per element of the
    natural shape (fixture also same as X_k).
    """
    config = config if config is not None else load_component_config()
    sensor = sensor if sensor is not None else ctx.sensor
    if component_id not in COMPONENT_REGISTRY:
        raise KeyError(f"Unknown component_id: {component_id}. "
                       f"Known: {list(COMPONENT_REGISTRY)}")
    res = COMPONENT_REGISTRY[component_id]["builder"](
        ctx, config.get("component_config", {}), sensor)
    if len(res) == 2:
        X, V = res
        params = None
    else:
        X, V, params = res
    meta = COMPONENT_REGISTRY[component_id]["meta"]
    kind = meta.get("kind", "continuous")
    unit_key = meta.get("unit_field", "load_unit")
    unit_map = {
        "load_unit": sensor["load_unit"],
        "load_unit_time": f"{sensor['load_unit']}*s",
        "load_unit_rate": f"{sensor['load_unit']}/s",
        "cell_area_unit": sensor["cell_area_unit"],
        "cell_area_unit_per_s": f"{sensor['cell_area_unit']}/s",
        "coords_unit": sensor["coords_unit"],
        "coords_unit_squared": f"({sensor['coords_unit']})^2",
        "coords_unit_per_s": f"{sensor['coords_unit']}/s",
        "ratio_per_s": "ratio/s",
        "transformed_coords": "transformed_normalized_coords",
    }
    unit = unit_map.get(unit_key, unit_key)
    if kind == "binary":
        X = X.astype(np.uint8)
    elif kind == "event_time":
        X = np.asarray(X, dtype=np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)
    V = np.asarray(V, dtype=bool)
    if X.shape != V.shape:
        # broadcast/align validity to X shape when builder returns reduced
        # validity (e.g. [N,T] for [N,T,1] or scalar-like masks)
        try:
            V = np.broadcast_to(V, X.shape).copy()
        except ValueError:
            if V.ndim <= X.ndim and X.shape[:V.ndim] == V.shape:
                Vr = V.reshape(V.shape + (1,) * (X.ndim - V.ndim))
                V = np.broadcast_to(Vr, X.shape).copy()
            elif V.ndim <= X.ndim and X.shape[-V.ndim:] == V.shape:
                Vr = V.reshape((1,) * (X.ndim - V.ndim) + V.shape)
                V = np.broadcast_to(Vr, X.shape).copy()
            else:
                raise ValueError(
                    f"{component_id}: validity shape {V.shape} incompatible "
                    f"with X shape {X.shape}")
    spec = build_component_spec(component_id, ctx, unit, params, config)
    spec["shape"] = list(X.shape[1:])
    spec["dtype"] = str(X.dtype)
    spec["n_samples"] = int(X.shape[0])
    # Unified validity exit: invalid entries are always stored as 0 in X_k.
    # This guarantees all operator paths (including differences/event deltas
    # at validity transitions) satisfy V_k==0 => X_k==0 before encoding.
    if np.issubdtype(X.dtype, np.floating):
        X = np.where(V, X, 0.0).astype(X.dtype)
    else:
        X = np.where(V, X, 0).astype(X.dtype)
    return X, V, spec


def compute_components(X, sensor, config=None, component_ids=None,
                       include_refs=True, sample_indices=None):
    """Compute selected components for batch X[N,T,2,H,W].

    Returns (components, refs) where components is an OrderedDict mapping
    component_id -> {"X": array, "V": bool array, "spec": dict}; refs holds
    normalization reference quantities (removed references for recovery) and
    event-boundary truncation flags.
    """
    config = config if config is not None else load_component_config()
    comp_cfg = dict(config.get("component_config", {}))
    comp_cfg.setdefault("hz", sensor.get("hz", 1.0))
    ctx = ComponentContext(X, sensor, comp_cfg,
                           sample_indices=sample_indices)
    ids = list(component_ids) if component_ids is not None else \
        component_catalog_ids(config)
    out = OrderedDict()
    refs = {}

    # precompute reference quantities if transforms requested
    if include_refs:
        if "norm.zscore_field" in ids:
            Vf = ctx.V_field
            cnt = Vf.sum(axis=(1, 3, 4)).astype(np.float64)
            s = np.where(Vf, ctx.F, 0.0).sum(axis=(1, 3, 4),
                                            dtype=np.float64)
            mean = np.where(cnt > 0, s / np.maximum(cnt, 1),
                            0.0).astype(np.float32)
            diff = np.where(Vf, ctx.F - mean[:, None, :, None, None], 0.0)
            ss = (diff.astype(np.float64) ** 2).sum(axis=(1, 3, 4))
            std = np.sqrt(np.where(cnt > 0, ss / np.maximum(cnt, 1),
                                   0.0)).astype(np.float32)
            refs["zscore_mean_std"] = np.stack([mean, std], axis=-1)  # N,2,2
        if "norm.phase_field" in ids:
            pi = ctx.contact_phase_intervals()
            refs["phase_durations"] = pi["durations"]  # N,2
            refs["phase_intervals_frames"] = np.stack(
                [pi["i0"], pi["i1"]], axis=-1).astype(np.int64)  # N,2,2
            refs["phase_intervals_valid"] = pi["valid"].astype(bool)
            refs["phase_invalid_reason_code"] = pi[
                "invalid_reason_code"].astype(np.int8)
        if "norm.weight" in ids:
            ref = sensor.get("reference_weight")
            if ctx.weight_by_sample is not None:
                w_ref = ctx.weight_by_sample.astype(np.float32)
            elif isinstance(ref, dict) and ref.get("value") is not None:
                try:
                    w_ref = np.full(
                        (ctx.N,), float(ref["value"]),
                        dtype=np.float32)
                except (TypeError, ValueError):
                    w_ref = np.full((ctx.N,), np.nan, dtype=np.float32)
            else:
                w_ref = np.full((ctx.N,), np.nan, dtype=np.float32)
            refs["weight_reference"] = w_ref  # per-sample removed w [N]
            refs["weight_reference_valid"] = (
                np.isfinite(w_ref) & (w_ref > 0)).astype(bool)
            refs["weight_reference_unit"] = np.asarray(
                str(ref.get("unit", "")) if isinstance(ref, dict) else "")
        if ("norm.frame_total" in ids) or ("norm.region_ratio" in ids):
            L, V_L = ctx.load_total()
            refs["frame_total_reference_L"] = L  # N,T,2
            refs["frame_total_reference_L_valid"] = V_L
        if "norm.region_ratio" in ids:
            Lr, V_Lr = ctx.region_load()
            refs["region_ratio_reference_Lr"] = Lr  # N,T,2,R
            refs["region_ratio_reference_Lr_valid"] = V_Lr
        if "norm.coord_cop" in ids:
            refs["coord_scale_reference_origin"] = np.asarray(
                sensor["coord_origin"], dtype=np.float32)
            refs["coord_scale_reference_scale"] = np.asarray(
                sensor["coord_scale_value"], dtype=np.float32)
            g = ctx.q_and_cop()
            refs["coord_cop_reference_raw_cop"] = g["cop"].astype(np.float32)
            refs["coord_cop_reference_raw_cop_valid"] = g["V_cop"]
        timing_ids = {
            "time.first_contact", "time.last_contact", "time.peak_time",
            "time.contact_duration_map", "time.peak_time_foot",
            "time.contact_duration_foot", "time.post_contact_peak_region",
            "time.region_load_diff", "bilateral.event_diff",
            "norm.phase_field",
        }
        if any(cid in timing_ids for cid in ids):
            flags = ctx.event_boundary_flags()
            for k, v in flags.items():
                refs[k] = v.astype(bool)
            fe = ctx.foot_events()
            rs = ctx.region_contact_stats()
            ce = ctx.cell_events()
            refs["foot_n_contacts"] = fe["n_contacts"].astype(np.int16)
            refs["foot_single_event_valid"] = fe[
                "V_single_event"].astype(bool)
            refs["foot_single_event_invalid_reason_code"] = fe[
                "invalid_reason_code"].astype(np.int8)
            refs["foot_window_first_contact_time"] = fe[
                "window_first_contact_time"]
            refs["foot_window_last_contact_time"] = fe[
                "window_last_contact_time"]
            refs["foot_window_contact_span"] = fe["window_contact_span"]
            refs["region_n_contacts"] = rs["n_contacts"].astype(np.int16)
            refs["region_single_event_valid"] = rs[
                "single_event_valid"].astype(bool)
            refs["cell_n_contacts"] = ce["n_contacts"].astype(np.int16)
            refs["cell_single_event_valid"] = ce[
                "single_event_valid"].astype(bool)

    for cid in ids:
        Xc, Vc, spec = compute_component(ctx, cid, config, sensor)
        out[cid] = {"X": Xc, "V": Vc, "spec": spec}
    return out, refs


def compute_physical_refs(ctx):
    """Simple interpretable physical reference quantities for analysis
    targets (window mean total load per foot / combined, max total load)."""
    L, V = ctx.load_total()  # N,T,2
    cnt = V.sum(axis=1).astype(np.float64)  # N,2
    s = np.where(V, L, 0.0).sum(axis=1, dtype=np.float64)
    mean_load = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0).astype(np.float32)
    max_load = np.where(V, L, 0.0).max(axis=1).astype(np.float32)
    total_mean = mean_load.sum(axis=1, keepdims=True)
    return {
        "window_mean_total_load_per_foot": mean_load,  # N,2
        "window_max_total_load_per_foot": max_load,   # N,2
        "window_mean_total_load": total_mean,         # N,1
    }


# ---------------------------------------------------------------------------
# Component cache access (shared by dataset, pretraining and analysis)
# ---------------------------------------------------------------------------
class ComponentCache:
    """Read-only access to a prepared component cache directory."""

    def __init__(self, cache_dir):
        self.cache_dir = os.path.abspath(cache_dir)
        manifest_path = os.path.join(self.cache_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"Missing component cache {manifest_path}. Run "
                f"`python -m domainbed.scripts.prepare_tactile_sequence_cache` "
                f"(build the new full-sequence cache) first.")
        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.dataset = self.manifest["dataset"]
        meta_npz = np.load(os.path.join(self.cache_dir, "meta.npz"),
                           allow_pickle=True)
        self.meta = {k: meta_npz[k] for k in meta_npz.files}
        self.sensor = load_sensor_meta_npz(
            os.path.join(self.cache_dir, "sensor.npz"),
            self.manifest.get("sensor_layout"))
        refs_path = os.path.join(self.cache_dir, "refs.npz")
        self.refs = {}
        if os.path.exists(refs_path):
            z = np.load(refs_path, allow_pickle=True)
            self.refs = {k: z[k] for k in z.files}
        self._mmap = {}

    @property
    def component_ids(self):
        return list(self.manifest.get("components", {}).keys())

    def spec(self, component_id):
        return self.manifest["components"][component_id]

    def component_paths(self, component_id):
        spec = self.spec(component_id)
        base = os.path.join(self.cache_dir, spec.get("path", ""))
        return os.path.join(base, spec.get("X_file", "X.npy")), \
            os.path.join(base, spec.get("V_file", "V.npy"))

    def _load_mm(self, component_id):
        if component_id not in self._mmap:
            xp, vp = self.component_paths(component_id)
            self._mmap[component_id] = (
                np.load(xp, mmap_mode="r"), np.load(vp, mmap_mode="r"))
        return self._mmap[component_id]

    def get_component(self, component_id, indices=None, with_valid=True):
        xm, vm = self._load_mm(component_id)
        idx = None if indices is None else np.asarray(indices, dtype=np.int64)
        X = np.asarray(xm[idx] if idx is not None else xm)
        if not with_valid:
            return X
        V = np.asarray(vm[idx] if idx is not None else vm).astype(bool)
        return X, V

    def packed_specs(self, component_ids):
        """Return ordered branch specs with flat offsets for packed input."""
        out = []
        offset = 0
        for cid in component_ids:
            spec = dict(self.spec(cid))
            shape = tuple(spec["shape"])
            flat = int(np.prod(shape)) if shape else 1
            spec["component_id"] = cid
            spec["offset"] = offset
            spec["flat_shape"] = [flat] if len(shape) == 0 else list(shape)
            spec["flat_dim"] = flat
            offset += flat
            out.append(spec)
        return out, offset
