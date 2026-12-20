#!/usr/bin/env python3
"""Prepare tactile physical component caches from DomainBed tactile caches.

Reads an existing classification cache
  <source_dir>/<Dataset>/{X.npy, meta.npz, manifest.json}
and writes
  <out_dir>/<Dataset>_components/{manifest.json, meta.npz, sensor.npz,
                                  refs.npz, components/<id>/{X.npy,V.npy}}

Every component stores X_k and an explicit validity mask V_k (same shape).
Invalid cells/events are 0 in X_k and flagged in V_k; they are never meant
to be read as true zeros.  Component definitions (operator chain phi_k,
params eta_k, physical group, output config, unit) and sensor metadata
(coords, area proxy, active mask, regions, theta, reference weight status)
are recorded in manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

from domainbed import tactile_components as TC
from domainbed.lib import splits


_PROJECT_ROOT_DEFAULT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _file_sha256(path, max_bytes=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
            if max_bytes is not None and f.tell() > max_bytes:
                break
    return h.hexdigest()


def select_subset_indices(meta, max_sessions=None, max_windows=None):
    """Deterministic subset selection preserving original window order.

    - max_sessions: round-robin over domains/subjects to cover environments,
      then pick whole sessions (no session split).
    - max_windows: evenly spaced subset of remaining windows.
    """
    n = len(meta["y"])
    idx = np.arange(n, dtype=np.int64)
    if max_sessions is not None and max_sessions < n:
        sessions = np.asarray(meta["session"])
        domains = np.asarray(meta["domain"])
        # map session -> domain (first occurrence)
        sess_dom = {}
        for s, d in zip(sessions.tolist(), domains.tolist()):
            sess_dom.setdefault(s, d)
        by_dom = {}
        for s in sorted(sess_dom):
            by_dom.setdefault(sess_dom[s], []).append(s)
        dom_order = sorted(by_dom)
        chosen = []
        round_i = 0
        while len(chosen) < max_sessions:
            added = False
            for d in dom_order:
                lst = by_dom[d]
                if round_i < len(lst) and len(chosen) < max_sessions:
                    chosen.append(lst[round_i])
                    added = True
            if not added:
                break
            round_i += 1
        keep_sessions = set(chosen)
        keep = np.array([i for i in range(n) if sessions[i] in keep_sessions],
                        dtype=np.int64)
        idx = keep
    if max_windows is not None and max_windows < len(idx):
        sel = np.unique(np.linspace(0, len(idx) - 1, max_windows).round().astype(int))
        idx = idx[sel]
    return np.sort(idx).astype(np.int64)


def prepare_dataset(dataset, args, config):
    src_dir = os.path.join(args.source_dir, dataset)
    manifest_path = os.path.join(src_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Missing source cache {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        src_manifest = json.load(f)
    meta_npz = np.load(os.path.join(src_dir, "meta.npz"), allow_pickle=True)
    meta = {k: meta_npz[k] for k in meta_npz.files}
    x_path = os.path.join(src_dir, "X.npy")
    mm = np.load(x_path, mmap_mode="r")
    shape = tuple(mm.shape)  # (N,T,2,H,W)
    idx = select_subset_indices(meta, args.max_sessions, args.max_windows)
    X = np.asarray(mm[idx]).astype(np.float32, copy=True)

    # Sensor metadata.  Active cell mask is explicit config or full grid
    # (all_cells); never derived from cache statistics (which would depend on
    # subject/test data and silently drop zero-valued cells).
    cfg_ds = config["datasets"][TC._dataset_key(dataset)]
    layout = cfg_ds["sensor_layout"]

    # UnderPressure per-sample metadata (subject/weight_kg/insole_size) from
    # processed_v1/index.csv (+ processed npz verification with stale-path
    # fallback).  Never fabricate size/area when missing.
    sample_metadata = None
    up_md = None
    if TC._dataset_key(dataset) == "TactileUnderPressureAction":
        up_md = TC.load_underpressure_metadata(
            args.project_root, meta=meta, indices=idx, config=config,
            verify_npz=True)
        sample_metadata = up_md

    sensor = TC.get_sensor_meta(
        dataset, config, args.project_root,
        sample_metadata=sample_metadata)

    hz = float(src_manifest.get("config", {}).get("hz", 1.0))
    sensor["hz"] = hz
    comp_cfg = dict(config.get("component_config", {}))
    comp_cfg["hz"] = hz

    ids = list(args.components) if args.components else \
        TC.component_catalog_ids(config)
    components, refs = TC.compute_components(
        X, sensor, config=config, component_ids=ids, include_refs=True)
    # add simple physical analysis references
    ctx = TC.ComponentContext(X, sensor, comp_cfg)
    phys_refs = TC.compute_physical_refs(ctx)
    refs.update(phys_refs)

    # UnderPressure per-sample metadata into refs.npz (arrays also go to
    # meta.npz below; manifest gets a JSON summary).
    sample_metadata_summary = None
    if up_md is not None:
        refs["subject"] = np.asarray(up_md["subject"], dtype="<U16")
        refs["weight_kg"] = np.asarray(up_md["weight_kg"], dtype=np.float32)
        refs["insole_size"] = np.asarray(up_md["insole_size"],
                                         dtype=np.int64)
        refs["reference_weight_N"] = np.asarray(
            up_md["reference_weight_N"], dtype=np.float32)
        ca = np.asarray(sensor["cell_area"], dtype=np.float32)
        if ca.ndim == 4:
            refs["cell_area_cm2_total_per_foot"] = ca.sum(axis=(2, 3))
        sample_metadata_summary = {
            "subject": {
                "source": "UnderPressure meta.npz / session prefix "
                          "(subject:sequence) / domain",
                "per_sample_files": ["meta.npz", "refs.npz"],
                "by_subject_summary": up_md["by_subject"],
                "n_samples": up_md["n_samples"],
                "session_matches": up_md["session_matches"],
                "subject_fallback_matches":
                    up_md["subject_fallback_matches"],
            },
            "weight_kg": {
                "source": "data/underpressure/processed_v1/index.csv:"
                          "weight_kg (verified against processed npz "
                          "weight_kg where readable)",
                "source_file": up_md["source_file"],
                "per_sample_files": ["meta.npz", "refs.npz"],
                "n_missing_samples": up_md["missing_weight_samples"],
                "conversion_to_reference_weight": up_md["conversion"],
                "column_unit": "kg (mass); converted to reference load N",
            },
            "insole_size": {
                "source": "index.csv:insole_size verified against processed "
                          "npz insole_size and cell_areas table; "
                          "layout.json subject_insole_sizes only as subject "
                          "fallback",
                "source_file": up_md["source_file"],
                "per_sample_files": ["meta.npz", "refs.npz", "sensor.npz"],
                "n_missing_samples": up_md["missing_insole_size_samples"],
                "npz_verification": up_md["npz_verification"],
                "by_subject": up_md["by_subject"],
                "area_tables": {
                    str(k): "sensor.npz:cell_area_by_size_%d" % k
                    for k in sorted((sensor.get("cell_area_by_size") or {}))
                },
            },
            "layout_json_file": up_md.get("layout_json_file"),
        }

    out_ds = os.path.join(args.out_dir, f"{dataset}_components")
    os.makedirs(out_ds, exist_ok=True)
    comp_root = os.path.join(out_ds, "components")
    os.makedirs(comp_root, exist_ok=True)
    comp_entries = {}
    for cid, item in components.items():
        safe = cid.replace("/", "_")
        cdir = os.path.join(comp_root, safe)
        os.makedirs(cdir, exist_ok=True)
        xp = os.path.join(cdir, "X.npy")
        vp = os.path.join(cdir, "V.npy")
        np.save(xp, item["X"])
        np.save(vp, item["V"].astype(np.uint8))
        spec = dict(item["spec"])
        spec["path"] = os.path.join("components", safe)
        spec["X_file"] = "X.npy"
        spec["V_file"] = "V.npy"
        spec["n_valid"] = int(item["V"].sum())
        spec["n_elements"] = int(item["V"].size)
        comp_entries[cid] = spec

    # Cached sensor arrays are full per-sample arrays in cache row order;
    # clear the source-cache selection marker so downstream sample_indices
    # index these cache rows explicitly.
    sensor["per_sample_metadata_selection_applied"] = False
    sensor["per_sample_metadata_selected_indices"] = None
    TC.save_sensor_meta_npz(os.path.join(out_ds, "sensor.npz"), sensor)
    np.savez(os.path.join(out_ds, "refs.npz"), **{
        k: np.asarray(v) for k, v in refs.items()})

    # slice all source meta arrays consistently
    out_meta = {k: np.asarray(v)[idx] for k, v in meta.items()}
    if up_md is not None:
        out_meta["subject"] = np.asarray(up_md["subject"], dtype="<U16")
        out_meta["sequence"] = np.asarray(up_md["sequence"], dtype="<U48")
        out_meta["weight_kg"] = np.asarray(up_md["weight_kg"],
                                           dtype=np.float32)
        out_meta["insole_size"] = np.asarray(up_md["insole_size"],
                                             dtype=np.int64)
    out_meta["src_index"] = idx
    np.savez(os.path.join(out_ds, "meta.npz"), **out_meta)

    manifest = {
        "cache_version": 2,
        "schema": {
            "version": 2,
            "meta_file": "meta.npz",
            "sensor_file": "sensor.npz",
            "refs_file": "refs.npz",
            "component_files": "components/<id>/{X.npy,V.npy}",
            "validity": "V_k has same shape as X_k (uint8 on disk); invalid "
                        "values are stored 0 but must be read via V_k",
            "sensor_keys": [
                "coords", "cell_area", "active_mask", "region_masks",
                "region_names", "coord_origin", "coord_scale_value",
                "optional: cell_area_by_size_<size>, cell_area_sizes, "
                "adjacency, region_id, reference_weight_by_sample"],
            "meta_keys": "source meta arrays plus (UnderPressure) subject, "
                         "sequence, weight_kg, insole_size, src_index",
            "refs_keys": "normalization recovery references, event boundary "
                         "flags, physical refs; per-dataset metadata in "
                         "UnderPressure (subject, weight_kg, insole_size, "
                         "reference_weight_N, cell_area_cm2_total_per_foot)",
            "stage2_object_schema": {
                "reference_objects": ["quasi-static fragment J",
                                      "B[2,H,W]", "s=sum B>0", "F/s",
                                      "q_B,c_B,K_B", "b_k only if defined",
                                      "R_k=X_k-b_k", "F_H,F_not_H",
                                      "L_H,L_not_H"],
                "reference_segment": "recording id, frame/time indices, "
                                     "validity, subject/wear condition, "
                                     "explicit selection params, sample "
                                     "mapping",
                "reference_protocol": "source-domain LOSO excludes target "
                                      "reference; target static fragment is "
                                      "a separately flagged cross-subject "
                                      "with-static-reference setting and is "
                                      "never used in training/encoder/"
                                      "selection",
                "independent_static_objects": "one fragment per subject/wear "
                                              "condition; mappings to dynamic "
                                              "windows are not independent "
                                              "static samples",
                "missing_reference_policy": "missing/invalid references are "
                                            "recorded as missing_reference "
                                            "or not_applicable; never "
                                            "zero-filled",
                "treatments": "generic component x treatment contract lives in "
                              "tactile_treatments.py; legacy norm.* untouched",
                "backward_compatible_with_45_components_and_legacy_norm": True,
            },
        },
        "dataset": dataset,
        "base_dataset": TC._dataset_key(dataset),
        "task_type": "tactile_components",
        "source_cache": {
            "dir": os.path.join(args.source_dir, dataset),
            "manifest_sha256": _file_sha256(manifest_path),
            "manifest_config": src_manifest.get("config", {}),
            "input_shape": list(src_manifest.get("input_shape", shape[1:])),
            "num_classes": src_manifest.get("num_classes"),
            "classes": src_manifest.get("classes", []),
            "environments": src_manifest.get("environments", []),
        },
        "n_windows": int(len(idx)),
        "n_source_windows": int(shape[0]),
        "subset": {
            "max_sessions": args.max_sessions,
            "max_windows": args.max_windows,
            "idx_sha256": hashlib.sha256(
                idx.astype(np.int64).tobytes()).hexdigest(),
        },
        "config": {
            "hz": hz,
            "window_sec": src_manifest.get("config", {}).get("window_sec"),
            "stride_sec": src_manifest.get("config", {}).get("stride_sec"),
            "component_config": comp_cfg,
            "component_config_path": os.path.abspath(args.config) if args.config else TC.DEFAULT_CONFIG_PATH,
        },
        "sensor_layout": TC.sensor_manifest_entry(sensor),
        "sample_metadata": sample_metadata_summary,
        "load_conversion_note": sensor.get("load_conversion_note", ""),
        "event_boundary_policy": {
            "policy": "fixed_window_contact_statistics_mainline__"
                      "single_event_analysis_separate",
            "description": "Mainline timing quantities are fixed-window "
                           "contact statistics from the raw contact mask "
                           "without smoothing/gap-filling/longest-run "
                           "selection: per-cell total contact duration "
                           "D_i=dt*sum_t M_i(t) (time.contact_duration_map), "
                           "per-foot total contact duration "
                           "D_l=dt*sum_t 1[exists i: M_li(t)=1] "
                           "(time.contact_duration_foot), window first/last "
                           "observed contact times (not true touchdown/"
                           "landing; V=0 when no contact) and window span "
                           "t_last-t_first (refs foot_window_contact_span; a "
                           "span, not single-support duration). Multiple "
                           "contact runs remain valid for all window "
                           "statistics; no contact gives valid total duration "
                           "0. Separate single-contact-event analysis "
                           "quantities (norm.phase_field, "
                           "time.post_contact_peak_region, "
                           "time.region_load_diff) require exactly one "
                           "contiguous contact run and mark multi-contact "
                           "samples invalid with reason code 2 "
                           "(multi_contact_span), without affecting window "
                           "statistics. Contact on the first/last frame of a "
                           "fixed-duration window may be a truncated event; "
                           "boundary flags cell/foot_contact_at_window_start/"
                           "end and cell/foot_single_event_touches_window_"
                           "boundary are stored in refs.npz and do not "
                           "silently zero V_k. n_contacts / reason metadata "
                           "is recorded in refs.npz and config "
                           "contact_event_policy.",
            "refs_keys": [
                "cell_contact_at_window_start",
                "cell_contact_at_window_end",
                "foot_contact_at_window_start",
                "foot_contact_at_window_end",
                "cell_single_event_touches_window_boundary",
                "foot_single_event_touches_window_boundary",
                "foot_n_contacts",
                "foot_single_event_valid",
                "foot_single_event_invalid_reason_code",
                "foot_window_first_contact_time",
                "foot_window_last_contact_time",
                "foot_window_contact_span",
                "region_n_contacts",
                "region_single_event_valid",
                "cell_n_contacts",
                "cell_single_event_valid",
                "phase_invalid_reason_code"],
        },
        "static_references": {
            "status": "not_generated_in_prepare_by_default",
            "reference_file": None,
            "mapping_file": None,
            "note": "Use scripts/extract_static_references.py with explicit "
                    "source-data parameters and thresholds, then attach via "
                    "--attach_cache_dir; missing references are recorded, "
                    "never zero-filled. Static reference objects are separate "
                    "from the 45 component files and from legacy norm.*.",
            "objects": ["B", "s", "F_over_s", "q_B", "c_B", "K_B", "b_k",
                        "R_k=X_k-b_k", "F_H", "F_not_H", "L_H", "L_not_H"],
            "reference_segment_non_overlap": "dynamic evaluation windows must "
                                             "not overlap J",
            "protocol_settings": ["direct_loso_no_target_reference",
                                  "cross_subject_with_static_reference"],
        },
        "normalization_references": {
            "refs_file": "refs.npz",
            "keys": {k: list(np.asarray(v).shape) for k, v in refs.items()},
            "zscore_scope": "per-window per-foot over valid active cells; "
                            "restore F = z * sigma + mu with refs "
                            "zscore_mean_std",
            "phase_durations_unit": "s",
            "phase_refs": "phase_durations [N,2], phase_intervals_frames "
                          "[N,2,2], phase_intervals_valid [N,2], "
                          "phase_invalid_reason_code [N,2] (event-analysis "
                          "transform requiring exactly one contiguous contact "
                          "run; multi-contact invalid); resampling is not "
                          "exactly lossless",
            "frame_total_refs": "frame_total_reference_L [N,T,2] restores "
                                "F_i = q_i * L(t) where valid",
            "region_ratio_refs": "region_ratio_reference_L / _Lr restore "
                                 "L_r = q_r * L",
            "coord_scale_refs": "coord_scale_reference_origin/scale and "
                                "coord_cop_reference_raw_cop",
            "weight_refs": "weight_reference [N] + "
                           "weight_reference_valid [N] restore "
                           "F_i = (F_i/w_i) * w_i where valid",
            "weight_normalization": sensor.get("reference_weight"),
            "weight_normalization_note": sensor.get(
                "weight_norm_unavailable_reason"),
            "weight_normalization_missing_note": sensor.get(
                "weight_norm_missing_note"),
        },
        "components": comp_entries,
        "selected_components": ids,
        "physical_groups": {
            "load_magnitude": "载荷大小",
            "contact_geometry": "接触几何",
            "load_distribution": "载荷分布与转移",
            "timing": "接触与发力时序",
            "bilateral": "双脚分工与协调",
            "reference": "完整场共同参照",
        },
        "units_note": sensor["physical_note"],
    }
    _save_json(os.path.join(out_ds, "manifest.json"), manifest)
    print(f"{dataset}: wrote {len(idx)} windows, {len(ids)} components -> {out_ds}")

    if args.save_split_file:
        env_candidates = src_manifest.get("environments")
        if dataset == "TactileSelfActionSession":
            env_candidates = [f"fold{i}" for i in range(5)]
        env_names = splits.infer_env_names(dataset, out_meta, env_candidates,
                                           n_folds=5)
        spec = splits.build_shared_split_spec(
            dataset, out_meta, env_names=env_names,
            holdout_fraction=args.holdout_fraction,
            trial_seed=args.trial_seed)
        # for subset smoke caches, empty envs are dropped with explicit note
        spec_path = args.save_split_file
        if args.save_split_file_per_dataset:
            spec_path = os.path.join(args.save_split_file,
                                     f"{dataset}_split.json")
        splits.save_split_spec(spec_path, spec)
        print(f"  saved split spec -> {spec_path} hash={spec['hash']}")
    return manifest


def _filter_valid_envs_for_subset(args, dataset, meta, env_names):
    """Helper for subset smoke split specs: keep only environments present."""
    present = sorted(set(np.asarray(meta["domain"]).tolist())) \
        if dataset != "TactileSelfActionSession" else None
    return present


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["TactileSelfAction", "TactileUnderPressureAction",
                             "TactileMovePortAction"])
    ap.add_argument("--source_dir",
                    default=os.path.join(_PROJECT_ROOT_DEFAULT, "data", "domainbed_tactile"))
    ap.add_argument("--out_dir",
                    default=os.path.join(_PROJECT_ROOT_DEFAULT, "data", "domainbed_tactile_components"))
    ap.add_argument("--config", default=None,
                    help="Path to tactile_components.json config")
    ap.add_argument("--project_root",
                    default=_PROJECT_ROOT_DEFAULT)
    ap.add_argument("--components", nargs="+", default=None,
                    help="Component ids to compute (default: config default_components)")
    ap.add_argument("--max_sessions", type=int, default=None,
                    help="Smoke: select at most N whole sessions (round-robin over envs)")
    ap.add_argument("--max_windows", type=int, default=None,
                    help="Smoke: cap selected windows (evenly spaced)")
    ap.add_argument("--holdout_fraction", type=float, default=0.2)
    ap.add_argument("--trial_seed", type=int, default=0)
    ap.add_argument("--save_split_file", default=None)
    ap.add_argument("--save_split_file_per_dataset", action="store_true")
    args = ap.parse_args()

    config = TC.load_component_config(args.config)
    os.makedirs(args.out_dir, exist_ok=True)
    for ds in args.datasets:
        try:
            prepare_dataset(ds, args, config)
        except Exception as e:
            print(f"ERROR {ds}: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
